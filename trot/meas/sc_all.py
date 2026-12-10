"""All four SC-CCSD energies, PT2CCSD's and optionally CISD's, from one estimator.

The kinds (:data:`trot.trial.sc_ccsd.SC_CCSD_KINDS`) differ only in how the
same- and opposite-spin doubles enter the overlap: the spin-separated kinds
keep ``N_ss`` and ``N_os`` (asymmetric: ``N^NS_ss``, ``N^NS_os``) apart, the
combined kinds use their sum, and the symmetric kinds the symmetric parts.
Everything linear in the doubles, ``N^NS_ss``, ``N^NS_os`` and per Cholesky
vector ``W^NS_ss(L_g)``, ``W^NS_os(L_g)``, is therefore computed once per spin
part; only occupied-space algebra is repeated for each of the six matrices of
the four kinds (:data:`SLOTS`). The doubles applications are those of one
spin-separated estimator.

The reference overlap is ``<phi|Phi'>``. Each kind contributes the components
``[Omega / <phi|Phi'>, (Omega / <phi|Phi'>) (E - h0)]``, whose block averages
give its energy. Unrestricted overlaps contain square roots; they are continued
per walker in ``PropState.branch``, by the step of a guide whose overlap forms
them (``EstimatorOps.guide_branch``) or else by the mixed-estimator block, and
their signs reach the component kernels through :class:`BranchedWalkers`.

PT2CCSD shares the reference ``|Phi'> = exp(T1)|HF>`` and the doubles: of its
components ``[theta, electronic_0, h_t]`` (:mod:`trot.meas.ptccsd`), ``theta``
is the first-order term in ``T2`` of the kinds' ``Omega / <phi|Phi'>``, and
``electronic_0`` and ``h_t`` the zeroth- and first-order terms of their
``(Omega / <phi|Phi'>) (E - h0)``, so they are formed from the same per-vector
quantities with ``A = I``. The doubles are the stored channels,
``K_ss + K_os``.

CISD (the CISD trial of the same amplitudes, ``c1 = t1`` and ``c2 = t2 + t1 t1``,
on ``|HF>``) has its own Green function and doubles: a model that measures it
(trial :class:`ScAllCisdTrial`) adds the CISD walker part and per-vector terms
of :mod:`trot.meas.cisd_modes` (restricted) or :mod:`trot.meas.ucisd`
(unrestricted) as one more column, with ratio ``Omega_CISD / <phi|Phi'>``.

The estimator sums columns, each a walker-only part plus a sum of per-vector
terms times a per-walker ratio: one per kind, with ratio ``Omega / <phi|Phi'>``,
then CISD's if measured, and three PT2CCSD columns with ratio one
(:data:`PT_COLUMNS`). A walker leaves a kind, CISD, or PT2CCSD as a whole, when
its part there is not finite. :func:`estimates` and :func:`component_names` give
the reported energies and the components.

Population control uses the energy of a ``primary`` kind, normally the guide's
own kind; the guide's local energy is then not evaluated unless
``measure_guide_energy=True``.

Pair sampling evaluates the walker-only parts and an exact Cholesky head for
every column and samples walker--Cholesky pairs for the rest; each pair yields
the terms of all columns. Tuning bounds every column's tail variance with the
per-vector maximum of their second moments.
"""

from __future__ import annotations

import math
import time
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util
from jax.sharding import PartitionSpec as P

from .. import walkers as wk
from ..core.ops import (
    BlockComponentEstimate,
    BlockComponentRetuneResult,
    EstimatorOps,
    d_pt_component_sampling_noise_imag,
    d_pt_component_sampling_noise_real,
    d_pt_estimator_phase_coherence,
    d_pt_walker_proposal_ess,
)
from ..ham.chol import HamChol
from ..trial.sc_ccsd import SC_CCSD_FORMS, SC_CCSD_KINDS
from . import pair_sampling, sc_common
from .pair_sampling import sampling_for_hamiltonian
from .ptccsd import combine_first_order_energy
from .ptccsd_modes import (
    PtccsdModePairTuningCfg,
    PtccsdModePopulationStats,
)

SC_CCSD_ALL = "sc_ccsd_all"
N_KINDS = len(SC_CCSD_KINDS)
CISD_KIND = "cisd"
PT_KIND = "ptccsd"
# The PT2CCSD columns, last, each with ratio one.
PT_COLUMNS = ("theta", "electronic_0", "h_t")
N_PT = len(PT_COLUMNS)


def estimates(cisd: bool = False) -> tuple[str, ...]:
    """Every energy the estimator reports: the kinds', optionally CISD's, then PT2CCSD's."""
    return SC_CCSD_KINDS + ((CISD_KIND,) if cisd else ()) + (PT_KIND,)


def component_names(cisd: bool = False) -> tuple[str, ...]:
    """``[ratio, ratio_energy]`` per kind (and CISD), then PT2CCSD's ratio and columns."""
    pairs = estimates(cisd)[:-1]
    return tuple(name for k in pairs for name in (f"{k}_ratio", f"{k}_ratio_energy")) + (
        f"{PT_KIND}_ratio",
        *(f"{PT_KIND}_{name}" for name in PT_COLUMNS),
    )


ESTIMATES = estimates()
COMPONENT_NAMES = component_names()


class ScAllCisdTrial(NamedTuple):
    """Trial data of the estimator with CISD: the SC-CCSD trial and the CISD trial."""

    sc: Any
    cisd: Any


class Slot(NamedTuple):
    """One amplitude matrix: its kind, the stored channels it sums, and its form."""

    kind: int
    parts: tuple[int, ...]
    symmetric: bool


def _slots() -> tuple[Slot, ...]:
    slots = []
    for index, kind in enumerate(SC_CCSD_KINDS):
        form, separated = SC_CCSD_FORMS[kind]
        for parts in ((0,), (1,)) if separated else ((0, 1),):
            slots.append(Slot(index, parts, form == "symmetric"))
    return tuple(slots)


SLOTS = _slots()


def sum_parts(values, parts: tuple[int, ...]):
    """``sum_p values[p]`` over a slot's stored channels."""
    total = values[parts[0]]
    for p in parts[1:]:
        total = total + values[p]
    return total


def kind_products(values: list, kind: int):
    """Product of per-slot values over one kind's slots."""
    selected = [value for value, slot in zip(values, SLOTS) if slot.kind == kind]
    total = selected[0]
    for value in selected[1:]:
        total = total * value
    return total


# ---------------------------------------------------------------------------
# Components and their combination
# ---------------------------------------------------------------------------


def column_valid(valid):
    """Per-column validity (last axis), the PT2CCSD columns valid only together."""
    pt = jnp.all(valid[..., -N_PT:], axis=-1, keepdims=True)
    return jnp.concatenate(
        [valid[..., :-N_PT], jnp.broadcast_to(pt, valid[..., -N_PT:].shape)], axis=-1
    )


def layout(ratios, weighted):
    """Components in :func:`component_names` order from per-column sums (last axis).

    ``ratios`` and ``weighted`` hold each column's ratio and ratio times its
    value: ``[ratio, ratio (E - h0)]`` per kind (and CISD), then the PT2CCSD
    ratio and its three ratio-weighted columns.
    """
    pairs = jnp.stack([ratios[..., :-N_PT], weighted[..., :-N_PT]], axis=-1)
    pairs = pairs.reshape(pairs.shape[:-2] + (2 * pairs.shape[-2],))
    return jnp.concatenate([pairs, ratios[..., -N_PT:][..., :1], weighted[..., -N_PT:]], -1)


def interleave(ratios: jax.Array, values: jax.Array) -> jax.Array:
    """One walker's components from its column ratios and values (:func:`layout`).

    A kind whose ratio or energy is not finite contributes zeros, so the walker
    drops out of that kind only, as it would from that kind's own estimator;
    PT2CCSD likewise, as a whole.
    """
    valid = column_valid(jnp.isfinite(ratios) & jnp.isfinite(values))
    return layout(jnp.where(valid, ratios, 0.0), jnp.where(valid, ratios * values, 0.0))


def kind_energies(h0, components):
    """The energy of every entry of :func:`estimates` (last axis).

    A kind's (or CISD's) means ``[mean(f), mean(f (E - h0))]``, with ``f = Omega /
    <phi|Phi'>``, give ``h0 + mean(f (E - h0)) / mean(f)``; PT2CCSD's ``[theta,
    electronic_0, h_t]`` means combine as in
    :func:`trot.meas.ptccsd.combine_first_order_energy`.

    Concrete inputs are combined with NumPy: the driver's error analyses call this
    on host arrays for every block grouping, where eager ``jax.numpy`` dispatch
    dominated the analysis time. Traced inputs use ``jax.numpy``.
    """
    traced = isinstance(h0, jax.core.Tracer) or isinstance(components, jax.core.Tracer)
    xp = jnp if traced else np
    if not traced:
        h0, components = np.asarray(h0), np.asarray(components)
    n_pairs = (components.shape[-1] - N_PT - 1) // 2
    pairs = components[..., : 2 * n_pairs].reshape(components.shape[:-1] + (n_pairs, 2))
    pt = components[..., 2 * n_pairs :]
    pt_energy = combine_first_order_energy(h0, pt[..., 1:] / pt[..., :1])
    return xp.concatenate([h0 + pairs[..., 1] / pairs[..., 0], pt_energy[..., None]], axis=-1)


def combine_kind(h0, components, *, index: int):
    return kind_energies(h0, components)[..., index]


def _energies(walker, ham_data: HamChol, meas_ctx, trial_data, batch_size):
    model = meas_ctx.model
    common = model.common(walker, ham_data, meas_ctx, trial_data)
    rows = model.rows(ham_data, meas_ctx, trial_data, slice(None))
    total = sc_common.sum_chol_terms(common, rows, meas_ctx.cfg, trial_data, model, batch_size)
    return common, common.h_t_base + total


def components_kernel(walker, ham_data: HamChol, meas_ctx, trial_data) -> jax.Array:
    """Deterministic components of all kinds; ``memory_mode="low"`` bounds the batch."""
    cfg = meas_ctx.cfg
    batch = cfg.chol_batch_size if cfg.memory_mode == "low" else None
    common, energies = _energies(walker, ham_data, meas_ctx, trial_data, batch)
    return interleave(common.ratios, energies)


def initial_components_kernel(walker, ham_data: HamChol, meas_ctx, trial_data) -> jax.Array:
    common, energies = _energies(
        walker, ham_data, meas_ctx, trial_data, sc_common.INITIAL_ENERGY_CHOL_BATCH_SIZE
    )
    return interleave(common.ratios, energies)


# ---------------------------------------------------------------------------
# Continued square roots travel with the walkers
# ---------------------------------------------------------------------------


@tree_util.register_pytree_node_class
class BranchedWalkers:
    """Walkers with their continued square roots (rows of ``PropState.branch``)."""

    def __init__(self, walkers, roots):
        self.walkers, self.roots = walkers, roots

    @property
    def shape(self):
        return tree_util.tree_leaves(self.walkers)[0].shape

    def __getitem__(self, index):
        return BranchedWalkers(
            tree_util.tree_map(lambda leaf: leaf[index], self.walkers), self.roots[index]
        )

    def tree_flatten(self):
        return (self.walkers, self.roots), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


def with_branch(walkers, branch) -> BranchedWalkers:
    return BranchedWalkers(walkers, branch)


def split_branch(walker):
    """``(walker, continued roots or None)``."""
    if isinstance(walker, BranchedWalkers):
        return walker.walkers, walker.roots
    return walker, None


def _walker_axis(walkers):
    if isinstance(walkers, BranchedWalkers):
        return walkers
    return sc_common._walker_axis(walkers)


# ---------------------------------------------------------------------------
# Pair-sampled block components
# ---------------------------------------------------------------------------


def _head_moments(
    common, indices, ham_data, meas_ctx, trial_data, *, n_chunks, chol_batch_size, square
):
    """Exact head sums and (if ``square``) squared magnitudes, both ``(n_walkers, n_columns)``."""
    zero = jnp.zeros_like(common.h_t_base, dtype=jnp.complex128)
    zero_sq = jnp.zeros_like(jnp.real(common.h_t_base), dtype=jnp.float64)
    head_size = int(indices.shape[0])
    if head_size == 0:
        return zero, zero_sq
    batch_size = head_size if chol_batch_size <= 0 else min(chol_batch_size, head_size)
    n_batches = math.ceil(head_size / batch_size)
    padded = n_batches * batch_size
    batches = jnp.pad(indices, (0, padded - head_size)).reshape(n_batches, batch_size)
    valid = (jnp.arange(padded) < head_size).reshape(n_batches, batch_size)

    def body(carry, xs):
        indices_i, valid_i = xs
        terms = sc_common._index_terms(
            common, indices_i, ham_data, meas_ctx, trial_data, n_chunks=n_chunks
        )
        terms = jnp.where(valid_i[None, :, None], terms, 0.0)
        total = carry[0] + jnp.sum(terms, axis=1, dtype=jnp.complex128)
        squared = carry[1]
        if square:
            squared = squared + jnp.sum(jnp.abs(terms).astype(jnp.float64) ** 2, axis=1)
        return (total, squared), None

    (total, squared), _ = jax.lax.scan(body, (zero, zero_sq), (batches, valid))
    return total, squared


def _local_head_moments(common, ham_data, meas_ctx, trial_data, *, n_chunks, square):
    """The head sums and squares on a Cholesky model mesh, reduced over the model axis."""
    data = meas_ctx.model_sampling
    axes, walker_spec = pair_sampling._local_cholesky_axes(data.mesh)
    zero = jnp.zeros_like(common.h_t_base, dtype=jnp.complex128)
    if data.head_indices.shape[1] == 0:
        return zero, jnp.real(zero).astype(jnp.float64)
    width = data.head_indices.shape[1]
    limit = meas_ctx.component_sampling.head_chol_batch_size
    batch = min(limit, width) if limit > 0 else width

    def local(common, arrays, ctx, trial):
        h = HamChol(*arrays, basis=ham_data.basis)
        pad = (-width) % batch
        indices = jnp.pad(ctx.model_sampling.head_indices[0], (0, pad)).reshape(-1, batch)
        valid = jnp.pad(ctx.model_sampling.head_valid[0], (0, pad)).reshape(-1, batch)
        # As in the PT helper: combining a model-local and a walker zero makes
        # the scan carry vary over the same mesh axes as the summed terms.
        shape = common.h_t_base.shape
        total = jnp.zeros_like(indices, shape=shape, dtype=jnp.complex128) + jnp.zeros_like(
            common.h_t_base, dtype=jnp.complex128
        )
        squared = jnp.real(total).astype(jnp.float64)

        def step(carry, xs):
            idx, keep = xs
            terms = sc_common._index_terms(common, idx, h, ctx, trial, n_chunks=n_chunks)
            terms = jnp.where(keep[None, :, None], terms, 0.0)
            total = carry[0] + jnp.sum(terms, axis=1, dtype=jnp.complex128)
            squared = carry[1]
            if square:
                squared = squared + jnp.sum(jnp.abs(terms).astype(jnp.float64) ** 2, axis=1)
            return (total, squared), None

        sums, _ = jax.lax.scan(step, (total, squared), (indices, valid))
        return jax.tree.map(lambda a: jax.lax.psum(a, "model"), sums)

    return jax.shard_map(
        local,
        mesh=data.mesh,
        axis_names=set(axes),
        in_specs=(
            walker_spec,
            (P(), P(), P("model")),
            pair_sampling._model_context_specs(meas_ctx, sc_common.local_context_specs),
            P(),
        ),
        out_specs=(walker_spec, walker_spec),
    )(common, (ham_data.h0, ham_data.h1, ham_data.chol), meas_ctx, trial_data)


def _valid_pair_terms(common, sample_walker, sample_chol, ham_data, meas_ctx, trial, *, n_chunks=1):
    """Sampled pair terms, zero for kinds in which the walker is not valid (NaN ratio)."""
    terms = sc_common._pair_terms(
        common, sample_walker, sample_chol, ham_data, meas_ctx, trial, n_chunks=n_chunks
    )
    return jnp.where(jnp.isfinite(common.ratios[sample_walker]), terms, 0.0)


def _safe_divide(numerator, denominator):
    return numerator / jnp.where(denominator == 0.0, 1.0, denominator)


def sample_block_components(
    walkers,
    candidate_weights: jax.Array,
    rng_key: jax.Array,
    n_chunks: int,
    ham_data: HamChol,
    meas_ctx,
    trial_data,
) -> BlockComponentEstimate:
    """Exact head and walker-only parts plus a sampled pair tail, for every column.

    ``candidate_weights`` are the guide weights reweighted to the reference
    overlap; each column adds its ratio. Walkers are proposed from the largest
    column weight (optionally mixed with the largest projected head RMS), tail
    vectors from the context's scores, and each pair contributes all columns'
    terms. On a Cholesky model mesh the head and tail are local.
    """
    sampling = meas_ctx.component_sampling
    if sampling is None:
        raise ValueError("All-kind component sampling requires a component sampling config.")
    head_rms = sampling.walker_guide_policy == "head_rms"
    walkers = _walker_axis(walkers)
    n_walkers = int(walkers.shape[0])
    if candidate_weights.shape != (n_walkers,):
        raise ValueError(f"candidate_weights must have shape {(n_walkers,)}.")
    model = meas_ctx.model
    common = wk.vmap_chunked(model.common, n_chunks=n_chunks, in_axes=(0, None, None, None))(
        walkers, ham_data, meas_ctx, trial_data
    )
    finite = jnp.isfinite(candidate_weights)

    if meas_ctx.model_sampling is not None:
        head_sum, head_square = _local_head_moments(
            common, ham_data, meas_ctx, trial_data, n_chunks=n_chunks, square=head_rms
        )
    else:
        head_sum, head_square = _head_moments(
            common,
            meas_ctx.chol_head_indices,
            ham_data,
            meas_ctx,
            trial_data,
            n_chunks=n_chunks,
            chol_batch_size=sampling.head_chol_batch_size,
            square=head_rms,
        )
    energies = common.h_t_base + head_sum  # (n_walkers, n_columns), head only
    # A walker drops out of a kind whose ratio or head energy is not finite only.
    kind_valid = column_valid(
        finite[:, None] & jnp.isfinite(common.ratios) & jnp.isfinite(energies)
    )
    valid = jnp.any(kind_valid, axis=1)
    weights = jnp.where(valid, candidate_weights, 0.0)
    kind_weights = jnp.where(kind_valid, weights[:, None] * common.ratios, 0.0)
    safe_energies = jnp.where(kind_valid, energies, 0.0)
    # Invalid pairs carry a NaN ratio; _valid_pair_terms zeroes their sampled terms.
    tail_common = common._replace(ratios=jnp.where(kind_valid, common.ratios, jnp.nan))
    ratio_sum = jnp.sum(kind_weights, axis=0)
    energy_sum = jnp.sum(kind_weights * safe_energies, axis=0)

    abs_kind = jnp.abs(kind_weights).astype(jnp.float64)
    abs_weights = jnp.max(abs_kind, axis=1)
    abs_sum = jnp.sum(abs_weights)
    walker_prob = jnp.where(abs_sum == 0.0, 1.0 / n_walkers, _safe_divide(abs_weights, abs_sum))
    if head_rms:
        normalized = jnp.abs(_safe_divide(kind_weights, ratio_sum[None, :])).astype(jnp.float64)
        scores = jnp.sqrt(jnp.max(jnp.where(kind_valid, normalized**2 * head_square, 0.0), axis=1))
        scores = jnp.where(valid & jnp.isfinite(scores), scores, 0.0)
        score_sum = jnp.sum(scores)
        guided = jnp.where(score_sum == 0.0, walker_prob, _safe_divide(scores, score_sum))
        mix = sampling.walker_guide_weight_mix
        walker_prob = mix * walker_prob + (1.0 - mix) * guided

    weight_sum = jnp.sum(weights)
    diagnostics: dict[str, jax.Array] = {
        d_pt_estimator_phase_coherence: _safe_divide(
            jnp.abs(weight_sum), jnp.sum(jnp.abs(weights)).astype(jnp.float64)
        ),
        d_pt_walker_proposal_ess: 1.0 / jnp.sum(walker_prob**2),
    }

    tail_size = int(meas_ctx.chol_tail_indices.shape[0])
    if tail_size > 0:

        def sample_tail(key):
            key_walker, key_chol = jax.random.split(key)
            sample_walker = jax.random.choice(
                key_walker, n_walkers, shape=(sampling.pair_sample_size,), p=walker_prob
            )
            sample_rel = jax.random.choice(
                key_chol, tail_size, shape=(sampling.pair_sample_size,), p=meas_ctx.chol_tail_prob
            )
            walker_batch = (n_walkers + n_chunks - 1) // n_chunks
            terms = _valid_pair_terms(
                tail_common,
                sample_walker,
                meas_ctx.chol_tail_indices[sample_rel],
                ham_data,
                meas_ctx,
                trial_data,
                n_chunks=math.ceil(sampling.pair_sample_size / walker_batch),
            )
            scale = walker_prob[sample_walker] * meas_ctx.chol_tail_prob[sample_rel]
            samples = kind_weights[sample_walker] * terms / scale[:, None]
            tail = jnp.mean(samples, axis=0)
            first = sampling.pair_sample_size // 2
            difference = jnp.mean(samples[:first], axis=0) - jnp.mean(samples[first:], axis=0)
            spread = math.sqrt(first * (sampling.pair_sample_size - first))
            return tail, difference * spread / sampling.pair_sample_size

        zero = jnp.zeros(energy_sum.shape, dtype=energy_sum.dtype)
        if meas_ctx.model_sampling is not None:
            tail, half_difference = pair_sampling.local_cholesky_tail(
                tail_common,
                kind_weights,
                walker_prob,
                rng_key,
                ham_data,
                meas_ctx,
                trial_data,
                pair_fn=_valid_pair_terms,
                context_specs_fn=sc_common.local_context_specs,
                n_chunks=n_chunks,
                components=True,
                n_terms=int(energy_sum.shape[0]),
            )
        else:
            tail, half_difference = jax.lax.cond(
                abs_sum > 0.0, sample_tail, lambda key: (zero, zero), rng_key
            )
        energy_sum = energy_sum + tail
        if sampling.track_half_sample_diagnostic:
            # Largest noise over the columns.
            noise = _safe_divide(half_difference, ratio_sum)
            worst = jnp.argmax(jnp.abs(noise))
            diagnostics[d_pt_component_sampling_noise_real] = jnp.real(noise[worst])
            diagnostics[d_pt_component_sampling_noise_imag] = jnp.imag(noise[worst])
    elif sampling.track_half_sample_diagnostic:
        diagnostics[d_pt_component_sampling_noise_real] = jnp.asarray(0.0, dtype=jnp.float64)
        diagnostics[d_pt_component_sampling_noise_imag] = jnp.asarray(0.0, dtype=jnp.float64)

    numerator = layout(ratio_sum, energy_sum)
    return BlockComponentEstimate(weight=weight_sum, numerator=numerator, diagnostics=diagnostics)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


@jax.jit
def _common_batch(walkers, ham_data, meas_ctx, trial_data):
    return jax.vmap(meas_ctx.model.common, in_axes=(0, None, None, None))(
        walkers, ham_data, meas_ctx, trial_data
    )


@jax.jit
def _term_batch(common, chol_indices, ham_data, meas_ctx, trial_data):
    return sc_common._index_terms(common, chol_indices, ham_data, meas_ctx, trial_data, n_chunks=1)


def population_statistics(
    walkers,
    candidate_weights,
    ham_data: HamChol,
    meas_ctx,
    trial_data,
    *,
    n_walker_chunks: int,
    chol_batch_size: int,
):
    """Per-vector moments bounding every column's tail, and the exact energy of every estimate.

    For column ``k`` the pair ``(w, g)`` contributes ``n_kw t_kwg`` to the block
    value, with ``n_kw`` the walker's normalized column weight. The returned
    second moments are the per-vector maxima over columns of ``sum_w |Re n_kw
    t_kwg|^2 / p_w`` (``p_w`` proportional to the largest column weight) with
    zero means, an upper bound for each column's importance-sampling variance.
    """
    started = time.perf_counter()
    walkers = _walker_axis(walkers)
    n_walkers = int(walkers.shape[0])
    n_chol = int(ham_data.chol.shape[0])
    batch = math.ceil(n_walkers / min(n_walker_chunks, n_walkers))
    candidate = np.asarray(jax.device_get(candidate_weights), dtype=np.complex128)

    # Each batch's walker part is computed once and used by both passes.
    batches = []
    for start in range(0, n_walkers, batch):
        stop = min(start + batch, n_walkers)
        index = np.minimum(start + np.arange(batch, dtype=np.int32), n_walkers - 1)
        common = _common_batch(walkers[jnp.asarray(index)], ham_data, meas_ctx, trial_data)
        batches.append((start, stop, common))

    kind_weights = None
    for start, stop, common in batches:
        n_valid = stop - start
        ratios = np.asarray(jax.device_get(common.ratios), dtype=np.complex128)[:n_valid]
        if kind_weights is None:
            kind_weights = np.zeros((n_walkers, ratios.shape[1]), dtype=np.complex128)
        bases = np.asarray(jax.device_get(common.h_t_base), dtype=np.complex128)[:n_valid]
        valid = np.isfinite(candidate[start:stop, None]) & np.isfinite(ratios) & np.isfinite(bases)
        valid = np.asarray(column_valid(jnp.asarray(valid)))
        with np.errstate(invalid="ignore"):
            kind_weights[start:stop] = np.where(valid, candidate[start:stop, None] * ratios, 0.0)
    assert kind_weights is not None
    ratio_sum = np.sum(kind_weights, axis=0)
    if not np.all(np.isfinite(ratio_sum)) or np.any(ratio_sum == 0.0):
        raise ValueError("SC-CCSD calibration population has a zero or nonfinite kind weight.")
    normalized = kind_weights / ratio_sum[None, :]
    abs_weights = np.max(np.abs(kind_weights), axis=1)
    walker_prob = abs_weights / np.sum(abs_weights)

    n_columns = kind_weights.shape[1]
    second = np.zeros((n_columns, n_chol))
    energies = np.zeros(n_columns, dtype=np.complex128)
    for start, stop, common in batches:
        n_valid = stop - start
        norm_b = np.zeros((batch, n_columns), dtype=np.complex128)
        norm_b[:n_valid] = normalized[start:stop]
        prob_b = np.zeros(batch)
        prob_b[:n_valid] = walker_prob[start:stop]
        totals = np.asarray(jax.device_get(common.h_t_base), dtype=np.complex128)
        totals = np.where(norm_b != 0.0, totals, 0.0)
        for c_start in range(0, n_chol, chol_batch_size):
            c_stop = min(c_start + chol_batch_size, n_chol)
            index = np.minimum(c_start + np.arange(chol_batch_size, dtype=np.int32), n_chol - 1)
            terms = _term_batch(common, jnp.asarray(index), ham_data, meas_ctx, trial_data)
            terms = np.asarray(jax.device_get(terms), dtype=np.complex128)[:, : c_stop - c_start]
            # Columns in which a walker is not valid, and nonfinite terms, contribute nothing.
            terms = np.where((norm_b[:, None, :] != 0.0) & np.isfinite(terms), terms, 0.0)
            totals = totals + np.sum(terms, axis=1)
            projected = np.real(norm_b[:, None, :] * terms)  # (walker, vector, column)
            safe_prob = np.where(prob_b > 0.0, prob_b, 1.0)[:, None, None]
            contribution = np.where(prob_b[:, None, None] > 0.0, projected**2 / safe_prob, 0.0)
            second[:, c_start:c_stop] += np.sum(contribution, axis=0).T
        energies += np.sum(norm_b[:n_valid] * totals[:n_valid], axis=0)
    bound = np.max(second, axis=0)
    # Column means (each normalized by its own weight) to the estimates' energies.
    kind_energy = np.real(
        np.asarray(
            kind_energies(float(np.asarray(ham_data.h0)), layout(np.ones(n_columns), energies))
        )
    )
    weights_sum = np.sum(candidate)
    stats = PtccsdModePopulationStats(
        term_means=np.zeros(n_chol),
        term_second_moments=bound,
        rms_scores=np.sqrt(bound),
        exact_block_energy_ha=float(kind_energy[0]),
        phase_coherence=float(abs(weights_sum) / max(np.sum(np.abs(candidate)), 1.0e-300)),
        wall_seconds=time.perf_counter() - started,
        population_term_means=np.zeros((1, n_chol)),
        population_term_second_moments=bound[None, :],
        population_exact_energies_ha=kind_energy[:1].copy(),
    )
    return stats, kind_energy


def retune_sampling(
    state,
    equilibration_components,
    equilibration_weights,
    params,
    ham_data: HamChol,
    estimator_ctx,
    trial_data,
    *,
    reference_overlap,
    guide_data,
    guide_meas_ops,
    guide_meas_ctx,
    advance_blocks,
    tuning_cfg: PtccsdModePairTuningCfg,
    target_error: float | None = None,
    branched: bool = False,
) -> BlockComponentRetuneResult:
    """Calibrate the sampler of every column on exact population statistics and install it."""
    del equilibration_components, equilibration_weights, guide_meas_ctx

    def statistics(walkers, candidate):
        return population_statistics(
            walkers,
            candidate,
            ham_data,
            estimator_ctx,
            trial_data,
            n_walker_chunks=tuning_cfg.tuning_n_chunks,
            chol_batch_size=tuning_cfg.tuning_chol_batch_size,
        )

    return sc_common.retune_component_sampling(
        state,
        params,
        ham_data,
        estimator_ctx,
        trial_data,
        reference_overlap=reference_overlap,
        guide_data=guide_data,
        guide_meas_ops=guide_meas_ops,
        advance_blocks=advance_blocks,
        tuning_cfg=tuning_cfg,
        target_error=target_error,
        statistics=statistics,
        branch_walkers=with_branch if branched else None,
        label="SC-CCSD all-kind",
    )


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def all_estimator_ops(
    model,
    reference_overlap,
    cfg,
    *,
    primary: str = "sc_ccsd",
    component_sampling=None,
    component_tuning: PtccsdModePairTuningCfg | None = None,
    branch_roots=None,
    guide_branch=None,
    cisd: bool = False,
) -> EstimatorOps:
    """Estimator of all four kinds and PT2CCSD (and CISD with ``cisd``).

    ``primary``'s energy controls the population.
    """
    if primary not in SC_CCSD_KINDS:
        raise ValueError(f"primary must be one of {SC_CCSD_KINDS}, got {primary!r}.")
    if component_tuning is not None and component_sampling is None:
        raise ValueError("component_tuning requires an equilibration component_sampling config.")
    branched = branch_roots is not None

    def build(ham_data, trial_data, guide_data=None, guide_ctx=None):
        return sc_common.build_estimator_ctx(
            model,
            ham_data,
            trial_data,
            cfg,
            component_sampling=sampling_for_hamiltonian(component_sampling, ham_data),
            guide_data=guide_data,
            guide_ctx=guide_ctx,
        )

    return EstimatorOps(
        reference_overlap=reference_overlap,
        components=components_kernel,
        initial_components=initial_components_kernel,
        combine_energy=partial(combine_kind, index=SC_CCSD_KINDS.index(primary)),
        component_names=component_names(cisd),
        build_estimator_ctx=build,
        build_estimator_ctx_from_guide=build,
        block_components=sample_block_components if component_sampling is not None else None,
        retune_block_components=(
            partial(
                retune_sampling,
                tuning_cfg=component_tuning,
                reference_overlap=reference_overlap,
                branched=branched,
            )
            if component_tuning is not None
            else None
        ),
        use_for_population_control=True,
        branch_roots=branch_roots,
        branch_walkers=with_branch if branched else None,
        guide_branch=guide_branch,
    )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class KindEnergy(NamedTuple):
    mean_energy_ha: float
    stderr_ha: float
    reliable: bool


def kind_results(
    result, h0, *, error_method: str = "gamma", zeta: float | None = 20.0
) -> dict[str, KindEnergy]:
    """Mean and error of every entry of :func:`estimates` from a run's production blocks.

    Each applies the driver's robust block cleanup (``zeta``, as
    ``estimator_outlier_zeta``) to its own block energies, as it would as the
    estimator of a run.
    """
    from ..driver import _analyze_component_estimator_errors
    from ..stat_utils import component_estimator_outlier_mask

    weights = np.asarray(result.estimator_block_weights)
    components = np.asarray(result.estimator_block_components)
    out = {}
    layouts = {len(component_names(cisd)): cisd for cisd in (False, True)}
    if components.shape[1] not in layouts:
        raise ValueError(
            f"{components.shape[1]} components match neither layout of this estimator "
            f"({sorted(layouts)})."
        )
    for index, kind in enumerate(estimates(layouts[components.shape[1]])):
        combine = partial(combine_kind, index=index)
        _, keep = component_estimator_outlier_mask(h0, weights, components, combine, zeta=zeta)
        analysis = _analyze_component_estimator_errors(
            h0, weights[keep], components[keep], combine, error_method=error_method
        )
        out[kind] = KindEnergy(
            float(analysis.mean), float(analysis.stderr), bool(analysis.reliable)
        )
    return out
