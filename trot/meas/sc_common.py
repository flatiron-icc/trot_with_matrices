"""Shared SC-CCSD measurement machinery for the restricted and unrestricted trials.

Both trials write the local energy as a walker base plus one term per Cholesky
vector, ``E = base + sum_g term_g``. A *model* (restricted or unrestricted)
supplies, as static methods,

* ``common(walker, ham, ctx, trial)``: walker intermediates with ``base`` and
  the PT-CCSD component fields ``theta``, ``electronic_0_base``, ``h_t_base``;
* ``rows(ham, ctx, trial, index)``: the per-vector tensors of the selected
  Cholesky vectors (each with the Cholesky index first);
* ``terms(common, rows, cfg, trial)``: one walker's term for each supplied vector;
* ``tensors(ham, trial)`` / ``extras(ham, trial)``: setup of the stored
  per-vector tensors (model sharded) and of small replicated arrays;
* ``reference_walker(trial)`` and ``force_bias(walker, ham, ctx, trial)``.

Everything else is shared: bounded-memory and model-sharded Cholesky sums, the
CISD-mode walker--Cholesky pair sampler of the guide's block energy, the
PT-CCSD pair sampler of the projected estimator's components (the energy is
reported as ``[0, 0, E - h0]``), population statistics, post-equilibration
retuning and local Cholesky sampling on model meshes.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, tree_util
from jax.sharding import PartitionSpec as P

from .. import walkers as wk
from ..core.ops import (
    BlockComponentEstimate,
    BlockComponentRetuneResult,
    BlockComponentsAdvanceFn,
    BlockEnergyAdvanceFn,
    BlockEnergyEstimate,
    BlockEnergyRetuneResult,
    MeasOps,
    d_energy_head_guard_count,
    d_energy_head_guard_weight,
    d_energy_sampling_noise,
    d_energy_walker_guide_ess,
    d_energy_walker_guide_max_correction,
)
from ..ham.chol import HamChol
from ..sharding import cholesky_model_mesh
from .chol_contract import contract_cholesky
from . import _pt_pair_sampling as pt_sampling
from .cisd_modes import (
    CisdModePairSamplingCfg,
    CisdModePairTuningCfg,
    CisdModePopulationStats,
    average_cisd_mode_population_statistics,
    configure_cisd_mode_pair_sampling,
    select_cisd_mode_pair_sampling,
)
from .pair_sampling import (
    ModelPairSamplingData,
    local_cholesky_head,
    local_cholesky_tail,
    local_common_and_head,
    local_pair_mesh,
    local_pair_tail,
)
from .ptccsd_modes import (
    PtccsdModePairSamplingCfg,
    PtccsdModePairTuningCfg,
    PtccsdModePairTuningResult,
    PtccsdModePopulationStats,
)
from .ptuccsd import PtuccsdMeasCfg

INITIAL_ENERGY_CHOL_BATCH_SIZE = 64
SC_CFG_ATTR = "_sc_ccsd_meas_cfg"

# Memory mode, Cholesky batch size, mixed dtypes and the model mesh.
ScCcsdMeasCfg = PtuccsdMeasCfg


def force_bias_contract(chol: jax.Array, matrix: jax.Array, cfg: ScCcsdMeasCfg) -> jax.Array:
    """``L_g : M`` for every Cholesky vector, for the force bias.

    In high-memory mode one contraction over all vectors, as the CISD guide's
    :func:`trot.meas.cisd._force_bias_chol_contract_high_realimag`; in low-memory
    mode batches of ``cfg.chol_batch_size`` vectors (:func:`contract_cholesky`).
    """
    if cfg.memory_mode == "high":
        cfg = replace(cfg, chol_batch_size=max(cfg.chol_batch_size, int(chol.shape[0])))
    return contract_cholesky(chol, matrix, cfg)


# The projected estimator reuses the PT-CCSD component layout and machinery
# with theta = electronic_0 = 0: combine_first_order_energy then returns
# h0 + h_t, the SC-CCSD energy.
SC_CCSD_ESTIMATOR_COMPONENTS = ("unused_theta", "unused_electronic_0", "energy_minus_h0")


def make_cfg(memory_mode: str, mixed_precision: bool, chol_batch_size: int) -> ScCcsdMeasCfg:
    if memory_mode not in ("low", "high"):
        raise ValueError(f"Unsupported SC-CCSD memory_mode: {memory_mode!r}")
    return ScCcsdMeasCfg(
        memory_mode=memory_mode,  # pyright: ignore[reportArgumentType]
        chol_batch_size=chol_batch_size,
        mixed_real_dtype=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype=jnp.complex64 if mixed_precision else jnp.complex128,
    )


def get_sc_ccsd_meas_cfg(meas_ops: MeasOps) -> ScCcsdMeasCfg | None:
    cfg = getattr(meas_ops, SC_CFG_ATTR, None)
    return cfg if isinstance(cfg, PtuccsdMeasCfg) else None


# ---------------------------------------------------------------------------
# Contexts
# ---------------------------------------------------------------------------


def _children(ctx):
    return (
        ctx.tensors,
        ctx.extras,
        ctx.reference_chol_scores,
        ctx.chol_head_indices,
        ctx.chol_tail_indices,
        ctx.chol_tail_prob,
        ctx.model_sampling,
    )


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ScGuideCtx:
    """Guide context; ``energy_sampling`` drives the block-energy pair sampler."""

    tensors: tuple  # per-vector tensors, Cholesky index first (model sharded)
    extras: tuple  # small replicated arrays
    reference_chol_scores: jax.Array
    chol_head_indices: jax.Array
    chol_tail_indices: jax.Array
    chol_tail_prob: jax.Array
    cfg: ScCcsdMeasCfg
    model: Any
    energy_sampling: CisdModePairSamplingCfg | None = None
    model_sampling: ModelPairSamplingData | None = None

    @property
    def rot_chol(self) -> jax.Array:
        """A per-vector tensor (its leading dimension is the Cholesky count)."""
        return self.tensors[0]

    def tree_flatten(self):
        return _children(self), (self.cfg, self.model, self.energy_sampling)

    @classmethod
    def tree_unflatten(cls, aux, children):
        cfg, model, sampling = aux
        tensors, extras, scores, head, tail, prob, model_sampling = children
        return cls(tensors, extras, scores, head, tail, prob, cfg, model, sampling, model_sampling)


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ScEstimatorCtx:
    """Projected-estimator context; ``component_sampling`` drives component sampling."""

    tensors: tuple
    extras: tuple
    reference_chol_scores: jax.Array
    chol_head_indices: jax.Array
    chol_tail_indices: jax.Array
    chol_tail_prob: jax.Array
    cfg: ScCcsdMeasCfg
    model: Any
    component_sampling: PtccsdModePairSamplingCfg | None = None
    model_sampling: ModelPairSamplingData | None = None

    @property
    def rot_chol(self) -> jax.Array:
        return self.tensors[0]

    def tree_flatten(self):
        return _children(self), (self.cfg, self.model, self.component_sampling)

    @classmethod
    def tree_unflatten(cls, aux, children):
        cfg, model, sampling = aux
        tensors, extras, scores, head, tail, prob, model_sampling = children
        return cls(tensors, extras, scores, head, tail, prob, cfg, model, sampling, model_sampling)


ScCtx = ScGuideCtx | ScEstimatorCtx


@tree_util.register_pytree_node_class
class SpinWalkers:
    """Unrestricted walkers ``(W_a, W_b)`` indexed along the walker axis.

    The PT-CCSD component sampler and its population statistics read
    ``walkers.shape[0]`` and ``walkers[indices]``; this pair supports both.
    """

    def __init__(self, alpha, beta):
        self.alpha, self.beta = alpha, beta

    @property
    def shape(self):
        return self.alpha.shape

    def __getitem__(self, index):
        return SpinWalkers(self.alpha[index], self.beta[index])

    def tree_flatten(self):
        return (self.alpha, self.beta), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


def _walker_axis(walkers):
    return SpinWalkers(*walkers) if isinstance(walkers, (tuple, list)) else walkers


def _new_ctx(cls, model, ham_data: HamChol, trial_data, cfg: ScCcsdMeasCfg, shared=None):
    if ham_data.basis != "restricted":
        raise ValueError("SC-CCSD measurements require HamChol.basis == 'restricted'.")
    cfg = replace(cfg, chol_mesh=cholesky_model_mesh(ham_data.chol))
    if shared is not None:
        print("[setup] reusing the SC-CCSD guide's Cholesky tensors for the estimator", flush=True)
    if shared is None:
        tensors = tuple(model.tensors(ham_data, trial_data))
        extras = tuple(model.extras(ham_data, trial_data))
    else:
        # The guide's tensors, then those the model adds to its base model's.
        tensors, extras = shared.tensors, shared.extras
        if hasattr(model, "added_tensors"):
            tensors = tensors + tuple(model.added_tensors(ham_data, trial_data))
        if hasattr(model, "added_extras"):
            extras = extras + tuple(model.added_extras(ham_data, trial_data))
    return cls(
        tensors=tensors,
        extras=extras,
        reference_chol_scores=jnp.empty((0,), dtype=jnp.float64),
        chol_head_indices=jnp.empty((0,), dtype=jnp.int32),
        chol_tail_indices=jnp.empty((0,), dtype=jnp.int32),
        chol_tail_prob=jnp.empty((0,), dtype=jnp.float64),
        cfg=cfg,
        model=model,
    )


def local_context_specs(ctx):
    specs = jax.tree.map(lambda _: P(), ctx)
    return replace(specs, tensors=tuple(P("model") for _ in ctx.tensors))


# ---------------------------------------------------------------------------
# Deterministic kernels
# ---------------------------------------------------------------------------


def sum_chol_terms(common, rows, cfg, trial, model, batch_size: int | None) -> jax.Array:
    """``sum_g term_g`` over the supplied vectors, in batches when ``batch_size`` is set.

    A term may be a scalar or a vector (one entry per kind) for each vector.
    """

    def local_sum(common, rows, trial):
        n_chol = rows[0].shape[0]

        def terms_sum(batch):
            return jnp.sum(model.terms(common, batch, cfg, trial), axis=0, dtype=jnp.complex128)

        # The walker base has the term shape: a scalar, or one entry per kind.
        zero = jnp.zeros_like(rows[0], shape=jnp.shape(common.base), dtype=jnp.complex128)
        if n_chol == 0:
            return zero

        if batch_size is None or n_chol <= batch_size:
            return zero + terms_sum(rows)
        size: int = batch_size

        def accumulate(index, total):
            start = index * size
            return total + terms_sum(
                tuple(lax.dynamic_slice_in_dim(r, start, size, axis=0) for r in rows)
            )

        n_batches, remainder = divmod(n_chol, size)
        total = lax.fori_loop(0, n_batches, accumulate, zero)
        if remainder:
            start = n_batches * size
            total = total + terms_sum(tuple(r[start:] for r in rows))
        return total

    if batch_size is not None and cfg.chol_mesh is not None:
        return jax.shard_map(
            lambda c, r, t: lax.psum(local_sum(c, r, t), "model"),
            mesh=cfg.chol_mesh,
            in_specs=(P(), tuple(P("model") for _ in rows), P()),
            out_specs=P(),
        )(common, rows, trial)
    return local_sum(common, rows, trial)


def energy_kernel(walker, ham_data: HamChol, meas_ctx: ScCtx, trial_data) -> jax.Array:
    """Deterministic local energy; ``memory_mode="low"`` bounds the Cholesky batch."""
    model, cfg = meas_ctx.model, meas_ctx.cfg
    common = model.common(walker, ham_data, meas_ctx, trial_data)
    rows = model.rows(ham_data, meas_ctx, trial_data, slice(None))
    batch = cfg.chol_batch_size if cfg.memory_mode == "low" else None
    return common.base + sum_chol_terms(common, rows, cfg, trial_data, model, batch)


def initial_energy_kernel(walker, ham_data: HamChol, meas_ctx: ScCtx, trial_data) -> jax.Array:
    """Same energy in bounded Cholesky batches, used once for initialization."""
    model = meas_ctx.model
    common = model.common(walker, ham_data, meas_ctx, trial_data)
    rows = model.rows(ham_data, meas_ctx, trial_data, slice(None))
    total = sum_chol_terms(
        common, rows, meas_ctx.cfg, trial_data, model, INITIAL_ENERGY_CHOL_BATCH_SIZE
    )
    return common.base + total


def force_bias_kernel(walker, ham_data: HamChol, meas_ctx: ScCtx, trial_data) -> jax.Array:
    return meas_ctx.model.force_bias(walker, ham_data, meas_ctx, trial_data)


def force_bias_roots_kernel(walker, ham_data: HamChol, meas_ctx: ScCtx, trial_data):
    """Force bias and the walker's principal roots (continued overlaps)."""
    return meas_ctx.model.force_bias_roots(walker, ham_data, meas_ctx, trial_data)


# ---------------------------------------------------------------------------
# Index-resolved terms shared by both samplers
# ---------------------------------------------------------------------------


def _index_terms(common, indices, ham_data, meas_ctx, trial, *, n_chunks):
    """Terms for every walker at arbitrary Cholesky indices, shape ``(nw, n)``."""
    model = meas_ctx.model
    rows = model.rows(ham_data, meas_ctx, trial, indices)
    return wk.vmap_chunked(
        lambda common_i: model.terms(common_i, rows, meas_ctx.cfg, trial),
        n_chunks=n_chunks,
    )(common)


def _single_walker_index_terms(common, indices, ham_data, meas_ctx, trial, *, n_chunks):
    """One walker's terms at arbitrary indices, mapped in index chunks."""
    model = meas_ctx.model
    return wk.vmap_chunked(
        lambda index: model.terms(
            common, model.rows(ham_data, meas_ctx, trial, index[None]), meas_ctx.cfg, trial
        )[0],
        n_chunks=n_chunks,
        shard_walkers=False,
    )(indices)


def _pair_terms(common, sample_walker, sample_chol, ham_data, meas_ctx, trial, *, n_chunks=1):
    """Terms for drawn walker--Cholesky pairs, gathered one microbatch at a time."""
    model = meas_ctx.model
    return wk.vmap_chunked(
        lambda walker_i, chol_i: model.terms(
            tree_util.tree_map(lambda value: value[walker_i], common),
            model.rows(ham_data, meas_ctx, trial, chol_i[None]),
            meas_ctx.cfg,
            trial,
        )[0],
        n_chunks=n_chunks,
        in_axes=(0, 0),
        shard_walkers=False,
    )(sample_walker, sample_chol)


@partial(
    jax.jit,
    static_argnames=("chol_batch_size", "component"),
    compiler_options={"xla_gpu_autotune_level": 0},
)
def _reference_scores(ham_data, meas_ctx, trial, *, chol_batch_size: int, component: bool):
    """Scores ``|term_g|`` (real part for the estimator) at the Thouless reference."""
    model, cfg = meas_ctx.model, meas_ctx.cfg
    common = model.common(model.reference_walker(trial), ham_data, meas_ctx, trial)

    def scores_of(terms):
        values = jnp.abs(jnp.real(terms) if component else terms).astype(jnp.float64)
        if values.ndim > 1:  # vector terms: the largest over the kinds
            values = jnp.max(values, axis=tuple(range(1, values.ndim)))
        return jnp.maximum(values, 1.0e-300)

    def local_scores(common, ham_local, ctx_local, trial):
        n_local = ctx_local.tensors[0].shape[0]
        terms = _single_walker_index_terms(
            common,
            jnp.arange(n_local, dtype=jnp.int32),
            ham_local,
            ctx_local,
            trial,
            n_chunks=max(1, math.ceil(n_local / chol_batch_size)),
        )
        return scores_of(terms)

    if cfg.chol_mesh is None:
        return local_scores(common, ham_data, meas_ctx, trial)

    def sharded(common, arrays, ctx_local, trial):
        return local_scores(common, HamChol(*arrays, basis=ham_data.basis), ctx_local, trial)

    return jax.shard_map(
        sharded,
        mesh=cfg.chol_mesh,
        in_specs=(P(), (P(), P(), P("model")), local_context_specs(meas_ctx), P()),
        out_specs=P("model"),
    )(common, (ham_data.h0, ham_data.h1, ham_data.chol), meas_ctx, trial)


# ---------------------------------------------------------------------------
# Guide role: pair-sampled block energy (CISD-mode policy)
# ---------------------------------------------------------------------------


def _index_moments_for_walkers(
    common,
    chol_indices,
    ham_data,
    meas_ctx,
    trial,
    *,
    n_walker_chunks: int,
    chol_batch_size: int,
    compute_squared_norm: bool = True,
):
    """Exact head sum and noncancelling real squared norm per walker."""
    head_size = int(chol_indices.shape[0])
    zero_total = jnp.zeros_like(common.base, dtype=jnp.complex128)
    zero_square = jnp.zeros_like(jnp.real(common.base), dtype=jnp.float64)
    if head_size == 0:
        return zero_total, zero_square
    batch_size = head_size if chol_batch_size <= 0 else min(chol_batch_size, head_size)
    n_batches = math.ceil(head_size / batch_size)
    padded = n_batches * batch_size
    indices = jnp.pad(chol_indices, (0, padded - head_size)).reshape(n_batches, batch_size)
    valid = (jnp.arange(padded) < head_size).reshape(n_batches, batch_size)

    def batch_moments(indices_i, valid_i):
        terms = _index_terms(common, indices_i, ham_data, meas_ctx, trial, n_chunks=n_walker_chunks)
        terms = jnp.where(valid_i[None, :], terms, 0.0)
        total = jnp.sum(terms, axis=1, dtype=jnp.complex128)
        if not compute_squared_norm:
            return total, zero_square
        square = jnp.sum(jnp.real(terms).astype(jnp.float64) ** 2, axis=1, dtype=jnp.float64)
        return total, square

    if n_batches == 1:
        return batch_moments(indices[0], valid[0])

    def scan_body(carry, xs):
        total, square = batch_moments(*xs)
        return (carry[0] + total, carry[1] + square), None

    (total, square), _ = lax.scan(scan_body, (zero_total, zero_square), (indices, valid))
    return total, square


def _common_for_walkers(walkers, ham_data, meas_ctx, trial, n_chunks):
    return wk.vmap_chunked(meas_ctx.model.common, n_chunks=n_chunks, in_axes=(0, None, None, None))(
        walkers, ham_data, meas_ctx, trial
    )


def pair_sampled_block_energy(
    walkers,
    weights: jax.Array,
    overlaps: jax.Array,
    rng_key: jax.Array,
    n_chunks: int,
    ham_data: HamChol,
    meas_ctx: ScGuideCtx,
    trial_data,
    e_ref: jax.Array,
    energy_clip_threshold: jax.Array,
) -> jax.Array | BlockEnergyEstimate:
    """Exact Cholesky head plus sampled walker--Cholesky tail of the guide energy.

    This is the CISD-mode estimator: walkers are proposed by weight (optionally
    mixed with their head RMS), tail vectors by the context's scores, and
    guarded walkers contribute ``e_ref``.
    """
    del overlaps
    sampling = meas_ctx.energy_sampling
    if sampling is None:
        raise ValueError("pair_sampled_block_energy requires an energy sampling config.")
    if meas_ctx.model_sampling is not None and sampling.sample_local_walkers:
        raise ValueError(
            "A Cholesky layout already handles local walkers; leave sample_local_walkers=False."
        )
    local_mesh = local_pair_mesh(walkers, sampling.sample_local_walkers)
    if local_mesh is not None:
        common, local_head, local_squared = local_common_and_head(
            local_mesh,
            walkers,
            ham_data,
            meas_ctx,
            trial_data,
            common_fn=meas_ctx.model.common,
            moments_fn=_index_moments_for_walkers,
            n_chunks=n_chunks,
        )
    else:
        common = _common_for_walkers(walkers, ham_data, meas_ctx, trial_data, n_chunks)

    weights_real = jnp.real(weights).astype(jnp.float64)
    weight_sum = jnp.sum(weights_real, dtype=jnp.float64)
    norm_weights = weights_real / jnp.where(weight_sum == 0.0, 1.0, weight_sum)

    if meas_ctx.model_sampling is not None:
        head_sum, head_squared_norm = local_cholesky_head(
            common,
            ham_data,
            meas_ctx,
            trial_data,
            terms_fn=_index_terms,
            context_specs_fn=local_context_specs,
            n_chunks=n_chunks,
        )
        head_energy = jnp.real(common.base + head_sum)
    elif local_mesh is not None:
        head_energy = jnp.real(common.base + local_head)
        head_squared_norm = local_squared
    elif sampling.chol_head_size > 0:
        head_sum, head_squared_norm = _index_moments_for_walkers(
            common,
            meas_ctx.chol_head_indices,
            ham_data,
            meas_ctx,
            trial_data,
            n_walker_chunks=n_chunks,
            chol_batch_size=sampling.head_chol_batch_size,
            compute_squared_norm=sampling.walker_guide_policy == "head_rms",
        )
        head_energy = jnp.real(common.base + head_sum)
    else:
        head_energy = jnp.real(common.base)
        head_squared_norm = jnp.zeros_like(head_energy, dtype=jnp.float64)

    finite_head = jnp.isfinite(head_energy)
    if sampling.guard_head_deviations:
        finite_weights = jnp.where(finite_head, norm_weights, 0.0)
        finite_weight = jnp.sum(finite_weights, dtype=jnp.float64)
        head_center = jnp.sum(
            finite_weights * jnp.where(finite_head, head_energy, 0.0), dtype=jnp.float64
        ) / jnp.where(finite_weight == 0.0, 1.0, finite_weight)
        head_center = jnp.where(finite_weight == 0.0, jnp.real(e_ref), head_center)
        head_guarded = (~finite_head) | (jnp.abs(head_energy - head_center) > energy_clip_threshold)
    else:
        head_guarded = jnp.zeros_like(finite_head)

    safe_head = jnp.where(finite_head, head_energy, jnp.real(e_ref))
    block_head = jnp.sum(
        norm_weights * jnp.where(head_guarded, jnp.real(e_ref), safe_head), dtype=jnp.float64
    )
    accepted_weights = jnp.where(head_guarded, 0.0, norm_weights)
    accepted_weight = jnp.sum(accepted_weights, dtype=jnp.float64)
    accepted_prob = accepted_weights / jnp.where(accepted_weight == 0.0, 1.0, accepted_weight)
    accepted_prob = jnp.where(
        accepted_weight == 0.0,
        jnp.ones_like(accepted_weights) / accepted_weights.shape[0],
        accepted_prob,
    )
    diagnostics: dict[str, jax.Array] = {}
    if sampling.guard_head_deviations:
        diagnostics[d_energy_head_guard_count] = jnp.sum(head_guarded, dtype=jnp.int32)
        diagnostics[d_energy_head_guard_weight] = jnp.sum(
            norm_weights * head_guarded, dtype=jnp.float64
        )

    if sampling.walker_guide_policy == "head_rms":
        scores = jnp.sqrt(jnp.maximum(head_squared_norm, 0.0))
        scores = jnp.where(head_guarded | (~jnp.isfinite(scores)), 0.0, scores)
        guided = accepted_weights * scores
        guided_sum = jnp.sum(guided, dtype=jnp.float64)
        guided_prob = guided / jnp.where(guided_sum == 0.0, 1.0, guided_sum)
        guided_prob = jnp.where(guided_sum == 0.0, accepted_prob, guided_prob)
        mix = sampling.walker_guide_weight_mix
        walker_prob = mix * accepted_prob + (1.0 - mix) * guided_prob
        walker_corrections = jnp.where(walker_prob > 0.0, accepted_weights / walker_prob, 0.0)
        diagnostics[d_energy_walker_guide_ess] = 1.0 / jnp.sum(walker_prob**2, dtype=jnp.float64)
        diagnostics[d_energy_walker_guide_max_correction] = jnp.max(walker_corrections)
    else:
        walker_prob = accepted_prob
        walker_corrections = jnp.full_like(accepted_weights, accepted_weight)

    tail_size = int(meas_ctx.chol_tail_prob.shape[0])
    if tail_size == 0:
        if sampling.track_half_sample_diagnostic:
            diagnostics[d_energy_sampling_noise] = jnp.asarray(0.0, dtype=jnp.float64)
        return BlockEnergyEstimate(block_head, diagnostics) if diagnostics else block_head

    if meas_ctx.model_sampling is not None or local_mesh is not None:
        if meas_ctx.model_sampling is not None:
            tail, noise = local_cholesky_tail(
                common,
                accepted_weights,
                walker_prob,
                rng_key,
                ham_data,
                meas_ctx,
                trial_data,
                pair_fn=_pair_terms,
                context_specs_fn=local_context_specs,
                n_chunks=n_chunks,
            )
        else:
            assert local_mesh is not None
            tail, noise = local_pair_tail(
                local_mesh,
                common,
                accepted_weights,
                walker_prob,
                rng_key,
                ham_data,
                meas_ctx,
                trial_data,
                pair_fn=_pair_terms,
                n_chunks=n_chunks,
            )
        if sampling.track_half_sample_diagnostic:
            diagnostics[d_energy_sampling_noise] = noise
        energy = block_head + tail
        return BlockEnergyEstimate(energy, diagnostics) if diagnostics else energy

    key_walker, key_chol = jax.random.split(rng_key)
    sample_walker = jax.random.choice(
        key_walker,
        weights_real.shape[0],
        shape=(sampling.pair_sample_size,),
        replace=True,
        p=walker_prob,
    )
    sample_rel = jax.random.choice(
        key_chol,
        tail_size,
        shape=(sampling.pair_sample_size,),
        replace=True,
        p=meas_ctx.chol_tail_prob,
    )
    walker_batch = (int(weights_real.shape[0]) + n_chunks - 1) // n_chunks
    terms = _pair_terms(
        common,
        sample_walker,
        meas_ctx.chol_tail_indices[sample_rel],
        ham_data,
        meas_ctx,
        trial_data,
        n_chunks=math.ceil(sampling.pair_sample_size / walker_batch),
    )
    samples = (
        walker_corrections[sample_walker] * jnp.real(terms) / meas_ctx.chol_tail_prob[sample_rel]
    )
    energy = block_head + jnp.mean(samples, dtype=jnp.float64)
    if sampling.track_half_sample_diagnostic:
        first = sampling.pair_sample_size // 2
        second = sampling.pair_sample_size - first
        scale = math.sqrt(first * second) / sampling.pair_sample_size
        diagnostics[d_energy_sampling_noise] = scale * (
            jnp.mean(samples[:first], dtype=jnp.float64)
            - jnp.mean(samples[first:], dtype=jnp.float64)
        )
    return BlockEnergyEstimate(energy, diagnostics) if diagnostics else energy


@jax.jit
def _population_common_batch(walkers, ham_data, meas_ctx, trial_data):
    return jax.vmap(meas_ctx.model.common, in_axes=(0, None, None, None))(
        walkers, ham_data, meas_ctx, trial_data
    )


@jax.jit
def _population_term_batch(common, chol_indices, ham_data, meas_ctx, trial_data):
    return _index_terms(common, chol_indices, ham_data, meas_ctx, trial_data, n_chunks=1)


def _take_walkers(walkers, indices):
    return tree_util.tree_map(lambda leaf: leaf[jnp.asarray(indices)], walkers)


def stream_population_statistics(
    walkers,
    weights: jax.Array,
    ham_data: HamChol,
    meas_ctx: ScGuideCtx,
    trial_data,
    *,
    n_walker_chunks: int = 10,
    chol_batch_size: int = 16,
) -> CisdModePopulationStats:
    """Weighted term moments without storing an ``Nw x Nchol`` table (CISD-mode policy)."""
    if n_walker_chunks <= 0 or chol_batch_size <= 0:
        raise ValueError("n_walker_chunks and chol_batch_size must be positive.")
    started = time.perf_counter()
    n_walkers = int(weights.shape[0])
    n_chol = int(meas_ctx.tensors[0].shape[0])
    walker_batch = math.ceil(n_walkers / min(n_walker_chunks, n_walkers))
    weights_np = np.maximum(
        np.real(np.asarray(jax.device_get(weights), dtype=np.complex128)), 0.0
    ).astype(np.float64)
    weight_sum = float(np.sum(weights_np))
    norm_weights = (
        weights_np / weight_sum
        if np.isfinite(weight_sum) and weight_sum > 0.0
        else np.full(n_walkers, 1.0 / n_walkers)
    )
    term_means = np.zeros(n_chol)
    term_second = np.zeros(n_chol)
    local_energies = np.empty(n_walkers)
    for w_start in range(0, n_walkers, walker_batch):
        w_stop = min(w_start + walker_batch, n_walkers)
        n_valid = w_stop - w_start
        idx = np.minimum(w_start + np.arange(walker_batch, dtype=np.int32), n_walkers - 1)
        common = _population_common_batch(
            _take_walkers(walkers, idx), ham_data, meas_ctx, trial_data
        )
        base = np.real(np.asarray(jax.device_get(common.base), dtype=np.complex128))
        term_sum = np.zeros(walker_batch)
        batch_weights = np.zeros(walker_batch)
        batch_weights[:n_valid] = norm_weights[w_start:w_stop]
        for c_start in range(0, n_chol, chol_batch_size):
            c_stop = min(c_start + chol_batch_size, n_chol)
            n_c = c_stop - c_start
            c_idx = np.minimum(c_start + np.arange(chol_batch_size, dtype=np.int32), n_chol - 1)
            terms = _population_term_batch(
                common, jnp.asarray(c_idx), ham_data, meas_ctx, trial_data
            )
            terms = np.real(np.asarray(jax.device_get(terms), dtype=np.complex128))[:, :n_c]
            term_sum += np.sum(terms, axis=1)
            term_means[c_start:c_stop] += np.sum(batch_weights[:, None] * terms, axis=0)
            term_second[c_start:c_stop] += np.sum(batch_weights[:, None] * terms**2, axis=0)
        local_energies[w_start:w_stop] = base[:n_valid] + term_sum[:n_valid]
    exact = float(np.sum(norm_weights * local_energies))
    sum_w2 = float(np.sum(norm_weights**2))
    variance = float(
        np.sum(norm_weights * (local_energies - exact) ** 2) / max(1.0e-300, 1.0 - sum_w2)
    )
    return CisdModePopulationStats(
        term_means=term_means,
        term_second_moments=term_second,
        rms_scores=np.sqrt(np.maximum(term_second, 0.0)),
        local_energies=local_energies,
        exact_block_energy_ha=exact,
        independent_population_std_ha=math.sqrt(max(0.0, variance * sum_w2)),
        wall_seconds=time.perf_counter() - started,
        population_term_means=term_means[None, :],
        population_term_second_moments=term_second[None, :],
    )


def configure_guide_sampling(
    meas_ctx: ScGuideCtx, sampling: CisdModePairSamplingCfg, scores: jax.Array
) -> ScGuideCtx:
    """The CISD-mode head/tail installer; it only touches the shared sampler fields."""
    configured = configure_cisd_mode_pair_sampling(
        meas_ctx, sampling, scores  # pyright: ignore[reportArgumentType]
    )
    return cast(ScGuideCtx, configured)


def retune_pair_sampling(
    state,
    equilibration_energies: jax.Array,
    equilibration_weights: jax.Array,
    params,
    ham_data: HamChol,
    meas_ctx: ScGuideCtx,
    trial_data,
    *,
    advance_blocks: BlockEnergyAdvanceFn,
    tuning_cfg: CisdModePairTuningCfg,
    target_error: float | None = None,
) -> BlockEnergyRetuneResult:
    """Tune and install the production guide-energy sampler (CISD-mode policy)."""
    if meas_ctx.model_sampling is not None:
        raise ValueError(
            "Local Cholesky sampling requires frozen settings (no automatic retuning)."
        )
    if meas_ctx.energy_sampling is not None and meas_ctx.energy_sampling.sample_local_walkers:
        raise ValueError("Local walker sampling currently requires frozen settings (no retuning).")
    del equilibration_energies, equilibration_weights
    populations = []
    for index in range(tuning_cfg.tuning_population_count):
        if index > 0:
            state, _, _ = advance_blocks(
                state, n_blocks=tuning_cfg.tuning_population_spacing_blocks
            )
            jax.block_until_ready(state)
        stats_i = stream_population_statistics(
            state.walkers,
            state.weights,
            ham_data,
            meas_ctx,
            trial_data,
            n_walker_chunks=tuning_cfg.tuning_n_chunks,
            chol_batch_size=tuning_cfg.tuning_chol_batch_size,
        )
        populations.append(stats_i)
        state = state._replace(
            e_estimate=jnp.asarray(
                stats_i.exact_block_energy_ha, dtype=jnp.result_type(state.e_estimate)
            )
        )
        print(
            f"[SC-CCSD sampling] population {index + 1}/{tuning_cfg.tuning_population_count}: "
            f"exact energy={stats_i.exact_block_energy_ha:.10f} Ha, "
            f"statistics_seconds={stats_i.wall_seconds:.1f}."
        )
    stats = average_cisd_mode_population_statistics(populations)
    snapshots = np.asarray([p.exact_block_energy_ha for p in populations])
    if snapshots.size > 1:
        calibration_std = float(np.std(snapshots, ddof=1))
        source = "exact calibration-population standard deviation"
    else:
        calibration_std = stats.independent_population_std_ha
        source = "independent population standard deviation fallback"
    selected = select_cisd_mode_pair_sampling(
        stats,
        tuning_cfg,
        n_walkers=int(state.weights.shape[0]),
        reference_guide_scores=np.asarray(jax.device_get(meas_ctx.reference_chol_scores)),
        calibration_std_ha=calibration_std,
        calibration_source=source,
        final_error_target_ha=target_error,
        n_blocks=int(params.n_blocks) if params is not None else None,
    )
    scores = (
        stats.rms_scores
        if tuning_cfg.guide_policy == "population_rms"
        else np.asarray(jax.device_get(meas_ctx.reference_chol_scores))
    )
    production_ctx = configure_guide_sampling(
        meas_ctx, selected.sampling, jnp.asarray(scores, dtype=jnp.float64)
    )
    print(
        "[SC-CCSD sampling] selected guide-energy estimator: "
        f"chol_head_size={selected.sampling.chol_head_size}/{stats.rms_scores.size}, "
        f"pair_sample_size={selected.sampling.pair_sample_size}, "
        f"tail_std={selected.estimated_tail_std_ha:.3e} Ha, "
        f"target={selected.target_tail_std_ha:.3e} Ha ({selected.target_tail_std_source})."
    )
    state = state._replace(
        e_estimate=jnp.asarray(stats.exact_block_energy_ha, dtype=jnp.result_type(state.e_estimate))
    )
    return BlockEnergyRetuneResult(
        state=state,
        meas_ctx=production_ctx,
        initial_n_chunks=tuning_cfg.production_initial_n_chunks,
        settling_blocks=tuning_cfg.settling_blocks,
    )


def build_guide_ctx(
    model,
    ham_data: HamChol,
    trial_data,
    cfg: ScCcsdMeasCfg,
    *,
    energy_sampling: CisdModePairSamplingCfg | None = None,
) -> ScGuideCtx:
    ctx = _new_ctx(ScGuideCtx, model, ham_data, trial_data, cfg)
    if energy_sampling is None:
        return ctx
    if energy_sampling.chol_head_size > int(ham_data.chol.shape[0]):
        raise ValueError("chol_head_size must not exceed the number of Cholesky vectors.")
    scores = _reference_scores(
        ham_data,
        ctx,
        trial_data,
        chol_batch_size=energy_sampling.guide_chol_batch_size,
        component=False,
    )
    ctx = replace(ctx, reference_chol_scores=scores)
    return configure_guide_sampling(ctx, energy_sampling, scores)


# ---------------------------------------------------------------------------
# Estimator role: pair-sampled components (PT-CCSD machinery)
# ---------------------------------------------------------------------------


def _component_terms(terms: jax.Array) -> jax.Array:
    """Map energy terms into the PT ``[electronic_0, h_t]`` term layout."""
    return jnp.stack([jnp.zeros_like(terms), terms], axis=-1)


def _estimator_head_terms(common, indices, h, ctx, trial, *, n_chunks):
    return _component_terms(_index_terms(common, indices, h, ctx, trial, n_chunks=n_chunks))


def _estimator_pair_terms(common, sample_walker, sample_chol, h, ctx, trial, *, n_chunks=1):
    return _component_terms(
        _pair_terms(common, sample_walker, sample_chol, h, ctx, trial, n_chunks=n_chunks)
    )


def _components(energy: jax.Array, h0: jax.Array) -> jax.Array:
    zero = jnp.zeros_like(energy)
    return jnp.stack([zero, zero, energy - h0])


def components_kernel(walker, ham_data: HamChol, meas_ctx: ScCtx, trial_data) -> jax.Array:
    """Deterministic ``[0, 0, E - h0]`` for the PT component layout."""
    return _components(energy_kernel(walker, ham_data, meas_ctx, trial_data), ham_data.h0)


def initial_components_kernel(walker, ham_data: HamChol, meas_ctx: ScCtx, trial_data):
    energy = initial_energy_kernel(walker, ham_data, meas_ctx, trial_data)
    return _components(energy, ham_data.h0)


def pair_sampled_block_components(
    walkers,
    candidate_weights: jax.Array,
    rng_key: jax.Array,
    n_chunks: int,
    ham_data: HamChol,
    meas_ctx: ScEstimatorCtx,
    trial_data,
) -> BlockComponentEstimate:
    """Exact complex block weight and sampled energy numerator (PT-CCSD sampler)."""
    return pt_sampling.sample_block_components(
        _walker_axis(walkers),
        candidate_weights,
        rng_key,
        n_chunks,
        ham_data,
        meas_ctx,
        trial_data,
        common_fn=meas_ctx.model.common,
        terms_fn=_estimator_head_terms,
        pair_fn=_estimator_pair_terms,
        context_specs_fn=local_context_specs,
    )


@jax.jit
def _estimator_term_batch(common, chol_indices, ham_data, meas_ctx, trial_data):
    return _estimator_head_terms(common, chol_indices, ham_data, meas_ctx, trial_data, n_chunks=1)


def stream_estimator_statistics(
    walkers,
    candidate_weights,
    ham_data,
    meas_ctx,
    trial_data,
    *,
    n_walker_chunks=10,
    chol_batch_size=16,
) -> PtccsdModePopulationStats:
    return pt_sampling.stream_population_statistics(
        _walker_axis(walkers),
        candidate_weights,
        ham_data,
        meas_ctx,
        trial_data,
        n_walker_chunks=n_walker_chunks,
        chol_batch_size=chol_batch_size,
        common_batch=_population_common_batch,
        term_batch=_estimator_term_batch,
        stats_type=PtccsdModePopulationStats,
        label="SC-CCSD",
    )


def _average_estimator_statistics(population_stats):
    return pt_sampling.average_population_statistics(
        population_stats, stats_type=PtccsdModePopulationStats
    )


def _select_estimator_sampling(stats, cfg, **kwargs):
    return pt_sampling.select_pair_sampling(
        stats,
        cfg,
        sampling_type=PtccsdModePairSamplingCfg,
        result_type=PtccsdModePairTuningResult,
        **kwargs,
    )


def configure_estimator_sampling(meas_ctx, sampling, guide_scores):
    return pt_sampling.configure_pair_sampling(
        meas_ctx, sampling, guide_scores, n_chol=meas_ctx.tensors[0].shape[0]
    )


def retune_component_sampling(
    state,
    params,
    ham_data: HamChol,
    estimator_ctx: ScEstimatorCtx,
    trial_data,
    *,
    reference_overlap,
    guide_data,
    guide_meas_ops: MeasOps,
    advance_blocks: BlockComponentsAdvanceFn,
    tuning_cfg: PtccsdModePairTuningCfg,
    target_error: float | None,
    statistics,
    branch_roots=None,
    branch_walkers=None,
    label: str = "SC-CCSD",
) -> BlockComponentRetuneResult:
    """Calibrate an SC estimator's pair sampler on exact population statistics.

    ``statistics(walkers, candidate_weights)`` returns the per-vector moments
    and the exact energy of every measured kind. Continued square roots enter
    the reference overlap through ``branch_roots``, as in the block scanner, or
    reach ``statistics`` with the walkers through ``branch_walkers``. A relative
    tail target follows the smallest calibration spread among the kinds.
    """
    if estimator_ctx.model_sampling is not None:
        raise ValueError(
            "Local Cholesky sampling requires frozen settings (no automatic retuning)."
        )
    if tuning_cfg.tuning_population_count < 2 and tuning_cfg.target_tail_std_ha is None:
        raise ValueError(
            f"{label} pair tuning requires at least two calibration populations or "
            "target_tail_std_ha."
        )
    populations, energies = [], []
    for index in range(tuning_cfg.tuning_population_count):
        if index > 0:
            state, _, _ = advance_blocks(
                state, n_blocks=tuning_cfg.tuning_population_spacing_blocks
            )
            jax.block_until_ready(state)
        n_chunks = min(tuning_cfg.tuning_n_chunks, int(state.weights.shape[0]))
        overlap = partial(wk.vmap_chunked, n_chunks=n_chunks, in_axes=(0, None))
        guide = overlap(guide_meas_ops.overlap)(state.walkers, guide_data)
        reference = overlap(reference_overlap)(state.walkers, trial_data)
        if state.guide_sign is not None:
            # The stored walkers carry the continued guide's absorbed branch signs.
            reference = reference / state.guide_sign
        walkers = state.walkers
        if branch_walkers is not None:
            walkers = branch_walkers(state.walkers, state.branch)
        elif branch_roots is not None:
            principal = overlap(branch_roots)(state.walkers, trial_data)
            reference = reference * jnp.prod(state.branch / principal, axis=-1)
        ratio = reference / guide
        candidate = jnp.where(jnp.isfinite(ratio), state.weights * ratio, 0.0)
        stats_i, energies_i = statistics(walkers, candidate)
        populations.append(stats_i)
        energies.append(np.asarray(energies_i, dtype=np.float64))
        print(
            f"[{label} sampling] population {index + 1}/{tuning_cfg.tuning_population_count}: "
            "exact energies=" + ", ".join(f"{e:.10f}" for e in energies_i) + " Ha, "
            f"statistics_seconds={stats_i.wall_seconds:.1f}."
        )
    stats = _average_estimator_statistics(populations)
    energies = np.asarray(energies)
    if energies.shape[0] > 1:
        calibration_std = float(np.min(np.std(energies, axis=0, ddof=1)))
        source = "smallest exact calibration-population standard deviation"
    else:
        calibration_std = float("nan")
        source = "unavailable (one calibration population)"
    reference_scores = np.asarray(jax.device_get(estimator_ctx.reference_chol_scores))
    selected = _select_estimator_sampling(
        stats,
        tuning_cfg,
        n_walkers=int(state.weights.shape[0]),
        reference_guide_scores=reference_scores,
        calibration_std_ha=calibration_std,
        calibration_source=source,
        final_error_target_ha=target_error,
        n_blocks=int(params.n_blocks),
    )
    scores = stats.rms_scores if tuning_cfg.guide_policy == "population_rms" else reference_scores
    production_ctx = configure_estimator_sampling(
        estimator_ctx, selected.sampling, jnp.asarray(scores, dtype=jnp.float64)
    )
    print(
        f"[{label} sampling] selected: "
        f"chol_head_size={selected.sampling.chol_head_size}/{stats.rms_scores.size}, "
        f"pair_sample_size={selected.sampling.pair_sample_size}, "
        f"tail_std={selected.estimated_tail_std_ha:.3e} Ha, "
        f"target={selected.target_tail_std_ha:.3e} Ha ({selected.target_tail_std_source})."
    )
    return BlockComponentRetuneResult(
        state=state,
        estimator_ctx=production_ctx,
        initial_n_chunks=tuning_cfg.production_initial_n_chunks,
        settling_blocks=tuning_cfg.settling_blocks,
    )


def retune_estimator_sampling(
    state,
    equilibration_components,
    equilibration_weights,
    params,
    ham_data: HamChol,
    estimator_ctx: ScEstimatorCtx,
    trial_data,
    *,
    reference_overlap,
    guide_data,
    guide_meas_ops: MeasOps,
    guide_meas_ctx,
    advance_blocks: BlockComponentsAdvanceFn,
    tuning_cfg: PtccsdModePairTuningCfg,
    target_error: float | None = None,
    branch_roots=None,
) -> BlockComponentRetuneResult:
    """Calibrate the single-kind estimator sampler on exact population statistics."""
    del equilibration_components, equilibration_weights, guide_meas_ctx

    def statistics(walkers, candidate):
        stats = stream_estimator_statistics(
            walkers,
            candidate,
            ham_data,
            estimator_ctx,
            trial_data,
            n_walker_chunks=tuning_cfg.tuning_n_chunks,
            chol_batch_size=tuning_cfg.tuning_chol_batch_size,
        )
        return stats, [stats.exact_block_energy_ha]

    return retune_component_sampling(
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
        branch_roots=branch_roots,
    )


def build_estimator_ctx(
    model,
    ham_data: HamChol,
    trial_data,
    cfg: ScCcsdMeasCfg,
    *,
    component_sampling: PtccsdModePairSamplingCfg | None = None,
    guide_data=None,
    guide_ctx=None,
) -> ScEstimatorCtx:
    # As PT-UCCSD shares the guide's beta Cholesky tensor: reuse an SC guide's
    # per-vector tensors when the models build the same tensors from the same orbitals.
    # A model extending another (``base_model``) shares that model's tensors.
    base = getattr(model, "base_model", model)
    shared = None
    if (
        isinstance(guide_ctx, ScGuideCtx)
        and guide_ctx.model.tensors is base.tensors
        and guide_ctx.model.extras is base.extras
        and model.same_reference(trial_data, guide_data)
    ):
        shared = guide_ctx
    ctx = _new_ctx(ScEstimatorCtx, model, ham_data, trial_data, cfg, shared)
    if component_sampling is None:
        return ctx
    if component_sampling.chol_head_size > int(ham_data.chol.shape[0]):
        raise ValueError("chol_head_size must not exceed the number of Cholesky vectors.")
    scores = _reference_scores(
        ham_data,
        ctx,
        trial_data,
        chol_batch_size=component_sampling.guide_chol_batch_size,
        component=True,
    )
    return configure_estimator_sampling(ctx, component_sampling, scores)
