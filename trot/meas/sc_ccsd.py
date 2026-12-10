"""Force bias and local energy of the restricted SC-CCSD trial.

Notation follows :mod:`trot.trial.sc_ccsd`; further, ``C = mo_t`` with occupied
rows ``C_occ``, ``R_v`` the virtual columns of ``R``, ``S_v`` the retained-virtual
columns of the identity, and for a Cholesky vector ``L_g`` (symmetric, as ``h1``)
``lg_g = tr(G L_g)`` and ``lg1_g = C^H L_g R^T``. For a one-body operator X acting
on the walker, the draft's ``Y_c(X)`` reduces to ``A_c^{-1} dNt_c[X]`` with

    dNt_c[X] = 1/2 (z_c Lam[X]^T + (K_c Lam[X]) g^T),   Lam[X] = (G X (1 - G))[occ, vir],

symmetrized for the symmetric forms. Its trace is linear in ``Lam[X]``:
``sum_c tr Y_c(X) = <Lam[X], Z>`` with ``Z = sum_c 1/2 (A_c^{-1} z_c + K_c (A_c^{-T} g))``.

As in the PT-CCSD mode kernels, ``G = C^* R`` and the virtual complement is
``G[:, vir] - S_v = B P`` with ``B = [C^*, S_v]`` and ``P = [R_v; -I]``
(``greenp_coeff``). Hence ``Lam[L] = -C_occ Q`` with ``Q = (R L B) P`` and
``R L B = [lg1^T, R L[:, vir]]``: only the retained virtual rows of each
Cholesky vector enter beyond the half rotation ``C^H L``. With ``Zt = C_occ^T Z``:

* force bias: ``v_g = 2 lg_g - 2 <Q_g, Zt> = 2 lg_g - 2 L_g : (B (Zt P^T)^T R)``,
* local energy: ``E = base + sum_g term_g``, where the walker-only base is
  ``h0 + 2 h1:G - 2 <R h1 B P, Zt>`` and every Cholesky vector contributes

      term_g = 2 lg_g^2 - tr(lg1_g^2) + 2 lg_g t_g + 2 tr(Q_g Zt^T lg1_g^T)
               + sum_c <K_c Lam_g, A_c^{-T} Lam_g> + t_g^2 / 2 - 2 sum_c tr(y_cg^2),

  with ``t_g = -2 <Q_g, Zt>`` and ``y_cg = A_c^{-1} dNt_c[L_g]``.

The expression equals ``[H acting on the walker inside Omega] / Omega``, so the
force bias and energy follow from exact first and second derivatives of the
trial overlap. Pair sampling, batching and sharding come from :mod:`trot.meas.sc_common`.

Precision follows the CISD and PT-CCSD mode kernels: half rotations, the
reference two-body energy and the walker-level algebra keep input precision;
the walker's own doubles applications project at the stored mode dtype and
reconstruct in float64 (as :func:`trot.trial.cisd_modes.mode_apply`); the
Cholesky products beyond the half rotation, the per-Cholesky doubles
applications and the per-vector occupied-space algebra use the mixed dtypes.
Compressed eigenvectors may be stored in float32.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.ops import (
    EstimatorOps,
    MeasOps,
    k_energy,
    k_energy_init,
    k_force_bias,
    k_force_bias_roots,
)
from ..core.system import System
from ..ham.chol import HamChol
from ..trial.sc_ccsd import (
    ScTrial,
    amplitude_matrices,
    apply_channels,
    apply_channels_each,
    occupied_virtual_green,
    overlap_r,
    pad_core,
    reference_half_green,
)
from . import sc_all, sc_common
from .chol_contract import contract_half_rotated
from .chol_setup import transform_cholesky
from ..sharding import cholesky_model_mesh
from ..trial.cisd_modes import CisdModeTrial
from .cisd import CisdMeasCfg
from .cisd_modes import (
    CisdModeEnergyCommon,
    CisdModeMeasCtx,
    CisdModePairSamplingCfg,
    CisdModePairTuningCfg,
    _build_lci1,
    _cisd_mode_chol_terms,
    _cisd_mode_energy_common,
)
from .pair_sampling import InitialSampling, sampling_for_hamiltonian
from .ptccsd import combine_first_order_energy
from .ptccsd_modes import PtccsdModePairSamplingCfg, PtccsdModePairTuningCfg, _energy_gl_batched
from .sc_common import ScCcsdMeasCfg, ScCtx, get_sc_ccsd_meas_cfg, make_cfg

_SETUP_CHOL_BATCH_SIZE = 256

__all__ = [
    "ScCcsdMeasCfg",
    "build_estimator_ctx",
    "build_meas_ctx",
    "get_sc_ccsd_meas_cfg",
    "make_sc_ccsd_estimator_ops",
    "make_sc_ccsd_meas_ops",
]


class ScCcsdWalker(NamedTuple):
    """Walker data shared by the overlap derivatives (input precision; the channel
    applications as :func:`trot.trial.sc_ccsd.apply_channels` with ``real_dtype=None``)."""

    half_green: jax.Array  # R, (o, n)
    greenp_coeff: jax.Array  # P = [R_v; -I], (o + v, v)
    g: jax.Array  # G[occ, vir], (o, v)
    zs: tuple  # z_c = K_c g, (o, v) each
    a_invs: tuple  # A_c^{-1}, (o, o) each
    zt: jax.Array  # C_occ^T Z, (o, v)


class ScCcsdCommon(NamedTuple):
    """Per-walker data outside the Cholesky sum, laid out for both samplers."""

    half_green: jax.Array
    greenp_coeff: jax.Array
    g: jax.Array
    zs: tuple
    a_invs: tuple
    zt: jax.Array
    theta: jax.Array  # zero: PT component layout
    electronic_0_base: jax.Array  # zero: PT component layout
    h_t_base: jax.Array  # walker-only electronic energy
    base: jax.Array  # h0 + h_t_base


def sc_ccsd_walker(walker: jax.Array, trial: ScTrial) -> ScCcsdWalker:
    _, half_green = reference_half_green(walker, trial)
    nocc, nvir = trial.nocc, trial.nvir
    g = occupied_virtual_green(trial, half_green)
    greenp_coeff = jnp.vstack(
        [half_green[:, nocc : nocc + nvir], -jnp.eye(nvir, dtype=half_green.dtype)]
    )
    zs, mats = amplitude_matrices(trial, g)
    a_invs = [jnp.linalg.inv(mat) for mat in mats]
    core = trial.ncore
    back = apply_channels_each(trial, [(a_inv.T @ g)[core:] for a_inv in a_invs])
    z_total = jnp.zeros_like(g)
    for a_inv, z, kx in zip(a_invs, zs, back):
        z_total = z_total + 0.5 * (a_inv @ z + pad_core(trial, kx))
    zt = trial.mo_t.conj()[:nocc].T @ z_total
    return ScCcsdWalker(half_green, greenp_coeff, g, tuple(zs), tuple(a_invs), zt)


def q_and_lam(green, cocc, r_v, lg1, vir_rows, cfg: ScCcsdMeasCfg):
    """``Q = (R L B) P`` and ``Lam = -C_occ Q`` for every supplied vector.

    ``green`` is the half Green function ``R`` (o, n), ``cocc`` is ``C_occ`` (o, o),
    or ``None`` when ``C_occ`` is the identity, ``r_v`` the block ``R_v`` (o, v) of
    ``P = [R_v; -I]``, ``lg1`` the vectors' (o, o) matrices and ``vir_rows`` the
    rows ``L[vir, :]`` of each vector (g, v, n). With ``R L B = [lg1^T, R L[:, vir]]``,

        Q = lg1^T R_v - R L[:, vir],   Lam = -(lg1 C_occ^T)^T R_v + (C_occ R) L[:, vir],

    where ``R L[:, vir]`` and ``(C_occ R) L[:, vir]`` come from one contraction
    over the stacked rows ``[R; C_occ R]``; with ``C_occ = I`` the contraction
    covers ``R`` alone and ``Lam = -Q``. The unrestricted kernels pass each
    spin's ``R_s``, ``C_occ,s``, ``R_s V_s`` and rows ``V_s^T L``.
    """
    nocc = r_v.shape[0]
    mixed_c = cfg.mixed_complex_dtype
    rows = green if cocc is None else jnp.concatenate([green, cocc.astype(green.dtype) @ green])
    # Same mixed-precision contraction as PT-CCSD; it reads only the dtypes of cfg.
    gl = _energy_gl_batched(
        rows,
        vir_rows,
        cfg,  # pyright: ignore[reportArgumentType]
    ).astype(mixed_c)
    n_vec = lg1.shape[0]
    r_v = r_v.astype(mixed_c)
    lg1 = lg1.astype(mixed_c)
    q = jnp.einsum("gki,ka->gia", lg1, r_v) - gl[:, :nocc]
    if cocc is None:
        return q, -q
    lc = (lg1.reshape(n_vec * nocc, nocc) @ cocc.astype(mixed_c).T).reshape(n_vec, nocc, nocc)
    lam = gl[:, nocc:] - jnp.einsum("gki,ka->gia", lc, r_v)
    return q, lam


def q_overlaps(q, zts):
    """``Q_g Zt_k^T`` for every vector ``g`` and every ``Zt_k`` in ``zts`` (n_k, o, v).

    One GEMM; the result has shape (g, o, n_k, o).
    """
    n_vec, nocc, nvir = q.shape
    n_k = zts.shape[0]
    flat = q.reshape(n_vec * nocc, nvir) @ zts.reshape(n_k * nocc, nvir).T
    return flat.reshape(n_vec, nocc, n_k, nocc)


def per_vector(left, right):
    """``(g, o, v) x (o2, v) -> (g, o, o2)``: ``left_g right^T`` as one (g * o, v) GEMM."""
    n_vec, nocc, nvir = left.shape
    return (left.reshape(n_vec * nocc, nvir) @ right.T).reshape(n_vec, nocc, right.shape[0])


def _q_and_lam(common, lg1, chol, cfg: ScCcsdMeasCfg, trial: ScTrial):
    """:func:`q_and_lam` for the restricted trial."""
    nocc, nvir = trial.nocc, trial.nvir
    return q_and_lam(
        common.half_green,
        None if trial.occupied_identity else trial.mo_t.conj()[:nocc],
        common.greenp_coeff[:nocc],
        lg1,
        chol[:, nocc : nocc + nvir, :],
        cfg,
    )


def sc_ccsd_chol_terms(
    common: ScCcsdCommon,
    chol: jax.Array,
    rot_chol: jax.Array,
    cfg: ScCcsdMeasCfg,
    trial: ScTrial,
) -> jax.Array:
    """Return one walker's complex energy term for each supplied Cholesky vector."""
    nocc = trial.nocc
    mixed_c, mixed_r = cfg.mixed_complex_dtype, cfg.mixed_real_dtype
    half_green = common.half_green
    acc = jnp.result_type(half_green, jnp.complex64)

    lg1 = contract_half_rotated(rot_chol, half_green, exchange=True)  # (g, o, o)
    lg = jnp.trace(lg1, axis1=-2, axis2=-1)
    e20 = 2.0 * lg * lg - jnp.sum(lg1 * jnp.swapaxes(lg1, -1, -2), axis=(-1, -2))

    q, lam = _q_and_lam(common, lg1, chol, cfg, trial)
    # Q_g Zt^T: t_g = -2 tr(Q_g Zt^T) and g2_g = tr(Q_g Zt^T lg1_g^T).
    qzt = q_overlaps(q, common.zt.astype(mixed_c)[None])[:, :, 0]
    t = -2.0 * jnp.trace(qzt, axis1=-2, axis2=-1)
    g2 = jnp.sum(lg1.astype(mixed_c) * qzt, axis=(-1, -2))

    kappas = apply_channels(trial, lam[:, trial.ncore :], real_dtype=mixed_r)
    g = common.g.astype(mixed_c)
    symmetric = trial.form == "symmetric"
    lin = jnp.zeros(lg.shape, dtype=acc)
    quad = jnp.zeros(lg.shape, dtype=acc)
    for z, a_inv, kappa in zip(common.zs, common.a_invs, kappas):
        kappa = pad_core(trial, kappa.astype(mixed_c))
        a_inv = a_inv.astype(mixed_c)
        # dNt_c^T, then y_cg^T = dNt_c^T A_c^{-T}; tr(y^2) = tr((y^T)^2).
        d_t = 0.5 * (
            per_vector(lam, z.astype(mixed_c)) + jnp.swapaxes(per_vector(kappa, g), -1, -2)
        )
        if symmetric:
            d_t = 0.5 * (d_t + jnp.swapaxes(d_t, -1, -2))
        n_vec = lam.shape[0]
        y_t = (d_t.reshape(n_vec * nocc, nocc) @ a_inv.T).reshape(n_vec, nocc, nocc)
        quad = quad + jnp.einsum("gik,gki->g", y_t, y_t).astype(acc)
        lin = lin + jnp.einsum("gia,ji,gja->g", kappa, a_inv, lam, optimize="optimal").astype(acc)

    t = t.astype(acc)
    return (
        e20.astype(acc)
        + 2.0 * lg.astype(acc) * t
        + 2.0 * g2.astype(acc)
        + lin
        + 0.5 * t * t
        - 2.0 * quad
    )


class RestrictedModel:
    """Restricted SC-CCSD terms for :mod:`trot.meas.sc_common`.

    Stored per-vector tensors: ``(C^H L,)``; the retained virtual rows are
    read from the Hamiltonian's own Cholesky vectors.
    """

    @staticmethod
    def tensors(ham_data: HamChol, trial: ScTrial):
        left = trial.mo_t.conj().T
        return (transform_cholesky(ham_data.chol, left=left, batch_size=_SETUP_CHOL_BATCH_SIZE),)

    @staticmethod
    def extras(ham_data: HamChol, trial: ScTrial):
        return ()

    @staticmethod
    def reference_walker(trial: ScTrial) -> jax.Array:
        return trial.mo_t.astype(jnp.complex128)

    @staticmethod
    def rows(ham_data: HamChol, ctx: ScCtx, trial: ScTrial, index):
        return ham_data.chol[index], ctx.tensors[0][index]

    @staticmethod
    def terms(common: ScCcsdCommon, rows, cfg: ScCcsdMeasCfg, trial: ScTrial) -> jax.Array:
        return sc_ccsd_chol_terms(common, rows[0], rows[1], cfg, trial)

    @staticmethod
    def common(walker, ham_data: HamChol, meas_ctx: ScCtx, trial: ScTrial) -> ScCcsdCommon:
        w = sc_ccsd_walker(walker, trial)
        nocc, nvir = trial.nocc, trial.nvir
        reference = trial.mo_t.conj()
        h1 = ham_data.h1
        h1_trial = jnp.vstack([reference.T @ h1, h1[nocc : nocc + nvir, :]])
        one_body = 2.0 * jnp.sum(h1_trial[:nocc] * w.half_green)
        r_h1_p = (w.half_green @ h1_trial.T) @ w.greenp_coeff
        h_t_base = one_body - 2.0 * jnp.sum(r_h1_p * w.zt)
        zero = jnp.zeros_like(h_t_base)
        return ScCcsdCommon(
            *w,
            theta=zero,
            electronic_0_base=zero,
            h_t_base=h_t_base,
            base=ham_data.h0 + h_t_base,
        )

    @staticmethod
    def same_reference(trial: ScTrial, other) -> bool:
        """Whether ``other`` has the same stored tensors (host comparison of ``mo_t``)."""
        mo_t = getattr(other, "mo_t", None)
        return (
            mo_t is not None
            and mo_t.shape == trial.mo_t.shape
            and bool(np.array_equal(np.asarray(mo_t), np.asarray(trial.mo_t)))
        )

    @staticmethod
    def force_bias(walker, ham_data: HamChol, meas_ctx: ScCtx, trial: ScTrial) -> jax.Array:
        """``v_g = 2 lg_g - 2 L_g : (B (Zt P^T)^T R)``: the log-derivative of ``Omega``."""
        w = sc_ccsd_walker(walker, trial)
        nocc, nvir = trial.nocc, trial.nvir
        lg = contract_half_rotated(meas_ctx.tensors[0], w.half_green)
        weights = w.zt @ w.greenp_coeff.T  # (o, o + v)
        b_wt = trial.mo_t.conj() @ weights[:, :nocc].T  # (n, o)
        b_wt = b_wt.at[nocc : nocc + nvir].add(weights[:, nocc:].T)
        rows = trial.reference_rows
        correction = sc_common.force_bias_contract(
            ham_data.chol[:, :rows, :], b_wt[:rows] @ w.half_green, meas_ctx.cfg
        )
        return 2.0 * lg - 2.0 * correction.astype(lg.dtype)


def build_meas_ctx(
    ham_data: HamChol,
    trial_data: ScTrial,
    cfg: ScCcsdMeasCfg = ScCcsdMeasCfg(),
    *,
    energy_sampling: CisdModePairSamplingCfg | None = None,
):
    return sc_common.build_guide_ctx(
        RestrictedModel, ham_data, trial_data, cfg, energy_sampling=energy_sampling
    )


def build_estimator_ctx(
    ham_data: HamChol,
    trial_data: ScTrial,
    cfg: ScCcsdMeasCfg = ScCcsdMeasCfg(),
    *,
    component_sampling: PtccsdModePairSamplingCfg | None = None,
):
    return sc_common.build_estimator_ctx(
        RestrictedModel, ham_data, trial_data, cfg, component_sampling=component_sampling
    )


def guide_meas_ops(
    model,
    overlap,
    cfg: ScCcsdMeasCfg,
    *,
    energy_sampling=None,
    energy_tuning: CisdModePairTuningCfg | None = None,
    overlap_continued=None,
) -> MeasOps:
    """Guide measurements of an SC-CCSD model (overlap, force bias, local energy)."""
    if energy_tuning is not None and energy_sampling is None:
        raise ValueError("energy_tuning requires an equilibration energy_sampling config.")
    if energy_tuning is not None and getattr(energy_sampling, "sample_local_walkers", False):
        raise ValueError("Local walker sampling requires frozen settings (energy_tuning=None).")
    meas_ops = MeasOps(
        overlap=overlap,
        build_meas_ctx=lambda ham_data, trial_data: sc_common.build_guide_ctx(
            model,
            ham_data,
            trial_data,
            cfg,
            energy_sampling=sampling_for_hamiltonian(energy_sampling, ham_data),
        ),
        kernels={
            k_force_bias: sc_common.force_bias_kernel,
            k_energy: sc_common.energy_kernel,
            k_energy_init: sc_common.initial_energy_kernel,
            **(
                {k_force_bias_roots: sc_common.force_bias_roots_kernel}
                if overlap_continued is not None
                else {}
            ),
        },
        block_energy=(sc_common.pair_sampled_block_energy if energy_sampling is not None else None),
        retune_block_energy=(
            partial(sc_common.retune_pair_sampling, tuning_cfg=energy_tuning)
            if energy_tuning is not None
            else None
        ),
        overlap_continued=overlap_continued,
    )
    object.__setattr__(meas_ops, sc_common.SC_CFG_ATTR, cfg)
    return meas_ops


def estimator_ops(
    model,
    reference_overlap,
    cfg: ScCcsdMeasCfg,
    *,
    component_sampling=None,
    component_tuning: PtccsdModePairTuningCfg | None = None,
    branch_roots=None,
) -> EstimatorOps:
    """SC-CCSD projected estimator in the PT-CCSD component layout ``[0, 0, E - h0]``."""
    if component_tuning is not None and component_sampling is None:
        raise ValueError("component_tuning requires an equilibration component_sampling config.")
    return EstimatorOps(
        reference_overlap=reference_overlap,
        components=sc_common.components_kernel,
        initial_components=sc_common.initial_components_kernel,
        combine_energy=combine_first_order_energy,
        component_names=sc_common.SC_CCSD_ESTIMATOR_COMPONENTS,
        build_estimator_ctx=lambda ham_data, trial_data: sc_common.build_estimator_ctx(
            model,
            ham_data,
            trial_data,
            cfg,
            component_sampling=sampling_for_hamiltonian(component_sampling, ham_data),
        ),
        build_estimator_ctx_from_guide=lambda ham_data, trial_data, guide_data, guide_ctx: (
            sc_common.build_estimator_ctx(
                model,
                ham_data,
                trial_data,
                cfg,
                component_sampling=sampling_for_hamiltonian(component_sampling, ham_data),
                guide_data=guide_data,
                guide_ctx=guide_ctx,
            )
        ),
        block_components=(
            sc_common.pair_sampled_block_components if component_sampling is not None else None
        ),
        retune_block_components=(
            partial(
                sc_common.retune_estimator_sampling,
                tuning_cfg=component_tuning,
                reference_overlap=reference_overlap,
                branch_roots=branch_roots,
            )
            if component_tuning is not None
            else None
        ),
        use_for_population_control=True,
        branch_roots=branch_roots,
    )


def make_sc_ccsd_meas_ops(
    sys: System,
    memory_mode: str = "high",
    mixed_precision: bool = True,
    *,
    chol_batch_size: int = 64,
    energy_sampling: InitialSampling[CisdModePairSamplingCfg] | None = None,
    energy_tuning: CisdModePairTuningCfg | None = None,
) -> MeasOps:
    """Guide measurements (overlap, force bias, local energy) for restricted SC-CCSD.

    ``memory_mode="low"`` sums the Cholesky terms in batches of
    ``chol_batch_size``. ``energy_sampling`` evaluates the block energy with an
    exact Cholesky head and a sampled walker--Cholesky tail; ``energy_tuning``
    additionally retunes that sampler after equilibration.
    """
    _check_system(sys)
    return guide_meas_ops(
        RestrictedModel,
        overlap_r,
        make_cfg(memory_mode, mixed_precision, chol_batch_size),
        energy_sampling=energy_sampling,
        energy_tuning=energy_tuning,
    )


def make_sc_ccsd_estimator_ops(
    sys: System,
    memory_mode: str = "high",
    mixed_precision: bool = True,
    *,
    chol_batch_size: int = 64,
    component_sampling: InitialSampling[PtccsdModePairSamplingCfg] | None = None,
    component_tuning: PtccsdModePairTuningCfg | None = None,
) -> EstimatorOps:
    """Restricted SC-CCSD projected estimator reweighted from any guide.

    The energy is reported in the PT-CCSD component layout ``[0, 0, E - h0]``,
    so PT-CCSD component sampling, tuning, local Cholesky sampling, cleanup and
    error analysis apply unchanged.
    """
    _check_system(sys)
    return estimator_ops(
        RestrictedModel,
        overlap_r,
        make_cfg(memory_mode, mixed_precision, chol_batch_size),
        component_sampling=component_sampling,
        component_tuning=component_tuning,
    )


# ---------------------------------------------------------------------------
# All four kinds, PT2CCSD and CISD from the stored K_ss and K_os (see trot.meas.sc_all)
# ---------------------------------------------------------------------------


class ScAllCommon(NamedTuple):
    """Walker data of all four kinds and PT2CCSD (columns of :mod:`trot.meas.sc_all`)."""

    half_green: jax.Array
    greenp_coeff: jax.Array
    g: jax.Array
    zs: tuple  # (K_ss g, K_os g), every occupied row
    a_invs: tuple  # A^{-1} of each slot (sc_all.SLOTS)
    zts: jax.Array  # (n_kinds + 1, o, v): C_occ^T Z_k, then C_occ^T (K_ss + K_os) g
    theta: jax.Array  # PT2CCSD theta = <(K_ss + K_os) g, g>
    ratios: jax.Array  # (n_columns,): Omega_k / det(C^H W)^2, then one per PT2CCSD column
    h_t_base: jax.Array  # (n_columns,): walker-only parts
    base: jax.Array  # h0 + h_t_base


def _check_stored_channels(trial: ScTrial) -> None:
    if not trial.spin_separated:
        raise ValueError("All-kind SC-CCSD needs a trial storing K_ss and K_os separately.")


def reference_overlap_all(walker: jax.Array, trial_data: ScTrial) -> jax.Array:
    """``O = det(C^H W)^2``: the root-free reference of the all-kind estimator."""
    det_ref, _ = reference_half_green(walker, trial_data)
    return det_ref * det_ref


def sc_all_walker(walker: jax.Array, trial: ScTrial):
    """Shared channel products, every slot's ``A^{-1}``, every kind's ``Zt`` and ratio.

    Also PT2CCSD's ``theta = <z, g>`` and ``Zt = C_occ^T z`` with ``z = (K_ss +
    K_os) g``: the first-order terms of the kinds' ratios and ``Z``.
    """
    _check_stored_channels(trial)
    _, half_green = reference_half_green(walker, trial)
    nocc, nvir, core = trial.nocc, trial.nvir, trial.ncore
    g = occupied_virtual_green(trial, half_green)
    greenp_coeff = jnp.vstack(
        [half_green[:, nocc : nocc + nvir], -jnp.eye(nvir, dtype=half_green.dtype)]
    )
    zs = [pad_core(trial, z) for z in apply_channels(trial, g[core:])]
    eye = jnp.eye(nocc, dtype=jnp.result_type(g, zs[0]))
    a_invs, dets = [], []
    for slot in sc_all.SLOTS:
        twice_n = sc_all.sum_parts(zs, slot.parts) @ g.T
        if slot.symmetric:
            twice_n = 0.5 * (twice_n + twice_n.T)
        mat = eye + twice_n
        a_invs.append(jnp.linalg.inv(mat))
        dets.append(jnp.linalg.det(mat))
    # Z_k = sum over k's slots of 1/2 (A^{-1} z + K (A^{-T} g)): one batched
    # application of each stored channel to the slots that contain it.
    xs = [(a_inv.T @ g)[core:] for a_inv in a_invs]
    members = [[i for i, slot in enumerate(sc_all.SLOTS) if part in slot.parts] for part in (0, 1)]
    applied = apply_channels_each(trial, [jnp.stack([xs[i] for i in m]) for m in members])
    back = [jnp.zeros_like(g) for _ in sc_all.SLOTS]
    for part in (0, 1):
        for j, i in enumerate(members[part]):
            back[i] = back[i] + pad_core(trial, applied[part][j])
    z_kinds = [jnp.zeros_like(g) for _ in range(sc_all.N_KINDS)]
    for i, slot in enumerate(sc_all.SLOTS):
        z = sc_all.sum_parts(zs, slot.parts)
        z_kinds[slot.kind] = z_kinds[slot.kind] + 0.5 * (a_invs[i] @ z + back[i])
    z_pt = zs[0] + zs[1]
    theta = jnp.sum(z_pt * g)
    cocc_t = trial.mo_t.conj()[:nocc].T
    zts = jnp.stack([cocc_t @ z for z in z_kinds + [z_pt]])
    kinds = jnp.stack([sc_all.kind_products(dets, k) for k in range(sc_all.N_KINDS)])
    pt = jnp.where(jnp.isfinite(theta), 1.0, jnp.nan).astype(kinds.dtype)
    ratios = jnp.concatenate([kinds, jnp.full((len(sc_all.PT_COLUMNS),), pt)])
    return half_green, greenp_coeff, g, tuple(zs), tuple(a_invs), zts, theta, ratios


def sc_all_chol_terms(common: ScAllCommon, chol, rot_chol, cfg: ScCcsdMeasCfg, trial: ScTrial):
    """One walker's terms of every column for each supplied vector, ``(n, n_columns)``.

    The kind-independent part and the two channel applications are those of
    :func:`sc_ccsd_chol_terms`; each slot then adds only occupied-space algebra.
    PT2CCSD takes the terms with ``A = I`` and the last ``Zt``: ``electronic_0``
    the reference ``e20``, ``h_t`` ``theta e20`` plus the first-order terms.
    """
    nocc = trial.nocc
    mixed_c, mixed_r = cfg.mixed_complex_dtype, cfg.mixed_real_dtype
    half_green = common.half_green
    acc = jnp.result_type(half_green, jnp.complex64)

    lg1 = contract_half_rotated(rot_chol, half_green, exchange=True)  # (g, o, o)
    lg = jnp.trace(lg1, axis1=-2, axis2=-1)
    e20 = 2.0 * lg * lg - jnp.sum(lg1 * jnp.swapaxes(lg1, -1, -2), axis=(-1, -2))
    q, lam = _q_and_lam(common, lg1, chol, cfg, trial)
    # Q_g Zt_k^T for every row k: t_gk = -2 tr(Q_g Zt_k^T), g2_gk = tr(Q_g Zt_k^T lg1_g^T).
    qzt = q_overlaps(q, common.zts.astype(mixed_c))
    t = -2.0 * jnp.trace(qzt, axis1=1, axis2=3)
    g2 = jnp.einsum("gij,gikj->gk", lg1.astype(mixed_c), qzt)

    kappas = [
        pad_core(trial, kappa.astype(mixed_c))
        for kappa in apply_channels(trial, lam[:, trial.ncore :], real_dtype=mixed_r)
    ]
    g = common.g.astype(mixed_c)
    n_vec = lam.shape[0]
    # Per stored channel: dNt^T before symmetrization, and M[i, j] = sum_a kappa_ia lam_ja.
    d_ts = [
        0.5 * (per_vector(lam, z.astype(mixed_c)) + jnp.swapaxes(per_vector(kappa, g), -1, -2))
        for z, kappa in zip(common.zs, kappas)
    ]
    m_parts = [jnp.einsum("gia,gja->gij", kappa, lam) for kappa in kappas]
    lin = [jnp.zeros(lg.shape, dtype=acc) for _ in range(sc_all.N_KINDS)]
    quad = [jnp.zeros(lg.shape, dtype=acc) for _ in range(sc_all.N_KINDS)]
    for slot, a_inv in zip(sc_all.SLOTS, common.a_invs):
        a_inv = a_inv.astype(mixed_c)
        d_t = sc_all.sum_parts(d_ts, slot.parts)
        if slot.symmetric:
            d_t = 0.5 * (d_t + jnp.swapaxes(d_t, -1, -2))
        # y^T = dNt^T A^{-T}; tr(y^2) = tr((y^T)^2).
        y_t = (d_t.reshape(n_vec * nocc, nocc) @ a_inv.T).reshape(n_vec, nocc, nocc)
        quad[slot.kind] = quad[slot.kind] + jnp.einsum("gik,gki->g", y_t, y_t).astype(acc)
        m = sc_all.sum_parts(m_parts, slot.parts)
        lin[slot.kind] = lin[slot.kind] + jnp.einsum("ji,gij->g", a_inv, m).astype(acc)

    t = t.astype(acc)
    g2 = g2.astype(acc)
    e20 = e20.astype(acc)
    lg = lg.astype(acc)
    n = sc_all.N_KINDS
    kinds = (
        e20[:, None]
        + 2.0 * lg[:, None] * t[:, :n]
        + 2.0 * g2[:, :n]
        + jnp.stack(lin, axis=-1)
        + 0.5 * t[:, :n] * t[:, :n]
        - 2.0 * jnp.stack(quad, axis=-1)
    )
    # PT2CCSD (A = I): <K Lam, Lam> is the trace of M summed over the channels.
    lin_pt = jnp.sum(jnp.stack([jnp.trace(m, axis1=-2, axis2=-1) for m in m_parts]), axis=0)
    lin_pt = lin_pt.astype(acc)
    h_t = common.theta.astype(acc) * e20 + 2.0 * lg * t[:, n] + 2.0 * g2[:, n] + lin_pt
    return jnp.concatenate([kinds, jnp.stack([jnp.zeros_like(e20), e20, h_t], axis=-1)], axis=-1)


class RestrictedAllModel(RestrictedModel):
    """All four restricted kinds from one trial storing ``K_ss`` and ``K_os``."""

    @staticmethod
    def terms(common: ScAllCommon, rows, cfg: ScCcsdMeasCfg, trial: ScTrial) -> jax.Array:
        return sc_all_chol_terms(common, rows[0], rows[1], cfg, trial)

    @staticmethod
    def common(walker, ham_data: HamChol, meas_ctx: ScCtx, trial: ScTrial) -> ScAllCommon:
        half_green, greenp_coeff, g, zs, a_invs, zts, theta, ratios = sc_all_walker(walker, trial)
        nocc, nvir = trial.nocc, trial.nvir
        reference = trial.mo_t.conj()
        h1 = ham_data.h1
        h1_trial = jnp.vstack([reference.T @ h1, h1[nocc : nocc + nvir, :]])
        one_body = 2.0 * jnp.sum(h1_trial[:nocc] * half_green)
        r_h1_p = (half_green @ h1_trial.T) @ greenp_coeff
        rows = one_body - 2.0 * jnp.einsum("ia,kia->k", r_h1_p, zts)
        # Kinds; then PT2CCSD theta, electronic_0 and h_t = theta one_body + first order.
        pt = jnp.stack([theta, one_body, theta * one_body + rows[-1] - one_body])
        h_t_base = jnp.concatenate([rows[:-1], pt.astype(rows.dtype)])
        return ScAllCommon(
            half_green,
            greenp_coeff,
            g,
            zs,
            a_invs,
            zts,
            theta,
            ratios,
            h_t_base,
            ham_data.h0 + h_t_base,
        )


class ScAllCisdCommon(NamedTuple):
    """Walker data of the four kinds and PT2CCSD, of CISD, and of every column."""

    sc: ScAllCommon
    cisd: CisdModeEnergyCommon
    ratios: jax.Array  # the kinds', Omega_CISD / det(C^H W)^2, then PT2CCSD's
    h_t_base: jax.Array
    base: jax.Array


def _cisd_ctx(chol: jax.Array, lci1: jax.Array, cfg: ScCcsdMeasCfg, trial) -> CisdModeMeasCtx:
    """The fields of a CISD mode context that its energy functions read."""
    no_index = jnp.empty((0,), dtype=jnp.int32)
    no_value = jnp.empty((0,), dtype=jnp.float64)
    return CisdModeMeasCtx(
        rot_chol=chol[:, : trial.nocc_full, :],
        lci1=lci1,
        reference_chol_scores=no_value,
        chol_head_indices=no_index,
        chol_tail_indices=no_index,
        chol_tail_prob=no_value,
        # As make_cisd_mode_meas_ops: the doubles at the mixed dtypes.
        cfg=CisdMeasCfg(
            memory_mode="high",
            mixed_real_dtype=cfg.mixed_real_dtype,
            mixed_complex_dtype=cfg.mixed_complex_dtype,
            mixed_real_dtype_testing=cfg.mixed_real_dtype,
            mixed_complex_dtype_testing=cfg.mixed_complex_dtype,
        ),
        n_mode_chunks=1,
        energy_sampling=None,
    )


class RestrictedAllCisdModel(RestrictedAllModel):
    """The four kinds, PT2CCSD and CISD (trial :class:`trot.meas.sc_all.ScAllCisdTrial`).

    CISD is the column ``Omega_CISD / det(C^H W)^2`` with energy ``E_CISD``, its
    walker part and per-vector terms those of :mod:`trot.meas.cisd_modes` (a CISD
    mode trial). Its reference is ``|HF>``: ``rot_chol`` is a slice of ``L`` and
    only ``lci1`` is stored.
    """

    base_model = RestrictedAllModel

    @staticmethod
    def added_tensors(ham_data: HamChol, trial: sc_all.ScAllCisdTrial):
        cisd = trial.cisd
        if not isinstance(cisd, CisdModeTrial):
            raise TypeError(
                "The restricted CISD column needs a CISD mode trial, got "
                f"{type(cisd).__name__}; build it with a positive compression tolerance."
            )
        lci1 = _build_lci1(
            ham_data.chol,
            cisd.ci1,
            vir_start=cisd.vir_act_slice.start,
            vir_stop=cisd.vir_act_slice.stop,
            mesh=cholesky_model_mesh(ham_data.chol),
        )
        return (lci1,)

    @staticmethod
    def tensors(ham_data: HamChol, trial: sc_all.ScAllCisdTrial):
        return RestrictedAllModel.tensors(
            ham_data, trial.sc
        ) + RestrictedAllCisdModel.added_tensors(ham_data, trial)

    @staticmethod
    def extras(ham_data: HamChol, trial: sc_all.ScAllCisdTrial):
        return RestrictedAllModel.extras(ham_data, trial.sc)

    @staticmethod
    def reference_walker(trial: sc_all.ScAllCisdTrial) -> jax.Array:
        return RestrictedAllModel.reference_walker(trial.sc)

    @staticmethod
    def same_reference(trial: sc_all.ScAllCisdTrial, other) -> bool:
        return RestrictedAllModel.same_reference(trial.sc, other)

    @staticmethod
    def rows(ham_data: HamChol, ctx: ScCtx, trial: sc_all.ScAllCisdTrial, index):
        return ham_data.chol[index], ctx.tensors[0][index], ctx.tensors[1][index]

    @staticmethod
    def common(
        walker, ham_data: HamChol, meas_ctx: ScCtx, trial: sc_all.ScAllCisdTrial
    ) -> ScAllCisdCommon:
        sc = RestrictedAllModel.common(walker, ham_data, meas_ctx, trial.sc)
        ctx = _cisd_ctx(ham_data.chol, meas_ctx.tensors[1], meas_ctx.cfg, trial.cisd)
        cisd = _cisd_mode_energy_common(walker, ham_data, ctx, trial.cisd)
        det_t, _ = reference_half_green(walker, trial.sc)
        det_hf = jnp.linalg.det(walker[: trial.cisd.nocc_full])
        ratio = ((det_hf / det_t) ** 2 * cisd.overlap).astype(sc.ratios.dtype)
        energy = (cisd.base - ham_data.h0).astype(sc.h_t_base.dtype)
        n = sc_all.N_KINDS
        ratios = jnp.concatenate([sc.ratios[:n], ratio[None], sc.ratios[n:]])
        h_t_base = jnp.concatenate([sc.h_t_base[:n], energy[None], sc.h_t_base[n:]])
        return ScAllCisdCommon(sc, cisd, ratios, h_t_base, ham_data.h0 + h_t_base)

    @staticmethod
    def terms(
        common: ScAllCisdCommon, rows, cfg: ScCcsdMeasCfg, trial: sc_all.ScAllCisdTrial
    ) -> jax.Array:
        sc = RestrictedAllModel.terms(common.sc, rows[:2], cfg, trial.sc)
        chol, lci1 = rows[0], rows[2]
        ctx = _cisd_ctx(chol, lci1, cfg, trial.cisd)
        cisd = _cisd_mode_chol_terms(common.cisd, chol, ctx.rot_chol, lci1, ctx, trial.cisd).astype(
            sc.dtype
        )
        n = sc_all.N_KINDS
        return jnp.concatenate([sc[:, :n], cisd[:, None], sc[:, n:]], axis=-1)


def make_sc_ccsd_all_estimator_ops(
    sys: System,
    memory_mode: str = "high",
    mixed_precision: bool = True,
    *,
    primary: str = "sc_ccsd",
    chol_batch_size: int = 64,
    component_sampling: InitialSampling[PtccsdModePairSamplingCfg] | None = None,
    component_tuning: PtccsdModePairTuningCfg | None = None,
    cisd: bool = False,
) -> EstimatorOps:
    """All four restricted SC-CCSD energies and PT2CCSD's from one estimator.

    See :mod:`trot.meas.sc_all`. The trial must store ``K_ss`` and ``K_os`` (a
    spin-separated kind); with ``cisd`` it is a :class:`trot.meas.sc_all.ScAllCisdTrial`
    and CISD's energy is measured too. The ``primary`` kind's energy controls the
    population; normally the guide's kind.
    """
    _check_system(sys)
    return sc_all.all_estimator_ops(
        RestrictedAllCisdModel if cisd else RestrictedAllModel,
        (lambda walker, trial: reference_overlap_all(walker, trial.sc))
        if cisd
        else reference_overlap_all,
        make_cfg(memory_mode, mixed_precision, chol_batch_size),
        primary=primary,
        component_sampling=component_sampling,
        component_tuning=component_tuning,
        cisd=cisd,
    )


def _check_system(sys: System) -> None:
    if sys.walker_kind.lower() != "restricted":
        raise ValueError(
            f"SC-CCSD measurements support only restricted walkers, got {sys.walker_kind!r}."
        )
    if sys.nup != sys.ndn:
        raise ValueError("Restricted SC-CCSD requires a closed-shell system (nup == ndn).")
