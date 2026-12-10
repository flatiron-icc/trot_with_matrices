"""Force bias and local energy of the unrestricted SC-CCSD trial.

Notation follows :mod:`trot.trial.sc_uccsd` and :mod:`trot.meas.sc_ccsd`. Each
spin ``s`` is handled in the alpha basis of the walkers with trial occupied
orbitals ``C_s``, retained virtual columns ``V_s`` and ``B_s = [C_s^*, V_s]``.
With ``R_s`` the half Green function, ``P_s = [R_s V_s; -I]`` and
``Lam_s[X] = -C_occ,s (R_s X B_s) P_s``, the log derivative of ``Omega`` is

    d ln Omega = sum_s [tr(G_s X) + <Lam_s[X], Z_s>],
    Z_s = 1/2 sum_c [A_c,s^{-1} y_c,s + (T_c (A_c^{-T} g))_s],

using that every channel operator ``T_c`` is symmetric on the combined pair
space. For a Cholesky vector, with ``lg = sum_s tr(G_s L)``,
``tau = sum_s <Lam_s, Z_s>``, ``kappa_c = T_c Lam`` and
``Y_c,s = A_c,s^{-1} dN_c,s``, ``dN = 1/2 (y Lam^T + kappa g^T)`` (symmetrized
for the symmetric forms), the energy term is

    1/2 lg^2 - 1/2 sum_s tr(lg1_s^2) + lg tau + 1/2 tau^2 + sum_s <lg1_s, Q_s Zt_s^T>
    + 1/2 sum_c,s <A_c,s^{-1} kappa_c,s, Lam_s> - sum_c,s tr(Y_c,s^2),

with ``lg1_s = C_s^H L R_s^T``, ``Q_s = R_s L B_s P_s`` and ``Zt_s = C_occ,s^T Z_s``.
For alpha = beta this is the restricted kernel. Only the rows ``B_s^T L`` of
each Cholesky vector enter: ``C_a^H L``, ``C_b^H L`` and ``V_b^T L`` are stored,
and the alpha virtual rows are a slice of ``L``. The kernels are
derivatives of ``ln Omega`` and do not depend on the square-root branch.
Pair sampling, batching and sharding come from :mod:`trot.meas.sc_common`.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from ..core.ops import EstimatorOps, MeasOps
from ..core.system import System
from ..ham.chol import HamChol
from ..trial.sc_ccsd import SC_CCSD_KINDS
from ..trial.sc_uccsd import (
    ScUccsdModeTrial,
    ScUTrial,
    amplitude_matrices,
    apply_channel,
    continue_overlap,
    excitation_ratios,
    half_greens,
    occupied_block,
    occupied_orbitals,
    overlap,
    overlap_continued,
    overlap_factors,
    principal_roots,
    virtual_part,
)
from ..trial.ucisd import overlap_r as ucisd_k_overlap
from ..trial.ucisd_modes import UcisdModeTrial
from ..trial.ucisd_modes import overlap_r as ucisd_mode_overlap
from .chol_contract import contract_half_rotated
from .chol_setup import transform_cholesky
from .cisd_modes import CisdModePairSamplingCfg, CisdModePairTuningCfg
from .pair_sampling import InitialSampling
from .ptccsd_modes import PtccsdModePairSamplingCfg, PtccsdModePairTuningCfg
from . import sc_all
from .sc_ccsd import estimator_ops, guide_meas_ops, per_vector, q_and_lam, q_overlaps
from .sc_common import ScCcsdMeasCfg, ScCtx, force_bias_contract, make_cfg
from .ucisd import (
    UcisdKEnergyCommon,
    UcisdMeasCfg,
    _k_apply_realimag,
    _k_quadratic_batched_realimag,
    _ucisd_k_chol_terms,
    _ucisd_k_energy_common,
)
from .ucisd import build_meas_ctx as build_ucisd_ctx
from .ucisd_modes import _k_mode_apply_realimag, _k_mode_quadratic_batched_realimag

_SETUP_CHOL_BATCH_SIZE = 256


class ScUccsdCommon(NamedTuple):
    greens: tuple  # R_s, (o_s, n)
    rvs: tuple  # R_s V_s, (o_s, v_s)
    gs: tuple  # g_s
    zs: tuple  # per channel (y_a, y_b)
    a_invs: tuple  # per channel (A_a^{-1}, A_b^{-1})
    zts: tuple  # Zt_s = C_occ,s^T Z_s
    theta: jax.Array  # zero: PT component layout
    electronic_0_base: jax.Array  # zero: PT component layout
    h_t_base: jax.Array  # walker-only electronic energy
    base: jax.Array  # h0 + h_t_base


def _contraction_block(trial: ScUTrial, spin: int) -> jax.Array | None:
    """``C_occ,s`` for :func:`q_and_lam`, or ``None`` when it is the identity."""
    return None if trial.occupied_identity else occupied_block(trial, spin)


def _greenp(rv: jax.Array) -> jax.Array:
    """``P = [R V; -I]``, shape ``(o + v, v)``."""
    return jnp.vstack([rv, -jnp.eye(rv.shape[1], dtype=rv.dtype)])


def _walker_terms(walker, trial: ScUTrial, real_dtype=None):
    _, greens = half_greens(walker, trial)
    rvs = tuple(virtual_part(trial, s, greens[s]) for s in range(2))
    gs = excitation_ratios(trial, greens)
    zs, mats = amplitude_matrices(trial, gs, real_dtype)
    a_invs = [tuple(jnp.linalg.inv(a) for a in pair) for pair in mats]
    z_tot = [jnp.zeros_like(g) for g in gs]
    for channel, ys, invs in zip(trial.channels, zs, a_invs):
        back = apply_channel(trial, channel, tuple(a.T @ g for a, g in zip(invs, gs)), real_dtype)
        for s in range(2):
            z_tot[s] = z_tot[s] + 0.5 * (invs[s] @ ys[s] + back[s])
    zts = tuple(occupied_block(trial, s).T @ z_tot[s] for s in range(2))
    return greens, rvs, gs, tuple(zs), tuple(a_invs), zts, mats


def sc_uccsd_chol_terms(common: ScUccsdCommon, rows, cfg: ScCcsdMeasCfg, trial: ScUTrial):
    """One walker's complex energy term for each supplied Cholesky vector."""
    mixed_c, mixed_r = cfg.mixed_complex_dtype, cfg.mixed_real_dtype
    acc = jnp.result_type(common.greens[0], jnp.complex64)
    # Spin sums start from Python zeros (weakly typed: no dtype promotion).
    lg: Any = 0.0
    exchange: Any = 0.0
    tau: Any = 0.0
    g2: Any = 0.0
    lams = []
    for s in range(2):
        rot, vir = rows[2 * s], rows[2 * s + 1]
        green = common.greens[s]
        lg1 = contract_half_rotated(rot, green, exchange=True)  # (g, o, o)
        lg = lg + jnp.trace(lg1, axis1=-2, axis2=-1)
        exchange = exchange + jnp.sum(lg1 * jnp.swapaxes(lg1, -1, -2), axis=(-1, -2))
        q, lam = q_and_lam(green, _contraction_block(trial, s), common.rvs[s], lg1, vir, cfg)
        # Q_s Zt_s^T: tau gains -tr(Q_s Zt_s^T) = <Lam_s, Z_s>, g2 gains <lg1_s, Q_s Zt_s^T>.
        qzt = q_overlaps(q, common.zts[s].astype(mixed_c)[None])[:, :, 0]
        tau = tau - jnp.trace(qzt, axis1=-2, axis2=-1).astype(acc)
        g2 = g2 + jnp.sum(lg1.astype(mixed_c) * qzt, axis=(-1, -2))
        lams.append(lam)

    symmetric = trial.form == "symmetric"
    lin = quad = jnp.zeros(lg.shape, dtype=acc)
    for channel, ys, invs in zip(trial.channels, common.zs, common.a_invs):
        kappas = apply_channel(trial, channel, tuple(lams), real_dtype=mixed_r)
        for y, a_inv, kappa, lam, g in zip(ys, invs, kappas, lams, common.gs):
            kappa, a_inv = kappa.astype(mixed_c), a_inv.astype(mixed_c)
            # dN^T, then Y^T = dN^T A^{-T}; tr(Y^2) = tr((Y^T)^2).
            d_t = 0.5 * (
                per_vector(lam, y.astype(mixed_c))
                + jnp.swapaxes(per_vector(kappa, g.astype(mixed_c)), -1, -2)
            )
            if symmetric:
                d_t = 0.5 * (d_t + jnp.swapaxes(d_t, -1, -2))
            n_vec, n_occ = lam.shape[:2]
            y_t = (d_t.reshape(n_vec * n_occ, n_occ) @ a_inv.T).reshape(n_vec, n_occ, n_occ)
            quad = quad + jnp.einsum("gik,gki->g", y_t, y_t).astype(acc)
            lin = lin + jnp.einsum("gja,ij,gia->g", kappa, a_inv, lam, optimize="optimal").astype(
                acc
            )
    lg = lg.astype(acc)
    return (
        0.5 * lg * lg
        - 0.5 * exchange.astype(acc)
        + lg * tau
        + 0.5 * tau * tau
        + g2.astype(acc)
        + 0.5 * lin
        - quad
    )


class UnrestrictedModel:
    """Unrestricted SC-CCSD terms for :mod:`trot.meas.sc_common`.

    Stored per-vector tensors: ``(C_a^H L, C_b^H L, V_b^T L)``; extras: the
    one-body rows ``B_s^T h1`` of both spins.
    """

    @staticmethod
    def tensors(ham_data: HamChol, trial: ScUTrial):
        c_a, c_b = occupied_orbitals(trial)
        v_b = virtual_part(trial, 1, jnp.eye(trial.norb, dtype=c_b.dtype))
        batch = _SETUP_CHOL_BATCH_SIZE
        return (
            transform_cholesky(ham_data.chol, left=c_a.conj().T, batch_size=batch),
            transform_cholesky(ham_data.chol, left=c_b.conj().T, batch_size=batch),
            transform_cholesky(ham_data.chol, left=v_b.T, batch_size=batch),
        )

    @staticmethod
    def extras(ham_data: HamChol, trial: ScUTrial):
        c_a, c_b = occupied_orbitals(trial)
        v_b = virtual_part(trial, 1, jnp.eye(trial.norb, dtype=c_b.dtype))
        h1 = 0.5 * (ham_data.h1 + ham_data.h1.T)
        noa, _ = trial.nocc
        nva, _ = trial.nvir
        return (
            jnp.vstack([c_a.conj().T @ h1, h1[noa : noa + nva]]),
            jnp.vstack([c_b.conj().T @ h1, v_b.T @ h1]),
        )

    @staticmethod
    def reference_walker(trial: ScUTrial):
        return tuple(c.astype(jnp.complex128) for c in occupied_orbitals(trial))

    @staticmethod
    def rows(ham_data: HamChol, ctx: ScCtx, trial: ScUTrial, index):
        noa, _ = trial.nocc
        nva, _ = trial.nvir
        rot_a, rot_b, vir_b = ctx.tensors
        return (rot_a[index], ham_data.chol[index, noa : noa + nva], rot_b[index], vir_b[index])

    @staticmethod
    def terms(common: ScUccsdCommon, rows, cfg: ScCcsdMeasCfg, trial: ScUTrial):
        return sc_uccsd_chol_terms(common, rows, cfg, trial)

    @staticmethod
    def common(walker, ham_data: HamChol, meas_ctx: ScCtx, trial: ScUTrial) -> ScUccsdCommon:
        greens, rvs, gs, zs, a_invs, zts, _ = _walker_terms(
            walker, trial, meas_ctx.cfg.mixed_real_dtype
        )
        energy: Any = 0.0
        for s in range(2):
            rows = meas_ctx.extras[s]
            noc = greens[s].shape[0]
            r_h1_p = (greens[s] @ rows.T) @ _greenp(rvs[s])
            energy = energy + jnp.sum(rows[:noc] * greens[s]) - jnp.sum(r_h1_p * zts[s])
        zero = jnp.zeros_like(energy)
        return ScUccsdCommon(
            greens, rvs, gs, zs, a_invs, zts, zero, zero, energy, ham_data.h0 + energy
        )

    @staticmethod
    def force_bias(walker, ham_data: HamChol, meas_ctx: ScCtx, trial: ScUTrial):
        return UnrestrictedModel.force_bias_roots(walker, ham_data, meas_ctx, trial)[0]

    @staticmethod
    def force_bias_roots(walker, ham_data: HamChol, meas_ctx: ScCtx, trial: ScUTrial):
        """``v_g = sum_s [tr(G_s L_g) - <Q_s,g, Zt_s>]`` and the walker's principal roots.

        ``<Q_s, Zt_s> = L : (B_s P_s Zt_s^T R_s)``. When the two spins' trial
        rows exceed the orbital count, both corrections are summed into one
        alpha-basis matrix and contracted once, as in PT-UCCSD's spin sum;
        otherwise each spin contracts only its rows ``B_s^T L``.
        """
        greens, rvs, _, _, _, zts, mats = _walker_terms(
            walker, trial, meas_ctx.cfg.mixed_real_dtype
        )
        rows = UnrestrictedModel.rows(ham_data, meas_ctx, trial, slice(None))
        cfg = meas_ctx.cfg
        # P_s Zt_s^T, (o + v, o): the weights P_s Zt_s^T R_s have rank o, so B_s is
        # applied to this factor before R_s.
        left = [_greenp(rvs[s]) @ zts[s].T for s in range(2)]
        lg = contract_half_rotated(rows[0], greens[0]) + contract_half_rotated(rows[2], greens[1])
        if sum(x.shape[0] for x in left) > trial.norb:
            eye = jnp.eye(trial.norb, dtype=trial.mo_coeff_b.dtype)
            spin_sum: Any = 0.0
            for s, c in enumerate(occupied_orbitals(trial)):
                b = jnp.hstack([c.conj(), virtual_part(trial, s, eye)])  # (n, o + v)
                spin_sum = spin_sum + (b @ left[s]) @ greens[s]
            correction = force_bias_contract(ham_data.chol, spin_sum, cfg)
        else:
            correction: Any = 0.0
            for s in range(2):
                noc = greens[s].shape[0]
                weights = left[s] @ greens[s]  # (o + v, n)
                correction = correction + force_bias_contract(rows[2 * s], weights[:noc], cfg)
                correction = correction + force_bias_contract(rows[2 * s + 1], weights[noc:], cfg)
        return lg - correction.astype(lg.dtype), principal_roots(mats)

    @staticmethod
    def same_reference(trial: ScUTrial, other) -> bool:
        """Whether ``other`` has the same stored tensors (host comparison of small arrays)."""
        names = ("mo_t_a", "mo_t_b", "mo_coeff_b")
        if not all(hasattr(other, name) for name in names) or other.nvir != trial.nvir:
            return False
        return all(
            np.array_equal(np.asarray(getattr(trial, n)), np.asarray(getattr(other, n)))
            for n in names
        )


def branch_roots(walker, trial_data: ScUTrial) -> jax.Array:
    """Principal roots ``(det A_c,s)^(1/2)``, continued per step by the mixed-estimator block."""
    return overlap_factors(walker, trial_data)[1]


def make_sc_uccsd_meas_ops(
    sys: System,
    memory_mode: str = "high",
    mixed_precision: bool = True,
    *,
    chol_batch_size: int = 64,
    energy_sampling: InitialSampling[CisdModePairSamplingCfg] | None = None,
    energy_tuning: CisdModePairTuningCfg | None = None,
) -> MeasOps:
    """Guide measurements for unrestricted SC-CCSD, with continued square roots."""
    _check_system(sys)
    return guide_meas_ops(
        UnrestrictedModel,
        overlap,
        make_cfg(memory_mode, mixed_precision, chol_batch_size),
        energy_sampling=energy_sampling,
        energy_tuning=energy_tuning,
        overlap_continued=overlap_continued,
    )


def make_sc_uccsd_estimator_ops(
    sys: System,
    memory_mode: str = "high",
    mixed_precision: bool = True,
    *,
    chol_batch_size: int = 64,
    component_sampling: InitialSampling[PtccsdModePairSamplingCfg] | None = None,
    component_tuning: PtccsdModePairTuningCfg | None = None,
) -> EstimatorOps:
    """Unrestricted SC-CCSD projected estimator.

    Its square roots are continued along every propagation step from
    ``branch_roots`` by the mixed-estimator block, per walker in ``PropState.branch``.
    """
    _check_system(sys)
    return estimator_ops(
        UnrestrictedModel,
        overlap,
        make_cfg(memory_mode, mixed_precision, chol_batch_size),
        component_sampling=component_sampling,
        component_tuning=component_tuning,
        branch_roots=branch_roots,
    )


# ---------------------------------------------------------------------------
# All four kinds, PT2CCSD and UCISD from the stored same- and opposite-spin channels (sc_all)
# ---------------------------------------------------------------------------

_STORED_CHANNELS = ("same", "opposite")


class ScUccsdAllCommon(NamedTuple):
    """Walker data of all four kinds and PT2CCSD (columns of :mod:`trot.meas.sc_all`)."""

    greens: tuple
    rvs: tuple
    gs: tuple
    ys: tuple  # per stored channel (y_a, y_b)
    a_invs: tuple  # per slot (A_a^{-1}, A_b^{-1})
    zts: tuple  # per spin (n_kinds + 1, o_s, v_s): C_occ,s^T Z_k,s, then C_occ,s^T y_s
    theta: jax.Array  # PT2CCSD theta = 1/2 sum_s <y_s, g_s>, y = y_same + y_opposite
    ratios: jax.Array  # (n_columns,): Omega_k / s with continued roots, then PT2CCSD ones
    h_t_base: jax.Array  # (n_columns,)
    base: jax.Array


def _all_amplitude_matrices(trial: ScUTrial, gs, real_dtype=None):
    """Stored channel products ``(y_a, y_b)`` and every slot's ``(A_a, A_b)``.

    Every kind stores both channels, so any trial gives all six slots.
    """
    ys = [apply_channel(trial, channel, gs, real_dtype) for channel in _STORED_CHANNELS]
    mats = []
    for slot in sc_all.SLOTS:
        pair = []
        for s in range(2):
            m = sc_all.sum_parts([ys[0][s], ys[1][s]], slot.parts) @ gs[s].T
            if slot.symmetric:
                m = 0.5 * (m + m.T)
            pair.append(jnp.eye(m.shape[0], dtype=m.dtype) + m)
        mats.append(tuple(pair))
    return ys, mats


def all_principal_roots(walker, trial_data: ScUTrial, real_dtype=None) -> jax.Array:
    """Principal roots of every slot, ordered (slot, spin); continued per step."""
    walker, _ = sc_all.split_branch(walker)
    _, greens = half_greens(walker, trial_data)
    gs = excitation_ratios(trial_data, greens)
    _, mats = _all_amplitude_matrices(trial_data, gs, real_dtype)
    return principal_roots(mats)


def overlap_continued_branch(walker_new, roots_old, branch_old, trial_data: ScUTrial):
    """:func:`overlap_continued` that also continues the four-kind estimator's roots.

    The guide kind's amplitude matrices are slots of :data:`sc_all.SLOTS`, all
    formed from the two stored channel products, so one set of channel
    applications gives every slot's principal roots ``q``. The guide's slots
    continue its overlap from ``roots_old``; every root is continued from the
    estimator's ``branch_old`` as by the mixed-estimator block, ``r = +-q`` with
    ``Re(r / r_old) >= 0``. Returns ``(walker_new', overlap_new, sign, branch_new)``.
    """
    dets, greens = half_greens(walker_new, trial_data)
    _, mats = _all_amplitude_matrices(trial_data, excitation_ratios(trial_data, greens))
    q_all = principal_roots(mats)
    kind = SC_CCSD_KINDS.index(trial_data.kind)
    rows = [2 * i + s for i, slot in enumerate(sc_all.SLOTS) if slot.kind == kind for s in range(2)]
    walker, overlap_new, sign = continue_overlap(
        walker_new, dets[0] * dets[1], q_all[np.array(rows)], roots_old, trial_data
    )
    branch = jnp.where(jnp.real(q_all / branch_old) < 0.0, -q_all, q_all)
    return walker, overlap_new, sign, branch


def guide_branch(estimator_data: ScUTrial, guide_data):
    """:func:`overlap_continued_branch` if ``guide_data`` forms the estimator's roots, else None.

    That holds for a guide trial of the same class with the same reference and
    the same stored channel operators (host comparison).
    """
    if type(guide_data) is not type(estimator_data):
        return None
    if not UnrestrictedModel.same_reference(estimator_data, guide_data):
        return None
    mode_trial = isinstance(estimator_data, ScUccsdModeTrial)
    pairs = []
    for name in ("modes", "eigenvalues") if mode_trial else ("taa", "tab", "tbb"):
        mine, theirs = getattr(estimator_data, name), getattr(guide_data, name)
        if mode_trial and len(mine) != len(theirs):
            return None
        pairs += list(zip(mine, theirs, strict=True)) if mode_trial else [(mine, theirs)]
    for a, b in pairs:
        if a.dtype != b.dtype or not np.array_equal(np.asarray(a), np.asarray(b)):
            return None
    return overlap_continued_branch


def reference_overlap_all(walker, trial_data: ScUTrial) -> jax.Array:
    """``s = det(C_a^H W_a) det(C_b^H W_b)``: the root-free reference."""
    walker, _ = sc_all.split_branch(walker)
    dets, _ = half_greens(walker, trial_data)
    return dets[0] * dets[1]


def _all_walker_terms(walker, trial: ScUTrial, real_dtype=None):
    walker, roots = sc_all.split_branch(walker)
    _, greens = half_greens(walker, trial)
    rvs = tuple(virtual_part(trial, s, greens[s]) for s in range(2))
    gs = excitation_ratios(trial, greens)
    ys, mats = _all_amplitude_matrices(trial, gs, real_dtype)
    a_invs = [tuple(jnp.linalg.inv(a) for a in pair) for pair in mats]
    principal = principal_roots(mats)
    # The continued roots' signs, applied to this kernel's principal roots.
    roots = (
        principal
        if roots is None
        else jnp.where(jnp.real(roots / principal) < 0.0, -principal, principal)
    )
    members = [[i for i, slot in enumerate(sc_all.SLOTS) if p in slot.parts] for p in (0, 1)]
    back = [[jnp.zeros_like(g) for g in gs] for _ in sc_all.SLOTS]
    for p, channel in enumerate(_STORED_CHANNELS):
        xs = tuple(jnp.stack([a_invs[i][s].T @ gs[s] for i in members[p]]) for s in range(2))
        applied = apply_channel(trial, channel, xs, real_dtype)
        for j, i in enumerate(members[p]):
            for s in range(2):
                back[i][s] = back[i][s] + applied[s][j]
    z = [[jnp.zeros_like(g) for g in gs] for _ in range(sc_all.N_KINDS)]
    for i, slot in enumerate(sc_all.SLOTS):
        for s in range(2):
            y = sc_all.sum_parts([ys[0][s], ys[1][s]], slot.parts)
            z[slot.kind][s] = z[slot.kind][s] + 0.5 * (a_invs[i][s] @ y + back[i][s])
    # PT2CCSD: theta and Z are the first-order terms of the kinds' ratios and Z.
    y_pt = [ys[0][s] + ys[1][s] for s in range(2)]
    theta = 0.5 * sum(jnp.sum(y_pt[s] * gs[s]) for s in range(2))
    zts = tuple(
        jnp.stack(
            [
                occupied_block(trial, s).T @ v
                for v in [z[k][s] for k in range(sc_all.N_KINDS)] + [y_pt[s]]
            ]
        )
        for s in range(2)
    )
    slot_roots = [roots[2 * i] * roots[2 * i + 1] for i in range(len(sc_all.SLOTS))]
    kinds = jnp.stack([sc_all.kind_products(slot_roots, k) for k in range(sc_all.N_KINDS)])
    pt = jnp.where(jnp.isfinite(theta), 1.0, jnp.nan).astype(kinds.dtype)
    ratios = jnp.concatenate([kinds, jnp.full((len(sc_all.PT_COLUMNS),), pt)])
    return greens, rvs, gs, tuple(tuple(y) for y in ys), tuple(a_invs), zts, theta, ratios


def sc_uccsd_all_chol_terms(common: ScUccsdAllCommon, rows, cfg: ScCcsdMeasCfg, trial: ScUTrial):
    """One walker's terms of every column for each supplied vector, ``(n, n_columns)``.

    PT2CCSD takes the terms with ``A = I`` and the last ``Zt``: ``electronic_0``
    the reference terms, ``h_t`` ``theta`` times them plus the first-order terms.
    """
    mixed_c, mixed_r = cfg.mixed_complex_dtype, cfg.mixed_real_dtype
    acc = jnp.result_type(common.greens[0], jnp.complex64)
    lg: Any = 0.0
    exchange: Any = 0.0
    tau: Any = 0.0
    g2: Any = 0.0
    lams = []
    for s in range(2):
        rot, vir = rows[2 * s], rows[2 * s + 1]
        green = common.greens[s]
        lg1 = contract_half_rotated(rot, green, exchange=True)  # (g, o, o)
        lg = lg + jnp.trace(lg1, axis1=-2, axis2=-1)
        exchange = exchange + jnp.sum(lg1 * jnp.swapaxes(lg1, -1, -2), axis=(-1, -2))
        q, lam = q_and_lam(green, _contraction_block(trial, s), common.rvs[s], lg1, vir, cfg)
        # Q_s Zt_k,s^T for every row k: tau_k gains -tr(Q_s Zt_k,s^T), g2_k <lg1_s, Q_s Zt_k,s^T>.
        qzt = q_overlaps(q, common.zts[s].astype(mixed_c))
        tau = tau - jnp.trace(qzt, axis1=1, axis2=3).astype(acc)
        g2 = g2 + jnp.einsum("gij,gikj->gk", lg1.astype(mixed_c), qzt)
        lams.append(lam)

    kappas = [apply_channel(trial, c, tuple(lams), real_dtype=mixed_r) for c in _STORED_CHANNELS]
    d_parts, m_parts = [], []
    for ys, kappa_pair in zip(common.ys, kappas):
        d_spin, m_spin = [], []
        for y, kappa, lam, g in zip(ys, kappa_pair, lams, common.gs):
            kappa = kappa.astype(mixed_c)
            # dN^T before symmetrization.
            d_spin.append(
                0.5
                * (
                    per_vector(lam, y.astype(mixed_c))
                    + jnp.swapaxes(per_vector(kappa, g.astype(mixed_c)), -1, -2)
                )
            )
            m_spin.append(jnp.einsum("gia,gja->gij", kappa, lam))
        d_parts.append(d_spin)
        m_parts.append(m_spin)
    lin = [jnp.zeros(lg.shape, dtype=acc) for _ in range(sc_all.N_KINDS)]
    quad = [jnp.zeros(lg.shape, dtype=acc) for _ in range(sc_all.N_KINDS)]
    for slot, invs in zip(sc_all.SLOTS, common.a_invs):
        for s in range(2):
            a_inv = invs[s].astype(mixed_c)
            d_t = sc_all.sum_parts([d_parts[0][s], d_parts[1][s]], slot.parts)
            if slot.symmetric:
                d_t = 0.5 * (d_t + jnp.swapaxes(d_t, -1, -2))
            n_vec, n_occ = d_t.shape[:2]
            y_t = (d_t.reshape(n_vec * n_occ, n_occ) @ a_inv.T).reshape(n_vec, n_occ, n_occ)
            quad[slot.kind] = quad[slot.kind] + jnp.einsum("gik,gki->g", y_t, y_t).astype(acc)
            m = sc_all.sum_parts([m_parts[0][s], m_parts[1][s]], slot.parts)
            lin[slot.kind] = lin[slot.kind] + jnp.einsum("ji,gij->g", a_inv, m).astype(acc)
    n = sc_all.N_KINDS
    lg = lg.astype(acc)
    g2 = g2.astype(acc)
    e0 = 0.5 * lg * lg - 0.5 * exchange.astype(acc)
    kinds = (
        e0[:, None]
        + lg[:, None] * tau[:, :n]
        + 0.5 * tau[:, :n] * tau[:, :n]
        + g2[:, :n]
        + 0.5 * jnp.stack(lin, axis=-1)
        - jnp.stack(quad, axis=-1)
    )
    # PT2CCSD (A = I): <T Lam, Lam> is the trace of M summed over channels and spins.
    traces = [jnp.trace(m, axis1=-2, axis2=-1) for pair in m_parts for m in pair]
    lin_pt = jnp.sum(jnp.stack(traces), axis=0).astype(acc)
    h_t = common.theta.astype(acc) * e0 + lg * tau[:, n] + g2[:, n] + 0.5 * lin_pt
    return jnp.concatenate([kinds, jnp.stack([jnp.zeros_like(e0), e0, h_t], axis=-1)], axis=-1)


class UnrestrictedAllModel(UnrestrictedModel):
    """All four unrestricted kinds from one trial storing both spin channels."""

    @staticmethod
    def terms(common: ScUccsdAllCommon, rows, cfg: ScCcsdMeasCfg, trial: ScUTrial):
        return sc_uccsd_all_chol_terms(common, rows, cfg, trial)

    @staticmethod
    def common(walker, ham_data: HamChol, meas_ctx: ScCtx, trial: ScUTrial) -> ScUccsdAllCommon:
        greens, rvs, gs, ys, a_invs, zts, theta, ratios = _all_walker_terms(
            walker, trial, meas_ctx.cfg.mixed_real_dtype
        )
        one_body: Any = 0.0
        linear: Any = 0.0
        for s in range(2):
            rows = meas_ctx.extras[s]
            noc = greens[s].shape[0]
            r_h1_p = (greens[s] @ rows.T) @ _greenp(rvs[s])
            one_body = one_body + jnp.sum(rows[:noc] * greens[s])
            linear = linear - jnp.einsum("ia,kia->k", r_h1_p, zts[s])
        # Kinds; then PT2CCSD theta, electronic_0 and h_t = theta one_body + first order.
        pt = jnp.stack([theta, one_body, theta * one_body + linear[-1]])
        energy = jnp.concatenate([one_body + linear[:-1], pt.astype(linear.dtype)])
        return ScUccsdAllCommon(
            greens, rvs, gs, ys, a_invs, zts, theta, ratios, energy, ham_data.h0 + energy
        )


class ScUccsdAllCisdCommon(NamedTuple):
    """Walker data of the four kinds and PT2CCSD, of CISD, and of every column."""

    sc: ScUccsdAllCommon
    cisd: UcisdKEnergyCommon
    ratios: jax.Array  # the kinds', Omega_CISD / s, then PT2CCSD's
    h_t_base: jax.Array
    base: jax.Array


def _ucisd_ctx(
    chol_b, lci1_a, lci1_b, n_occ: tuple[int, int], cfg: ScCcsdMeasCfg, *, h1_b=None, chol_a=None
):
    """The fields of a UCISD context that its energy functions read.

    The walker part reads ``h1_b``; the per-vector terms read the Cholesky rows
    (``chol_a`` in the alpha basis gives ``rot_chol_a``).
    """
    base = SimpleNamespace(
        h1_b=h1_b,
        chol_b=chol_b,
        rot_chol_a=None if chol_a is None else chol_a[:, : n_occ[0], :],
        rot_chol_b=chol_b[:, : n_occ[1], :],
        lci1_a=lci1_a,
        lci1_b=lci1_b,
        # As make_ucisd_mode_meas_ops and make_ucisd_k_meas_ops: the doubles at the mixed dtypes.
        cfg=UcisdMeasCfg(
            memory_mode="high",
            mixed_real_dtype=cfg.mixed_real_dtype,
            mixed_complex_dtype=cfg.mixed_complex_dtype,
            mixed_real_dtype_testing=cfg.mixed_real_dtype,
            mixed_complex_dtype_testing=cfg.mixed_complex_dtype,
        ),
    )
    return SimpleNamespace(base=base, n_mode_chunks=1)


def _ucisd_kernels(trial):
    """Overlap, doubles application and quadratic of a UCISD mode or dense (K) trial."""
    if isinstance(trial, UcisdModeTrial):
        return ucisd_mode_overlap, _k_mode_apply_realimag, _k_mode_quadratic_batched_realimag
    return ucisd_k_overlap, _k_apply_realimag, _k_quadratic_batched_realimag


class UnrestrictedAllCisdModel(UnrestrictedAllModel):
    """The four kinds, PT2CCSD and UCISD (trial :class:`trot.meas.sc_all.ScAllCisdTrial`).

    UCISD is the column ``Omega_UCISD / s`` with energy ``E_UCISD``, its walker
    part and per-vector terms those of :mod:`trot.meas.ucisd` with the mode
    (:mod:`trot.meas.ucisd_modes`) or dense doubles of the trial, which take
    restricted walkers; so is the reference walker that ranks the Cholesky
    vectors (the alpha reference orbitals). It stores ``L`` in the beta basis
    and both ``lci1`` tensors.
    """

    base_model = UnrestrictedAllModel

    @staticmethod
    def added_tensors(ham_data: HamChol, trial: sc_all.ScAllCisdTrial):
        ctx = build_ucisd_ctx(ham_data, trial.cisd, UcisdMeasCfg(memory_mode="high"))
        return ctx.chol_b, ctx.lci1_a, ctx.lci1_b

    @staticmethod
    def added_extras(ham_data: HamChol, trial: sc_all.ScAllCisdTrial):
        # h1 in the beta basis, as trot.meas.ucisd.build_meas_ctx.
        c_b = trial.cisd.mo_coeff_b
        return (0.5 * (c_b.conj().T @ (ham_data.h1 + ham_data.h1.T) @ c_b),)

    @staticmethod
    def tensors(ham_data: HamChol, trial: sc_all.ScAllCisdTrial):
        return tuple(UnrestrictedAllModel.tensors(ham_data, trial.sc)) + tuple(
            UnrestrictedAllCisdModel.added_tensors(ham_data, trial)
        )

    @staticmethod
    def extras(ham_data: HamChol, trial: sc_all.ScAllCisdTrial):
        return tuple(UnrestrictedAllModel.extras(ham_data, trial.sc)) + tuple(
            UnrestrictedAllCisdModel.added_extras(ham_data, trial)
        )

    @staticmethod
    def reference_walker(trial: sc_all.ScAllCisdTrial):
        return occupied_orbitals(trial.sc)[0].astype(jnp.complex128)

    @staticmethod
    def same_reference(trial: sc_all.ScAllCisdTrial, other) -> bool:
        return UnrestrictedAllModel.same_reference(trial.sc, other)

    @staticmethod
    def rows(ham_data: HamChol, ctx: ScCtx, trial: sc_all.ScAllCisdTrial, index):
        sc_ctx = replace(ctx, tensors=ctx.tensors[:3])
        chol_b, lci1_a, lci1_b = ctx.tensors[3:]
        sc = UnrestrictedAllModel.rows(ham_data, sc_ctx, trial.sc, index)
        return tuple(sc) + (ham_data.chol[index], chol_b[index], lci1_a[index], lci1_b[index])

    @staticmethod
    def common(
        walker, ham_data: HamChol, meas_ctx: ScCtx, trial: sc_all.ScAllCisdTrial
    ) -> ScUccsdAllCisdCommon:
        sc = UnrestrictedAllModel.common(walker, ham_data, meas_ctx, trial.sc)
        plain, _ = sc_all.split_branch(walker)
        if isinstance(plain, (tuple, list)):
            raise TypeError("The UCISD column of the all-kind estimator takes restricted walkers.")
        chol_b, lci1_a, lci1_b = meas_ctx.tensors[3:]
        ctx = _ucisd_ctx(
            chol_b, lci1_a, lci1_b, trial.cisd.nocc, meas_ctx.cfg, h1_b=meas_ctx.extras[2]
        )
        overlap, apply, _ = _ucisd_kernels(trial.cisd)
        cisd = _ucisd_k_energy_common(plain, ham_data, ctx, trial.cisd, apply)
        ratio = overlap(plain, trial.cisd) / reference_overlap_all(plain, trial.sc)
        energy = (cisd.base - ham_data.h0).astype(sc.h_t_base.dtype)
        n = sc_all.N_KINDS
        ratios = jnp.concatenate(
            [sc.ratios[:n], ratio[None].astype(sc.ratios.dtype), sc.ratios[n:]]
        )
        h_t_base = jnp.concatenate([sc.h_t_base[:n], energy[None], sc.h_t_base[n:]])
        return ScUccsdAllCisdCommon(sc, cisd, ratios, h_t_base, ham_data.h0 + h_t_base)

    @staticmethod
    def terms(common: ScUccsdAllCisdCommon, rows, cfg: ScCcsdMeasCfg, trial: sc_all.ScAllCisdTrial):
        sc = UnrestrictedAllModel.terms(common.sc, rows[:4], cfg, trial.sc)
        chol_a, chol_b, lci1_a, lci1_b = rows[4:]
        ctx = _ucisd_ctx(chol_b, lci1_a, lci1_b, trial.cisd.nocc, cfg, chol_a=chol_a)
        # The terms read only the Hamiltonian's (sampled) Cholesky vectors, alpha basis.
        ham = cast(HamChol, SimpleNamespace(chol=chol_a))
        cisd = _ucisd_k_chol_terms(
            common.cisd, ham, ctx, trial.cisd, _ucisd_kernels(trial.cisd)[2]
        ).astype(sc.dtype)
        n = sc_all.N_KINDS
        return jnp.concatenate([sc[:, :n], cisd[:, None], sc[:, n:]], axis=-1)


def make_sc_uccsd_all_estimator_ops(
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
    """All four unrestricted SC-CCSD energies and PT2CCSD's from one estimator.

    See :mod:`trot.meas.sc_all`. With ``cisd`` the trial is a
    :class:`trot.meas.sc_all.ScAllCisdTrial` and UCISD's energy is measured too
    (restricted walkers). Every slot's square roots are continued per walker: by
    the step of an SC guide with the same reference and stored channels
    (:func:`guide_branch`), otherwise by the mixed-estimator block.
    """
    _check_system(sys)
    if cisd and sys.walker_kind.lower() != "restricted":
        raise ValueError("The UCISD column of the all-kind estimator needs restricted walkers.")
    cfg = make_cfg(memory_mode, mixed_precision, chol_batch_size)
    # The components take only the signs of the continued roots.
    roots = partial(all_principal_roots, real_dtype=cfg.mixed_real_dtype)
    if cisd:
        return sc_all.all_estimator_ops(
            UnrestrictedAllCisdModel,
            lambda walker, trial: reference_overlap_all(walker, trial.sc),
            cfg,
            primary=primary,
            component_sampling=component_sampling,
            component_tuning=component_tuning,
            branch_roots=lambda walker, trial: roots(walker, trial.sc),
            guide_branch=lambda estimator_data, guide: guide_branch(estimator_data.sc, guide),
            cisd=True,
        )
    return sc_all.all_estimator_ops(
        UnrestrictedAllModel,
        reference_overlap_all,
        cfg,
        primary=primary,
        component_sampling=component_sampling,
        component_tuning=component_tuning,
        branch_roots=roots,
        guide_branch=guide_branch,
    )


def _check_system(sys: System) -> None:
    if sys.walker_kind.lower() not in ("restricted", "unrestricted"):
        raise ValueError(
            f"SC-UCCSD supports restricted or unrestricted walkers, got {sys.walker_kind!r}."
        )
