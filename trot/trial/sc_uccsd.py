"""Size-consistent CCSD trial (SC-CCSD) for unrestricted (UCCSD) amplitudes.

Notation follows :mod:`trot.trial.sc_ccsd`. The spin-orbital matrix ``N`` of
draft.tex is block diagonal in spin. With ``s = <Phi'|phi> = prod_s det(C_s^H W_s)``
and ``g_s = G_s[occ, vir]`` in each spin's own orbital basis, every channel ``c``
applies a symmetric pair operator on the combined (alpha, beta) pair space,

    full:          y_a = T_aa g_a + T_ab g_b,     y_b = T_ab^T g_a + T_bb g_b,
    same spin:     y_a = T_aa g_a,                y_b = T_bb g_b,
    opposite spin: y_a = T_ab g_b,                y_b = T_ab^T g_a,

with ``T_aa[(i,a),(k,b)] = t2aa[i,a,k,b]`` (antisymmetric UCCSD doubles in
``(i,a,j,b)`` layout), ``T_ab[(i,a),(k,b)] = t2ab[i,a,k,b]`` and likewise
``T_bb``. ``A_c,s = I + y_c,s g_s^T`` (asymmetric forms) or its symmetric part,
and

    Omega = s * prod_c prod_s (det A_c,s)^(1/2).

For alpha = beta (``T_aa = T_bb = t2 - t2_ex``, ``T_ab = t2``) the two spin
roots multiply to ``det A_c`` and this is the restricted trial.

Square roots. ``ln Omega`` and hence the force bias and local energy do not
depend on the branch. Along a propagation step each factor's root is continued:
its step ratio is ``+-q_new/q_old`` (principal roots), the sign giving a
nonnegative real part, which depends only on the two walkers. The product of
these signs is absorbed into the new walker by rescaling one occupied column
(``-1``, or ``i`` for a column shared by both spins of a restricted walker).
This multiplies ``s`` by the sign and leaves ``G``, ``g`` and every ``A``
unchanged, so the principal overlap of each stored walker is its continued
overlap; orthonormalization and reconfiguration preserve that.

Walkers are restricted ``W`` (spin blocks ``W[:, :n_a]``, ``W[:, :n_b]``) or
unrestricted ``(W_a, W_b)``, both in the alpha MO basis; ``mo_coeff_b``
holds the beta orbitals in that basis. Orbitals and amplitudes must be real.

Two representations share every kernel: :class:`ScUccsdTrial` keeps the
dense pair blocks, :class:`ScUccsdModeTrial` the eigenmodes of the same-spin
operator ``blockdiag(T_aa, T_bb)`` and of the opposite-spin operator (the
``T_ab`` blocks), for every kind; both use the PT-UCCSD factorization with the
other blocks set to zero. The full channel ``[[T_aa, T_ab], [T_ab^T, T_bb]]``
applies their sum, so all four kinds share one compressed representation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util

from ..core.ops import TrialOps
from ..core.system import System
from .ptuccsd import get_rdm1 as _projector_rdm1
from .ptuccsd import thouless_mo_from_t1
from .ptuccsd_modes import factorize_t2_modes
from .sc_ccsd import (
    SC_CCSD_FORMS,
    _real_linear,
    check_pair_symmetric,
    modes_apply,
    occupied_is_identity,
)

_CHANNELS = {False: ("full",), True: ("same", "opposite")}
# Archive families of the stored same- and opposite-spin operators, in storage
# order; the full channel applies both.
_FAMILIES = ("sc_ss", "sc_os")
_STORED = {"same": (0,), "opposite": (1,), "full": (0, 1)}


def factorize_sc_uccsd_modes(t2aa, t2ab, t2bb, family: str, **options):
    """Eigenmodes of a stored spin channel via the PT-UCCSD factorization."""
    blocks = [np.asarray(t2aa), np.asarray(t2ab), np.asarray(t2bb)]
    if family == "sc_ss":
        blocks[1] = np.zeros_like(blocks[1])
    elif family == "sc_os":
        blocks[0], blocks[2] = np.zeros_like(blocks[0]), np.zeros_like(blocks[2])
    else:
        raise ValueError(f"Unknown SC-UCCSD mode family {family!r}.")
    threshold = options.pop("threshold", None)
    return factorize_t2_modes(*blocks, mode_threshold=threshold, **options)


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ScUccsdTrial:
    """Unrestricted SC-CCSD trial with dense pair matrices.

    ``mo_t_a`` / ``mo_t_b`` are the Thouless occupied orbitals in the alpha /
    beta MO basis; ``mo_coeff_b`` holds the beta MOs in the alpha basis.
    ``taa``, ``tab`` and ``tbb`` are the pair matrices over occupied times
    retained-virtual pairs of each spin. ``occupied_identity`` records that the
    occupied rows of both ``mo_t_a`` and ``mo_t_b`` are the identity.
    """

    mo_t_a: jax.Array
    mo_t_b: jax.Array
    mo_coeff_b: jax.Array
    taa: jax.Array
    tab: jax.Array
    tbb: jax.Array
    nvir: tuple[int, int]
    form: str = "symmetric"
    spin_separated: bool = False
    occupied_identity: bool = False

    def __post_init__(self) -> None:
        if self.form not in ("symmetric", "asymmetric"):
            raise ValueError(f"form must be 'symmetric' or 'asymmetric', got {self.form!r}.")

    @property
    def nocc(self) -> tuple[int, int]:
        return int(self.mo_t_a.shape[1]), int(self.mo_t_b.shape[1])

    @property
    def norb(self) -> int:
        return int(self.mo_t_a.shape[0])

    @property
    def channels(self) -> tuple[str, ...]:
        return _CHANNELS[self.spin_separated]

    @property
    def kind(self) -> str:
        for kind, variant in SC_CCSD_FORMS.items():
            if variant == (self.form, self.spin_separated):
                return kind
        raise AssertionError("unreachable")

    def tree_flatten(self):
        children = (self.mo_t_a, self.mo_t_b, self.mo_coeff_b, self.taa, self.tab, self.tbb)
        return children, (self.nvir, self.form, self.spin_separated, self.occupied_identity)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, *aux)


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ScUccsdModeTrial:
    """Unrestricted SC-CCSD trial storing combined-space eigenmodes of both spin channels.

    ``modes[p]`` (``p = 0, 1``: same-, opposite-spin) has shape ``(r_p, o_a v_a +
    o_b v_b)`` over the concatenated alpha and beta pairs; ``eigenvalues[p]``
    stays in float64. The full channel of the combined kinds applies both.
    ``occupied_identity`` is as for :class:`ScUccsdTrial`.
    """

    mo_t_a: jax.Array
    mo_t_b: jax.Array
    mo_coeff_b: jax.Array
    eigenvalues: tuple
    modes: tuple
    nvir: tuple[int, int]
    form: str = "symmetric"
    spin_separated: bool = False
    n_mode_chunks: int = 1
    occupied_identity: bool = False

    nocc = ScUccsdTrial.nocc
    norb = ScUccsdTrial.norb
    channels = ScUccsdTrial.channels
    kind = ScUccsdTrial.kind
    __post_init__ = ScUccsdTrial.__post_init__

    @property
    def mode_ranks(self) -> tuple[int, ...]:
        return tuple(int(values.shape[0]) for values in self.eigenvalues)

    def tree_flatten(self):
        children = (self.mo_t_a, self.mo_t_b, self.mo_coeff_b, self.eigenvalues, self.modes)
        aux = (
            self.nvir,
            self.form,
            self.spin_separated,
            self.n_mode_chunks,
            self.occupied_identity,
        )
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        mo_t_a, mo_t_b, mo_coeff_b, eigenvalues, modes = children
        return cls(mo_t_a, mo_t_b, mo_coeff_b, tuple(eigenvalues), tuple(modes), *aux)


ScUTrial = ScUccsdTrial | ScUccsdModeTrial


# ---------------------------------------------------------------------------
# Spin geometry (all in the alpha MO basis of the walkers)
# ---------------------------------------------------------------------------


def spin_walkers(walker, trial: ScUTrial) -> tuple[jax.Array, jax.Array]:
    """``(W_a, W_b)`` for an unrestricted pair or a restricted walker."""
    if isinstance(walker, (tuple, list)):
        return walker[0], walker[1]
    if hasattr(walker, "alpha"):  # meas.sc_common.SpinWalkers
        return walker.alpha, walker.beta
    noa, nob = trial.nocc
    return walker[:, :noa], walker[:, :nob]


def occupied_orbitals(trial: ScUTrial) -> tuple[jax.Array, jax.Array]:
    """Trial occupied orbitals of each spin in the alpha basis."""
    return trial.mo_t_a, trial.mo_coeff_b @ trial.mo_t_b


def virtual_part(trial: ScUTrial, spin: int, x: jax.Array) -> jax.Array:
    """``x V_s``: the retained-virtual columns of spin ``s`` (orbital axis last)."""
    noa, nob = trial.nocc
    nva, nvb = trial.nvir
    if spin == 0:
        return x[..., noa : noa + nva]
    return x @ trial.mo_coeff_b[:, nob : nob + nvb]


def occupied_block(trial: ScUTrial, spin: int) -> jax.Array:
    """``mo_t_s^*[:o_s]``: maps half-Green rows to occupied spin orbitals."""
    mo_t = trial.mo_t_a if spin == 0 else trial.mo_t_b
    return mo_t.conj()[: mo_t.shape[1]]


def half_greens(walker, trial: ScUTrial) -> tuple[tuple, tuple]:
    """Per spin ``det(C_s^H W_s)`` and ``R_s = (W_s (C_s^H W_s)^{-1})^T``."""
    dets, greens = [], []
    for c, w in zip(occupied_orbitals(trial), spin_walkers(walker, trial)):
        overlap = c.conj().T @ w
        dets.append(jnp.linalg.det(overlap))
        greens.append(jnp.linalg.solve(overlap.T, w.T))
    return tuple(dets), tuple(greens)


def excitation_ratios(trial: ScUTrial, greens) -> tuple[jax.Array, jax.Array]:
    """``g_s = G_s[occ, vir]`` in each spin's own basis."""
    return tuple(
        occupied_block(trial, s) @ virtual_part(trial, s, greens[s]) for s in range(2)
    )  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Channel operators and amplitude matrices
# ---------------------------------------------------------------------------


def apply_channel(trial: ScUTrial, channel: str, xs, real_dtype=None):
    """Apply a channel's pair operator to ``(x_a, x_b)`` of shapes ``(..., o_s, v_s)``."""
    xa, xb = xs
    flat_a = xa.reshape(xa.shape[:-2] + (-1,))
    flat_b = xb.reshape(xb.shape[:-2] + (-1,))
    dtype = jnp.float64 if real_dtype is None else real_dtype
    if isinstance(trial, ScUccsdModeTrial):
        # real_dtype=None: project at the stored mode dtype and reconstruct in
        # float64, as trot.trial.ptuccsd_modes.mode_apply.
        operators = [
            (
                trial.modes[p].astype(trial.modes[p].dtype if real_dtype is None else dtype),
                trial.eigenvalues[p].astype(dtype),
            )
            for p in _STORED[channel]
        ]

        def apply_modes(v):
            out = modes_apply(*operators[0], v, trial.n_mode_chunks)
            for vectors, values in operators[1:]:
                out = out + modes_apply(vectors, values, v, trial.n_mode_chunks)
            return out

        flat = jnp.concatenate([flat_a, flat_b], axis=-1)
        y = _real_linear(apply_modes, flat, dtype)
        pa = flat_a.shape[-1]
        return y[..., :pa].reshape(xa.shape), y[..., pa:].reshape(xb.shape)

    def apply(matrix, vector, transpose=False):
        matrix = matrix.astype(dtype)
        spec = "qp,...q->...p" if transpose else "pq,...q->...p"
        return _real_linear(lambda v: jnp.einsum(spec, matrix, v), vector, dtype)

    if channel == "full":
        ya = apply(trial.taa, flat_a) + apply(trial.tab, flat_b)
        yb = apply(trial.tbb, flat_b) + apply(trial.tab, flat_a, transpose=True)
    elif channel == "same":
        ya, yb = apply(trial.taa, flat_a), apply(trial.tbb, flat_b)
    elif channel == "opposite":
        ya, yb = apply(trial.tab, flat_b), apply(trial.tab, flat_a, transpose=True)
    else:
        raise ValueError(f"Unknown SC-UCCSD channel {channel!r}.")
    return ya.reshape(xa.shape), yb.reshape(xb.shape)


def amplitude_matrices(trial: ScUTrial, gs, real_dtype=None) -> tuple[list, list]:
    """Per channel ``(y_a, y_b)`` and ``(A_a, A_b)``, ``A_s = I + y_s g_s^T`` (symmetrized).

    ``real_dtype`` is passed to :func:`apply_channel`.
    """
    zs, mats = [], []
    for channel in trial.channels:
        ys = apply_channel(trial, channel, gs, real_dtype)
        pair = []
        for y, g in zip(ys, gs):
            m = y @ g.T
            if trial.form == "symmetric":
                m = 0.5 * (m + m.T)
            pair.append(jnp.eye(m.shape[0], dtype=m.dtype) + m)
        zs.append(ys)
        mats.append(tuple(pair))
    return zs, mats


# ---------------------------------------------------------------------------
# Overlaps
# ---------------------------------------------------------------------------


def principal_roots(mats) -> jax.Array:
    """Principal ``(det A_c,s)^(1/2)`` of the amplitude matrices, ordered (channel, spin)."""
    return jnp.stack([jnp.sqrt(jnp.linalg.det(a)) for pair in mats for a in pair])


def overlap_factors(walker, trial: ScUTrial) -> tuple[jax.Array, jax.Array]:
    """``s`` and the principal roots ``(det A_c,s)^(1/2)``, ordered (channel, spin)."""
    dets, greens = half_greens(walker, trial)
    _, mats = amplitude_matrices(trial, excitation_ratios(trial, greens))
    return dets[0] * dets[1], principal_roots(mats)


def overlap(walker, trial_data: ScUTrial) -> jax.Array:
    """``Omega`` with principal roots: the continued overlap of a stored walker."""
    s, roots = overlap_factors(walker, trial_data)
    return s * jnp.prod(roots)


def _absorb_sign(walker, trial: ScUTrial, sign: jax.Array):
    """Multiply ``s`` by ``sign = +-1`` by rescaling one occupied column."""
    noa, nob = trial.nocc
    if isinstance(walker, (tuple, list)):
        spin = 0 if noa else 1
        parts = list(walker)
        parts[spin] = parts[spin].at[:, 0].multiply(sign.astype(parts[spin].dtype))
        return type(walker)(parts)
    # A restricted column shared by both spin determinants enters s twice.
    shared = noa > 0 and nob > 0
    factor = jnp.where(sign < 0, 1j, 1.0) if shared else sign
    return walker.at[:, 0].multiply(factor.astype(walker.dtype))


def continue_overlap(walker_new, s_new, q_new, roots_old, trial: ScUTrial):
    """``(walker_new', overlap, sign)``: the continued overlap with its sign absorbed.

    ``q_new`` are the new walker's principal roots and ``roots_old`` the old
    walker's; a root whose ratio ``q_new / q_old`` has a negative real part
    changes sign, so the overlap is ``sign s_new prod q_new`` with ``sign = +-1``.
    ``walker_new'`` is ``walker_new`` rescaled so that its reference overlap is
    ``sign s_new``: its principal overlap is the continued one. Every other
    overlap of ``walker_new'`` carries ``sign`` too (``PropState.guide_sign``).
    """
    flips = jnp.sum(jnp.real(q_new / roots_old) < 0.0)
    sign = jnp.where(flips % 2 == 1, -1.0, 1.0)
    overlap = sign * s_new * jnp.prod(q_new)
    return _absorb_sign(walker_new, trial, sign), overlap, sign


def overlap_continued(walker_new, roots_old, trial_data: ScUTrial):
    """Continue the square roots to ``walker_new`` from the old walker's principal roots.

    ``roots_old`` comes with the old walker's force bias. Returns ``walker_new``
    with the branch sign absorbed, its overlap and the sign (:func:`continue_overlap`),
    so that ``overlap(walker) / overlap(walker_old)`` is the continued step ratio.
    """
    s_new, q_new = overlap_factors(walker_new, trial_data)
    return continue_overlap(walker_new, s_new, q_new, roots_old, trial_data)


def get_rdm1(trial_data: ScUTrial) -> jax.Array:
    """Spin projectors onto the Thouless reference (as for PT-UCCSD)."""
    return _projector_rdm1(trial_data)  # pyright: ignore[reportArgumentType]


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _pair_matrix(t2: np.ndarray) -> np.ndarray:
    o1, v1, o2, v2 = t2.shape
    return np.asarray(t2, dtype=np.float64).reshape(o1 * v1, o2 * v2)


def make_sc_uccsd_trial_data(
    data: Mapping[str, Any], sys: System | None = None, *, kind: str = "sc_ccsd"
) -> ScUccsdTrial:
    """Trial from ``mo_coeff_b``, ``t1a``/``t1b`` (or ``mo_t_a``/``mo_t_b``) and
    connected ``t2aa``/``t2ab``/``t2bb`` in ``(i,a,j,b)`` layout."""
    if kind not in SC_CCSD_FORMS:
        raise ValueError(f"Unknown SC-CCSD kind {kind!r}; choose one of {tuple(SC_CCSD_FORMS)}.")
    form, spin_separated = SC_CCSD_FORMS[kind]
    mo_coeff_b = np.asarray(data["mo_coeff_b"])
    norb = mo_coeff_b.shape[0]
    t2 = {block: np.asarray(data["t2" + block]) for block in ("aa", "ab", "bb")}
    if any(np.iscomplexobj(x) for x in (mo_coeff_b, *t2.values())):
        raise ValueError("SC-UCCSD requires real orbitals and amplitudes.")
    noa, nva = t2["aa"].shape[:2]
    nob, nvb = t2["bb"].shape[:2]
    if t2["aa"].shape != (noa, nva, noa, nva) or t2["bb"].shape != (nob, nvb, nob, nvb):
        raise ValueError("t2aa and t2bb must have shape (o, v, o, v).")
    if t2["ab"].shape != (noa, nva, nob, nvb):
        raise ValueError(f"t2ab must have shape {(noa, nva, nob, nvb)}, got {t2['ab'].shape}.")
    for block in ("aa", "bb"):
        check_pair_symmetric(t2[block], "t2" + block)
    mos = []
    for spin, (o, v) in zip("ab", ((noa, nva), (nob, nvb))):
        if f"mo_t_{spin}" in data:
            mo_t = np.asarray(data[f"mo_t_{spin}"])
        else:
            mo_t = np.asarray(thouless_mo_from_t1(jnp.asarray(data["t1" + spin]), norb))
        if np.iscomplexobj(mo_t) or mo_t.shape != (norb, o) or o + v > norb:
            raise ValueError(f"Spin {spin} orbitals do not fit the amplitudes: {mo_t.shape}.")
        mos.append(mo_t)
    if sys is not None and ((noa, nob) != tuple(sys.nelec) or norb != sys.norb):
        raise ValueError(
            f"SC-UCCSD amplitudes ({noa}, {nob}) electrons in {norb} orbitals do not match "
            f"the system {sys.nelec} in {sys.norb}."
        )
    return ScUccsdTrial(
        mo_t_a=jnp.asarray(mos[0]),
        mo_t_b=jnp.asarray(mos[1]),
        mo_coeff_b=jnp.asarray(mo_coeff_b),
        taa=jnp.asarray(_pair_matrix(t2["aa"])),
        tab=jnp.asarray(_pair_matrix(t2["ab"])),
        tbb=jnp.asarray(_pair_matrix(t2["bb"])),
        nvir=(int(nva), int(nvb)),
        form=form,
        spin_separated=spin_separated,
        occupied_identity=all(occupied_is_identity(mo) for mo in mos),
    )


def channel_families(kind: str) -> tuple[str, ...]:
    """Archive mode families of the stored spin channels, the same for every kind."""
    if kind not in SC_CCSD_FORMS:
        raise ValueError(f"Unknown SC-CCSD kind {kind!r}; choose one of {tuple(SC_CCSD_FORMS)}.")
    return _FAMILIES


def make_sc_uccsd_mode_trial_data(
    channels: list[Mapping[str, Any]],
    sys: System | None = None,
    *,
    kind: str = "sc_ccsd",
    mixed_precision: bool = True,
    n_mode_chunks: int = 1,
) -> ScUccsdModeTrial:
    """Compressed trial from the same- and opposite-spin records (``channel_families``), any kind.

    Each record holds ``mo_coeff_b``, ``t1a``/``t1b``, ``eigenvalues`` and
    combined ``modes`` of shape ``(r, o_a v_a + o_b v_b)``, as the PT-UCCSD records do.
    """
    if kind not in SC_CCSD_FORMS:
        raise ValueError(f"Unknown SC-CCSD kind {kind!r}; choose one of {tuple(SC_CCSD_FORMS)}.")
    form, spin_separated = SC_CCSD_FORMS[kind]
    if len(channels) != len(_FAMILIES):
        raise ValueError(f"{kind!r} needs the {_FAMILIES} mode records.")
    first = channels[0]
    mo_coeff_b = np.asarray(first["mo_coeff_b"])
    norb = mo_coeff_b.shape[0]
    t1 = [np.asarray(first[name]) for name in ("t1a", "t1b")]
    (noa, nva), (nob, nvb) = t1[0].shape, t1[1].shape
    for record in channels[1:]:
        if not all(
            np.array_equal(np.asarray(record[name]), value)
            for name, value in (("mo_coeff_b", mo_coeff_b), ("t1a", t1[0]), ("t1b", t1[1]))
        ):
            raise ValueError("The mode records disagree on mo_coeff_b, t1a or t1b.")
    if noa + nva > norb or nob + nvb > norb:
        raise ValueError(f"Spin orbitals ({noa + nva}, {nob + nvb}) exceed the {norb} orbitals.")
    if sys is not None and ((noa, nob) != tuple(sys.nelec) or norb != sys.norb):
        raise ValueError(
            f"SC-UCCSD modes ({noa}, {nob}) electrons in {norb} orbitals do not match "
            f"the system {sys.nelec} in {sys.norb}."
        )
    mode_dtype = jnp.float32 if mixed_precision else jnp.float64
    values, vectors = [], []
    for record in channels:
        modes = np.asarray(record["modes"])
        if modes.shape[1:] != (noa * nva + nob * nvb,):
            raise ValueError(f"Combined modes of shape {modes.shape} do not fit the pair spaces.")
        values.append(jnp.asarray(np.asarray(record["eigenvalues"]), dtype=jnp.float64))
        vectors.append(jnp.asarray(modes, dtype=mode_dtype))
    mo_t_a = np.asarray(thouless_mo_from_t1(jnp.asarray(t1[0]), norb))
    mo_t_b = np.asarray(thouless_mo_from_t1(jnp.asarray(t1[1]), norb))
    return ScUccsdModeTrial(
        mo_t_a=jnp.asarray(mo_t_a),
        mo_t_b=jnp.asarray(mo_t_b),
        mo_coeff_b=jnp.asarray(mo_coeff_b),
        eigenvalues=tuple(values),
        modes=tuple(vectors),
        nvir=(int(nva), int(nvb)),
        form=form,
        spin_separated=spin_separated,
        n_mode_chunks=int(n_mode_chunks),
        occupied_identity=occupied_is_identity(mo_t_a) and occupied_is_identity(mo_t_b),
    )


def make_sc_uccsd_trial_ops(sys: System) -> TrialOps:
    if sys.walker_kind.lower() not in ("restricted", "unrestricted"):
        raise ValueError(
            f"SC-UCCSD supports restricted or unrestricted walkers, got {sys.walker_kind!r}."
        )
    return TrialOps(overlap=overlap, get_rdm1=get_rdm1)
