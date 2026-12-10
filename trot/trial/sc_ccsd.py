"""Size-consistent CCSD trial (SC-CCSD) for restricted walkers.

The trial uses the inputs of the PT-CCSD estimator: the Thouless reference
``|Phi'> = exp(T1)|Phi>`` (``mo_t``) and the connected RCCSD doubles
``t2[i, a, j, b]`` (the opposite-spin amplitudes, in (i, a, j, b) order). For a walker ``|phi>`` with ``O = <Phi'|phi>`` and
the mixed Green function ``G = mo_t^* R``, ``R = (W (mo_t^H W)^{-1})^T``, let
``g = G[occ, vir]``.

For restricted walkers the alpha and beta blocks of the spin-orbital matrix
``N/O`` of draft.tex are equal. Per spin, ``Nt = N/O`` is

    Nt^NS = 1/2 (K g) g^T,       K = 2 t2 - t2_ex,

where K acts on occupied-virtual pair matrices, ``(t2 x)[i, a] = sum_kb
t2[i,a,k,b] x[k,b]`` and ``(t2_ex x)[i, a] = sum_kb t2[i,b,k,a] x[k,b]``. Spin
separation splits K into the same-spin channel ``K_ss = t2 - t2_ex`` and the
opposite-spin channel ``K_os = t2``. The symmetric forms use
``(Nt + Nt^T) / 2``. Each channel ``c`` gives ``A_c = I + 2 Nt_c`` and, because
both spin blocks are equal,

    Omega = O * prod_c det(A_c),

so the ``det(...)^(1/2)`` of the spin-orbital expression is an ordinary
determinant here. To first order in T2, ``Omega = <(1 + T2) Phi'|phi>``.

Guide and estimator kinds:

    "sc_ccsd"        symmetric
    "sc_ccsd_ns"     asymmetric
    "sc_ccsd_ss"     symmetric, spin separated
    "sc_ccsd_ns_ss"  asymmetric, spin separated

Two representations share every kernel:

* :class:`ScCcsdTrial` stores each channel's pair matrix densely, like the
  CISD K trial, so one GEMM applies a channel.
* :class:`ScCcsdModeTrial` stores the eigenmodes of the two spin channels,
  ``K_ss ~= V^T diag(lambda) V`` and likewise ``K_os``, for every kind. The
  combined kinds apply ``K = K_ss + K_os`` as the sum of both, so all four kinds
  share one compressed representation at any truncation. Eigenvalues stay in
  float64; modes may be stored in float32.

Trial-only frozen occupied orbitals are handled by zero amplitude rows, and
FNO virtual spaces by the retained virtual count; ``Nt`` always spans every
occupied orbital of the walker. Orbitals and amplitudes must be real.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util

from ..cc_amplitudes import thouless_reference
from ..core.ops import TrialOps
from ..core.system import System
from .cisd import host_spin_adapted_kernel
from .cisd_modes import factorize_cisd_k_modes
from .ptccsd_modes import get_rdm1_thouless

SC_CCSD_FORMS: dict[str, tuple[str, bool]] = {
    "sc_ccsd": ("symmetric", False),
    "sc_ccsd_ns": ("asymmetric", False),
    "sc_ccsd_ss": ("symmetric", True),
    "sc_ccsd_ns_ss": ("asymmetric", True),
}
SC_CCSD_KINDS = tuple(SC_CCSD_FORMS)

# Archive mode families of the stored channel operators K_ss and K_os. Every
# kind stores both; the combined kinds apply their sum.
SC_CCSD_MODE_FAMILIES = ("sc_ss", "sc_os")


def sc_ccsd_mode_families(kind: str) -> tuple[str, ...]:
    """Archive mode families of the stored ``(K_ss, K_os)``, the same for every kind."""
    _check_kind(kind)
    return SC_CCSD_MODE_FAMILIES


def _check_kind(kind: str) -> tuple[str, bool]:
    if kind not in SC_CCSD_FORMS:
        raise ValueError(f"Unknown SC-CCSD kind {kind!r}; choose one of {SC_CCSD_KINDS}.")
    return SC_CCSD_FORMS[kind]


def _exchange(t2: np.ndarray) -> np.ndarray:
    """``t2_ex[i, a, j, b] = t2[i, b, j, a]``."""
    return np.asarray(t2).transpose(0, 3, 2, 1)


def channel_pair_matrices(t2: np.ndarray, spin_separated: bool) -> list[np.ndarray]:
    """Dense pair matrices ``[2 t2 - t2_ex]`` or ``[t2 - t2_ex, t2]`` (host, float64)."""
    t2 = np.asarray(t2, dtype=np.float64)
    nocc, nvir = t2.shape[:2]
    pair_dim = nocc * nvir
    if not spin_separated:
        return [host_spin_adapted_kernel(t2)]
    same = (t2 - _exchange(t2)).reshape(pair_dim, pair_dim)
    return [same, t2.reshape(pair_dim, pair_dim).copy()]


def factorize_sc_ccsd_modes(t2: np.ndarray, family: str, **options):
    """Eigenmodes of one stored channel kernel through the CISD/PT host factorization.

    ``factorize_cisd_k_modes(A)`` diagonalizes ``2 A - A_ex``. The channel
    kernels follow from linear combinations of the connected doubles:
    ``A = (t2 - t2_ex) / 3`` gives ``t2 - t2_ex`` and ``A = (2 t2 + t2_ex) / 3``
    gives ``t2``.
    """
    t2 = np.asarray(t2, dtype=np.float64)
    if family == "sc_ss":
        amplitudes = (t2 - _exchange(t2)) / 3.0
    elif family == "sc_os":
        amplitudes = (2.0 * t2 + _exchange(t2)) / 3.0
    else:
        raise ValueError(f"Unknown SC-CCSD mode family {family!r}.")
    return factorize_cisd_k_modes(amplitudes, **options)


def occupied_is_identity(mo_t: np.ndarray) -> bool:
    """Whether the occupied rows of ``mo_t`` are exactly the identity (a Thouless reference)."""
    nocc = mo_t.shape[1]
    return bool(np.array_equal(np.asarray(mo_t)[:nocc], np.eye(nocc)))


def check_pair_symmetric(t2: np.ndarray, name: str = "t2") -> None:
    """Raise unless ``t2[i,a,j,b] = t2[j,b,i,a]``: the Frobenius norm of the difference
    must be at most 1e-10 times ``max(||t2||, 1)`` (the threshold of
    :func:`trot.trial.cisd_modes.factorize_cisd_k_modes`; the floor of 1 keeps rounding
    in a vanishing block, e.g. same-spin pairs with one virtual, from counting)."""
    t2 = np.asarray(t2)
    scale = max(float(np.linalg.norm(t2)), 1.0)
    error = float(np.linalg.norm(t2 - t2.transpose(2, 3, 0, 1))) / scale
    if error > 1.0e-10:
        raise ValueError(f"{name} is not pair symmetric: scaled error {error:.3e}.")


def _reference_rows(mo_t: np.ndarray, nocc: int, nvir: int) -> int:
    """Leading orbital rows that can be nonzero in ``[mo_t^*, S_v]``."""
    retained = nocc + nvir
    if np.all(np.asarray(mo_t)[retained:] == 0.0):
        return retained
    return int(mo_t.shape[0])


class _ScSpace:
    mo_t: jax.Array
    form: str
    spin_separated: bool
    reference_rows: int
    occupied_identity: bool

    @property
    def nocc(self) -> int:
        return int(self.mo_t.shape[1])

    @property
    def norb(self) -> int:
        return int(self.mo_t.shape[0])

    @property
    def kind(self) -> str:
        for kind, variant in SC_CCSD_FORMS.items():
            if variant == (self.form, self.spin_separated):
                return kind
        raise AssertionError("unreachable")

    @property
    def n_channels(self) -> int:
        return 2 if self.spin_separated else 1

    def _validate_space(self) -> None:
        if self.form not in ("symmetric", "asymmetric"):
            raise ValueError(f"form must be 'symmetric' or 'asymmetric', got {self.form!r}.")


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ScCcsdTrial(_ScSpace):
    """Dense SC-CCSD trial: one real pair matrix per channel.

    ``kernels[c]`` has shape ``(o_act * v, o_act * v)`` over active occupied and
    retained virtual pairs. Occupied rows ``[:ncore]`` carry no amplitudes.
    ``occupied_identity`` records that ``mo_t[:nocc]`` is the identity.
    """

    mo_t: jax.Array
    kernels: tuple
    nocc_act: int
    nvir: int
    form: str = "symmetric"
    spin_separated: bool = False
    reference_rows: int = 0
    occupied_identity: bool = False

    def __post_init__(self) -> None:
        self._validate_space()

    @property
    def ncore(self) -> int:
        return int(self.nocc - self.nocc_act)

    def tree_flatten(self):
        aux = (
            self.nocc_act,
            self.nvir,
            self.form,
            self.spin_separated,
            self.reference_rows,
            self.occupied_identity,
        )
        return (self.mo_t, tuple(self.kernels)), aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        mo_t, kernels = children
        return cls(mo_t, tuple(kernels), *aux)


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ScCcsdModeTrial(_ScSpace):
    """Compressed SC-CCSD trial: retained eigenmodes of ``K_ss`` and ``K_os``.

    ``modes[p]`` (``p = 0, 1`` for ``K_ss``, ``K_os``) has shape ``(r_p, nocc, nvir)``
    and spans every occupied row (trial-core rows are zero); ``eigenvalues[p]``
    has shape ``(r_p,)``. The spin-separated kinds apply ``modes[c]`` as channel
    ``c``; the combined kinds apply their sum as their single channel.
    ``occupied_identity`` records that ``mo_t[:nocc]`` is the identity.
    """

    mo_t: jax.Array
    eigenvalues: tuple
    modes: tuple
    form: str = "symmetric"
    spin_separated: bool = False
    reference_rows: int = 0
    n_mode_chunks: int = 1
    occupied_identity: bool = False

    def __post_init__(self) -> None:
        self._validate_space()

    @property
    def nocc_act(self) -> int:
        return self.nocc

    @property
    def nvir(self) -> int:
        return int(self.modes[0].shape[2])

    @property
    def ncore(self) -> int:
        return 0

    @property
    def mode_ranks(self) -> tuple[int, ...]:
        return tuple(int(values.shape[0]) for values in self.eigenvalues)

    def tree_flatten(self):
        aux = (
            self.form,
            self.spin_separated,
            self.reference_rows,
            self.n_mode_chunks,
            self.occupied_identity,
        )
        return (self.mo_t, tuple(self.eigenvalues), tuple(self.modes)), aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        mo_t, eigenvalues, modes = children
        return cls(mo_t, tuple(eigenvalues), tuple(modes), *aux)


ScTrial = ScCcsdTrial | ScCcsdModeTrial


def _real_linear(apply_real, x: jax.Array, real_dtype) -> jax.Array:
    """Apply a real linear map to real and imaginary parts at ``real_dtype``.

    Batched inputs send both parts through one application along a stacked
    leading axis. A single vector keeps two matrix-vector products: stacked, it
    becomes a two-row matrix product, which the default matmul precision runs in
    TF32 on A100 GPUs.
    """
    if not jnp.iscomplexobj(x):
        return apply_real(jnp.real(x).astype(real_dtype))
    complex_dtype = jnp.result_type(real_dtype, jnp.complex64)
    if x.ndim > 1:
        both = apply_real(jnp.stack([jnp.real(x), jnp.imag(x)]).astype(real_dtype))
        real, imag = both[0], both[1]
    else:
        real = apply_real(jnp.real(x).astype(real_dtype))
        imag = apply_real(jnp.imag(x).astype(real_dtype))
    return real.astype(complex_dtype) + jnp.asarray(1j, dtype=complex_dtype) * imag


def modes_apply(vectors: jax.Array, values: jax.Array, v: jax.Array, n_chunks: int = 1):
    """``K v`` for ``K = V^T diag(values) V`` (real ``v`` of shape ``(..., P)``).

    ``v`` is projected at the dtype of ``vectors``; the reconstruction runs at
    the promoted dtype of ``values`` and ``vectors``. As in the PT-CCSD mode
    kernels, ``n_chunks > 1`` scans the mode axis in that many partitions to
    bound the ``(..., r)`` projection temporaries; every mode is included.
    """
    rank = int(vectors.shape[0])
    n_chunks = max(1, min(int(n_chunks), rank))
    out_dtype = jnp.result_type(values.dtype, vectors.dtype)
    v = v.astype(vectors.dtype)
    if n_chunks == 1:
        projections = jnp.einsum("rp,...p->...r", vectors, v, optimize="optimal")
        weighted = values * projections.astype(out_dtype)
        return jnp.einsum("...r,rp->...p", weighted, vectors, optimize="optimal")
    base, n_larger = divmod(rank, n_chunks)
    offsets = jnp.arange(base + int(n_larger > 0), dtype=jnp.int32)

    def body(total, chunk):
        length = base + (chunk < n_larger).astype(jnp.int32)
        indices = jnp.minimum(chunk * base + jnp.minimum(chunk, n_larger) + offsets, rank - 1)
        vecs = vectors[indices]
        vals = jnp.where(offsets < length, values[indices], 0.0)
        projections = jnp.einsum("rp,...p->...r", vecs, v, optimize="optimal")
        weighted = vals * projections.astype(out_dtype)
        return total + jnp.einsum("...r,rp->...p", weighted, vecs, optimize="optimal"), None

    zero = jnp.zeros(v.shape, dtype=out_dtype)
    total, _ = jax.lax.scan(body, zero, jnp.arange(n_chunks, dtype=jnp.int32))
    return total


def _apply_channel(trial: ScTrial, channel: int, x: jax.Array, real_dtype) -> jax.Array:
    """Return ``K_c x`` for pair matrices ``x`` of shape ``(..., o_act, v)``."""
    shape = x.shape
    flat = x.reshape(shape[:-2] + (shape[-2] * shape[-1],))
    if isinstance(trial, ScCcsdTrial):
        kernel = trial.kernels[channel]
        dtype = kernel.dtype if real_dtype is None else real_dtype
        kernel = kernel.astype(dtype)

        def apply_real(v):
            return jnp.einsum("pq,...q->...p", kernel, v, optimize="optimal")

        out = _real_linear(apply_real, flat, dtype)
    else:
        # real_dtype=None: project at the stored mode dtype and reconstruct in
        # float64, as trot.trial.cisd_modes.mode_apply.
        dtype = jnp.float64 if real_dtype is None else real_dtype
        parts = (channel,) if trial.spin_separated else tuple(range(len(trial.modes)))
        operators = [
            (
                trial.modes[p]
                .reshape(trial.modes[p].shape[0], -1)
                .astype(trial.modes[p].dtype if real_dtype is None else dtype),
                trial.eigenvalues[p].astype(dtype),
            )
            for p in parts
        ]

        def apply_real(v):
            out = modes_apply(*operators[0], v, trial.n_mode_chunks)
            for vectors, values in operators[1:]:
                out = out + modes_apply(vectors, values, v, trial.n_mode_chunks)
            return out

        out = _real_linear(apply_real, flat, dtype)
    return out.reshape(shape)


def apply_channels(trial: ScTrial, x: jax.Array, real_dtype=None) -> list:
    """Return ``[K_c x]``.

    ``real_dtype=None``: modes project at their stored dtype and reconstruct in
    float64 (dense kernels keep their dtype); otherwise everything runs at
    ``real_dtype``.
    """
    return [_apply_channel(trial, c, x, real_dtype) for c in range(trial.n_channels)]


def apply_channels_each(trial: ScTrial, xs: list, real_dtype=None) -> list:
    """Return ``[K_c xs[c]]``: each channel applied to its own input."""
    return [_apply_channel(trial, c, x, real_dtype) for c, x in enumerate(xs)]


def pad_core(trial: ScTrial, x: jax.Array) -> jax.Array:
    """Embed active-occupied rows into every occupied row (zero core rows)."""
    core = trial.ncore
    if core == 0:
        return x
    widths = [(0, 0)] * (x.ndim - 2) + [(core, 0), (0, 0)]
    return jnp.pad(x, widths)


def reference_half_green(walker: jax.Array, trial: ScTrial) -> tuple[jax.Array, jax.Array]:
    """Return ``(det(mo_t^H W), R)`` with ``R = (W (mo_t^H W)^{-1})^T`` of shape ``(o, n)``."""
    overlap_mat = trial.mo_t.conj().T @ walker
    half_green = jnp.linalg.solve(overlap_mat.T, walker.T)
    return jnp.linalg.det(overlap_mat), half_green


def occupied_virtual_green(trial: ScTrial, half_green: jax.Array) -> jax.Array:
    """``g = G[occ, vir]`` with ``G = mo_t^* R``."""
    nocc, nvir = trial.nocc, trial.nvir
    return trial.mo_t.conj()[:nocc] @ half_green[:, nocc : nocc + nvir]


def amplitude_matrices(trial: ScTrial, g: jax.Array) -> tuple[list, list]:
    """Return ``([z_c], [A_c])`` for ``g`` of shape ``(o, v)`` (:func:`apply_channels`, ``real_dtype=None``).

    ``z_c = K_c g`` (all occupied rows) and ``A_c = I + 2 Nt_c`` with
    ``Nt_c = 1/2 z_c g^T``, symmetrized for the symmetric forms.
    """
    zs = [pad_core(trial, z) for z in apply_channels(trial, g[trial.ncore :])]
    eye = jnp.eye(g.shape[0], dtype=jnp.result_type(g, zs[0]))
    mats = []
    for z in zs:
        twice_n = z @ g.T
        if trial.form == "symmetric":
            twice_n = 0.5 * (twice_n + twice_n.T)
        mats.append(eye + twice_n)
    return zs, mats


def overlap_r(walker: jax.Array, trial_data: ScTrial) -> jax.Array:
    """``Omega = det(mo_t^H W)^2 prod_c det(A_c)`` for a restricted walker."""
    det_ref, half_green = reference_half_green(walker, trial_data)
    _, mats = amplitude_matrices(trial_data, occupied_virtual_green(trial_data, half_green))
    value = det_ref * det_ref
    for mat in mats:
        value = value * jnp.linalg.det(mat)
    return value


def get_rdm1(trial_data: ScTrial) -> jax.Array:
    """Projector onto the Thouless reference, as for the PT-CCSD mode trial."""
    return get_rdm1_thouless(trial_data)  # pyright: ignore[reportArgumentType]


def _thouless_orbitals(data: Mapping[str, Any], sys: System | None) -> np.ndarray:
    if "mo_t" in data:
        mo_t = np.asarray(data["mo_t"])
    else:
        t1 = np.asarray(data["t1"])
        core = int(np.asarray(data.get("nocc_t_core", 0)))
        outer = int(np.asarray(data.get("nvir_t_outer", 0)))
        mo_t = thouless_reference(t1, core, outer)
    if sys is not None:
        if sys.nup != sys.ndn:
            raise ValueError("Restricted SC-CCSD requires a closed-shell system (nup == ndn).")
        mo_t = mo_t[:, : sys.nup]
        if mo_t.shape[0] != sys.norb:
            raise ValueError(
                f"SC-CCSD orbitals span {mo_t.shape[0]} orbitals, but the system has {sys.norb}."
            )
    if np.iscomplexobj(mo_t):
        raise ValueError("SC-CCSD requires real Thouless orbitals.")
    return mo_t


def make_sc_ccsd_trial_data(
    data: Mapping[str, Any],
    sys: System | None = None,
    *,
    kind: str = "sc_ccsd",
) -> ScCcsdTrial:
    """Dense trial from ``mo_t`` (or ``t1``) and connected ``t2`` in ``(i, a, j, b)`` layout.

    This accepts the data of :func:`trot.trial.ptccsd.make_ptccsd_trial_data`.
    """
    form, spin_separated = _check_kind(kind)
    mo_t = _thouless_orbitals(data, sys)
    t2 = np.asarray(data["t2"])
    if np.iscomplexobj(t2):
        raise ValueError("SC-CCSD requires real doubles amplitudes.")
    nocc_act, nvir, nocc_act_2, nvir_2 = t2.shape
    if (nocc_act_2, nvir_2) != (nocc_act, nvir) or nocc_act > mo_t.shape[1]:
        raise ValueError(f"t2 shape {t2.shape} does not fit mo_t shape {mo_t.shape}.")
    if mo_t.shape[1] + nvir > mo_t.shape[0]:
        raise ValueError("Retained virtual orbitals exceed the orbital space.")
    check_pair_symmetric(t2)
    kernels = tuple(jnp.asarray(k) for k in channel_pair_matrices(t2, spin_separated))
    return ScCcsdTrial(
        mo_t=jnp.asarray(mo_t),
        kernels=kernels,
        nocc_act=int(nocc_act),
        nvir=int(nvir),
        form=form,
        spin_separated=spin_separated,
        reference_rows=_reference_rows(mo_t, mo_t.shape[1], nvir),
        occupied_identity=occupied_is_identity(mo_t),
    )


def make_sc_ccsd_mode_trial_data(
    channels: list[Mapping[str, Any]],
    sys: System | None = None,
    *,
    kind: str = "sc_ccsd",
    mixed_precision: bool = True,
    n_mode_chunks: int = 1,
) -> ScCcsdModeTrial:
    """Compressed trial from the ``K_ss`` and ``K_os`` mode records, for any kind.

    Each record holds ``eigenvalues`` and ``modes`` of shape ``(r, o_act, v)``;
    the first also supplies ``t1`` (or ``mo_t``) and the frozen-space counts.
    Record order follows :func:`sc_ccsd_mode_families`.
    """
    form, spin_separated = _check_kind(kind)
    if len(channels) != len(SC_CCSD_MODE_FAMILIES):
        raise ValueError(f"{kind!r} needs the {SC_CCSD_MODE_FAMILIES} mode records.")
    mo_t = _thouless_orbitals(channels[0], sys)
    nocc = mo_t.shape[1]
    mode_dtype = jnp.float32 if mixed_precision else jnp.float64
    eigenvalues, modes = [], []
    for record in channels:
        values = np.asarray(record["eigenvalues"])
        vectors = np.asarray(record["modes"])
        if np.iscomplexobj(values) or np.iscomplexobj(vectors):
            raise ValueError("SC-CCSD modes and eigenvalues must be real.")
        core = nocc - vectors.shape[1]
        if core < 0:
            raise ValueError(f"modes shape {vectors.shape} exceeds {nocc} occupied orbitals.")
        if core:
            vectors = np.pad(vectors, ((0, 0), (core, 0), (0, 0)))
        eigenvalues.append(jnp.asarray(values, dtype=jnp.float64))
        modes.append(jnp.asarray(vectors, dtype=mode_dtype))
    nvir = int(modes[0].shape[2])
    if any(m.shape[1:] != (nocc, nvir) for m in modes):
        raise ValueError("All channels must share the occupied and retained virtual spaces.")
    return ScCcsdModeTrial(
        mo_t=jnp.asarray(mo_t),
        eigenvalues=tuple(eigenvalues),
        modes=tuple(modes),
        form=form,
        spin_separated=spin_separated,
        reference_rows=_reference_rows(mo_t, nocc, nvir),
        n_mode_chunks=int(n_mode_chunks),
        occupied_identity=occupied_is_identity(mo_t),
    )


def make_sc_ccsd_trial_ops(sys: System) -> TrialOps:
    if sys.walker_kind.lower() != "restricted":
        raise ValueError(
            f"SC-CCSD currently supports only restricted walkers, got {sys.walker_kind!r}."
        )
    if sys.nup != sys.ndn:
        raise ValueError("Restricted SC-CCSD requires a closed-shell system (nup == ndn).")
    return TrialOps(overlap=overlap_r, get_rdm1=get_rdm1)
