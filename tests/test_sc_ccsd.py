from dataclasses import replace

from trot import config

# Use a GPU when one is visible; otherwise fall back to the CPU.
config.configure_once()

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pyscf import cc, gto, scf

from trot import testing
from trot.afqmc import Afqmc
from trot.driver import MixedEstimatorQmcResult
from trot.cc_amplitudes import thouless_reference
from trot.cisd_workflow import CcModeConfig
from trot.core.ops import BlockEnergyEstimate, k_energy, k_energy_init, k_force_bias
from trot.core.system import System
from trot.ham.chol import HamChol
from trot.meas import sc_ccsd as scm
from trot.meas import sc_common as scc
from trot.meas.cisd import make_cisd_k_meas_ops
from trot.meas.cisd_modes import CisdModePairSamplingCfg
from trot.meas.ptccsd_modes import PtccsdModePairSamplingCfg
from trot.meas import sc_all
from trot.meas.sc_ccsd import (
    make_sc_ccsd_all_estimator_ops,
    make_sc_ccsd_estimator_ops,
    make_sc_ccsd_meas_ops,
    reference_overlap_all,
)
from trot.setup import setup
from trot.staging import load, stage
from trot.trial.builders import make_estimator, make_guide
from trot.trial.sc_ccsd import (
    SC_CCSD_KINDS,
    ScCcsdModeTrial,
    ScCcsdTrial,
    factorize_sc_ccsd_modes,
    make_sc_ccsd_mode_trial_data,
    make_sc_ccsd_trial_data,
    make_sc_ccsd_trial_ops,
    overlap_r,
    sc_ccsd_mode_families,
)


def _random_sc_data(key, norb, nocc, *, core=0, outer=0, t1_scale=0.1, t2_scale=0.15):
    nocc_act, nvir = nocc - core, norb - nocc - outer
    k1, k2 = jax.random.split(key)
    t1 = t1_scale * np.asarray(jax.random.normal(k1, (nocc_act, nvir)))
    t2 = t2_scale * np.asarray(jax.random.normal(k2, (nocc_act, nvir, nocc_act, nvir)))
    t2 = 0.5 * (t2 + t2.transpose(2, 3, 0, 1))
    return {"mo_t": thouless_reference(t1, core, outer), "t2": t2}


def _mode_trial(data, sys, kind, *, mixed_precision=False, **options):
    options = options or {"threshold": 0.0}
    records = []
    for family in sc_ccsd_mode_families(kind):
        modes = factorize_sc_ccsd_modes(data["t2"], family, **options)
        records.append(
            {"mo_t": data["mo_t"], "eigenvalues": modes.eigenvalues, "modes": modes.modes}
        )
    return make_sc_ccsd_mode_trial_data(records, sys, kind=kind, mixed_precision=mixed_precision)


def _overlap_derivatives(walker, ham, trial):
    """Exact force bias and local energy from forward-mode derivatives of Omega.

    The local energy is ``[H acting on the walker inside Omega] / Omega`` with
    ``H = h0 + H_1 + 1/2 sum_g L_g^2`` and ``H_1 = h1 - 1/2 sum_g L_g L_g``.
    """
    omega0 = overlap_r(walker, trial)
    chol = ham.chol

    def along(mat):
        def f(x):
            w = walker + x * (mat @ walker) + 0.5 * x * x * (mat @ (mat @ walker))
            return overlap_r(w, trial)

        return f

    def first(f):
        return jax.jvp(f, (0.0,), (1.0,))[1]

    def second(f):
        return jax.jvp(lambda x: jax.jvp(f, (x,), (1.0,))[1], (0.0,), (1.0,))[1]

    force_bias = jnp.stack([first(along(chol[g])) for g in range(chol.shape[0])]) / omega0
    h1_eff = ham.h1 - 0.5 * jnp.einsum("gik,gkj->ij", chol, chol)
    two_body = sum(second(along(chol[g])) for g in range(chol.shape[0]))
    energy = ham.h0 + (first(along(h1_eff)) + 0.5 * two_body) / omega0
    return force_bias, energy


def _kernels(meas, ham, trial, walker):
    ctx = meas.build_meas_ctx(ham, trial)
    return (
        overlap_r(walker, trial),
        meas.require_kernel(k_force_bias)(walker, ham, ctx, trial),
        meas.require_kernel(k_energy)(walker, ham, ctx, trial),
    )


@pytest.mark.parametrize("kind", SC_CCSD_KINDS)
@pytest.mark.parametrize("core,outer", [(0, 0), (1, 2)])
def test_force_bias_and_energy_are_exact_overlap_derivatives(kind, core, outer):
    norb, nocc, nchol = 9, 4, 11
    key = jax.random.PRNGKey(17 + core)
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.fold_in(key, 1), norb=norb, n_chol=nchol)
    trial = make_sc_ccsd_trial_data(
        _random_sc_data(jax.random.fold_in(key, 2), norb, nocc, core=core, outer=outer),
        sys,
        kind=kind,
    )
    meas = make_sc_ccsd_meas_ops(sys, mixed_precision=False)
    ctx = meas.build_meas_ctx(ham, trial)
    for i in range(2):
        walker = testing.make_restricted_walker_near_ref(
            jax.random.fold_in(key, 10 + i), norb, nocc, mix=0.3
        )
        fb_ref, e_ref = _overlap_derivatives(walker, ham, trial)
        fb = meas.require_kernel(k_force_bias)(walker, ham, ctx, trial)
        energy = meas.require_kernel(k_energy)(walker, ham, ctx, trial)
        assert jnp.allclose(fb, fb_ref, rtol=1e-10, atol=1e-10), jnp.max(jnp.abs(fb - fb_ref))
        assert jnp.allclose(energy, e_ref, rtol=1e-10, atol=1e-10), (energy, e_ref)


def test_dense_builder_rejects_pair_asymmetric_doubles():
    norb, nocc = 9, 4
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    data = _random_sc_data(jax.random.PRNGKey(1), norb, nocc)
    make_sc_ccsd_trial_data(data, sys, kind="sc_ccsd")
    t2 = np.array(data["t2"])
    t2[0, 0, 1, 1] += 0.1
    with pytest.raises(ValueError, match="pair symmetric"):
        make_sc_ccsd_trial_data({**data, "t2": t2}, sys, kind="sc_ccsd")


def test_general_occupied_block_energy_is_exact_overlap_derivative():
    """Occupied orbitals rotated off the Thouless form use the general ``C_occ`` contraction."""
    norb, nocc, nchol = 9, 4, 11
    key = jax.random.PRNGKey(23)
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.fold_in(key, 1), norb=norb, n_chol=nchol)
    data = _random_sc_data(jax.random.fold_in(key, 2), norb, nocc, outer=2)
    rotation = np.eye(nocc) + 0.2 * np.asarray(
        jax.random.normal(jax.random.fold_in(key, 3), (nocc, nocc))
    )
    data = {**data, "mo_t": data["mo_t"] @ rotation}
    meas = make_sc_ccsd_meas_ops(sys, mixed_precision=False)
    walker = testing.make_restricted_walker_near_ref(
        jax.random.fold_in(key, 4), norb, nocc, mix=0.3
    )
    for kind in SC_CCSD_KINDS:
        trial = make_sc_ccsd_trial_data(data, sys, kind=kind)
        assert not trial.occupied_identity
        _, e_ref = _overlap_derivatives(walker, ham, trial)
        energy = meas.require_kernel(k_energy)(walker, ham, meas.build_meas_ctx(ham, trial), trial)
        assert jnp.allclose(energy, e_ref, rtol=1e-10, atol=1e-10), (kind, energy, e_ref)


@pytest.mark.parametrize("representation", ["dense", "modes"])
def test_identity_occupied_block_shortcut_equals_the_general_contraction(representation):
    """Thouless trials flag ``C_occ = I``; the shortcut gives the general path's values."""
    sys, ham, data = _all_kind_inputs()
    if representation == "dense":
        stored = make_sc_ccsd_trial_data(data, sys, kind="sc_ccsd_ns_ss")
    else:
        stored = _mode_trial(data, sys, "sc_ccsd_ns_ss")
    assert stored.occupied_identity
    general = replace(stored, occupied_identity=False)
    ops = make_sc_ccsd_all_estimator_ops(sys, mixed_precision=False)
    meas = make_sc_ccsd_meas_ops(sys, mixed_precision=False)
    for seed in (5, 6):
        walker = _near_ref(seed, sys)
        comps = [
            ops.components(walker, ham, ops.build_estimator_ctx(ham, t), t)
            for t in (stored, general)
        ]
        assert jnp.allclose(comps[0], comps[1], rtol=1e-12, atol=1e-12)
        energies = [
            meas.require_kernel(k_energy)(walker, ham, meas.build_meas_ctx(ham, t), t)
            for t in (stored, general)
        ]
        assert abs(energies[0] - energies[1]) < 1e-12


@pytest.mark.parametrize("kind", SC_CCSD_KINDS)
def test_full_rank_modes_match_dense_trial(kind):
    """Retained eigenmodes reproduce the dense pair matrices; float32 modes stay close."""
    norb, nocc, nchol = 9, 4, 11
    key = jax.random.PRNGKey(3)
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.fold_in(key, 1), norb=norb, n_chol=nchol)
    data = _random_sc_data(jax.random.fold_in(key, 2), norb, nocc, core=1, outer=2)
    walker = testing.make_restricted_walker_near_ref(
        jax.random.fold_in(key, 5), norb, nocc, mix=0.3
    )
    meas = make_sc_ccsd_meas_ops(sys, mixed_precision=False)
    dense = make_sc_ccsd_trial_data(data, sys, kind=kind)
    modes = _mode_trial(data, sys, kind)
    modes32 = _mode_trial(data, sys, kind, mixed_precision=True)
    assert modes.n_channels == dense.n_channels and modes.mode_ranks == (9, 9)
    assert modes32.modes[0].dtype == jnp.float32 and modes32.eigenvalues[0].dtype == jnp.float64
    o_d, fb_d, e_d = _kernels(meas, ham, dense, walker)
    o_m, fb_m, e_m = _kernels(meas, ham, modes, walker)
    o_32, fb_32, e_32 = _kernels(meas, ham, modes32, walker)
    assert abs(o_m / o_d - 1) < 1e-12
    assert jnp.allclose(fb_m, fb_d, rtol=1e-10, atol=1e-10)
    assert abs(e_m - e_d) < 1e-10
    assert abs(o_32 / o_d - 1) < 1e-5
    assert jnp.allclose(fb_32, fb_d, rtol=1e-5, atol=1e-5)
    assert abs(e_32 - e_d) < 1e-5


@pytest.mark.parametrize("kind", ["sc_ccsd", "sc_ccsd_ns_ss"])
def test_truncated_modes_define_a_consistent_trial(kind):
    """A truncated mode trial is its own wave function: kernels match its overlap derivatives."""
    norb, nocc, nchol = 9, 4, 9
    key = jax.random.PRNGKey(41)
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.fold_in(key, 1), norb=norb, n_chol=nchol)
    data = _random_sc_data(jax.random.fold_in(key, 2), norb, nocc)
    trial = _mode_trial(data, sys, kind, discarded_norm_target=0.3)
    assert all(rank < nocc * (norb - nocc) for rank in trial.mode_ranks)
    meas = make_sc_ccsd_meas_ops(sys, mixed_precision=False)
    walker = testing.make_restricted_walker_near_ref(
        jax.random.fold_in(key, 3), norb, nocc, mix=0.3
    )
    _, fb, energy = _kernels(meas, ham, trial, walker)
    fb_ref, e_ref = _overlap_derivatives(walker, ham, trial)
    assert jnp.allclose(fb, fb_ref, rtol=1e-10, atol=1e-10)
    assert abs(energy - e_ref) < 1e-10


def test_forms_differ_and_reduce_to_linear_trial_at_first_order():
    """All forms agree with <(1 + T2) Phi'|phi> to first order and differ beyond it."""
    norb, nocc = 8, 3
    key = jax.random.PRNGKey(5)
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    data = _random_sc_data(key, norb, nocc)
    walker = testing.make_restricted_walker_near_ref(jax.random.fold_in(key, 1), norb, nocc)
    mo_t = jnp.asarray(data["mo_t"])
    det = jnp.linalg.det(mo_t.T @ walker)
    half = jnp.linalg.solve((mo_t.T @ walker).T, walker.T)
    g = (mo_t[:nocc] @ half)[:, nocc:]
    for scale in (1e-2, 1e-3):
        t2 = scale * data["t2"]
        theta = 2 * jnp.einsum("iajb,ia,jb->", t2, g, g) - jnp.einsum("ibja,ia,jb->", t2, g, g)
        linear = det * det * (1 + theta)
        values = [
            overlap_r(walker, make_sc_ccsd_trial_data(dict(data, t2=t2), sys, kind=kind))
            for kind in SC_CCSD_KINDS
        ]
        # The deviation from the linear trial is second order in T2.
        for value in values:
            assert abs(value / linear - 1) < 50 * scale**2
        assert abs(values[0] / values[1] - 1) > 1e-3 * scale**2


@pytest.fixture(scope="module")
def h2():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.9", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    mycc = cc.CCSD(mf).run()
    return stage(mycc)


@pytest.mark.parametrize("kind", SC_CCSD_KINDS)
def test_two_electron_trial_equals_ccsd_derived_cisd(h2, kind):
    """For two electrons (1 + T2) exp(T1)|Phi> is the CISD state with c2 = t2 + t1 t1."""
    ham = h2.ham
    ham_data = HamChol(jnp.asarray(ham.h0), jnp.asarray(ham.h1), jnp.asarray(ham.chol))
    sc = make_guide(h2, kind, mixed_precision=False)
    ci = make_guide(h2, "cisd", mixed_precision=False)
    assert ci.system is not None
    # testing=True keeps the CISD quartic doubles term in double precision.
    ci = replace(ci, meas_ops=make_cisd_k_meas_ops(ci.system, mixed_precision=False, testing=True))
    sc_ctx = sc.meas_ops.build_meas_ctx(ham_data, sc.data)
    ci_ctx = ci.meas_ops.build_meas_ctx(ham_data, ci.data)
    key = jax.random.PRNGKey(3)
    for i in range(3):
        walker = testing.make_restricted_walker_near_ref(
            jax.random.fold_in(key, i), ham.norb, 1, mix=0.3
        )
        o_sc = sc.trial_ops.overlap(walker, sc.data)
        o_ci = ci.trial_ops.overlap(walker, ci.data)
        assert jnp.allclose(o_sc, o_ci, rtol=1e-12, atol=0.0), (o_sc, o_ci)
        for name in (k_force_bias, k_energy):
            v_sc = sc.meas_ops.require_kernel(name)(walker, ham_data, sc_ctx, sc.data)
            v_ci = ci.meas_ops.require_kernel(name)(walker, ham_data, ci_ctx, ci.data)
            assert jnp.allclose(v_sc, v_ci, rtol=1e-10, atol=1e-10), (name, v_sc, v_ci)


def _fragment(key, norb, nocc, nchol):
    ham = testing.make_random_ham_chol(jax.random.fold_in(key, 1), norb=norb, n_chol=nchol)
    data = _random_sc_data(jax.random.fold_in(key, 2), norb, nocc)
    walker = testing.make_restricted_walker_near_ref(jax.random.fold_in(key, 3), norb, nocc)
    return ham, data, walker


@pytest.mark.parametrize("kind", SC_CCSD_KINDS)
def test_noninteracting_fragments_are_size_consistent(kind):
    """Omega multiplies and the local energy adds for a product of two fragments."""
    (na, oa, ca), (nb, ob, cb) = (6, 2, 5), (7, 3, 6)
    key = jax.random.PRNGKey(11)
    ham_a, data_a, w_a = _fragment(jax.random.fold_in(key, 0), na, oa, ca)
    ham_b, data_b, w_b = _fragment(jax.random.fold_in(key, 1), nb, ob, cb)

    # Combined orbitals: occupied A, occupied B, virtual A, virtual B.
    order_a = np.r_[np.arange(oa), oa + ob + np.arange(na - oa)]
    order_b = np.r_[oa + np.arange(ob), na + ob + np.arange(nb - ob)]
    norb, nocc = na + nb, oa + ob

    def embed(mat_a, mat_b):
        out = np.zeros((norb, norb))
        out[np.ix_(order_a, order_a)] = mat_a
        out[np.ix_(order_b, order_b)] = mat_b
        return out

    chol = np.concatenate(
        [
            np.stack([embed(np.asarray(m), np.zeros((nb, nb))) for m in ham_a.chol]),
            np.stack([embed(np.zeros((na, na)), np.asarray(m)) for m in ham_b.chol]),
        ]
    )
    ham = HamChol(
        h0=ham_a.h0 + ham_b.h0,
        h1=jnp.asarray(embed(np.asarray(ham_a.h1), np.asarray(ham_b.h1))),
        chol=jnp.asarray(chol),
    )
    t1 = np.zeros((nocc, norb - nocc))
    t1[:oa, : na - oa] = data_a["mo_t"][oa:, :].T
    t1[oa:, na - oa :] = data_b["mo_t"][ob:, :].T
    t2 = np.zeros((nocc, norb - nocc, nocc, norb - nocc))
    t2[:oa, : na - oa, :oa, : na - oa] = data_a["t2"]
    t2[oa:, na - oa :, oa:, na - oa :] = data_b["t2"]
    walker = np.zeros((norb, nocc), dtype=complex)
    walker[order_a, :oa] = np.asarray(w_a)
    walker[order_b, oa:] = np.asarray(w_b)
    walker = jnp.asarray(walker)

    results = []
    for n, o, h, d, w in (
        (na, oa, ham_a, data_a, w_a),
        (nb, ob, ham_b, data_b, w_b),
        (norb, nocc, ham, {"mo_t": thouless_reference(t1), "t2": t2}, walker),
    ):
        sys = System(norb=n, nelec=(o, o), walker_kind="restricted")
        trial = make_sc_ccsd_trial_data(d, sys, kind=kind)
        results.append(_kernels(make_sc_ccsd_meas_ops(sys, mixed_precision=False), h, trial, w))
    (o_a, fb_a, e_a), (o_b, fb_b, e_b), (o_ab, fb_ab, e_ab) = results
    assert jnp.allclose(o_ab, o_a * o_b, rtol=1e-12, atol=0.0), (o_ab, o_a * o_b)
    assert jnp.allclose(fb_ab, jnp.concatenate([fb_a, fb_b]), rtol=1e-10, atol=1e-10)
    assert jnp.allclose(e_ab, e_a + e_b, rtol=1e-10, atol=1e-10), (e_ab, e_a + e_b)


@pytest.mark.parametrize("kind", SC_CCSD_KINDS)
def test_low_memory_initial_and_mixed_precision_energies(kind):
    norb, nocc, nchol = 9, 4, 23
    key = jax.random.PRNGKey(29)
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.fold_in(key, 1), norb=norb, n_chol=nchol)
    trial = make_sc_ccsd_trial_data(
        _random_sc_data(jax.random.fold_in(key, 2), norb, nocc, core=1), sys, kind=kind
    )
    walker = testing.make_restricted_walker_near_ref(jax.random.fold_in(key, 3), norb, nocc)

    def energy(kernel=k_energy, **kwargs):
        meas = make_sc_ccsd_meas_ops(sys, **kwargs)
        ctx = meas.build_meas_ctx(ham, trial)
        return meas.require_kernel(kernel)(walker, ham, ctx, trial)

    e_high = energy(mixed_precision=False)
    e_low = energy(mixed_precision=False, memory_mode="low", chol_batch_size=5)
    e_init = energy(k_energy_init, mixed_precision=False)
    # The force bias: one contraction (high) against batches of 5 of the 23 vectors (low).
    fb_high = energy(k_force_bias, mixed_precision=False)
    fb_low = energy(k_force_bias, mixed_precision=False, memory_mode="low", chol_batch_size=5)
    assert jnp.allclose(fb_low, fb_high, rtol=1e-12, atol=1e-12)
    # GPUs run float32 matmuls at a reduced default precision (trot's documented
    # policy). Compare the mixed dtype path itself at full float32 precision.
    with jax.default_matmul_precision("highest"):
        e_mixed = energy(mixed_precision=True)
    assert jnp.allclose(e_low, e_high, rtol=1e-12, atol=1e-12), (e_low, e_high)
    assert jnp.allclose(e_init, e_high, rtol=1e-12, atol=1e-12), (e_init, e_high)
    assert jnp.allclose(e_mixed, e_high, rtol=1e-5, atol=1e-5), (e_mixed, e_high)


# ---------------------------------------------------------------------------
# Pair sampling in the guide (block energy) and estimator (component) roles
# ---------------------------------------------------------------------------


def _sampling_inputs(kind, *, nw=6, nchol=12):
    norb, nocc = 8, 3
    key = jax.random.PRNGKey(61)
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.fold_in(key, 1), norb=norb, n_chol=nchol)
    trial = _mode_trial(_random_sc_data(jax.random.fold_in(key, 2), norb, nocc), sys, kind)
    walkers = jnp.stack(
        [
            testing.make_restricted_walker_near_ref(
                jax.random.fold_in(key, 10 + i), norb, nocc, mix=0.2
            )
            for i in range(nw)
        ]
    )
    weights = jnp.asarray(np.random.default_rng(5).uniform(0.5, 1.5, nw))
    ctx = scm.build_meas_ctx(ham, trial, scc.make_cfg("high", False, 64))
    energies = jax.vmap(scc.energy_kernel, in_axes=(0, None, None, None))(walkers, ham, ctx, trial)
    return sys, ham, trial, walkers, weights, energies


def _mean_and_error(samples):
    samples = np.asarray(samples)
    return samples.mean(axis=0), samples.std(axis=0, ddof=1) / np.sqrt(samples.shape[0])


@pytest.mark.parametrize("kind", ["sc_ccsd", "sc_ccsd_ns_ss"])
def test_guide_block_energy_sampler_exact_head_and_unbiased_tail(kind):
    sys, ham, trial, walkers, weights, energies = _sampling_inputs(kind)
    exact = float(jnp.sum(weights * jnp.real(energies)) / jnp.sum(weights))
    nchol = ham.chol.shape[0]

    def run(sampling, keys):
        ctx = scm.build_meas_ctx(
            ham, trial, scc.make_cfg("high", False, 64), energy_sampling=sampling
        )
        assert ctx.reference_chol_scores.shape == (nchol,)

        def one(key):
            out = scc.pair_sampled_block_energy(
                walkers,
                weights,
                weights,
                key,
                2,
                ham,
                ctx,
                trial,
                jnp.asarray(exact),
                jnp.asarray(jnp.inf),
            )
            return out.energy if isinstance(out, BlockEnergyEstimate) else out

        return np.asarray(jax.jit(jax.vmap(one))(keys))

    full = CisdModePairSamplingCfg(chol_head_size=nchol, pair_sample_size=4)
    assert np.allclose(run(full, jax.random.split(jax.random.PRNGKey(0), 2)), exact, atol=1e-11)
    keys = jax.random.split(jax.random.PRNGKey(1), 400)
    for policy in ("weight", "head_rms"):
        tail = CisdModePairSamplingCfg(
            chol_head_size=3,
            pair_sample_size=16,
            rank_head_by_guide=True,
            walker_guide_policy=policy,
            track_half_sample_diagnostic=True,
        )
        mean, error = _mean_and_error(run(tail, keys))
        assert error > 0 and abs(mean - exact) < 5 * error, (policy, mean, exact, error)


@pytest.mark.parametrize("kind", ["sc_ccsd_ns", "sc_ccsd_ss"])
def test_estimator_component_sampler_exact_head_and_unbiased_tail(kind):
    sys, ham, trial, walkers, weights, energies = _sampling_inputs(kind)
    phases = jnp.asarray(np.exp(0.3j * np.random.default_rng(8).standard_normal(weights.shape[0])))
    candidate = weights * phases
    zero = jnp.zeros((), dtype=jnp.complex128)
    exact = jnp.stack([zero, zero, jnp.sum(candidate * (energies - ham.h0))])
    nchol = ham.chol.shape[0]
    ops = make_sc_ccsd_estimator_ops(sys, mixed_precision=False)
    combined = ops.combine_energy(ham.h0, exact / jnp.sum(candidate))
    assert abs(combined - jnp.sum(candidate * energies) / jnp.sum(candidate)) < 1e-12

    def run(sampling, keys):
        ctx = scm.build_estimator_ctx(
            ham, trial, scc.make_cfg("high", False, 64), component_sampling=sampling
        )

        def one(key):
            out = scc.pair_sampled_block_components(walkers, candidate, key, 2, ham, ctx, trial)
            return out.weight, out.numerator

        return jax.jit(jax.vmap(one))(keys)

    full = PtccsdModePairSamplingCfg(chol_head_size=nchol, pair_sample_size=4)
    weight, numerator = run(full, jax.random.split(jax.random.PRNGKey(0), 2))
    assert np.allclose(weight, jnp.sum(candidate), atol=1e-12)
    assert np.allclose(numerator, exact[None], atol=1e-11)
    keys = jax.random.split(jax.random.PRNGKey(2), 400)
    for policy in ("abs_weight", "head_rms"):
        tail = PtccsdModePairSamplingCfg(
            chol_head_size=3,
            pair_sample_size=16,
            rank_head_by_guide=True,
            walker_guide_policy=policy,
            track_half_sample_diagnostic=True,
        )
        weight, numerator = run(tail, keys)
        assert np.allclose(weight, jnp.sum(candidate), atol=1e-12)
        assert np.all(np.asarray(numerator[:, :2]) == 0)
        for part in (np.real, np.imag):
            mean, error = _mean_and_error(part(np.asarray(numerator[:, 2])))
            target = float(part(exact[2]))
            assert error > 0 and abs(mean - target) < 5 * error, (policy, mean, target, error)


@pytest.mark.parametrize("kind", ["sc_ccsd", "sc_ccsd_ns_ss"])
def test_population_statistics_reproduce_exact_energies(kind):
    sys, ham, trial, walkers, weights, energies = _sampling_inputs(kind)
    cfg = scc.make_cfg("high", False, 64)
    stats = scc.stream_population_statistics(
        walkers,
        weights,
        ham,
        scm.build_meas_ctx(ham, trial, cfg),
        trial,
        n_walker_chunks=4,
        chol_batch_size=5,
    )
    exact = float(jnp.sum(weights * jnp.real(energies)) / jnp.sum(weights))
    assert np.allclose(stats.local_energies, np.real(energies), atol=1e-11)
    assert abs(stats.exact_block_energy_ha - exact) < 1e-11
    candidate = weights * jnp.exp(0.2j * jnp.arange(weights.shape[0]))
    est = scc.stream_estimator_statistics(
        walkers,
        candidate,
        ham,
        scm.build_estimator_ctx(ham, trial, cfg),
        trial,
        n_walker_chunks=4,
        chol_batch_size=5,
    )
    expected = float(jnp.real(jnp.sum(candidate * energies) / jnp.sum(candidate)))
    assert abs(est.exact_block_energy_ha - expected) < 1e-11


# ---------------------------------------------------------------------------
# Staged inputs: roles, archive caching and AFQMC
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def water_ccsd():
    mol = gto.M(
        atom="""
        O        0.0000000000      0.0000000000      0.0000000000
        H        0.9562300000      0.0000000000      0.0000000000
        H       -0.2353791634      0.9268076728      0.0000000000
        """,
        basis="sto-6g",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    mycc = cc.CCSD(mf)
    mycc.frozen = 1
    mycc.run()
    return mycc


@pytest.fixture(scope="module")
def water_staged(water_ccsd):
    return stage(water_ccsd)


def test_staged_frozen_core_guides_are_exact_overlap_derivatives(water_staged):
    ham = water_staged.ham
    ham_data = HamChol(jnp.asarray(ham.h0), jnp.asarray(ham.h1), jnp.asarray(ham.chol))
    walker = testing.make_restricted_walker_near_ref(
        jax.random.PRNGKey(2), ham.norb, ham.nelec[0], mix=0.3
    )
    exact = CcModeConfig(discarded_norm_target=0.0)
    for kind in SC_CCSD_KINDS:
        values = []
        for modes, trial_type in ((None, ScCcsdTrial), (exact, ScCcsdModeTrial)):
            guide = make_guide(water_staged, kind, modes=modes, mixed_precision=False)
            assert guide.kind == kind and isinstance(guide.data, trial_type)
            ctx = guide.meas_ops.build_meas_ctx(ham_data, guide.data)
            fb_ref, e_ref = _overlap_derivatives(walker, ham_data, guide.data)
            fb = guide.meas_ops.require_kernel(k_force_bias)(walker, ham_data, ctx, guide.data)
            energy = guide.meas_ops.require_kernel(k_energy)(walker, ham_data, ctx, guide.data)
            assert jnp.allclose(fb, fb_ref, rtol=1e-10, atol=1e-10)
            assert jnp.allclose(energy, e_ref, rtol=1e-10, atol=1e-10), (kind, energy, e_ref)
            values.append(energy)
        assert abs(values[0] - values[1]) < 1e-10


@pytest.mark.parametrize("guide", SC_CCSD_KINDS)
def test_any_guide_with_any_estimator(water_staged, guide):
    """Guide and estimator are independent; the same kind in both roles is one trial."""
    for estimator in (None, *SC_CCSD_KINDS, "ptccsd"):
        job = setup(water_staged, guide=guide, estimator=estimator, mixed_precision=False)
        assert job.guide_kind == guide and isinstance(job.trial_data, ScCcsdTrial)
        assert job.trial_data.kind == guide
        if estimator in (None, guide):
            assert job.estimator is None
        else:
            assert job.estimator is not None and job.estimator.kind == estimator
            if estimator != "ptccsd":
                assert isinstance(job.estimator.data, ScCcsdTrial)
                assert job.estimator.data.kind == estimator
                assert job.estimator.ops.reference_overlap is overlap_r
    job = setup(water_staged, estimator=guide, mixed_precision=False)
    assert job.guide_kind == "cisd" and job.estimator is not None and job.estimator.kind == guide


def test_compressed_roles_sample_and_cache_their_mode_families(water_ccsd, tmp_path):
    path = tmp_path / "water.h5"
    staged = stage(
        water_ccsd, cache=path, guide="sc_ccsd_ss", estimator="sc_ccsd", compression=0.05
    )
    with h5py.File(path, "r") as handle:
        derived = sorted(key.split("_modes_")[0] for key in handle["trial/derived"])
    # Every kind stores the same K_ss and K_os records.
    assert derived == ["sc_os", "sc_ss"]
    assert {m.metadata["representation"] for m in staged.prepared_modes.values()} == {
        "sc_ss_modes",
        "sc_os_modes",
    }

    job = setup(path, guide="sc_ccsd_ss", estimator="sc_ccsd")
    assert isinstance(job.trial_data, ScCcsdModeTrial) and job.trial_data.n_channels == 2
    assert job.estimator is not None
    assert isinstance(job.estimator.data, ScCcsdModeTrial) and job.estimator.data.n_channels == 1
    assert len(job.estimator.data.modes) == 2
    assert job.trial_data.modes[0].dtype == jnp.float32
    # The estimator controls the population, so only its components are sampled.
    assert job.meas_ops.block_energy is None
    assert job.estimator.ops.block_components and job.estimator.ops.retune_block_components

    same = setup(path, guide="sc_ccsd_ns_ss", estimator="sc_ccsd_ns_ss")
    assert same.estimator is None and isinstance(same.trial_data, ScCcsdModeTrial)
    assert same.meas_ops.block_energy and same.meas_ops.retune_block_energy

    assert setup(path, guide="sc_ccsd", pair_sampling=False).meas_ops.block_energy is None
    loaded = load(path, guide="sc_ccsd_ss", estimator="guide", compression=0.05)
    assert "modes" in loaded.trial.data and len(loaded.prepared_modes) == 2

    estimator = make_estimator(path, "sc_ccsd_ns_ss", compression=0.05)
    assert isinstance(estimator.data, ScCcsdModeTrial) and estimator.ops.block_components
    dense = make_estimator(path, "sc_ccsd_ns_ss", compression=0.0, pair_sampling=False)
    assert isinstance(dense.data, ScCcsdTrial) and dense.ops.block_components is None


def test_sc_ccsd_trial_ops_reject_unsupported_systems():
    with pytest.raises(ValueError, match="restricted walkers"):
        make_sc_ccsd_trial_ops(System(norb=6, nelec=(2, 2), walker_kind="unrestricted"))
    with pytest.raises(ValueError, match="closed-shell"):
        make_sc_ccsd_trial_ops(System(norb=6, nelec=(3, 2), walker_kind="restricted"))
    with pytest.raises(ValueError, match="Unknown SC-CCSD kind"):
        make_sc_ccsd_trial_data(_random_sc_data(jax.random.PRNGKey(0), 6, 2), kind="sc")
    with pytest.raises(ValueError, match="restricted walkers"):
        make_sc_ccsd_estimator_ops(System(norb=6, nelec=(2, 2), walker_kind="unrestricted"))


@pytest.mark.parametrize(
    "guide,estimator,options",
    [
        ("sc_ccsd", None, {}),
        (None, "sc_ccsd_ns_ss", {}),
        ("sc_ccsd_ss", "sc_ccsd_ns", {}),
        ("sc_ccsd_ns", None, {"pair_sampling": True}),
        (None, "sc_ccsd_ss", {"pair_sampling": True}),
    ],
)
def test_afqmc_runs_with_sc_ccsd_roles(water_ccsd, guide, estimator, options):
    af = Afqmc(
        water_ccsd,
        guide=guide,
        estimator=estimator,
        n_walkers=8,
        n_blocks=4,
        n_eql_blocks=2,
        seed=3,
        **options,
    )
    af.mixed_precision = False
    energy, error = af.kernel()
    job = af.job
    assert job is not None
    if estimator is None:
        # An SC-CCSD guide measures its own energy by default.
        assert job.guide_kind == guide and job.estimator is None
        assert (job.meas_ops.block_energy is not None) == bool(options)
    else:
        assert job.estimator is not None and job.estimator.kind == estimator
        assert (job.estimator.ops.block_components is not None) == bool(options)
    assert np.isfinite(energy) and abs(energy - water_ccsd.e_tot) < 0.1


@pytest.mark.parametrize("kind", ["sc_ccsd", "sc_ccsd_ns_ss"])
def test_chunked_modes_equal_unchunked(kind):
    norb, nocc, nchol = 9, 4, 11
    key = jax.random.PRNGKey(3)
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.fold_in(key, 1), norb=norb, n_chol=nchol)
    data = _random_sc_data(jax.random.fold_in(key, 2), norb, nocc, core=1, outer=2)
    trial = _mode_trial(data, sys, kind)
    chunked = replace(trial, n_mode_chunks=4)  # rank 9 does not divide evenly
    walker = testing.make_restricted_walker_near_ref(
        jax.random.fold_in(key, 5), norb, nocc, mix=0.3
    )
    meas = make_sc_ccsd_meas_ops(sys, mixed_precision=False)
    (o1, f1, e1), (o2, f2, e2) = (_kernels(meas, ham, t, walker) for t in (trial, chunked))
    assert abs(o2 / o1 - 1) < 1e-12
    assert jnp.allclose(f2, f1, rtol=1e-12, atol=1e-12)
    assert abs(e2 - e1) < 1e-12


def test_from_staged_compressed_roles_run_in_mixed_precision(water_ccsd, tmp_path):
    path = tmp_path / "water.h5"
    stage(water_ccsd, cache=path, guide="sc_ccsd_ss", estimator="sc_ccsd", compression=0.05)
    af = Afqmc.from_staged(
        path,
        guide="sc_ccsd_ss",
        estimator="sc_ccsd",
        n_walkers=8,
        n_blocks=4,
        n_eql_blocks=2,
        seed=3,
    )
    assert af.mixed_precision
    energy, _ = af.kernel()
    job = af.job
    assert job is not None
    assert isinstance(job.trial_data, ScCcsdModeTrial)
    assert job.trial_data.modes[0].dtype == jnp.float32
    assert job.estimator is not None and isinstance(job.estimator.data, ScCcsdModeTrial)
    assert job.estimator.ops.block_components is not None
    assert np.isfinite(energy) and abs(energy - water_ccsd.e_tot) < 0.1


def test_measured_guide_energy_with_an_sc_estimator(water_ccsd):
    af = Afqmc(
        water_ccsd,
        estimator="sc_ccsd_ss",
        measure_guide_energy=True,
        n_walkers=8,
        n_blocks=4,
        n_eql_blocks=2,
        seed=3,
    )
    af.mixed_precision = False
    energy, _ = af.kernel()
    job = af.job
    assert job is not None and job.guide_kind == "cisd"
    assert job.estimator is not None and job.estimator.kind == "sc_ccsd_ss"
    result = af.qmc_result
    assert isinstance(result, MixedEstimatorQmcResult) and result.guide_energy_label == "Guide"
    guide_energy = float(result.guide_mean_energy)
    assert np.isfinite(energy) and abs(energy - water_ccsd.e_tot) < 0.1
    assert np.isfinite(guide_energy) and abs(guide_energy - water_ccsd.e_tot) < 0.1


# ---------------------------------------------------------------------------
# All four kinds from one estimator, for any SC-CCSD guide
# ---------------------------------------------------------------------------


def _all_kind_inputs():
    norb, nocc, nchol = 9, 4, 11
    key = jax.random.PRNGKey(3)
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.fold_in(key, 1), norb=norb, n_chol=nchol)
    data = _random_sc_data(jax.random.fold_in(key, 2), norb, nocc, core=1, outer=2)
    return sys, ham, data


def _near_ref(seed, sys):
    return testing.make_restricted_walker_near_ref(
        jax.random.PRNGKey(seed), sys.norb, sys.nup, mix=0.3
    )


def _all_kind_cisd_inputs():
    """The four-kind trial with the CISD trial of the same amplitudes (``ci2 = t2 + t1 t1``)."""
    from trot.trial.cisd_modes import make_cisd_mode_trial_data

    norb, nocc, core, outer, nchol = 9, 4, 1, 2, 11
    key = jax.random.PRNGKey(5)
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.fold_in(key, 1), norb=norb, n_chol=nchol)
    k1, k2 = jax.random.split(jax.random.fold_in(key, 2))
    nocc_act, nvir = nocc - core, norb - nocc - outer
    t1 = 0.1 * np.asarray(jax.random.normal(k1, (nocc_act, nvir)))
    t2 = 0.15 * np.asarray(jax.random.normal(k2, (nocc_act, nvir, nocc_act, nvir)))
    t2 = 0.5 * (t2 + t2.transpose(2, 3, 0, 1))
    sc = _mode_trial({"mo_t": thouless_reference(t1, core, outer), "t2": t2}, sys, "sc_ccsd_ns_ss")
    ci2 = t2 + np.einsum("ia,jb->iajb", t1, t1)
    cisd_data = {"ci1": t1, "ci2": ci2, "nocc_t_core": core, "nvir_t_outer": outer}
    cisd = make_cisd_mode_trial_data(cisd_data, sys, mixed_precision=False)
    return sys, ham, sc_all.ScAllCisdTrial(sc, cisd)


@pytest.mark.parametrize("representation", ["dense", "modes", "truncated"])
def test_all_kind_estimator_reproduces_each_kind(representation):
    """Each kind's energy and overlap ratio equal its own trial's, at any truncation."""
    sys, ham, data = _all_kind_inputs()

    def trial(kind):
        if representation == "dense":
            return make_sc_ccsd_trial_data(data, sys, kind=kind)
        if representation == "truncated":
            return _mode_trial(data, sys, kind, discarded_norm_target=0.3)
        return _mode_trial(data, sys, kind)

    stored = trial("sc_ccsd_ns_ss")
    if representation == "truncated":
        assert isinstance(stored, ScCcsdModeTrial)
        assert all(rank < 9 for rank in stored.mode_ranks)
    ops = make_sc_ccsd_all_estimator_ops(sys, mixed_precision=False, primary="sc_ccsd_ss")
    ctx = ops.build_estimator_ctx(ham, stored)
    meas = make_sc_ccsd_meas_ops(sys, mixed_precision=False)
    for seed in (5, 6):
        walker = _near_ref(seed, sys)
        components = ops.components(walker, ham, ctx, stored)
        energies = sc_all.kind_energies(ham.h0, components)
        reference = reference_overlap_all(walker, stored)
        for index, kind in enumerate(SC_CCSD_KINDS):
            single = trial(kind)
            single_ctx = meas.build_meas_ctx(ham, single)
            energy = meas.require_kernel(k_energy)(walker, ham, single_ctx, single)
            assert abs(energies[index] - energy) < 1e-10, (kind, energies[index], energy)
            ratio = components[2 * index] * reference / overlap_r(walker, single)
            assert abs(ratio - 1) < 1e-12
        primary = SC_CCSD_KINDS.index("sc_ccsd_ss")
        assert ops.combine_energy(ham.h0, components) == energies[primary]


def test_all_kind_components_in_batches_and_mixed_precision():
    sys, ham, data = _all_kind_inputs()
    stored = _mode_trial(data, sys, "sc_ccsd_ns_ss")
    walker = _near_ref(7, sys)
    high = make_sc_ccsd_all_estimator_ops(sys, mixed_precision=False)
    low = make_sc_ccsd_all_estimator_ops(sys, "low", mixed_precision=False, chol_batch_size=4)
    assert high.component_names == sc_all.COMPONENT_NAMES and len(high.component_names) == 12
    exact = high.components(walker, ham, high.build_estimator_ctx(ham, stored), stored)
    batched = low.components(walker, ham, low.build_estimator_ctx(ham, stored), stored)
    assert high.initial_components is not None
    initial = high.initial_components(walker, ham, high.build_estimator_ctx(ham, stored), stored)
    assert jnp.allclose(batched, exact, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(initial, exact, rtol=1e-12, atol=1e-12)
    # Mixed-precision measurement of the same (float64) modes, as for the single kinds.
    mixed = make_sc_ccsd_all_estimator_ops(sys, mixed_precision=True)
    with jax.default_matmul_precision("highest"):
        values = mixed.components(walker, ham, mixed.build_estimator_ctx(ham, stored), stored)
    # The single-kind mixed-precision criterion.
    assert jnp.allclose(
        sc_all.kind_energies(ham.h0, values),
        sc_all.kind_energies(ham.h0, exact),
        rtol=1e-5,
        atol=1e-5,
    )


def _walker_only_components(n_components):
    """Indices of the components without Cholesky terms: every ratio, and PT2CCSD's theta."""
    n_pairs = (n_components - len(sc_all.PT_COLUMNS) - 1) // 2
    return {2 * k for k in range(n_pairs)} | {2 * n_pairs, 2 * n_pairs + 1}


@pytest.mark.parametrize("cisd", [False, True])
def test_all_kind_pair_sampler_is_unbiased(cisd):
    """A full head is exact; a sampled tail is unbiased for every component."""
    if cisd:
        sys, ham, stored = _all_kind_cisd_inputs()
        model = scm.RestrictedAllCisdModel
    else:
        sys, ham, data = _all_kind_inputs()
        stored = _mode_trial(data, sys, "sc_ccsd_ns_ss")
        model = scm.RestrictedAllModel
    nw = 6
    walkers = jnp.stack([_near_ref(30 + i, sys) for i in range(nw)])
    weights = jnp.asarray(np.random.default_rng(5).uniform(0.5, 1.5, nw))
    candidate = weights * jnp.exp(0.3j * jnp.arange(nw))
    cfg = scc.make_cfg("high", False, 64)
    exact_ctx = scc.build_estimator_ctx(model, ham, stored, cfg)
    components = jax.vmap(sc_all.components_kernel, in_axes=(0, None, None, None))(
        walkers, ham, exact_ctx, stored
    )
    assert components.shape[1] == len(sc_all.component_names(cisd))
    target = jnp.sum(candidate[:, None] * components, axis=0)
    exact = _walker_only_components(components.shape[1])

    def sampled(sampling, keys):
        ctx = scc.build_estimator_ctx(model, ham, stored, cfg, component_sampling=sampling)

        def one(key):
            out = sc_all.sample_block_components(walkers, candidate, key, 2, ham, ctx, stored)
            return out.weight, out.numerator

        return jax.jit(jax.vmap(one))(keys)

    nchol = ham.chol.shape[0]
    weight, numerator = sampled(
        PtccsdModePairSamplingCfg(chol_head_size=nchol, pair_sample_size=4),
        jax.random.split(jax.random.PRNGKey(0), 2),
    )
    assert np.allclose(weight, jnp.sum(candidate), atol=1e-12)
    assert np.allclose(numerator, target[None, :], atol=1e-11)
    for policy in ("abs_weight", "head_rms"):
        sampling = PtccsdModePairSamplingCfg(
            chol_head_size=3,
            pair_sample_size=16,
            rank_head_by_guide=True,
            walker_guide_policy=policy,
            track_half_sample_diagnostic=True,
        )
        _, numerator = sampled(sampling, jax.random.split(jax.random.PRNGKey(2), 400))
        for column in range(numerator.shape[1]):
            for part in (np.real, np.imag):
                mean, error = _mean_and_error(part(np.asarray(numerator[:, column])))
                expected = float(part(target[column]))
                if column in exact:  # walker-only: exact, not sampled
                    assert np.allclose(np.asarray(part(numerator[:, column])), expected, atol=1e-11)
                else:
                    assert error > 0 and abs(mean - expected) < 5 * error, (column, policy)


@pytest.mark.parametrize("guide", SC_CCSD_KINDS)
def test_all_kind_estimator_shares_records_and_the_guide_energy(water_ccsd, tmp_path, guide):
    """Compressed guide and estimator use the same K_ss/K_os records and tensors; the
    estimator's energy of the guide's kind is the guide's own local energy."""
    path = tmp_path / "water.h5"
    staged = stage(water_ccsd, cache=path, guide=guide, estimator="sc_ccsd_all", compression=0.05)
    with h5py.File(path, "r") as handle:
        derived = sorted(key.split("_modes_")[0] for key in handle["trial/derived"])
    assert derived == ["sc_os", "sc_ss"]
    job = setup(path, guide=guide, estimator="sc_ccsd_all", mixed_precision=False)
    estimator = job.estimator
    assert estimator is not None and estimator.kind == sc_all.SC_CCSD_ALL
    assert estimator.ops.use_for_population_control and job.meas_ops.block_energy is None
    assert estimator.ops.block_components is not None
    data, guide_data = estimator.data, job.trial_data
    assert isinstance(data, ScCcsdModeTrial) and data.spin_separated
    assert isinstance(guide_data, ScCcsdModeTrial)
    for a, b in zip(data.modes, guide_data.modes):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    ham = HamChol(
        jnp.asarray(staged.ham.h0), jnp.asarray(staged.ham.h1), jnp.asarray(staged.ham.chol)
    )
    guide_ctx = job.meas_ops.build_meas_ctx(ham, job.trial_data)
    builder = estimator.ops.build_estimator_ctx_from_guide
    assert builder is not None
    ctx = builder(ham, estimator.data, job.trial_data, guide_ctx)
    assert all(a is b for a, b in zip(ctx.tensors, guide_ctx.tensors))
    walker = testing.make_restricted_walker_near_ref(
        jax.random.PRNGKey(2), staged.ham.norb, staged.ham.nelec[0], mix=0.3
    )
    energy = job.meas_ops.require_kernel(k_energy)(walker, ham, guide_ctx, job.trial_data)
    components = estimator.ops.components(walker, ham, ctx, estimator.data)
    index = SC_CCSD_KINDS.index(guide)
    assert abs(sc_all.kind_energies(ham.h0, components)[index] - energy) < 1e-10
    assert estimator.ops.combine_energy(ham.h0, components) == (
        sc_all.kind_energies(ham.h0, components)[index]
    )


@pytest.mark.parametrize(
    "guide,options",
    [(kind, {}) for kind in SC_CCSD_KINDS] + [("sc_ccsd_ss", {"pair_sampling": True})],
)
def test_afqmc_any_sc_guide_measures_all_four_kinds(water_ccsd, guide, options):
    af = Afqmc(
        water_ccsd,
        guide=guide,
        estimator="sc_ccsd_all",
        n_walkers=8,
        n_blocks=4,
        n_eql_blocks=2,
        seed=3,
        **options,
    )
    af.mixed_precision = False
    energy, _ = af.kernel()
    job, result = af.job, af.qmc_result
    assert job is not None and job.estimator is not None
    assert (job.estimator.ops.block_components is not None) == bool(options)
    assert isinstance(result, MixedEstimatorQmcResult)
    kinds = sc_all.kind_results(result, float(np.asarray(job.ham_data.h0)))
    assert tuple(kinds) == sc_all.ESTIMATES
    # The guide's kind controls the population and is the reported energy.
    assert abs(kinds[guide].mean_energy_ha - energy) < 1e-10
    for value in kinds.values():
        assert np.isfinite(value.mean_energy_ha)
        assert abs(value.mean_energy_ha - water_ccsd.e_tot) < 0.1


def test_all_kind_estimator_takes_its_primary_from_a_prebuilt_guide(water_ccsd):
    staged = stage(water_ccsd)
    guide = make_guide(staged, "sc_ccsd_ns_ss", mixed_precision=False)
    job = setup(staged, guide=guide, estimator="sc_ccsd_all", mixed_precision=False)
    assert job.estimator is not None
    components = jnp.asarray(
        np.random.default_rng(0).uniform(0.5, 1.5, len(sc_all.COMPONENT_NAMES))
    )
    index = SC_CCSD_KINDS.index("sc_ccsd_ns_ss")
    energy = job.estimator.ops.combine_energy(0.0, components)
    assert energy == sc_all.kind_energies(0.0, components)[index]


def test_kind_results_clean_each_kind_on_its_own_blocks():
    """A block that is an outlier only for one kind is dropped from that kind only."""
    from types import SimpleNamespace

    rng = np.random.default_rng(2)
    n_blocks = 40
    weights = rng.uniform(0.9, 1.1, n_blocks)
    ratios = rng.uniform(0.9, 1.1, (n_blocks, sc_all.N_KINDS))
    energies = -1.0 + 1e-3 * rng.normal(size=(n_blocks, sc_all.N_KINDS))
    energies[7, 2] = 5.0  # an outlier of the third kind only
    pt = np.column_stack(
        [np.ones(n_blocks), 0.1 + 1e-3 * rng.normal(size=(n_blocks, 3))]
    )  # PT2CCSD [ratio, theta, electronic_0, h_t]
    kinds_part = np.stack([ratios, ratios * energies], axis=-1).reshape(n_blocks, -1)
    components = np.concatenate([kinds_part, pt], axis=1)
    result = SimpleNamespace(estimator_block_weights=weights, estimator_block_components=components)
    kinds = sc_all.kind_results(result, 0.0, error_method="blocking")
    assert tuple(kinds) == sc_all.ESTIMATES
    for index, kind in enumerate(SC_CCSD_KINDS):
        keep = np.ones(n_blocks, dtype=bool)
        if index == 2:
            keep[7] = False
        num = np.sum(weights[keep] * components[keep, 2 * index + 1])
        den = np.sum(weights[keep] * components[keep, 2 * index])
        assert abs(kinds[kind].mean_energy_ha - num / den) < 1e-12, kind
    theta, e0, h_t = (np.sum(weights * pt[:, c]) / np.sum(weights) for c in (1, 2, 3))
    assert abs(kinds["ptccsd"].mean_energy_ha - (e0 + h_t - theta * e0)) < 1e-12


class _InvalidThirdKind(scm.RestrictedAllModel):
    """The third kind is not finite for walkers marked by a large first element."""

    @staticmethod
    def common(walker, ham_data, meas_ctx, trial):
        common = scm.RestrictedAllModel.common(walker, ham_data, meas_ctx, trial)
        bad = jnp.real(walker[0, 0]) > 5.0
        return common._replace(ratios=common.ratios.at[2].set(jnp.where(bad, jnp.nan, 1.0)))


def test_an_invalid_kind_drops_the_walker_from_that_kind_only():
    sys, ham, data = _all_kind_inputs()
    stored = _mode_trial(data, sys, "sc_ccsd_ns_ss")
    nw = 6
    walkers = jnp.stack([_near_ref(30 + i, sys) for i in range(nw)])
    walkers = walkers.at[0, 0, 0].set(7.0)
    candidate = jnp.asarray(np.random.default_rng(5).uniform(0.5, 1.5, nw), dtype=jnp.complex128)
    cfg = scc.make_cfg("high", False, 64)
    plain = scc.build_estimator_ctx(scm.RestrictedAllModel, ham, stored, cfg)
    marked = scc.build_estimator_ctx(_InvalidThirdKind, ham, stored, cfg)
    run = jax.vmap(sc_all.components_kernel, in_axes=(0, None, None, None))
    reference, values = run(walkers, ham, plain, stored), run(walkers, ham, marked, stored)
    assert bool(jnp.all(jnp.isfinite(values)))
    assert jnp.allclose(values[0, 4:6], 0.0)  # third kind of the marked walker
    others = [c for c in range(len(sc_all.COMPONENT_NAMES)) if c not in (4, 5)]
    assert jnp.allclose(values[:, others], reference[:, others], rtol=1e-12, atol=1e-12)
    sampling = PtccsdModePairSamplingCfg(
        chol_head_size=3, pair_sample_size=16, walker_guide_policy="head_rms"
    )
    ctx = scc.build_estimator_ctx(_InvalidThirdKind, ham, stored, cfg, component_sampling=sampling)
    out = sc_all.sample_block_components(
        walkers, candidate, jax.random.PRNGKey(1), 2, ham, ctx, stored
    )
    assert bool(jnp.all(jnp.isfinite(out.numerator)))
    target_ratio = jnp.sum(candidate[:, None] * values, axis=0)
    # The walker-only components: every ratio, and PT2CCSD's theta.
    exact = np.array(
        [2 * k for k in range(sc_all.N_KINDS)] + [2 * sc_all.N_KINDS, 2 * sc_all.N_KINDS + 1]
    )
    assert jnp.allclose(out.numerator[exact], target_ratio[exact], rtol=1e-12, atol=1e-12)
    stats, energies = sc_all.population_statistics(
        walkers, candidate, ham, ctx, stored, n_walker_chunks=2, chol_batch_size=4
    )
    assert np.all(np.isfinite(stats.term_second_moments)) and np.all(np.isfinite(energies))


def test_all_kind_estimator_measures_pt2ccsd():
    """PT2CCSD's columns equal the dense PT2CCSD estimator's components on the same walkers."""
    from trot.meas.ptccsd import combine_first_order_energy, make_ptccsd_estimator_ops
    from trot.trial.ptccsd import make_ptccsd_trial_data

    sys, ham, data = _all_kind_inputs()
    stored = make_sc_ccsd_trial_data(data, sys, kind="sc_ccsd_ns_ss")
    pt_trial = make_ptccsd_trial_data(data, sys)
    ops = make_sc_ccsd_all_estimator_ops(sys, mixed_precision=False)
    pt_ops = make_ptccsd_estimator_ops(sys, mixed_precision=False)
    ctx, pt_ctx = ops.build_estimator_ctx(ham, stored), pt_ops.build_estimator_ctx(ham, pt_trial)
    first = 2 * sc_all.N_KINDS
    for seed in (7, 8):
        walker = _near_ref(seed, sys)
        reference = ops.reference_overlap(walker, stored)
        assert abs(pt_ops.reference_overlap(walker, pt_trial) / reference - 1) < 1e-12
        values = ops.components(walker, ham, ctx, stored)
        pt = pt_ops.components(walker, ham, pt_ctx, pt_trial)
        assert values[first] == 1.0
        assert jnp.allclose(values[first + 1 :], pt, rtol=1e-10, atol=1e-10), (values, pt)
        energy = sc_all.kind_energies(ham.h0, values)[-1]
        assert abs(energy - combine_first_order_energy(ham.h0, pt)) < 1e-10


def test_all_kind_estimator_measures_cisd():
    """The CISD column is the CISD estimator's; the kinds' and PT2CCSD's are unchanged."""
    from trot.meas.cisd_modes import make_cisd_mode_meas_ops
    from trot.trial.cisd_modes import overlap_r as cisd_overlap

    sys, ham, trial = _all_kind_cisd_inputs()
    ops = make_sc_ccsd_all_estimator_ops(sys, mixed_precision=False, cisd=True)
    plain = make_sc_ccsd_all_estimator_ops(sys, mixed_precision=False)
    assert ops.component_names == sc_all.component_names(cisd=True)
    cisd_ops = make_cisd_mode_meas_ops(sys, mixed_precision=False)
    ctx, plain_ctx = ops.build_estimator_ctx(ham, trial), plain.build_estimator_ctx(ham, trial.sc)
    cisd_ctx = cisd_ops.build_meas_ctx(ham, trial.cisd)
    energy = cisd_ops.require_kernel(k_energy)
    n = 2 * sc_all.N_KINDS
    for seed in (7, 8):
        walker = _near_ref(seed, sys)
        values = ops.components(walker, ham, ctx, trial)
        reference = plain.components(walker, ham, plain_ctx, trial.sc)
        ratio = cisd_overlap(walker, trial.cisd) / plain.reference_overlap(walker, trial.sc)
        local = energy(walker, ham, cisd_ctx, trial.cisd)
        assert ops.reference_overlap(walker, trial) == plain.reference_overlap(walker, trial.sc)
        assert jnp.allclose(values[:n], reference[:n], rtol=1e-12, atol=1e-12)
        assert jnp.allclose(values[n + 2 :], reference[n:], rtol=1e-12, atol=1e-12)
        expected = jnp.stack([ratio, ratio * (local - ham.h0)])
        assert jnp.allclose(values[n : n + 2], expected, rtol=1e-10, atol=1e-10)
        energies = sc_all.kind_energies(ham.h0, values)
        assert abs(energies[sc_all.estimates(cisd=True).index("cisd")] - local) < 1e-10


@pytest.mark.parametrize("guide", ["sc_ccsd_ns", "sc_ccsd_ns_ss"])
def test_staged_run_measures_six_energies(water_ccsd, guide, tmp_path):
    """make_estimator(..., cisd=True) on a staged archive, run as the W4-17 runner does."""
    from trot.prop.types import QmcParams

    path = tmp_path / "water.h5"
    stage(water_ccsd, cache=path, guide=guide, estimator=sc_all.SC_CCSD_ALL, compression=0.05)
    guide_role = make_guide(
        path, guide, compression=0.05, pair_sampling=False, mixed_precision=False
    )
    estimator = make_estimator(
        path,
        sc_all.SC_CCSD_ALL,
        compression=0.05,
        pair_sampling=True,
        mixed_precision=False,
        primary=guide,
        cisd=True,
    )
    assert isinstance(estimator.data, sc_all.ScAllCisdTrial)
    assert estimator.ops.component_names == sc_all.component_names(cisd=True)
    assert estimator.ops.block_components is not None
    params = QmcParams(dt=0.005, n_walkers=8, n_prop_steps=10, n_eql_blocks=2, n_blocks=4, seed=3)
    job = setup(path, guide=guide_role, estimator=estimator, mixed_precision=False, params=params)
    result = job.kernel()
    kinds = sc_all.kind_results(result, float(np.asarray(job.ham_data.h0)))
    assert tuple(kinds) == sc_all.estimates(cisd=True)
    for value in kinds.values():
        assert np.isfinite(value.mean_energy_ha)
        assert abs(value.mean_energy_ha - water_ccsd.e_tot) < 0.1
