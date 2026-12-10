from trot import config

# Use a GPU when one is visible; otherwise fall back to the CPU.
config.configure_once()

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trot import testing
from trot.core.ops import BlockEnergyEstimate, k_energy, k_energy_init, k_force_bias
from trot.core.system import System
from trot.cisd_workflow import CcModeConfig
from trot.ham.chol import HamChol
from trot.meas import sc_common as scc
from trot.meas.sc_uccsd import UnrestrictedModel
from trot.meas.sc_ccsd import make_sc_ccsd_meas_ops
from trot.meas import sc_all
from trot.meas.ptccsd_modes import PtccsdModePairSamplingCfg
from trot.meas.sc_uccsd import (
    UnrestrictedAllCisdModel,
    UnrestrictedAllModel,
    all_principal_roots,
    make_sc_uccsd_all_estimator_ops,
    make_sc_uccsd_meas_ops,
    reference_overlap_all,
)
from trot.trial import sc_uccsd as scu
from trot.trial.sc_ccsd import SC_CCSD_KINDS, make_sc_ccsd_trial_data
from trot.trial.sc_ccsd import overlap_r as overlap_restricted
from trot.trial.sc_uccsd import make_sc_uccsd_trial_data


def _same_spin(rng, o, v, scale):
    x = rng.normal(size=(o, v, o, v))
    return scale * (x - x.transpose(2, 1, 0, 3) - x.transpose(0, 3, 2, 1) + x.transpose(2, 3, 0, 1))


def _random_u_data(seed, norb, nocc, nvir, *, t1_scale=0.1, t2_scale=0.08):
    rng = np.random.default_rng(seed)
    (noa, nob), (nva, nvb) = nocc, nvir
    mo_b, _ = np.linalg.qr(np.eye(norb) + 0.3 * rng.normal(size=(norb, norb)))
    return {
        "mo_coeff_b": mo_b,
        "t1a": t1_scale * rng.normal(size=(noa, nva)),
        "t1b": t1_scale * rng.normal(size=(nob, nvb)),
        "t2aa": _same_spin(rng, noa, nva, t2_scale),
        "t2ab": 2 * t2_scale * rng.normal(size=(noa, nva, nob, nvb)),
        "t2bb": _same_spin(rng, nob, nvb, t2_scale),
    }


def _walker(seed, norb, nocc, kind):
    key = jax.random.PRNGKey(seed)
    if kind == "restricted":
        return testing.make_restricted_walker_near_ref(key, norb, max(nocc), mix=0.3)
    ka, kb = jax.random.split(key)
    return (
        testing.make_restricted_walker_near_ref(ka, norb, nocc[0], mix=0.3),
        testing.make_restricted_walker_near_ref(kb, norb, nocc[1], mix=0.3),
    )


def _apply(walker, fn):
    return tuple(fn(w) for w in walker) if isinstance(walker, tuple) else fn(walker)


def _overlap_derivatives(walker, ham, trial, overlap_fn):
    """Exact force bias and local energy from forward-mode derivatives of Omega."""
    omega0 = overlap_fn(walker, trial)

    def along(mat):
        def f(x):
            return overlap_fn(
                _apply(walker, lambda w: w + x * (mat @ w) + 0.5 * x * x * (mat @ (mat @ w))),
                trial,
            )

        return f

    def first(f):
        return jax.jvp(f, (0.0,), (1.0,))[1]

    def second(f):
        return jax.jvp(lambda x: jax.jvp(f, (x,), (1.0,))[1], (0.0,), (1.0,))[1]

    chol = ham.chol
    force_bias = jnp.stack([first(along(chol[g])) for g in range(chol.shape[0])]) / omega0
    h1_eff = ham.h1 - 0.5 * jnp.einsum("gik,gkj->ij", chol, chol)
    two_body = sum(second(along(chol[g])) for g in range(chol.shape[0]))
    energy = ham.h0 + (first(along(h1_eff)) + 0.5 * two_body) / omega0
    return force_bias, energy


@pytest.mark.parametrize("kind", SC_CCSD_KINDS)
@pytest.mark.parametrize("walker_kind", ["restricted", "unrestricted"])
@pytest.mark.parametrize("nvir", [(4, 5), (1, 1)])
def test_force_bias_and_energy_are_exact_overlap_derivatives(kind, walker_kind, nvir):
    # (4, 5): both spins' trial rows exceed norb, one alpha-basis contraction;
    # (1, 1): few retained virtuals, compact per-spin rows.
    norb, nocc, nchol = 8, (3, 2), 9
    sys = System(norb=norb, nelec=nocc, walker_kind=walker_kind)
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(4), norb=norb, n_chol=nchol)
    trial = make_sc_uccsd_trial_data(_random_u_data(7, norb, nocc, nvir), sys, kind=kind)
    meas = make_sc_uccsd_meas_ops(sys, mixed_precision=False)
    ctx = meas.build_meas_ctx(ham, trial)
    for seed in (11, 12):
        walker = _walker(seed, norb, nocc, walker_kind)
        fb_ref, e_ref = _overlap_derivatives(walker, ham, trial, scu.overlap)
        fb = meas.require_kernel(k_force_bias)(walker, ham, ctx, trial)
        energy = meas.require_kernel(k_energy)(walker, ham, ctx, trial)
        assert jnp.allclose(fb, fb_ref, rtol=1e-10, atol=1e-10), jnp.max(jnp.abs(fb - fb_ref))
        assert jnp.allclose(energy, e_ref, rtol=1e-10, atol=1e-10), (energy, e_ref)


def test_builders_reject_inconsistent_inputs():
    norb, nocc, nvir = 8, (3, 2), (4, 5)
    sys = System(norb=norb, nelec=nocc, walker_kind="unrestricted")
    data = _random_u_data(7, norb, nocc, nvir)
    make_sc_uccsd_trial_data(data, sys, kind="sc_ccsd")
    t2aa = np.array(data["t2aa"])
    t2aa[0, 0, 1, 1] += 0.1
    with pytest.raises(ValueError, match="pair symmetric"):
        make_sc_uccsd_trial_data({**data, "t2aa": t2aa}, sys, kind="sc_ccsd")
    # Mode records built from different singles amplitudes.
    t2 = [data["t2" + block] for block in ("aa", "ab", "bb")]
    records = []
    for i, family in enumerate(scu.channel_families("sc_ccsd")):
        modes = scu.factorize_sc_uccsd_modes(*t2, family=family, threshold=0.0)
        t1a = data["t1a"] + (0.01 if i else 0.0)
        records.append(
            {
                "mo_coeff_b": data["mo_coeff_b"],
                "t1a": t1a,
                "t1b": data["t1b"],
                "eigenvalues": modes.eigenvalues,
                "modes": modes.modes,
            }
        )
    with pytest.raises(ValueError, match="disagree"):
        scu.make_sc_uccsd_mode_trial_data(records, sys, kind="sc_ccsd", mixed_precision=False)


def test_driver_rejects_a_branch_state_that_does_not_fit_the_estimator(oh_uccsd):
    from trot.prop.types import QmcParams
    from trot.setup import setup
    from trot.staging import stage

    params = QmcParams(dt=0.005, n_walkers=4, n_prop_steps=2, n_eql_blocks=0, n_blocks=1, seed=3)
    job = setup(
        stage(oh_uccsd),
        guide="sc_ccsd_ns",
        estimator="sc_ccsd_all",
        mixed_precision=False,
        params=params,
    )
    state, _ = job.prepare_runtime()
    bad = state._replace(branch=jnp.ones((4, 1), dtype=jnp.complex128))
    with pytest.raises(ValueError, match="does not fit"):
        job.kernel(state=bad)


@pytest.mark.parametrize("walker_kind", ["restricted", "unrestricted"])
def test_general_occupied_blocks_energy_is_exact_overlap_derivative(walker_kind):
    """Occupied orbitals rotated off the Thouless form use the general ``C_occ,s`` contraction."""
    norb, nocc, nvir, nchol = 8, (3, 2), (4, 5), 9
    sys = System(norb=norb, nelec=nocc, walker_kind=walker_kind)
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(4), norb=norb, n_chol=nchol)
    data = _random_u_data(7, norb, nocc, nvir)
    rng = np.random.default_rng(31)
    for spin, o in zip("ab", nocc):
        mo_t = np.asarray(scu.thouless_mo_from_t1(jnp.asarray(data["t1" + spin]), norb))
        data["mo_t_" + spin] = mo_t @ (np.eye(o) + 0.2 * rng.normal(size=(o, o)))
    meas = make_sc_uccsd_meas_ops(sys, mixed_precision=False)
    walker = _walker(11, norb, nocc, walker_kind)
    for kind in SC_CCSD_KINDS:
        trial = make_sc_uccsd_trial_data(data, sys, kind=kind)
        assert not trial.occupied_identity
        _, e_ref = _overlap_derivatives(walker, ham, trial, scu.overlap)
        energy = meas.require_kernel(k_energy)(walker, ham, meas.build_meas_ctx(ham, trial), trial)
        assert jnp.allclose(energy, e_ref, rtol=1e-10, atol=1e-10), (kind, energy, e_ref)


@pytest.mark.parametrize("walker_kind", ["restricted", "unrestricted"])
@pytest.mark.parametrize("representation", ["dense", "modes"])
def test_identity_occupied_blocks_shortcut_equals_the_general_contraction(
    representation, walker_kind
):
    """Thouless trials flag ``C_occ,s = I``; the shortcut gives the general path's values."""
    norb, nocc, nvir, nchol = 8, (3, 2), (4, 5), 9
    sys = System(norb=norb, nelec=nocc, walker_kind=walker_kind)
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(4), norb=norb, n_chol=nchol)
    data = _random_u_data(7, norb, nocc, nvir)
    if representation == "dense":
        stored = make_sc_uccsd_trial_data(data, sys, kind="sc_ccsd_ns_ss")
    else:
        stored = _u_mode_trial(data, sys, "sc_ccsd_ns_ss")
    assert stored.occupied_identity
    general = replace(stored, occupied_identity=False)
    ops = make_sc_uccsd_all_estimator_ops(sys, mixed_precision=False)
    meas = make_sc_uccsd_meas_ops(sys, mixed_precision=False)
    for seed in (16, 17):
        walker = _walker(seed, norb, nocc, walker_kind)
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


@pytest.mark.parametrize("nvir", [(4, 5), (1, 1)])
def test_force_bias_is_the_same_in_both_memory_modes(nvir):
    """One contraction (high) against batches of 5 of the 23 vectors (low), in both
    force-bias branches: (4, 5) contracts the full L, (1, 1) the stored per-spin rows."""
    norb, nocc, nchol = 8, (3, 2), 23
    sys = System(norb=norb, nelec=nocc, walker_kind="unrestricted")
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(5), norb=norb, n_chol=nchol)
    trial = make_sc_uccsd_trial_data(_random_u_data(8, norb, nocc, nvir), sys, kind="sc_ccsd_ns")
    walker = _walker(13, norb, nocc, "unrestricted")
    values = []
    for options in ({}, {"memory_mode": "low", "chol_batch_size": 5}):
        meas = make_sc_uccsd_meas_ops(sys, mixed_precision=False, **options)
        ctx = meas.build_meas_ctx(ham, trial)
        values.append(meas.require_kernel(k_force_bias)(walker, ham, ctx, trial))
    assert jnp.allclose(values[1], values[0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", SC_CCSD_KINDS)
def test_low_memory_initial_and_mixed_precision_energies(kind):
    norb, nocc, nvir, nchol = 8, (3, 2), (4, 5), 23
    sys = System(norb=norb, nelec=nocc, walker_kind="unrestricted")
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(5), norb=norb, n_chol=nchol)
    trial = make_sc_uccsd_trial_data(_random_u_data(8, norb, nocc, nvir), sys, kind=kind)
    walker = _walker(13, norb, nocc, "unrestricted")

    def energy(kernel=k_energy, **kwargs):
        meas = make_sc_uccsd_meas_ops(sys, **kwargs)
        return meas.require_kernel(kernel)(walker, ham, meas.build_meas_ctx(ham, trial), trial)

    e_high = energy(mixed_precision=False)
    e_low = energy(mixed_precision=False, memory_mode="low", chol_batch_size=5)
    e_init = energy(k_energy_init, mixed_precision=False)
    # GPUs run float32 matmuls at a reduced default precision (trot's documented
    # policy). Compare the mixed dtype path itself at full float32 precision.
    with jax.default_matmul_precision("highest"):
        e_mixed = energy(mixed_precision=True)
    assert jnp.allclose(e_low, e_high, rtol=1e-12, atol=1e-12), (e_low, e_high)
    assert jnp.allclose(e_init, e_high, rtol=1e-12, atol=1e-12), (e_init, e_high)
    assert jnp.allclose(e_mixed, e_high, rtol=1e-5, atol=1e-5), (e_mixed, e_high)


@pytest.mark.parametrize("kind", SC_CCSD_KINDS)
def test_equal_spins_reduce_to_the_restricted_trial(kind):
    """alpha = beta: T_aa = T_bb = t2 - t2_ex, T_ab = t2 gives the restricted kernels."""
    norb, nocc, nchol = 8, 3, 9
    rng = np.random.default_rng(21)
    t1 = 0.1 * rng.normal(size=(nocc, norb - nocc))
    t2 = 0.1 * rng.normal(size=(nocc, norb - nocc, nocc, norb - nocc))
    t2 = 0.5 * (t2 + t2.transpose(2, 3, 0, 1))
    same = t2 - t2.transpose(0, 3, 2, 1)
    u_data = {
        "mo_coeff_b": np.eye(norb),
        "t1a": t1,
        "t1b": t1,
        "t2aa": same,
        "t2ab": t2,
        "t2bb": same,
    }
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(6), norb=norb, n_chol=nchol)
    walker = _walker(14, norb, (nocc, nocc), "restricted")
    assert isinstance(walker, jax.Array)
    trial_u = make_sc_uccsd_trial_data(u_data, sys, kind=kind)
    trial_r = make_sc_ccsd_trial_data({"t1": t1, "t2": t2}, sys, kind=kind)
    meas_u = make_sc_uccsd_meas_ops(sys, mixed_precision=False)
    meas_r = make_sc_ccsd_meas_ops(sys, mixed_precision=False)
    ctx_u, ctx_r = meas_u.build_meas_ctx(ham, trial_u), meas_r.build_meas_ctx(ham, trial_r)
    o_u, o_r = scu.overlap(walker, trial_u), overlap_restricted(walker, trial_r)
    assert abs(o_u / o_r - 1) < 1e-12
    for name in (k_force_bias, k_energy):
        v_u = meas_u.require_kernel(name)(walker, ham, ctx_u, trial_u)
        v_r = meas_r.require_kernel(name)(walker, ham, ctx_r, trial_r)
        assert jnp.allclose(v_u, v_r, rtol=1e-10, atol=1e-10), (name, v_u, v_r)


def _loop_walkers(y0, d, rho, phis, norb, nocc, walker_kind):
    """Walkers [I; Y^T] with Y = y0 + rho e^{i phi} d, so that g follows the loop (t1 = 0)."""
    walkers = []
    for phi in phis:
        y = y0 + rho * np.exp(1j * phi) * d
        w = np.vstack([np.eye(max(nocc)), y]).astype(complex)
        if walker_kind == "restricted":
            walkers.append(jnp.asarray(w))
        else:
            walkers.append((jnp.asarray(w[:, : nocc[0]]), jnp.asarray(w[:, : nocc[1]])))
    return walkers


def _odd_winding_loop(walker_kind):
    """A closed walker loop around which the dets A wind an odd total number of times."""
    norb, nocc, nvir = 6, (2, 1), (4, 4)
    data = _random_u_data(3, norb, nocc, nvir, t1_scale=0.0, t2_scale=0.6)
    data["mo_coeff_b"] = np.eye(norb)
    sys = System(norb=norb, nelec=nocc, walker_kind=walker_kind)
    trial = make_sc_uccsd_trial_data(data, sys, kind="sc_ccsd_ns_ss")
    phis = np.linspace(0.0, 2.0 * np.pi, 801)
    rng = np.random.default_rng(0)
    for _ in range(200):
        y0 = 0.3 * rng.normal(size=(norb - max(nocc), max(nocc)))
        d = rng.normal(size=y0.shape) + 1j * rng.normal(size=y0.shape)
        walkers = _loop_walkers(y0, d, 1.2, phis, norb, nocc, walker_kind)
        factors = [scu.overlap_factors(w, trial) for w in walkers]
        dets = np.array([np.asarray(q) ** 2 for _, q in factors])
        windings = np.round(np.diff(np.unwrap(np.angle(dets), axis=0), axis=0).sum(0) / (2 * np.pi))
        steps = np.abs(np.diff(np.angle(dets), axis=0))
        steps = np.minimum(steps, 2 * np.pi - steps)
        if int(windings.sum()) % 2 == 1 and steps.max() < 0.5:
            return trial, walkers, factors
    pytest.fail("no loop with odd total winding found")


def _column_scale(stored, path):
    first = stored[0] if isinstance(stored, tuple) else stored
    reference = path[0] if isinstance(path, tuple) else path
    return first[0, 0] / reference[0, 0]


def _rescale(path, factor):
    if isinstance(path, tuple):
        return (path[0].at[:, 0].multiply(factor), path[1])
    return path.at[:, 0].multiply(factor)


@pytest.mark.parametrize("walker_kind", ["restricted", "unrestricted"])
def test_continued_roots_follow_the_monodromy_of_a_closed_walker_loop(walker_kind):
    """Around a closed loop each root returns multiplied by (-1)^(winding of det A).

    The continued overlap is continuous along the loop, the absorbed branch sign
    leaves the stored walker's (principal) overlap equal to the continued value,
    and after the loop it differs from the start by the product of those signs.
    """
    trial, walkers, factors = _odd_winding_loop(walker_kind)
    principal = np.array([complex(s * jnp.prod(q)) for s, q in factors])
    stored, value = walkers[0], complex(scu.overlap(walkers[0], trial))
    continued = [value]
    for path_old, path_new in zip(walkers[:-1], walkers[1:]):
        # Propagation acts on the stored walker, so it keeps the absorbed rescaling.
        walker_new = _rescale(path_new, _column_scale(stored, path_old))
        roots_old = scu.overlap_factors(stored, trial)[1]
        stored, value, _ = scu.overlap_continued(walker_new, roots_old, trial)
        value = complex(value)
        assert abs(complex(scu.overlap(stored, trial)) / value - 1) < 1e-10
        continued.append(value)
    continued = np.array(continued)
    # Each det A turns by < 0.5 rad per step: the continued overlap turns by < pi/2,
    # while the principal value jumps by pi where a root crosses its branch cut.
    assert np.max(np.abs(np.angle(continued[1:] / continued[:-1]))) < np.pi / 2
    assert np.max(np.abs(np.angle(principal[1:] / principal[:-1]))) > np.pi / 2
    assert abs(principal[-1] / principal[0] - 1) < 1e-10
    assert abs(continued[-1] / continued[0] + 1) < 1e-10


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("walker_kind", ["restricted", "unrestricted"])
def test_estimator_overlap_of_the_guide_kind_equals_the_continued_guide(walker_kind, shared):
    """With the accumulated guide sign, the estimator reproduces its guide's overlap.

    Around a loop on which roots change sign, the stored walker absorbs the
    guide's branch signs; the four-kind estimator's overlap of the guide's own
    kind, ``reference / guide_sign * ratio``, must equal the guide's overlap at
    every step (it is -1 times it at the steps after an odd number of flips
    without the sign).
    """
    from trot.meas import sc_uccsd as scu_meas

    trial, walkers, _ = _odd_winding_loop(walker_kind)
    kind = SC_CCSD_KINDS.index(trial.kind)
    stored = walkers[0]
    branch = all_principal_roots(stored, trial)
    guide_sign, flipped = 1.0, 0
    for path_old, path_new in zip(walkers[:-1], walkers[1:]):
        walker_new = _rescale(path_new, _column_scale(stored, path_old))
        roots_old = scu.overlap_factors(stored, trial)[1]
        if shared:
            stored, guide, sign, branch = scu_meas.overlap_continued_branch(
                walker_new, roots_old, branch, trial
            )
        else:  # as the mixed-estimator block continues the estimator's roots
            stored, guide, sign = scu.overlap_continued(walker_new, roots_old, trial)
            roots = all_principal_roots(stored, trial)
            branch = jnp.where(jnp.real(roots / branch) < 0.0, -roots, roots)
        guide_sign *= float(sign)
        flipped += guide_sign < 0
        ratios = scu_meas._all_walker_terms(sc_all.BranchedWalkers(stored, branch), trial)[-1]
        estimator = reference_overlap_all(stored, trial) / guide_sign * ratios[kind]
        assert abs(complex(estimator) / complex(guide) - 1) < 1e-10
    assert flipped > 0  # the loop exercises the sign


def test_step_uses_the_continued_walker_and_overlap():
    """The propagation step takes both outputs of ``MeasOps.overlap_continued``."""
    from trot.prop.afqmc import make_prop_ops
    from trot.prop.types import QmcParams

    norb, nocc, nvir = 6, (2, 1), (4, 4)
    sys = System(norb=norb, nelec=nocc, walker_kind="unrestricted")
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(9), norb=norb, n_chol=5)
    trial = make_sc_uccsd_trial_data(_random_u_data(4, norb, nocc, nvir), sys, kind="sc_ccsd")
    meas = make_sc_uccsd_meas_ops(sys, mixed_precision=False)
    calls = []

    def spy(walker_new, roots_old, trial_data):
        calls.append(1)
        walker, value, sign = scu.overlap_continued(walker_new, roots_old, trial_data)
        return (walker[0].at[:, 0].multiply(-1.0), walker[1]), -value, -sign

    meas = replace(meas, overlap_continued=spy)
    params = QmcParams(n_walkers=4, n_prop_steps=1, seed=1, n_eql_blocks=0, n_blocks=1)
    prop = make_prop_ops(ham.basis, sys.walker_kind)
    ctx = meas.build_meas_ctx(ham, trial)
    state = prop.init_prop_state(
        sys=sys,
        ham_data=ham,
        trial_ops=scu.make_sc_uccsd_trial_ops(sys),
        trial_data=trial,
        meas_ops=meas,
        params=params,
        meas_ctx=ctx,
    )
    prop_ctx = prop.build_prop_ctx(ham, scu.get_rdm1(trial), params)
    new = prop.step(
        state,
        params=params,
        ham_data=ham,
        trial_data=trial,
        trial_ops=scu.make_sc_uccsd_trial_ops(sys),
        meas_ops=meas,
        meas_ctx=ctx,
        prop_ctx=prop_ctx,
    )
    assert calls
    stored = jax.vmap(scu.overlap, in_axes=(0, None))(new.walkers, trial)
    assert jnp.allclose(new.overlaps, stored, rtol=1e-10, atol=0.0)
    assert new.guide_sign is None  # tracked only when the state carries it
    tracked = prop.step(
        state._replace(guide_sign=jnp.ones(4)),
        params=params,
        ham_data=ham,
        trial_data=trial,
        trial_ops=scu.make_sc_uccsd_trial_ops(sys),
        meas_ops=meas,
        meas_ctx=ctx,
        prop_ctx=prop_ctx,
    )
    assert tracked.guide_sign.shape == (4,) and jnp.all(jnp.abs(tracked.guide_sign) == 1.0)


@pytest.fixture(scope="module")
def oh_uccsd():
    from pyscf import cc, gto, scf

    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="6-31g", spin=1, verbose=0)
    mf = scf.UHF(mol).run()
    mycc = cc.UCCSD(mf)
    mycc.frozen = 1
    mycc.run()
    return mycc


def _u_mode_trial(data, sys, kind, **options):
    options = options or {"threshold": 0.0}
    t2 = [data["t2" + block] for block in ("aa", "ab", "bb")]
    records = []
    for family in scu.channel_families(kind):
        modes = scu.factorize_sc_uccsd_modes(*t2, family=family, **dict(options))
        records.append(
            {
                "mo_coeff_b": data["mo_coeff_b"],
                "t1a": data["t1a"],
                "t1b": data["t1b"],
                "eigenvalues": modes.eigenvalues,
                "modes": modes.modes,
            }
        )
    return scu.make_sc_uccsd_mode_trial_data(records, sys, kind=kind, mixed_precision=False)


@pytest.mark.parametrize("kind", SC_CCSD_KINDS)
@pytest.mark.parametrize("walker_kind", ["restricted", "unrestricted"])
def test_full_rank_unrestricted_modes_match_dense_trial(kind, walker_kind):
    norb, nocc, nvir, nchol = 8, (3, 2), (4, 5), 9
    sys = System(norb=norb, nelec=nocc, walker_kind=walker_kind)
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(4), norb=norb, n_chol=nchol)
    data = _random_u_data(7, norb, nocc, nvir)
    dense = make_sc_uccsd_trial_data(data, sys, kind=kind)
    modes = _u_mode_trial(data, sys, kind)
    assert modes.mode_ranks == (22, 22)
    meas = make_sc_uccsd_meas_ops(sys, mixed_precision=False)
    walker = _walker(16, norb, nocc, walker_kind)
    values = []
    for trial in (dense, modes):
        ctx = meas.build_meas_ctx(ham, trial)
        values.append(
            (
                scu.overlap(walker, trial),
                meas.require_kernel(k_force_bias)(walker, ham, ctx, trial),
                meas.require_kernel(k_energy)(walker, ham, ctx, trial),
            )
        )
    (o_d, fb_d, e_d), (o_m, fb_m, e_m) = values
    assert abs(o_m / o_d - 1) < 1e-12
    assert jnp.allclose(fb_m, fb_d, rtol=1e-10, atol=1e-10)
    assert abs(e_m - e_d) < 1e-10


def _u_sampling_inputs(kind, *, nw=6, nchol=12):
    norb, nocc, nvir = 8, (3, 2), (4, 5)
    sys = System(norb=norb, nelec=nocc, walker_kind="unrestricted")
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(61), norb=norb, n_chol=nchol)
    trial = _u_mode_trial(_random_u_data(9, norb, nocc, nvir), sys, kind)
    walkers = [_walker(30 + i, norb, nocc, "unrestricted") for i in range(nw)]
    walkers = tuple(jnp.stack([w[s] for w in walkers]) for s in range(2))
    weights = jnp.asarray(np.random.default_rng(5).uniform(0.5, 1.5, nw))
    ctx = scc.build_guide_ctx(UnrestrictedModel, ham, trial, scc.make_cfg("high", False, 64))
    energies = jax.vmap(scc.energy_kernel, in_axes=(0, None, None, None))(walkers, ham, ctx, trial)
    return ham, trial, walkers, weights, energies


def _mean_and_error(samples):
    samples = np.asarray(samples)
    return samples.mean(axis=0), samples.std(axis=0, ddof=1) / np.sqrt(samples.shape[0])


@pytest.mark.parametrize("kind", ["sc_ccsd", "sc_ccsd_ns_ss"])
def test_unrestricted_guide_and_estimator_samplers(kind):
    """Exact Cholesky head reproduces the deterministic energy; the sampled tail is unbiased."""
    from trot.meas.cisd_modes import CisdModePairSamplingCfg
    from trot.meas.ptccsd_modes import PtccsdModePairSamplingCfg

    ham, trial, walkers, weights, energies = _u_sampling_inputs(kind)
    nchol = ham.chol.shape[0]
    cfg = scc.make_cfg("high", False, 64)
    exact = float(jnp.sum(weights * jnp.real(energies)) / jnp.sum(weights))

    def guide(sampling, keys):
        ctx = scc.build_guide_ctx(UnrestrictedModel, ham, trial, cfg, energy_sampling=sampling)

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
    assert np.allclose(guide(full, jax.random.split(jax.random.PRNGKey(0), 2)), exact, atol=1e-11)
    tail = CisdModePairSamplingCfg(
        chol_head_size=3,
        pair_sample_size=16,
        rank_head_by_guide=True,
        walker_guide_policy="head_rms",
    )
    mean, error = _mean_and_error(guide(tail, jax.random.split(jax.random.PRNGKey(1), 400)))
    assert error > 0 and abs(mean - exact) < 5 * error, (mean, exact, error)

    candidate = weights * jnp.exp(0.3j * jnp.arange(weights.shape[0]))
    target = jnp.sum(candidate * (energies - ham.h0))

    def estimator(sampling, keys):
        ctx = scc.build_estimator_ctx(
            UnrestrictedModel, ham, trial, cfg, component_sampling=sampling
        )

        def one(key):
            out = scc.pair_sampled_block_components(walkers, candidate, key, 2, ham, ctx, trial)
            return out.weight, out.numerator

        return jax.jit(jax.vmap(one))(keys)

    weight, numerator = estimator(
        PtccsdModePairSamplingCfg(chol_head_size=nchol, pair_sample_size=4),
        jax.random.split(jax.random.PRNGKey(0), 2),
    )
    assert np.allclose(weight, jnp.sum(candidate), atol=1e-12)
    assert np.allclose(numerator[:, 2], target, atol=1e-11)
    _, numerator = estimator(
        PtccsdModePairSamplingCfg(chol_head_size=3, pair_sample_size=16, rank_head_by_guide=True),
        jax.random.split(jax.random.PRNGKey(2), 400),
    )
    for part in (np.real, np.imag):
        mean, error = _mean_and_error(part(np.asarray(numerator[:, 2])))
        assert error > 0 and abs(mean - float(part(target))) < 5 * error


@pytest.mark.parametrize("walker_kind", ["restricted", "unrestricted"])
def test_reconfiguration_payload_follows_the_copies(walker_kind):
    from trot import walkers as wk

    n = 7
    rng = np.random.default_rng(3)
    base = jnp.asarray(rng.normal(size=(n, 4, 2)) + 0j)
    walkers = base if walker_kind == "restricted" else (base, base[..., :1])
    payload = jnp.arange(n, dtype=jnp.float64)[:, None] * jnp.ones((n, 3))
    weights = jnp.asarray(rng.uniform(0.1, 2.0, n))
    w_new, weights_new, payload_new = wk.stochastic_reconfiguration(
        walkers, weights, 0.37, walker_kind, payload=payload
    )
    w_plain, weights_plain = wk.stochastic_reconfiguration(walkers, weights, 0.37, walker_kind)
    first = w_new if walker_kind == "restricted" else w_new[0]
    plain = w_plain if walker_kind == "restricted" else w_plain[0]
    assert jnp.array_equal(first, plain) and jnp.array_equal(weights_new, weights_plain)
    parents = payload_new[:, 0].astype(int)
    assert jnp.array_equal(first, base[parents])


def test_staged_uccsd_guides_estimators_and_modes(oh_uccsd, tmp_path):
    import h5py

    from trot.setup import setup
    from trot.staging import stage
    from trot.trial.builders import make_estimator, make_guide
    from trot.trial.sc_uccsd import ScUccsdModeTrial, ScUccsdTrial

    staged = stage(oh_uccsd)
    ham = staged.ham
    ham_data = HamChol(jnp.asarray(ham.h0), jnp.asarray(ham.h1), jnp.asarray(ham.chol))
    walker = _walker(15, ham.norb, ham.nelec, "restricted")
    exact = CcModeConfig(discarded_norm_target=0.0)
    for kind in SC_CCSD_KINDS:
        energies = []
        for modes, trial_type in ((None, ScUccsdTrial), (exact, ScUccsdModeTrial)):
            guide = make_guide(staged, kind, modes=modes, mixed_precision=False)
            assert isinstance(guide.data, trial_type) and guide.data.kind == kind
            assert guide.meas_ops.overlap_continued is not None
            ctx = guide.meas_ops.build_meas_ctx(ham_data, guide.data)
            fb_ref, e_ref = _overlap_derivatives(walker, ham_data, guide.data, scu.overlap)
            fb = guide.meas_ops.require_kernel(k_force_bias)(walker, ham_data, ctx, guide.data)
            energy = guide.meas_ops.require_kernel(k_energy)(walker, ham_data, ctx, guide.data)
            assert jnp.allclose(fb, fb_ref, rtol=1e-10, atol=1e-10)
            assert jnp.allclose(energy, e_ref, rtol=1e-10, atol=1e-10), (kind, energy, e_ref)
            energies.append(energy)
        assert abs(energies[0] - energies[1]) < 1e-10
        estimator = make_estimator(staged, kind, mixed_precision=False)
        assert isinstance(estimator.data, ScUccsdTrial)
        assert estimator.ops.branch_roots is not None and estimator.kind == kind

    job = setup(staged, guide="sc_ccsd_ss", estimator="sc_ccsd_ss", mixed_precision=False)
    assert job.estimator is None and isinstance(job.trial_data, ScUccsdTrial)
    job = setup(staged, guide="sc_ccsd", estimator="sc_ccsd_ns", mixed_precision=False)
    assert job.estimator is not None and job.estimator.ops.branch_roots is not None

    path = tmp_path / "oh.h5"
    compressed = stage(
        oh_uccsd, cache=path, guide="sc_ccsd_ss", estimator="sc_ccsd", compression=0.05
    )
    with h5py.File(path, "r") as handle:
        derived = sorted(key.split("_modes_")[0] for key in handle["trial/derived"])
    assert derived == ["sc_uos", "sc_uss"]
    assert {m.metadata["representation"] for m in compressed.prepared_modes.values()} == {
        "sc_uss_modes",
        "sc_uos_modes",
    }
    job = setup(path, guide="sc_ccsd_ss", estimator="sc_ccsd")
    assert isinstance(job.trial_data, ScUccsdModeTrial) and len(job.trial_data.modes) == 2
    assert job.estimator is not None and isinstance(job.estimator.data, ScUccsdModeTrial)
    assert job.estimator.ops.block_components and job.estimator.ops.retune_block_components
    same = setup(path, guide="sc_ccsd_ns_ss", estimator="sc_ccsd_ns_ss")
    assert (
        same.estimator is None and same.meas_ops.block_energy and same.meas_ops.retune_block_energy
    )


@pytest.mark.parametrize(
    "guide,estimator,walker_kind,options",
    [
        ("sc_ccsd", None, None, {}),
        ("sc_ccsd_ns_ss", None, "unrestricted", {}),
        ("sc_ccsd_ss", "ptccsd", None, {}),
        (None, "sc_ccsd_ns", None, {}),
        ("sc_ccsd", "sc_ccsd_ss", "unrestricted", {}),
        ("sc_ccsd_ns", None, None, {"pair_sampling": True}),
        (None, "sc_ccsd_ns_ss", None, {"pair_sampling": True}),
        # The single-kind estimator's retune with tuple walkers and continued roots.
        ("sc_ccsd", "sc_ccsd_ns", "unrestricted", {"pair_sampling": True}),
    ],
)
def test_afqmc_runs_with_unrestricted_sc_ccsd_roles(
    oh_uccsd, guide, estimator, walker_kind, options
):
    from trot.afqmc import Afqmc

    af = Afqmc(
        oh_uccsd,
        guide=guide,
        estimator=estimator,
        n_walkers=8,
        n_blocks=4,
        n_eql_blocks=2,
        seed=3,
        **options,
    )
    af.mixed_precision = False
    af.walker_kind = walker_kind
    energy, _ = af.kernel()
    job = af.job
    assert job is not None
    assert job.sys.walker_kind == (walker_kind or "restricted")
    if guide is not None:
        assert job.guide_kind == guide and job.meas_ops.overlap_continued is not None
    if estimator is None:
        assert job.estimator is None
        assert (job.meas_ops.block_energy is not None) == bool(options)
    else:
        assert job.estimator is not None and job.estimator.kind == estimator
        if estimator != "ptccsd":
            assert job.estimator.ops.branch_roots is not None
            assert (job.estimator.ops.block_components is not None) == bool(options)
    assert np.isfinite(energy) and abs(energy - oh_uccsd.e_tot) < 0.1


@pytest.mark.parametrize("kind", ["sc_ccsd", "sc_ccsd_ns_ss"])
def test_chunked_unrestricted_modes_equal_unchunked(kind):
    norb, nocc, nvir, nchol = 8, (3, 2), (4, 5), 9
    sys = System(norb=norb, nelec=nocc, walker_kind="unrestricted")
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(4), norb=norb, n_chol=nchol)
    trial = _u_mode_trial(_random_u_data(7, norb, nocc, nvir), sys, kind)
    chunked = replace(trial, n_mode_chunks=5)  # rank 22 does not divide evenly
    meas = make_sc_uccsd_meas_ops(sys, mixed_precision=False)
    walker = _walker(16, norb, nocc, "unrestricted")
    values = []
    for t in (trial, chunked):
        ctx = meas.build_meas_ctx(ham, t)
        values.append(
            [meas.require_kernel(k)(walker, ham, ctx, t) for k in (k_force_bias, k_energy)]
        )
    assert jnp.allclose(values[0][0], values[1][0], rtol=1e-12, atol=1e-12)
    assert abs(values[0][1] - values[1][1]) < 1e-12


def test_estimator_reuses_guide_tensors_only_for_the_same_reference():
    from trot.meas.sc_common import ScGuideCtx
    from trot.meas.sc_uccsd import make_sc_uccsd_estimator_ops

    norb, nocc, nvir, nchol = 8, (3, 2), (4, 5), 9
    sys = System(norb=norb, nelec=nocc, walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(4), norb=norb, n_chol=nchol)
    data = _random_u_data(7, norb, nocc, nvir)
    guide = make_sc_uccsd_trial_data(data, sys, kind="sc_ccsd")
    same = make_sc_uccsd_trial_data(data, sys, kind="sc_ccsd_ns_ss")
    other = make_sc_uccsd_trial_data(_random_u_data(8, norb, nocc, nvir), sys, kind="sc_ccsd")
    guide_ctx = make_sc_uccsd_meas_ops(sys, mixed_precision=False).build_meas_ctx(ham, guide)
    assert isinstance(guide_ctx, ScGuideCtx)
    ops = make_sc_uccsd_estimator_ops(sys, mixed_precision=False)
    from_guide = ops.build_estimator_ctx_from_guide
    assert from_guide is not None
    shared = from_guide(ham, same, guide, guide_ctx)
    separate = from_guide(ham, other, guide, guide_ctx)
    assert all(a is b for a, b in zip(shared.tensors, guide_ctx.tensors))
    assert not any(a is b for a, b in zip(separate.tensors, guide_ctx.tensors))
    fresh = ops.build_estimator_ctx(ham, same)
    walker = _walker(17, norb, nocc, "restricted")
    e_shared = ops.components(walker, ham, shared, same)
    e_fresh = ops.components(walker, ham, fresh, same)
    assert jnp.allclose(e_shared, e_fresh, rtol=1e-12, atol=1e-12)


def test_from_staged_compressed_roles_run_in_mixed_precision(oh_uccsd, tmp_path):
    from trot.afqmc import Afqmc
    from trot.staging import stage
    from trot.trial.sc_uccsd import ScUccsdModeTrial

    path = tmp_path / "oh.h5"
    stage(oh_uccsd, cache=path, guide="sc_ccsd_ss", estimator="sc_ccsd", compression=0.05)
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
    assert isinstance(job.trial_data, ScUccsdModeTrial)
    assert job.trial_data.modes[0].dtype == jnp.float32
    assert job.meas_ops.overlap_continued is not None
    assert job.estimator is not None and isinstance(job.estimator.data, ScUccsdModeTrial)
    assert job.estimator.ops.branch_roots is not None
    assert job.estimator.ops.block_components is not None
    assert np.isfinite(energy) and abs(energy - oh_uccsd.e_tot) < 0.1


def test_measured_guide_energy_with_an_unrestricted_sc_estimator(oh_uccsd):
    from trot.afqmc import Afqmc
    from trot.driver import MixedEstimatorQmcResult

    af = Afqmc(
        oh_uccsd,
        guide="sc_ccsd",
        estimator="sc_ccsd_ns_ss",
        measure_guide_energy=True,
        n_walkers=8,
        n_blocks=4,
        n_eql_blocks=2,
        seed=3,
    )
    af.mixed_precision = False
    energy, _ = af.kernel()
    result = af.qmc_result
    assert isinstance(result, MixedEstimatorQmcResult) and result.guide_energy_label == "Guide"
    guide_energy = float(result.guide_mean_energy)
    assert np.isfinite(energy) and abs(energy - oh_uccsd.e_tot) < 0.1
    assert np.isfinite(guide_energy) and abs(guide_energy - oh_uccsd.e_tot) < 0.1


def test_prop_state_npz_round_trip_keeps_the_branch(tmp_path):
    from trot.prop.blocks import dump_prop_state_npz, load_prop_state_npz
    from trot.prop.types import PropState

    rng = np.random.default_rng(0)
    nw, norb = 5, 6

    def complex_array(*shape):
        return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))

    state = PropState(
        walkers=(complex_array(nw, norb, 3), complex_array(nw, norb, 2)),
        weights=jnp.asarray(rng.uniform(size=nw)),
        overlaps=complex_array(nw),
        rng_key=jax.random.PRNGKey(0),
        pop_control_ene_shift=jnp.asarray(-75.4),
        e_estimate=jnp.asarray(-75.4),
        node_encounters=jnp.asarray(0),
        branch=complex_array(nw, 4),
    )
    for name, saved in (("branch.npz", state), ("plain.npz", state._replace(branch=None))):
        dump_prop_state_npz(saved, tmp_path / name)
        loaded = load_prop_state_npz(tmp_path / name)
        for a, b in zip(loaded.walkers, saved.walkers):
            assert jnp.array_equal(a, b)
        assert jnp.array_equal(loaded.weights, saved.weights)
        if saved.branch is None:
            assert loaded.branch is None
        else:
            assert loaded.branch is not None and jnp.array_equal(loaded.branch, saved.branch)


# ---------------------------------------------------------------------------
# All four kinds from one estimator, for any SC-CCSD guide
# ---------------------------------------------------------------------------

_ALL_DIMS = (8, (3, 2), (4, 5), 9)  # norb, nocc, nvir, nchol


@pytest.mark.parametrize("walker_kind", ["restricted", "unrestricted"])
@pytest.mark.parametrize("representation", ["dense", "modes", "truncated"])
def test_all_kind_estimator_reproduces_each_unrestricted_kind(representation, walker_kind):
    norb, nocc, nvir, nchol = _ALL_DIMS
    sys = System(norb=norb, nelec=nocc, walker_kind=walker_kind)
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(4), norb=norb, n_chol=nchol)
    data = _random_u_data(7, norb, nocc, nvir)

    def trial(kind):
        if representation == "dense":
            return make_sc_uccsd_trial_data(data, sys, kind=kind)
        if representation == "truncated":
            return _u_mode_trial(data, sys, kind, discarded_norm_target=0.3)
        return _u_mode_trial(data, sys, kind)

    stored = trial("sc_ccsd_ns_ss")
    if representation == "truncated":
        assert isinstance(stored, scu.ScUccsdModeTrial)
        assert all(rank < 22 for rank in stored.mode_ranks)
    ops = make_sc_uccsd_all_estimator_ops(sys, mixed_precision=False)
    ctx = ops.build_estimator_ctx(ham, stored)
    meas = make_sc_uccsd_meas_ops(sys, mixed_precision=False)
    for seed in (16, 17):
        walker = _walker(seed, norb, nocc, walker_kind)
        components = ops.components(walker, ham, ctx, stored)
        energies = sc_all.kind_energies(ham.h0, components)
        reference = reference_overlap_all(walker, stored)
        for index, kind in enumerate(SC_CCSD_KINDS):
            single = trial(kind)
            single_ctx = meas.build_meas_ctx(ham, single)
            energy = meas.require_kernel(k_energy)(walker, ham, single_ctx, single)
            assert abs(energies[index] - energy) < 1e-10, (kind, energies[index], energy)
            assert abs(components[2 * index] * reference / scu.overlap(walker, single) - 1) < 1e-12


def test_all_kind_ratios_take_the_continued_roots():
    """Continued roots enter only their own kinds' ratios; energies do not depend on them."""
    norb, nocc, nvir, nchol = _ALL_DIMS
    sys = System(norb=norb, nelec=nocc, walker_kind="unrestricted")
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(4), norb=norb, n_chol=nchol)
    stored = _u_mode_trial(_random_u_data(7, norb, nocc, nvir), sys, "sc_ccsd_ns_ss")
    ops = make_sc_uccsd_all_estimator_ops(sys, mixed_precision=False)
    roots_fn = ops.branch_roots
    assert isinstance(roots_fn, partial) and roots_fn.func is all_principal_roots
    assert ops.branch_walkers is sc_all.with_branch
    ctx = ops.build_estimator_ctx(ham, stored)
    walker = _walker(16, norb, nocc, "unrestricted")
    principal = all_principal_roots(walker, stored)
    assert principal.shape == (2 * len(sc_all.SLOTS),)
    signs = jnp.asarray([1, -1, 1, 1, -1, -1, 1, 1, 1, -1, 1, 1], dtype=jnp.float64)
    plain = ops.components(walker, ham, ctx, stored)
    branched = ops.components(sc_all.BranchedWalkers(walker, principal * signs), ham, ctx, stored)
    for index in range(sc_all.N_KINDS):
        flip = 1.0
        for i, slot in enumerate(sc_all.SLOTS):
            if slot.kind == index:
                flip *= float(signs[2 * i] * signs[2 * i + 1])
        pair = slice(2 * index, 2 * index + 2)
        assert jnp.allclose(branched[pair], flip * plain[pair], rtol=1e-13, atol=1e-13)
    assert jnp.allclose(
        sc_all.kind_energies(ham.h0, branched), sc_all.kind_energies(ham.h0, plain), atol=1e-12
    )


def test_all_kind_unrestricted_pair_sampler_is_unbiased():
    norb, nocc, nvir, nchol = 8, (3, 2), (4, 5), 12
    sys = System(norb=norb, nelec=nocc, walker_kind="unrestricted")
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(61), norb=norb, n_chol=nchol)
    stored = _u_mode_trial(_random_u_data(9, norb, nocc, nvir), sys, "sc_ccsd_ns_ss")
    nw = 6
    walkers = [_walker(30 + i, norb, nocc, "unrestricted") for i in range(nw)]
    walkers = tuple(jnp.stack([w[s] for w in walkers]) for s in range(2))
    roots = jax.vmap(all_principal_roots, in_axes=(0, None))(walkers, stored)
    flips = jnp.where(jnp.arange(roots.size).reshape(roots.shape) % 5 == 0, -1.0, 1.0)
    branched = sc_all.BranchedWalkers(walkers, roots * flips)
    weights = jnp.asarray(np.random.default_rng(5).uniform(0.5, 1.5, nw))
    candidate = weights * jnp.exp(0.3j * jnp.arange(nw))
    cfg = scc.make_cfg("high", False, 64)
    exact_ctx = scc.build_estimator_ctx(UnrestrictedAllModel, ham, stored, cfg)
    components = jax.vmap(sc_all.components_kernel, in_axes=(0, None, None, None))(
        branched, ham, exact_ctx, stored
    )
    target = jnp.sum(candidate[:, None] * components, axis=0)

    def sampled(sampling, keys):
        ctx = scc.build_estimator_ctx(
            UnrestrictedAllModel, ham, stored, cfg, component_sampling=sampling
        )

        def one(key):
            out = sc_all.sample_block_components(branched, candidate, key, 2, ham, ctx, stored)
            return out.weight, out.numerator

        return jax.jit(jax.vmap(one))(keys)

    weight, numerator = sampled(
        PtccsdModePairSamplingCfg(chol_head_size=nchol, pair_sample_size=4),
        jax.random.split(jax.random.PRNGKey(0), 2),
    )
    assert np.allclose(weight, jnp.sum(candidate), atol=1e-12)
    assert np.allclose(numerator, target[None, :], atol=1e-11)
    sampling = PtccsdModePairSamplingCfg(
        chol_head_size=3,
        pair_sample_size=16,
        rank_head_by_guide=True,
        walker_guide_policy="head_rms",
    )
    _, numerator = sampled(sampling, jax.random.split(jax.random.PRNGKey(2), 400))
    exact = _walker_only_components(numerator.shape[1])
    for column in range(numerator.shape[1]):
        for part in (np.real, np.imag):
            values = part(np.asarray(numerator[:, column]))
            expected = float(part(target[column]))
            if column in exact:
                assert np.allclose(values, expected, atol=1e-11), column
                continue
            mean, error = _mean_and_error(values)
            assert error > 0 and abs(mean - expected) < 5 * error, column


@pytest.mark.parametrize(
    "guide,walker_kind,options",
    [
        ("sc_ccsd", None, {}),
        ("sc_ccsd_ns_ss", "unrestricted", {}),
        ("sc_ccsd_ns", "unrestricted", {}),
        ("sc_ccsd_ss", None, {"pair_sampling": True}),
        ("sc_ccsd_ns_ss", "unrestricted", {"pair_sampling": True}),
    ],
)
def test_afqmc_any_unrestricted_sc_guide_measures_all_four_kinds(
    oh_uccsd, guide, walker_kind, options
):
    from trot.afqmc import Afqmc
    from trot.driver import MixedEstimatorQmcResult

    af = Afqmc(
        oh_uccsd,
        guide=guide,
        estimator="sc_ccsd_all",
        n_walkers=8,
        n_blocks=4,
        n_eql_blocks=2,
        seed=3,
        **options,
    )
    af.mixed_precision = False
    af.walker_kind = walker_kind
    energy, _ = af.kernel()
    job, result = af.job, af.qmc_result
    assert job is not None and job.estimator is not None
    assert job.estimator.ops.branch_walkers is sc_all.with_branch
    assert job.meas_ops.overlap_continued is not None
    assert isinstance(result, MixedEstimatorQmcResult)
    kinds = sc_all.kind_results(result, float(np.asarray(job.ham_data.h0)))
    assert abs(kinds[guide].mean_energy_ha - energy) < 1e-10
    for value in kinds.values():
        assert np.isfinite(value.mean_energy_ha)
        assert abs(value.mean_energy_ha - oh_uccsd.e_tot) < 0.1


@pytest.mark.parametrize("kind", SC_CCSD_KINDS)
@pytest.mark.parametrize("walker_kind", ["restricted", "unrestricted"])
@pytest.mark.parametrize("representation", ["dense", "modes"])
def test_guide_step_continues_the_all_kind_roots(kind, walker_kind, representation):
    from trot.meas import sc_uccsd as scu_meas

    norb, nocc, nvir = 8, (3, 2), (4, 5)
    sys = System(norb=norb, nelec=nocc, walker_kind=walker_kind)
    data = _random_u_data(7, norb, nocc, nvir)
    if representation == "dense":
        build = partial(make_sc_uccsd_trial_data, data, sys)
    else:
        build = partial(_u_mode_trial, data, sys)
    guide, estimator = build(kind=kind), build(kind="sc_ccsd_ns_ss")
    step = scu_meas.guide_branch(estimator, guide)
    assert step is scu_meas.overlap_continued_branch
    w_old, w_new = (_walker(seed, norb, nocc, walker_kind) for seed in (11, 12))
    roots_old = scu.overlap_factors(w_old, guide)[1]
    # A non-principal estimator branch: every continued root flips with it.
    branch_old = -all_principal_roots(w_old, estimator)
    walker, overlap_new, sign, branch = scu_meas.overlap_continued_branch(
        w_new, roots_old, branch_old, guide
    )
    walker_ref, overlap_ref, sign_ref = scu.overlap_continued(w_new, roots_old, guide)
    assert sign == sign_ref
    principal = all_principal_roots(w_new, estimator)
    branch_ref = jnp.where(jnp.real(principal / branch_old) < 0.0, -principal, principal)
    for a, b in zip(jax.tree.leaves(walker), jax.tree.leaves(walker_ref)):
        assert jnp.array_equal(a, b)
    assert abs(overlap_new / overlap_ref - 1) < 1e-12
    assert jnp.allclose(branch, branch_ref, rtol=1e-12, atol=0.0)
    assert jnp.allclose(branch, -principal, rtol=1e-12, atol=0.0)
    # Other amplitudes or another reference do not form the estimator's roots.
    other = _random_u_data(8, norb, nocc, nvir)
    assert scu_meas.guide_branch(estimator, make_sc_uccsd_trial_data(other, sys, kind=kind)) is None
    moved = dict(data, mo_coeff_b=_random_u_data(9, norb, nocc, nvir)["mo_coeff_b"])
    assert scu_meas.guide_branch(estimator, make_sc_uccsd_trial_data(moved, sys, kind=kind)) is None


@pytest.mark.parametrize(
    "guide,walker_kind", [("sc_ccsd", None), ("sc_ccsd_ns_ss", "unrestricted")]
)
def test_guide_continued_estimator_roots_match_the_block_continuation(
    oh_uccsd, guide, walker_kind, monkeypatch
):
    from trot.afqmc import Afqmc
    from trot.meas import sc_uccsd as scu_meas

    original = scu_meas.guide_branch
    shared_steps = []

    def run(share):
        def link(estimator_data, guide_data):
            assert original(estimator_data, guide_data) is scu_meas.overlap_continued_branch
            if not share:
                return None

            def counted(*args):
                shared_steps.append(1)
                return scu_meas.overlap_continued_branch(*args)

            return counted

        monkeypatch.setattr(scu_meas, "guide_branch", link)
        af = Afqmc(
            oh_uccsd,
            guide=guide,
            estimator="sc_ccsd_all",
            n_walkers=8,
            n_blocks=4,
            n_eql_blocks=2,
            seed=3,
        )
        af.mixed_precision = False
        af.walker_kind = walker_kind
        af.kernel()
        return sc_all.kind_results(af.qmc_result, float(np.asarray(af.job.ham_data.h0)))

    separate = run(False)
    assert not shared_steps
    shared = run(True)
    assert shared_steps
    for kind in SC_CCSD_KINDS:
        assert abs(shared[kind].mean_energy_ha - separate[kind].mean_energy_ha) < 1e-9, kind


@pytest.mark.parametrize("walker_kind", ["restricted", "unrestricted"])
def test_all_kind_estimator_measures_unrestricted_pt2ccsd(walker_kind):
    """PT2CCSD's columns: theta and electronic_0 as the dense PT-UCCSD estimator, and h_t
    from exact derivatives of the PT2CCSD overlap ``<phi|Phi'> (1 + theta)``."""
    from trot.meas.ptuccsd import make_ptuccsd_estimator_ops
    from trot.trial.ptuccsd import make_ptuccsd_trial_data

    norb, nocc, nchol = 8, (3, 2), 9
    nvir = (norb - nocc[0], norb - nocc[1])
    sys = System(norb=norb, nelec=nocc, walker_kind=walker_kind)
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(4), norb=norb, n_chol=nchol)
    data = _random_u_data(7, norb, nocc, nvir)
    stored = make_sc_uccsd_trial_data(data, sys, kind="sc_ccsd_ns_ss")
    pt_trial = make_ptuccsd_trial_data(dict(data, t2_layout="iajb"), sys)
    ops = make_sc_uccsd_all_estimator_ops(sys, mixed_precision=False)
    pt_ops = make_ptuccsd_estimator_ops(sys, mixed_precision=False)
    ctx, pt_ctx = ops.build_estimator_ctx(ham, stored), pt_ops.build_estimator_ctx(ham, pt_trial)

    def pt_overlap(walker, trial):
        theta = pt_ops.components(walker, ham, pt_ctx, trial)[0]
        return pt_ops.reference_overlap(walker, trial) * (1.0 + theta)

    first = 2 * sc_all.N_KINDS
    for seed in (11, 12):
        walker = _walker(seed, norb, nocc, walker_kind)
        reference = ops.reference_overlap(walker, stored)
        assert abs(pt_ops.reference_overlap(walker, pt_trial) / reference - 1) < 1e-12
        values = ops.components(walker, ham, ctx, stored)
        theta, electronic_0, _ = pt_ops.components(walker, ham, pt_ctx, pt_trial)
        _, local = _overlap_derivatives(walker, ham, pt_trial, pt_overlap)
        h_t = (1.0 + theta) * (local - ham.h0) - electronic_0
        assert values[first] == 1.0
        expected = jnp.stack([theta, electronic_0, h_t])
        assert jnp.allclose(values[first + 1 :], expected, rtol=1e-10, atol=1e-10)


def _ucisd_record(data, sys):
    """UCISD coefficients of the same amplitudes: ``c1 = t1``, ``c2 = t2 + t1 t1``."""
    t1a, t1b = data["t1a"], data["t1b"]

    def same(t1):
        return np.einsum("ia,jb->iajb", t1, t1) - np.einsum("ib,ja->iajb", t1, t1)

    return {
        "mo_coeff_a": np.eye(sys.norb),
        "mo_coeff_b": data["mo_coeff_b"],
        "c1a": t1a,
        "c1b": t1b,
        "ci2aa": data["t2aa"] + same(t1a),
        "ci2ab": data["t2ab"] + np.einsum("ia,jb->iajb", t1a, t1b),
        "ci2bb": data["t2bb"] + same(t1b),
    }


def _ucisd_trial(data, sys):
    """The UCISD mode trial (every mode kept) of the same amplitudes."""
    from trot.trial.ucisd_modes import factorize_ucisd_k_modes, make_ucisd_mode_trial_data

    record = _ucisd_record(data, sys)
    ci2 = [record.pop(name) for name in ("ci2aa", "ci2ab", "ci2bb")]
    modes = factorize_ucisd_k_modes(*ci2, threshold=0.0, solver="dense")
    record.update(eigenvalues=modes.eigenvalues, modes=modes.modes)
    return make_ucisd_mode_trial_data(record, sys, mixed_precision=False)


def _ucisd_dense_trial(data, sys):
    """The dense (K) UCISD trial of the same amplitudes, as built without compression."""
    from trot.trial.ucisd import make_ucisd_k_trial_data

    return make_ucisd_k_trial_data(_ucisd_record(data, sys), sys)


def _walker_only_components(n_components):
    """Indices of the components without Cholesky terms: every ratio, and PT2CCSD's theta."""
    n_pairs = (n_components - len(sc_all.PT_COLUMNS) - 1) // 2
    return {2 * k for k in range(n_pairs)} | {2 * n_pairs, 2 * n_pairs + 1}


def _all_kind_ucisd_inputs(representation="modes"):
    norb, nocc, nchol = 8, (3, 2), 9
    nvir = (norb - nocc[0], norb - nocc[1])
    sys = System(norb=norb, nelec=nocc, walker_kind="restricted")
    ham = testing.make_random_ham_chol(jax.random.PRNGKey(4), norb=norb, n_chol=nchol)
    data = _random_u_data(7, norb, nocc, nvir)
    if representation == "dense":
        sc = make_sc_uccsd_trial_data(data, sys, kind="sc_ccsd_ns_ss")
        return sys, ham, sc_all.ScAllCisdTrial(sc, _ucisd_dense_trial(data, sys))
    sc = _u_mode_trial(data, sys, "sc_ccsd_ns_ss")
    return sys, ham, sc_all.ScAllCisdTrial(sc, _ucisd_trial(data, sys))


@pytest.mark.parametrize("representation", ["modes", "dense"])
def test_all_kind_estimator_measures_ucisd(representation):
    """The UCISD column is the UCISD estimator's; the kinds' and PT2CCSD's are unchanged."""
    from trot.meas.ucisd import make_ucisd_k_meas_ops
    from trot.meas.ucisd_modes import make_ucisd_mode_meas_ops
    from trot.trial import ucisd as ucisd_trial
    from trot.trial import ucisd_modes as ucisd_mode_trial

    sys, ham, trial = _all_kind_ucisd_inputs(representation)
    norb, nocc = sys.norb, sys.nelec
    ops = make_sc_uccsd_all_estimator_ops(sys, mixed_precision=False, cisd=True)
    plain = make_sc_uccsd_all_estimator_ops(sys, mixed_precision=False)
    assert ops.component_names == sc_all.component_names(cisd=True)
    if representation == "dense":
        cisd_ops, ucisd_overlap = (
            make_ucisd_k_meas_ops(sys, mixed_precision=False),
            ucisd_trial.overlap_r,
        )
    else:
        cisd_ops = make_ucisd_mode_meas_ops(sys, mixed_precision=False)
        ucisd_overlap = ucisd_mode_trial.overlap_r
    ctx, plain_ctx = ops.build_estimator_ctx(ham, trial), plain.build_estimator_ctx(ham, trial.sc)
    cisd_ctx = cisd_ops.build_meas_ctx(ham, trial.cisd)
    energy = cisd_ops.require_kernel(k_energy)
    n = 2 * sc_all.N_KINDS
    for seed in (11, 12):
        walker = _walker(seed, norb, nocc, "restricted")
        values = ops.components(walker, ham, ctx, trial)
        reference = plain.components(walker, ham, plain_ctx, trial.sc)
        ratio = ucisd_overlap(walker, trial.cisd) / plain.reference_overlap(walker, trial.sc)
        local = energy(walker, ham, cisd_ctx, trial.cisd)
        assert ops.reference_overlap(walker, trial) == plain.reference_overlap(walker, trial.sc)
        assert jnp.allclose(values[:n], reference[:n], rtol=1e-12, atol=1e-12)
        assert jnp.allclose(values[n + 2 :], reference[n:], rtol=1e-12, atol=1e-12)
        expected = jnp.stack([ratio, ratio * (local - ham.h0)])
        assert jnp.allclose(values[n : n + 2], expected, rtol=1e-10, atol=1e-10)
        energies = sc_all.kind_energies(ham.h0, values)
        assert abs(energies[sc_all.estimates(cisd=True).index("cisd")] - local) < 1e-10


def test_all_kind_ucisd_pair_sampler_is_unbiased():
    """With the UCISD column, a full head is exact and a sampled tail is unbiased."""
    sys, ham, trial = _all_kind_ucisd_inputs()
    nw = 6
    walkers = jnp.stack([_walker(30 + i, sys.norb, sys.nelec, "restricted") for i in range(nw)])
    roots = jax.vmap(all_principal_roots, in_axes=(0, None))(walkers, trial.sc)
    flips = jnp.where(jnp.arange(roots.size).reshape(roots.shape) % 5 == 0, -1.0, 1.0)
    branched = sc_all.BranchedWalkers(walkers, roots * flips)
    weights = jnp.asarray(np.random.default_rng(5).uniform(0.5, 1.5, nw))
    candidate = weights * jnp.exp(0.3j * jnp.arange(nw))
    cfg = scc.make_cfg("high", False, 64)
    model = UnrestrictedAllCisdModel
    exact_ctx = scc.build_estimator_ctx(model, ham, trial, cfg)
    components = jax.vmap(sc_all.components_kernel, in_axes=(0, None, None, None))(
        branched, ham, exact_ctx, trial
    )
    assert components.shape[1] == len(sc_all.component_names(cisd=True))
    target = jnp.sum(candidate[:, None] * components, axis=0)

    def sampled(sampling, keys):
        ctx = scc.build_estimator_ctx(model, ham, trial, cfg, component_sampling=sampling)

        def one(key):
            out = sc_all.sample_block_components(branched, candidate, key, 2, ham, ctx, trial)
            return out.weight, out.numerator

        return jax.jit(jax.vmap(one))(keys)

    nchol = ham.chol.shape[0]
    weight, numerator = sampled(
        PtccsdModePairSamplingCfg(chol_head_size=nchol, pair_sample_size=4),
        jax.random.split(jax.random.PRNGKey(0), 2),
    )
    assert np.allclose(weight, jnp.sum(candidate), atol=1e-12)
    assert np.allclose(numerator, target[None, :], atol=1e-11)
    sampling = PtccsdModePairSamplingCfg(
        chol_head_size=3,
        pair_sample_size=16,
        rank_head_by_guide=True,
        walker_guide_policy="head_rms",
    )
    _, numerator = sampled(sampling, jax.random.split(jax.random.PRNGKey(2), 400))
    exact = _walker_only_components(numerator.shape[1])
    for column in range(numerator.shape[1]):
        for part in (np.real, np.imag):
            values = part(np.asarray(numerator[:, column]))
            expected = float(part(target[column]))
            if column in exact:
                assert np.allclose(values, expected, atol=1e-11), column
                continue
            mean, error = _mean_and_error(values)
            assert error > 0 and abs(mean - expected) < 5 * error, column


@pytest.mark.parametrize("guide", ["sc_ccsd_ns", "sc_ccsd_ns_ss"])
def test_staged_run_measures_six_energies(oh_uccsd, guide, tmp_path):
    """make_estimator(..., cisd=True) on a staged archive, run as the W4-17 runner does."""
    from trot.prop.types import QmcParams
    from trot.setup import setup
    from trot.staging import stage
    from trot.trial.builders import make_estimator, make_guide

    path = tmp_path / "oh.h5"
    stage(oh_uccsd, cache=path, guide=guide, estimator=sc_all.SC_CCSD_ALL, compression=0.05)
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
    job = setup(
        path,
        guide=guide_role,
        estimator=estimator,
        walker_kind="restricted",
        mixed_precision=False,
        params=params,
    )
    result = job.kernel()
    kinds = sc_all.kind_results(result, float(np.asarray(job.ham_data.h0)))
    assert tuple(kinds) == sc_all.estimates(cisd=True)
    for value in kinds.values():
        assert np.isfinite(value.mean_energy_ha)
        assert abs(value.mean_energy_ha - oh_uccsd.e_tot) < 0.1
