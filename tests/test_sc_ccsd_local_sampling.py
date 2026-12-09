"""SC-CCSD local Cholesky sampling: abstract tracing on CPU, numerical checks on GPUs."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

from dataclasses import replace
from typing import Any, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trot import walkers as wk
from trot.cc_amplitudes import thouless_reference
from trot.core.system import System
from trot.ham.chol import HamChol
from trot.meas import sc_all
from trot.meas import sc_ccsd as scm
from trot.meas import sc_common as scc
from trot.meas.cisd_modes import CisdModePairSamplingCfg
from trot.meas.pair_sampling import with_local_cholesky_sampling
from trot.meas.ptccsd_modes import PtccsdModePairSamplingCfg
from trot.sharding import plan_cholesky_layout, replicate, shard_cholesky_layout, shard_first_axis
from trot.trial.sc_ccsd import (
    factorize_sc_ccsd_modes,
    make_sc_ccsd_mode_trial_data,
    sc_ccsd_mode_families,
)
from tests.test_cholesky_pair_sampling import model_mesh

jax.config.update("jax_enable_x64", True)

NORB, NOCC, NCHOL, NW = 7, 3, 7, 12


@no_type_check
def host_inputs(kind, mixed):
    """Small real Hamiltonian, mode trial and walkers, prepared on the host."""
    rng = np.random.default_rng(509)
    h1 = rng.normal(size=(NORB, NORB))
    chol = rng.normal(size=(NCHOL, NORB, NORB))
    ham = HamChol(np.asarray(0.4), 0.1 * (h1 + h1.T), 0.1 * (chol + chol.transpose(0, 2, 1)))
    nvir = NORB - NOCC
    t2 = 0.1 * rng.normal(size=(NOCC, nvir, NOCC, nvir))
    t2 = 0.5 * (t2 + t2.transpose(2, 3, 0, 1))
    mo_t = thouless_reference(0.05 * rng.normal(size=(NOCC, nvir)))
    records = []
    for family in sc_ccsd_mode_families(kind):
        modes = factorize_sc_ccsd_modes(t2, family, threshold=0.0)
        records.append({"mo_t": mo_t, "eigenvalues": modes.eigenvalues, "modes": modes.modes})
    sys = System(norb=NORB, nelec=(NOCC, NOCC), walker_kind="restricted")
    trial = make_sc_ccsd_mode_trial_data(records, sys, kind=kind, mixed_precision=mixed)
    walkers = np.zeros((NW, NORB, NOCC), dtype=complex)
    walkers[:, :NOCC] = np.eye(NOCC)
    walkers += 0.2 * (rng.normal(size=walkers.shape) + 1j * rng.normal(size=walkers.shape))
    weights = rng.uniform(0.5, 1.5, NW)
    return ham, trial, walkers, weights


def prepare(kind, role, mixed, n_model, head_size, *, n_data=1, install=True):
    mesh = model_mesh(n_model, n_data)
    # The all-kind estimator reads a trial storing both spin channels.
    h, t, w, weights = host_inputs("sc_ccsd_ns_ss" if role == "all" else kind, mixed)
    # A non-prefix head and a nondivisible vector count exercise physical remapping.
    head = np.array([1, 4, 0, 6, 3, 5, 2])[:head_size]
    tail = np.setdiff1d(np.arange(NCHOL), head)
    p = np.arange(1, tail.size + 1, dtype=float)
    p = p / p.sum() if p.size else p
    layout = plan_cholesky_layout(NCHOL, n_model, head, tail, p)
    h = HamChol(
        replicate(h.h0, mesh),
        replicate(h.h1, mesh),
        shard_cholesky_layout(np.asarray(h.chol), mesh, layout),
    )
    t = jax.tree.map(lambda a: replicate(a, mesh), t)
    w, weights = jax.tree.map(lambda a: shard_first_axis(a, mesh), (w, weights))
    cfg = scc.make_cfg("high", mixed, 64)
    if role == "guide":
        ctx: Any = scm.build_meas_ctx(h, t, cfg)
        sampling: Any = CisdModePairSamplingCfg(
            head_size,
            17,
            head_chol_batch_size=2,
            guard_head_deviations=True,
            walker_guide_policy="head_rms",
            track_half_sample_diagnostic=True,
        )
        ctx = replace(ctx, energy_sampling=sampling)
    else:
        if role == "all":
            ctx = scc.build_estimator_ctx(scm.RestrictedAllModel, h, t, cfg)
        else:
            ctx = scm.build_estimator_ctx(h, t, cfg)
        sampling = PtccsdModePairSamplingCfg(
            head_size,
            17,
            head_chol_batch_size=2,
            walker_guide_policy="head_rms",
            track_half_sample_diagnostic=True,
        )
        ctx = replace(ctx, component_sampling=sampling)
    if install:
        ctx = with_local_cholesky_sampling(ctx, layout, mesh)
    else:
        ctx = replace(
            ctx,
            reference_chol_scores=replicate(np.arange(1.0, NCHOL + 1), mesh),
            chol_head_indices=replicate(layout.head_indices, mesh),
            chol_tail_indices=replicate(layout.tail_indices, mesh),
            chol_tail_prob=replicate(np.asarray(layout.tail_prob), mesh),
        )
    return mesh, layout, h, ctx, t, w, weights


def _block(role, chunks):
    if role == "guide":
        return lambda w, wt, key, h, c, t: scc.pair_sampled_block_energy(
            w, wt, wt, key, chunks, h, c, t, jnp.asarray(-2.0), jnp.asarray(100.0)
        )
    if role == "all":
        return lambda w, wt, key, h, c, t: sc_all.sample_block_components(
            w, wt.astype(jnp.complex128), key, chunks, h, c, t
        )
    return lambda w, wt, key, h, c, t: scc.pair_sampled_block_components(
        w, wt.astype(jnp.complex128), key, chunks, h, c, t
    )


@pytest.mark.parametrize("kind", ["sc_ccsd", "sc_ccsd_ns_ss"])
@pytest.mark.parametrize("role", ["guide", "estimator", "all"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("n_data,n_model", [(1, 4), (2, 2)])
def test_abstract_local_trace(kind, role, mixed, n_data, n_model):
    _, _, h, ctx, t, w, weights = prepare(kind, role, mixed, n_model, 3, n_data=n_data)
    key = np.array([0, 83], dtype=np.uint32)
    for chunks in (1, 5):
        value = jax.eval_shape(_block(role, chunks), w, weights, key, h, ctx, t)
        if role == "guide":
            assert value.energy.shape == () and value.energy.dtype == np.float64
        else:
            width = len(sc_all.COMPONENT_NAMES) if role == "all" else 3
            assert value.numerator.shape == (width,)
            assert value.numerator.dtype == np.complex128
    configure = (
        scc.configure_guide_sampling if role == "guide" else scc.configure_estimator_sampling
    )
    with pytest.raises(ValueError, match="frozen"):
        configure(
            ctx, ctx.energy_sampling if role == "guide" else ctx.component_sampling, jnp.ones(8)
        )


@pytest.mark.parametrize("kind", ["sc_ccsd", "sc_ccsd_ns_ss"])
@pytest.mark.parametrize("role", ["guide", "estimator", "all"])
@pytest.mark.parametrize("n_data,n_model", [(1, 1), (1, 4), (2, 2)])
def test_gpu_local_head_only_estimate_is_exact(kind, role, n_data, n_model):
    if jax.default_backend() != "gpu":
        pytest.skip("Numerical AFQMC kernel checks require GPUs")
    _, _, h, ctx, t, w, weights = prepare(kind, role, False, n_model, NCHOL, n_data=n_data)
    if role == "all":
        components = jax.jit(
            wk.vmap_chunked(sc_all.components_kernel, 1, in_axes=(0, None, None, None))
        )(w, h, ctx, t)
        target = np.sum(np.asarray(weights)[:, None] * np.asarray(components), axis=0)
        for chunks in (1, 5):
            value = jax.jit(_block(role, chunks))(w, weights, jax.random.PRNGKey(4), h, ctx, t)
            np.testing.assert_allclose(value.weight, np.asarray(weights).sum(), rtol=1e-12)
            np.testing.assert_allclose(value.numerator, target, rtol=1e-11, atol=1e-11)
        return
    energies = jax.jit(wk.vmap_chunked(scc.energy_kernel, 1, in_axes=(0, None, None, None)))(
        w, h, ctx, t
    )
    energies = np.asarray(energies, dtype=np.complex128)
    weights_np = np.asarray(weights, dtype=np.float64)
    for chunks in (1, 5):
        value = jax.jit(_block(role, chunks))(w, weights, jax.random.PRNGKey(4), h, ctx, t)
        if role == "guide":
            exact = np.sum(weights_np * energies.real) / weights_np.sum()
            np.testing.assert_allclose(value.energy, exact, rtol=1e-12, atol=1e-12)
        else:
            np.testing.assert_allclose(value.weight, weights_np.sum(), rtol=1e-12)
            numerator = np.sum(weights_np * (energies - float(h.h0)))
            np.testing.assert_allclose(value.numerator[2], numerator, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("kind", ["sc_ccsd", "sc_ccsd_ns_ss"])
@pytest.mark.parametrize("role", ["guide", "estimator", "all"])
@pytest.mark.parametrize("mixed", [False, True])
def test_runtime_reordering_preserves_energy_and_force_bias(kind, role, mixed, monkeypatch):
    from trot import pair_sampling_runtime as pr
    from trot.prop.chol_afqmc_ops import _build_prop_ctx
    from trot.runtime_layout import QmcRuntime

    mesh, _, h, c, t, w, _ = prepare(kind, role, mixed, 1, 3, install=False)
    reversed_head = c.chol_head_indices[::-1]
    c = replace(c, chol_head_indices=reversed_head, chol_tail_prob=c.chol_tail_prob[::-1])
    layout = plan_cholesky_layout(
        NCHOL, 1, c.chol_head_indices, c.chol_tail_indices, c.chol_tail_prob
    )
    assert not np.array_equal(layout.permutation, np.arange(NCHOL))
    p = _build_prop_ctx(
        h,
        jnp.eye(NORB),
        0.005,
        chol_flat_precision=jnp.float32 if mixed else jnp.float64,
        packed_cholesky=mixed,
    )
    energy_fn = jax.jit(wk.vmap_chunked(scc.energy_kernel, 1, in_axes=(0, None, None, None)))
    fb_fn = jax.jit(wk.vmap_chunked(scc.force_bias_kernel, 1, in_axes=(0, None, None, None)))
    energy, fb = np.asarray(energy_fn(w, h, c, t)), np.asarray(fb_fn(w, h, c, t))
    monkeypatch.setattr(pr, "cholesky_model_mesh", lambda _: mesh)
    runtime = QmcRuntime(h, p, c)
    h2, _, (c2,) = pr.prepare_local_cholesky_sampling(h, p, (c,), runtime=runtime)
    assert c2.model_sampling is not None
    perm = layout.permutation
    tol = 1e-5 if mixed else 2e-12
    np.testing.assert_allclose(energy_fn(w, h2, c2, t), energy, rtol=tol, atol=tol)
    np.testing.assert_allclose(fb_fn(w, h2, c2, t), fb[:, perm], rtol=tol, atol=tol)


@pytest.mark.parametrize("n_data,n_model", [(1, 4), (2, 2)])
def test_all_kind_components_on_a_model_mesh(n_data, n_model):
    """Batched all-kind components sum their vector terms over local Cholesky shards."""
    _, _, h, ctx, t, w, _ = prepare("sc_ccsd_ns_ss", "all", False, n_model, 3, n_data=n_data)
    assert ctx.cfg.chol_mesh is not None
    low = replace(ctx, cfg=replace(ctx.cfg, memory_mode="low", chol_batch_size=2))
    shape = jax.eval_shape(
        wk.vmap_chunked(sc_all.components_kernel, 1, in_axes=(0, None, None, None)),
        w,
        h,
        low,
        t,
    )
    assert shape.shape == (NW, len(sc_all.COMPONENT_NAMES))
    if jax.default_backend() != "gpu":
        return
    run = jax.jit(wk.vmap_chunked(sc_all.components_kernel, 1, in_axes=(0, None, None, None)))
    np.testing.assert_allclose(run(w, h, low, t), run(w, h, ctx, t), rtol=1e-12, atol=1e-12)


def _same_spin(rng, o, v):
    x = rng.normal(size=(o, v, o, v))
    return 0.05 * (x - x.transpose(2, 1, 0, 3) - x.transpose(0, 3, 2, 1) + x.transpose(2, 3, 0, 1))


def test_branched_unrestricted_walkers_shard_over_the_data_axis():
    """Walkers and their continued roots map together over a data mesh."""
    from trot.meas.sc_uccsd import UnrestrictedAllModel, all_principal_roots
    from trot.trial.sc_uccsd import make_sc_uccsd_trial_data

    norb, (oa, ob), (va, vb), nchol, nw = 8, (3, 2), (4, 5), 9, 8
    sys = System(norb=norb, nelec=(oa, ob), walker_kind="unrestricted")
    mesh = model_mesh(1, 4)
    rng = np.random.default_rng(3)
    h1 = rng.normal(size=(norb, norb))
    chol = rng.normal(size=(nchol, norb, norb))
    host_ham = HamChol(
        jnp.asarray(0.3),
        jnp.asarray(0.1 * (h1 + h1.T)),
        jnp.asarray(0.1 * (chol + chol.transpose(0, 2, 1))),
    )
    mo_coeff_b, _ = np.linalg.qr(np.eye(norb) + 0.1 * rng.normal(size=(norb, norb)))
    data = dict(
        mo_coeff_b=mo_coeff_b,
        t1a=0.1 * rng.normal(size=(oa, va)),
        t1b=0.1 * rng.normal(size=(ob, vb)),
        t2aa=_same_spin(rng, oa, va),
        t2ab=0.05 * rng.normal(size=(oa, va, ob, vb)),
        t2bb=_same_spin(rng, ob, vb),
    )
    trial = make_sc_uccsd_trial_data(data, sys, kind="sc_ccsd_ns_ss")
    walkers = []
    for o in (oa, ob):
        w = np.zeros((nw, norb, o), dtype=complex)
        w[:, :o] = np.eye(o)
        walkers.append(w + 0.2 * (rng.normal(size=w.shape) + 1j * rng.normal(size=w.shape)))
    walkers = tuple(walkers)
    roots = jax.vmap(all_principal_roots, in_axes=(0, None))(walkers, trial)
    flips = np.where(np.arange(roots.size).reshape(roots.shape) % 3 == 0, -1.0, 1.0)
    host = sc_all.BranchedWalkers(walkers, np.asarray(roots) * flips)
    cfg = scc.make_cfg("high", False, 64)
    run = wk.vmap_chunked(sc_all.components_kernel, 2, in_axes=(0, None, None, None))

    ham = HamChol(
        replicate(host_ham.h0, mesh), replicate(host_ham.h1, mesh), replicate(host_ham.chol, mesh)
    )
    sharded = jax.tree.map(lambda a: shard_first_axis(a, mesh), host)
    trial_r = jax.tree.map(lambda a: replicate(a, mesh), trial)
    ctx = scc.build_estimator_ctx(UnrestrictedAllModel, ham, trial_r, cfg)
    value = jax.eval_shape(run, sharded, ham, ctx, trial_r)
    assert value.shape == (nw, len(sc_all.COMPONENT_NAMES))
    if jax.default_backend() != "gpu":
        return
    host_ctx = scc.build_estimator_ctx(UnrestrictedAllModel, host_ham, trial, cfg)
    expected = jax.jit(run)(host, host_ham, host_ctx, trial)
    np.testing.assert_allclose(
        jax.jit(run)(sharded, ham, ctx, trial_r), expected, rtol=1e-12, atol=1e-12
    )
