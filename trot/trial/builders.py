"""Construction of independent propagation guides and projected-energy estimators."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import h5py
import jax.numpy as jnp
import numpy as np

from ..cc_amplitudes import CcAmplitudes, connected_amplitudes, thouless_reference
from ..cisd_workflow import (
    CcModeConfig,
    CisdPairSamplingConfig,
    CisdWorkflowConfig,
    _CcOptions,
    _ModeRequests,
    _cisd_mode_ops,
    _make_pair_sampling_configs,
    _prepare_from_trial,
    _prepare_selections,
    make_cisd_runtime_bundle,
)
from ..meas.sc_all import SC_CCSD_ALL
from .sc_ccsd import SC_CCSD_KINDS, SC_CCSD_MODE_FAMILIES, sc_ccsd_mode_families
from ..core.ops import EstimatorOps, MeasOps, TrialOps, k_energy
from ..core.system import System, WalkerKind
from ..staging import (
    StagedInputs,
    StagedMfOrCc,
    TrialInput,
    _stage_trial_input,
    _read_trial,
    _saved_cc_options,
)


def _supports_dense_k(sys: System, trial: TrialInput) -> bool:
    if sys.walker_kind != "restricted":
        return False
    # The canonical CC mapping forms the disconnected singles product on access.
    # Checking its source dtypes avoids materializing doubles just for dispatch.
    data = trial.data.connected if isinstance(trial.data, CcAmplitudes) else trial.data
    return all(
        not np.iscomplexobj(value)
        for name, value in data.items()
        if name.startswith(("ci", "t1", "t2", "mo_coeff"))
    )


def _make_trial_bundle(
    sys: System,
    tr: TrialInput,
    mixed_precision: bool,
    *,
    dense_k: bool = True,
) -> tuple[Any, Any, Any]:
    """Build matching trial data, propagation operations and measurements."""
    data = tr.data
    kind = tr.kind.lower()

    if kind == "rhf":
        from ..meas.rhf import make_rhf_meas_ops
        from .rhf import make_rhf_trial_data, make_rhf_trial_ops

        trial_data = make_rhf_trial_data(data, sys)
        trial_ops = make_rhf_trial_ops(sys=sys)
        meas_ops = make_rhf_meas_ops(sys=sys)

    elif kind in {"rohf", "uhf"}:
        from ..meas.uhf import make_uhf_meas_ops
        from .uhf import make_uhf_trial_data, make_uhf_trial_ops

        trial_data = make_uhf_trial_data(data, sys)
        trial_ops = make_uhf_trial_ops(sys=sys)
        meas_ops = make_uhf_meas_ops(sys=sys)

    elif kind == "ghf":
        from ..meas.ghf import make_ghf_meas_ops_chol
        from .ghf import make_ghf_trial_data, make_ghf_trial_ops

        trial_data = make_ghf_trial_data(data, sys=sys)
        trial_ops = make_ghf_trial_ops(sys=sys)
        meas_ops = make_ghf_meas_ops_chol(sys=sys)

    elif kind == "cisd":
        if dense_k and _supports_dense_k(sys, tr):
            from ..meas.cisd import make_cisd_k_meas_ops as make_cisd_meas_ops
            from .cisd import make_cisd_k_trial_data as make_cisd_trial_data
            from .cisd import make_cisd_k_trial_ops as make_cisd_trial_ops
        else:
            from ..meas.cisd import make_cisd_meas_ops
            from .cisd import make_cisd_trial_data, make_cisd_trial_ops

        trial_data = make_cisd_trial_data(data, sys)
        trial_ops = make_cisd_trial_ops(sys=sys)
        meas_ops = make_cisd_meas_ops(sys=sys, mixed_precision=mixed_precision)

    elif kind == "ucisd":
        if dense_k and _supports_dense_k(sys, tr):
            from ..meas.ucisd import make_ucisd_k_meas_ops as make_ucisd_meas_ops
            from .ucisd import make_ucisd_k_trial_data as make_ucisd_trial_data
            from .ucisd import make_ucisd_k_trial_ops as make_ucisd_trial_ops
        else:
            from ..meas.ucisd import make_ucisd_meas_ops
            from .ucisd import make_ucisd_trial_data, make_ucisd_trial_ops

        trial_data = make_ucisd_trial_data(data, sys)
        trial_ops = make_ucisd_trial_ops(sys=sys)
        meas_ops = make_ucisd_meas_ops(sys=sys, mixed_precision=mixed_precision)

    elif kind == "ucisdt":
        from ..meas.ucisdt import make_ucisdt_meas_ops
        from .ucisdt import make_ucisdt_trial_data, make_ucisdt_trial_ops

        trial_data = make_ucisdt_trial_data(data, sys)
        trial_ops = make_ucisdt_trial_ops(sys=sys)
        meas_ops = make_ucisdt_meas_ops(
            sys=sys, memory_mode="high", mixed_precision=mixed_precision
        )

    elif kind == "ucisdtq":
        from ..meas.ucisdtq import make_ucisdtq_meas_ops
        from .ucisdtq import make_ucisdtq_trial_data, make_ucisdtq_trial_ops

        trial_data = make_ucisdtq_trial_data(data, sys)
        trial_ops = make_ucisdtq_trial_ops(sys=sys)
        meas_ops = make_ucisdtq_meas_ops(sys=sys, trial_ops=trial_ops)

    elif kind == "gcisd":
        from ..meas.gcisd import make_gcisd_meas_ops
        from .gcisd import make_gcisd_trial_data, make_gcisd_trial_ops

        trial_data = make_gcisd_trial_data(data, sys)
        trial_ops = make_gcisd_trial_ops(sys=sys)
        meas_ops = make_gcisd_meas_ops(sys=sys)

    elif kind in SC_CCSD_KINDS:
        trial_data = _sc_dense_trial(data, sys, kind)
        trial_ops, meas_ops = _sc_guide_operations(sys, trial_data, mixed_precision)

    else:
        raise ValueError(f"Unsupported TrialInput.kind: {tr.kind!r}")
    return trial_data, trial_ops, meas_ops


@dataclass(frozen=True, eq=False)
class Estimator:
    """Data and operations for an independently projected energy."""

    data: Any
    ops: EstimatorOps
    kind: str = "custom"
    system: System | None = None


@dataclass(frozen=True, eq=False)
class Guide:
    """Data and operations for overlap, force bias, and guide local energy."""

    data: Any
    trial_ops: TrialOps
    meas_ops: MeasOps
    kind: str = "custom"
    system: System | None = None

    def as_estimator(self) -> Estimator:
        """Project the ordinary local energy against this guide's own overlap."""
        energy = self.meas_ops.require_kernel(k_energy)
        ops = EstimatorOps(
            reference_overlap=self.trial_ops.overlap,
            components=lambda w, h, ctx, t: jnp.expand_dims(energy(w, h, ctx, t), axis=-1),
            combine_energy=lambda h0, components: components[..., 0],
            component_names=("energy",),
            use_for_population_control=True,
            build_estimator_ctx=self.meas_ops.build_meas_ctx,
            # A continued guide's own overlap already carries its absorbed signs.
            is_guide_overlap=self.meas_ops.overlap_continued is not None,
        )
        return Estimator(self.data, ops, self.kind, self.system)


def _mode_options(
    guide,
    estimator,
    guide_modes,
    estimator_modes,
    cisd_workflow,
    compression=None,
    pair_sampling=None,
) -> _ModeRequests:
    if cisd_workflow is not None:
        if guide_modes is not None:
            raise ValueError("Choose guide_modes or the modes in cisd_workflow.")
        guide_modes = cisd_workflow.modes
        if guide is None and estimator is None and estimator_modes is None:
            estimator = "guide"
    return _ModeRequests(
        guide="custom" if isinstance(guide, Guide) else guide,
        guide_modes=guide_modes,
        estimator_modes=estimator_modes,
        estimator=(
            "custom"
            if isinstance(estimator, Estimator)
            # An SC-CCSD guide measures its own local energy unless asked otherwise.
            else estimator or ("guide" if guide in SC_CCSD_KINDS else "ptccsd")
        ),
        compression=compression,
        pair_sampling=pair_sampling,
    )


def _guide_bundle(staged, sys, kind, mixed_precision, workflow, *, overrides=None):
    if kind in SC_CCSD_KINDS:
        return _sc_guide_bundle(staged, sys, kind, mixed_precision, workflow)
    trial = staged.trial
    if workflow is not None:
        if kind not in (None, "cisd", trial.kind):
            raise ValueError("Guide mode compression requires a CISD guide.")
        bundle = make_cisd_runtime_bundle(
            sys, staged, mixed_precision=mixed_precision, workflow=workflow
        )
        return (
            Guide(bundle.trial_data, bundle.trial_ops, bundle.meas_ops, trial.kind, sys),
            bundle.staged,
        )

    if kind != "hf":
        trial = staged.raw_trial()
    trial = _guide_trial(trial, sys, kind)
    dense_k = overrides is None
    if overrides is not None and trial.kind in ("cisd", "ucisd"):
        from .cisd import CisdKTrial, k_overlap_r as cisd_k_overlap
        from .ucisd import UcisdKTrial, k_overlap_r as ucisd_k_overlap

        # A custom operation written for the original trial may read its raw doubles.
        # Only infer K for a partial override when its requested representation is known.
        raw_data, trial_ops, meas_ops = overrides
        dense_k = isinstance(raw_data, (CisdKTrial, UcisdKTrial)) or any(
            getattr(ops, "overlap", None) in (cisd_k_overlap, ucisd_k_overlap)
            for ops in (trial_ops, meas_ops)
        )
    data, trial_ops, meas_ops = _make_trial_bundle(sys, trial, mixed_precision, dense_k=dense_k)
    return Guide(data, trial_ops, meas_ops, trial.kind, sys), replace(staged, trial=trial)


def _guide_trial(trial, sys, kind):
    if kind == "hf":
        if trial.kind == "cisd":
            trial = replace(trial, kind="rhf", data={"mo": np.eye(sys.norb, sys.nup)})
        elif trial.kind in ("ucisd", "ucisdt", "ucisdtq"):
            data = {f"mo_{spin}": trial.data[f"mo_coeff_{spin}"] for spin in ("a", "b")}
            trial = replace(trial, kind="uhf", data=data)
        elif trial.kind == "gcisd":
            trial = replace(trial, kind="ghf", data={"mo": trial.data["mo_coeff"]})
        elif trial.kind not in ("rhf", "uhf", "rohf", "ghf"):
            raise ValueError(f"Cannot derive an HF guide from {trial.kind!r}.")
    elif kind in SC_CCSD_KINDS:
        trial = _sc_ccsd_trial(trial, sys, kind)
    elif kind not in (None, trial.kind) and not (
        kind == "cisd" and trial.kind in ("ucisd", "gcisd")
    ):
        raise ValueError(f"Guide {kind!r} cannot be built from staged trial {trial.kind!r}.")
    return trial


def _sc_dense_trial(data, sys, kind):
    """Dense restricted or unrestricted (``t2aa`` present) SC-CCSD trial data."""
    if "t2aa" in data:
        from .sc_uccsd import make_sc_uccsd_trial_data

        return make_sc_uccsd_trial_data(data, sys, kind=kind)
    from .sc_ccsd import make_sc_ccsd_trial_data

    return make_sc_ccsd_trial_data(data, sys, kind=kind)


def _sc_unrestricted(trial_data) -> bool:
    from .sc_uccsd import ScUccsdModeTrial, ScUccsdTrial

    return isinstance(trial_data, (ScUccsdTrial, ScUccsdModeTrial))


def _sc_guide_operations(sys, trial_data, mixed_precision, energy_sampling=None, tuning=None):
    """Trial and guide measurement operations for either SC-CCSD trial."""
    if _sc_unrestricted(trial_data):
        from ..meas.sc_uccsd import make_sc_uccsd_meas_ops as make_meas_ops
        from .sc_uccsd import make_sc_uccsd_trial_ops as make_trial_ops
    else:
        from ..meas.sc_ccsd import make_sc_ccsd_meas_ops as make_meas_ops
        from .sc_ccsd import make_sc_ccsd_trial_ops as make_trial_ops

    meas_ops = make_meas_ops(
        sys,
        mixed_precision=mixed_precision,
        energy_sampling=energy_sampling,
        energy_tuning=tuning,
    )
    return make_trial_ops(sys), meas_ops


def _sc_guide_bundle(staged, sys, kind, mixed_precision, workflow):
    """SC-CCSD guide from dense doubles, or from retained modes when a workflow is set.

    The workflow's modes select each channel's archive record and its pair
    sampling (if any) evaluates the guide's own block energy.
    """
    if workflow is None:
        trial = _sc_ccsd_trial(staged.raw_trial(), sys, kind)
        data, trial_ops, meas_ops = _make_trial_bundle(sys, trial, mixed_precision)
        return Guide(data, trial_ops, meas_ops, kind, sys), replace(staged, trial=trial)
    selections = [(method, workflow.modes) for method in sc_ccsd_mode_families(kind)]
    prepared_map = _prepare_selections(staged, selections)
    prepared = [prepared_map[selection] for selection in selections]
    data, trial_ops, meas_ops = _sc_guide_ops(
        sys,
        None,
        prepared,
        kind,
        mixed_precision,
        sampling=workflow.pair_sampling,
        n_chol=staged.ham.chol.shape[0],
        n_mode_chunks=workflow.n_mode_chunks,
    )
    staged = replace(
        staged, prepared_modes={**staged.prepared_modes, **{p.cache_key: p for p in prepared}}
    )
    return Guide(data, trial_ops, meas_ops, kind, sys), staged


def _sc_role_trial(sys, trial, prepared, kind, mixed_precision, n_mode_chunks=1):
    """Dense SC-CCSD trial from the raw CC input, or compressed from mode records."""
    if prepared is None:
        return _sc_dense_trial(_sc_ccsd_trial(trial, sys, kind).data, sys, kind)
    records = [record.data for record in prepared]
    if prepared[0].trial_kind == "ucisd":
        from .sc_uccsd import make_sc_uccsd_mode_trial_data as make_mode_trial
    else:
        from .sc_ccsd import make_sc_ccsd_mode_trial_data as make_mode_trial
    return make_mode_trial(
        records, sys, kind=kind, mixed_precision=mixed_precision, n_mode_chunks=n_mode_chunks
    )


def _sc_guide_ops(
    sys, trial, prepared, kind, mixed_precision, *, sampling, n_chol, n_mode_chunks=1
):
    energy_sampling, energy_tuning = _make_pair_sampling_configs(
        trial_kind="sc_ccsd", n_chol=n_chol, config=sampling
    )
    trial_data = _sc_role_trial(sys, trial, prepared, kind, mixed_precision, n_mode_chunks)
    trial_ops, meas_ops = _sc_guide_operations(
        sys, trial_data, mixed_precision, energy_sampling, energy_tuning
    )
    return trial_data, trial_ops, meas_ops


def _sc_estimator(
    sys, trial, prepared, kind, mixed_precision, *, sample, n_chol, primary=None, cisd_trial=None
):
    """SC-CCSD projected estimator; sampling uses the PT-CCSD component policy.

    ``kind="sc_ccsd_all"`` measures all four kinds and PT2CCSD from one trial
    storing both channels, and CISD with ``cisd_trial``, with ``primary``'s
    energy controlling the population. Unrestricted square roots are continued
    along every propagation step (``EstimatorOps.branch_roots``).
    """
    all_kinds = kind == SC_CCSD_ALL
    storage = "sc_ccsd_ns_ss" if all_kinds else kind
    trial_data = _sc_role_trial(sys, trial, prepared, storage, mixed_precision)
    unrestricted = _sc_unrestricted(trial_data)
    if cisd_trial is not None:
        if not all_kinds:
            raise ValueError("Only the sc_ccsd_all estimator measures CISD alongside.")
        from ..meas.sc_all import ScAllCisdTrial

        trial_data = ScAllCisdTrial(trial_data, cisd_trial)
    sampling, tuning = _make_pair_sampling_configs(
        trial_kind="ptccsd",
        n_chol=n_chol,
        config=CisdPairSamplingConfig() if sample else None,
    )
    if all_kinds:
        if unrestricted:
            from ..meas.sc_uccsd import make_sc_uccsd_all_estimator_ops as make_all
        else:
            from ..meas.sc_ccsd import make_sc_ccsd_all_estimator_ops as make_all
        ops = make_all(
            sys,
            mixed_precision=mixed_precision,
            primary=primary or SC_CCSD_KINDS[0],
            component_sampling=sampling,
            component_tuning=tuning,
            cisd=cisd_trial is not None,
        )
    else:
        if unrestricted:
            from ..meas.sc_uccsd import make_sc_uccsd_estimator_ops as make_ops
        else:
            from ..meas.sc_ccsd import make_sc_ccsd_estimator_ops as make_ops
        ops = make_ops(
            sys,
            mixed_precision=mixed_precision,
            component_sampling=sampling,
            component_tuning=tuning,
        )
    return Estimator(trial_data, ops, kind, sys)


def _sc_ccsd_trial(trial, sys, kind):
    """SC-CCSD input: the PT-CCSD Thouless reference(s) and connected T2."""
    if trial.kind in SC_CCSD_KINDS:
        return replace(trial, kind=kind)
    if trial.kind == "ucisd" and trial.source_kind == "cc":
        cc = connected_amplitudes(trial)
        if not np.allclose(cc["mo_coeff_a"], np.eye(sys.norb), atol=1e-8):
            raise ValueError("Unrestricted SC-CCSD expects the Hamiltonian in the alpha MO basis.")
        names = ("mo_coeff_b", "t1a", "t1b", "t2aa", "t2ab", "t2bb")
        return replace(trial, kind=kind, data={name: np.asarray(cc[name]) for name in names})
    if trial.kind != "cisd" or trial.source_kind != "cc":
        raise ValueError(
            f"Guide {kind!r} needs a CCSD or UCCSD amplitude source, got staged {trial.kind!r}."
        )
    cc = connected_amplitudes(trial)
    core, outer = int(cc.get("nocc_t_core", 0)), int(cc.get("nvir_t_outer", 0))
    t1 = np.asarray(cc["t1"])
    if (t1.shape[0] + core, t1.shape[1] + outer) != (
        sys.nup,
        sys.norb - sys.nup,
    ) or sys.ndn != sys.nup:
        raise ValueError("Restricted CCSD amplitudes do not match the staged orbital spaces.")
    mo_t = thouless_reference(t1, core, outer)
    return replace(trial, kind=kind, data={"mo_t": mo_t, "t2": np.asarray(cc["t2"])})


def _role_inputs(source, kind, modes, walker_kind, norb_frozen_core):
    """Read just the orbital space and the representations used by this role.

    The prepared records (one per archive family) are returned as a list.
    """
    if kind in SC_CCSD_KINDS or kind == SC_CCSD_ALL:
        methods = SC_CCSD_MODE_FAMILIES
    else:
        methods = ("ptccsd",) if kind == "ptccsd" else ("cisd",)
    sc_kinds = (*SC_CCSD_KINDS, SC_CCSD_ALL)
    if modes is not None and kind not in (None, "cisd", "ptccsd", "ucisd", *sc_kinds):
        raise ValueError(f"Mode compression is unavailable for {kind!r}.")
    prepared = None
    n_chol = None
    if isinstance(source, (StagedInputs, str, Path)):
        if norb_frozen_core is not None:
            raise ValueError("The frozen core is fixed in staged inputs.")
        if modes is not None:
            selections = [(method, modes) for method in methods]
            prepared_map = _prepare_selections(source, selections)
            prepared = [prepared_map[selection] for selection in selections]
        if isinstance(source, StagedInputs):
            ham = source.ham
            n_chol = ham.chol.shape[0]
            sys = System(ham.norb, ham.nelec, walker_kind or ham.basis)
            trial = source.trial if prepared is not None or kind == "hf" else source.raw_trial()
        else:
            with h5py.File(Path(source).expanduser(), "r") as handle:
                ham = cast(h5py.Group, handle["ham"])
                na, nb = np.asarray(ham["nelec"])
                sys = System(
                    int(np.asarray(ham.attrs["norb"]).item()),
                    (int(na), int(nb)),
                    walker_kind or cast(WalkerKind, str(ham.attrs["basis"])),
                )
                trial, _ = _read_trial(
                    handle["trial"],
                    prepared=prepared[0] if prepared is not None else None,
                    orbitals_only=kind == "hf",
                )

    else:
        obj = StagedMfOrCc(source, norb_frozen_core)
        core = int(obj.afqmc_frozen)
        generalized = obj.mf.kind == "ghf"
        if generalized and core:
            raise NotImplementedError(
                "Frozen-core staging is unavailable for generalized integrals."
            )
        norb = (obj.norb // 2 if generalized else obj.norb) - core
        sys = System(
            norb,
            tuple(n - core for n in obj.mol.nelec),
            walker_kind or ("generalized" if generalized else "restricted"),
        )
        trial = _stage_trial_input(obj)
        if modes is not None:
            prepared = [
                _prepare_from_trial(trial, modes, method=method, verbose=False)
                for method in methods
            ]
    return sys, trial, prepared, n_chol


def make_guide(
    source,
    kind: str | None = None,
    *,
    modes: CcModeConfig | None = None,
    compression: float | None = None,
    pair_sampling: bool | None = None,
    walker_kind: WalkerKind | None = None,
    mixed_precision: bool = True,
    norb_frozen_core: int | None = None,
) -> Guide:
    """Build a reusable guide without computing or reading Hamiltonian integrals.

    A positive compression tolerance also tunes the CISD guide's block energy.
    Pass pair_sampling=False to evaluate that energy deterministically.
    """
    policy = _CcOptions.resolve(
        _saved_cc_options(source),
        guide=kind,
        compression=compression,
        pair_sampling=pair_sampling,
        guide_modes=modes,
    )
    modes = policy.selections(kind, "guide")["guide_modes"]
    sys, trial, prepared, n_chol = _role_inputs(source, kind, modes, walker_kind, norb_frozen_core)
    if kind in SC_CCSD_KINDS:
        sampling = CisdPairSamplingConfig() if policy.sample and prepared is not None else None
        ops = _sc_guide_ops(
            sys, trial, prepared, kind, mixed_precision, sampling=sampling, n_chol=n_chol
        )
        return Guide(*ops, kind, sys)
    trial = _guide_trial(trial, sys, kind)
    if prepared is None:
        ops = _make_trial_bundle(sys, trial, mixed_precision)
    else:
        assert modes is not None
        workflow = CisdWorkflowConfig(
            modes=modes, pair_sampling=CisdPairSamplingConfig() if policy.sample else None
        )
        ops = _cisd_mode_ops(sys, prepared[0], workflow, mixed_precision, n_chol=n_chol)
    return Guide(*ops, trial.kind, sys)


def _pt_estimator(sys, source, prepared, mixed_precision, *, sample, n_chol):
    kind = source.kind
    if kind not in ("cisd", "ucisd") or source.source_kind != "cc":
        raise ValueError("PT-CCSD needs a CCSD or UCCSD amplitude source.")
    data = prepared.data if prepared is not None else connected_amplitudes(source)
    sampling, tuning = _make_pair_sampling_configs(
        trial_kind="ptuccsd" if kind == "ucisd" else "ptccsd",
        n_chol=n_chol,
        config=CisdPairSamplingConfig() if sample else None,
    )
    if kind == "ucisd":
        if prepared is None:
            from ..meas.ptuccsd import make_ptuccsd_estimator_ops
            from .ptuccsd import make_ptuccsd_trial_data

            trial = make_ptuccsd_trial_data(dict(data, t2_layout="iajb"), sys)
            ops = make_ptuccsd_estimator_ops(sys, mixed_precision=mixed_precision)
        else:
            from ..meas.ptuccsd_modes import make_ptuccsd_mode_estimator_ops
            from .ptuccsd_modes import make_ptuccsd_thouless_mode_trial_data

            trial = make_ptuccsd_thouless_mode_trial_data(
                data, sys, mixed_precision=mixed_precision
            )
            ops = make_ptuccsd_mode_estimator_ops(
                sys,
                mixed_precision=mixed_precision,
                component_sampling=sampling,
                component_tuning=tuning,
            )
    else:
        core, outer = int(data.get("nocc_t_core", 0)), int(data.get("nvir_t_outer", 0))
        t1 = data["t1"]
        if (t1.shape[0] + core, t1.shape[1] + outer) != (
            sys.nup,
            sys.norb - sys.nup,
        ) or sys.ndn != sys.nup:
            raise ValueError(
                "Restricted PT-CCSD amplitudes do not match the staged occupied and virtual spaces."
            )
        if prepared is None:
            from ..meas.ptccsd import make_ptccsd_estimator_ops
            from .ptccsd import make_ptccsd_trial_data

            mo_t = thouless_reference(t1, core, outer)
            trial = make_ptccsd_trial_data({"mo_t": mo_t, "t2": data["t2"]}, sys)
            ops = make_ptccsd_estimator_ops(sys, mixed_precision=mixed_precision)
        else:
            from ..meas.ptccsd_modes import make_ptccsd_thouless_mode_estimator_ops
            from .ptccsd_modes import make_ptccsd_thouless_mode_trial_data

            if core:
                data = dict(
                    data,
                    t1=np.pad(t1, ((core, 0), (0, 0))),
                    modes=np.pad(data["modes"], ((0, 0), (core, 0), (0, 0))),
                )
            trial = make_ptccsd_thouless_mode_trial_data(data, mixed_precision=mixed_precision)
            ops = make_ptccsd_thouless_mode_estimator_ops(
                sys,
                mixed_precision=mixed_precision,
                component_sampling=sampling,
                component_tuning=tuning,
            )
    return Estimator(trial, replace(ops, use_for_population_control=True), "ptccsd", sys)


def make_estimator(
    source,
    kind: str = "ptccsd",
    *,
    modes: CcModeConfig | None = None,
    compression: float | None = None,
    pair_sampling: bool | None = None,
    walker_kind: WalkerKind | None = None,
    mixed_precision: bool = True,
    norb_frozen_core: int | None = None,
    primary: str | None = None,
    cisd: bool = False,
) -> Estimator:
    """Build a projected estimator in the job's orbital basis.

    A positive compression tolerance tunes PT component sampling. Independent
    CISD projections evaluate the complex, overlap-reweighted energy deterministically.
    ``kind="sc_ccsd_all"`` measures all four SC-CCSD kinds and PT2CCSD; ``primary``
    (default ``"sc_ccsd"``) names the kind whose energy controls the population.
    With ``cisd`` it also measures the CISD trial of the same amplitudes, with
    modes at the same compression (:func:`trot.meas.sc_all.estimates`).
    """
    if cisd and kind != SC_CCSD_ALL:
        raise ValueError(f"cisd=True needs the {SC_CCSD_ALL!r} estimator, not {kind!r}.")
    mode_kind = "cisd" if kind == "ucisd" else kind
    policy = _CcOptions.resolve(
        _saved_cc_options(source),
        estimator=mode_kind,
        compression=compression,
        pair_sampling=pair_sampling,
        estimator_modes=modes,
    )
    modes = policy.selections("hf", mode_kind)["estimator_modes"]
    if kind in SC_CCSD_KINDS or kind == SC_CCSD_ALL:
        sys, trial, prepared, n_chol = _role_inputs(
            source, kind, modes, walker_kind, norb_frozen_core
        )
        sample = policy.sample and prepared is not None
        cisd_trial = None
        if cisd:
            cisd_trial = make_guide(
                source,
                "cisd",
                modes=modes,
                compression=compression,
                pair_sampling=False,
                walker_kind=walker_kind,
                mixed_precision=mixed_precision,
                norb_frozen_core=norb_frozen_core,
            ).data
        return _sc_estimator(
            sys,
            trial,
            prepared,
            kind,
            mixed_precision,
            sample=sample,
            n_chol=n_chol,
            primary=primary,
            cisd_trial=cisd_trial,
        )
    if kind != "ptccsd":
        guide = make_guide(
            source,
            kind,
            modes=modes,
            compression=0.0,
            pair_sampling=False,
            walker_kind=walker_kind,
            mixed_precision=mixed_precision,
            norb_frozen_core=norb_frozen_core,
        )
        return guide.as_estimator()
    sys, trial, prepared, n_chol = _role_inputs(source, kind, modes, walker_kind, norb_frozen_core)
    prepared = prepared[0] if prepared is not None else None
    return _pt_estimator(sys, trial, prepared, mixed_precision, sample=policy.sample, n_chol=n_chol)
