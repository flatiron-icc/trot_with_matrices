# Coupled-cluster guides and energy estimators

For a fresh PySCF CCSD or UCCSD input, standard phaseless AFQMC with restricted
walkers uses a CISD guide and a Thouless PT-CCSD estimator. The guide supplies
the overlap and force bias. Only PT-CCSD is measured on the population each
block, and its energy controls the population shift. Initialization evaluates
the guide on one walker to seed that shift. Hartree–Fock inputs, generalized
walkers, and free projection have their own defaults.

## Choose the guide and estimator

Given a converged CC calculation `mycc`, choose the measurement with the
`estimator` argument. The `guide` argument controls importance sampling.

```python
from trot import AFQMC

af = AFQMC(mycc)                          # CISD guide, PT-CCSD estimator
ci = AFQMC(mycc, estimator="guide")       # Measure the guide's own local energy
mixed = AFQMC(mycc, guide="hf", estimator="cisd")

paired = AFQMC(mycc, measure_guide_energy=True)
pt_energy, error = paired.kernel(sample_dir="paired_samples")
cisd_energy = paired.qmc_result.guide_mean_energy
```

In the paired calculation, both energies use the same walkers and the CISD
energy controls the shift. The result labels it `"Guide"`. In a PT-only run,
`guide_energy_label` is `"Shift"` and `guide_mean_energy` summarizes the shift
energies. As with an HF or CISD energy measurement, `af.qmc_result.block_energies`
and `block_weights` start with the initial value, followed by equilibration,
any post-tuning settling, and the production blocks retained for analysis.
For PT these are real per-block estimates and complex estimator weights.
The reported PT energy combines the weighted component means over retained
production blocks. To reanalyze all production blocks, use
`estimator_block_components`, `estimator_block_weights`, and
`estimator_block_keep_mask`. For the on-disk arrays, see
[production samples](afqmc_runtime.md#production-samples-and-results).

Roles can also be built once and passed to `setup()` or `AFQMC`. The factories
accept a PySCF object, staged inputs, or an archive path. A standalone role
needs only the orbitals and trial amplitudes.

```python
from trot import make_estimator, make_guide
from trot.setup import setup
from trot.staging import stage

staged = stage(mycc, cache="cc.h5")
hf = make_guide(staged, "hf")
pt = make_estimator(staged, "ptccsd")
job = setup(staged, guide=hf, estimator=pt)
```

For custom roles, construct `Guide(data, trial_ops, meas_ops)` or
`Estimator(data, estimator_ops)`. `guide.as_estimator()` pairs the guide's
scalar local energy with the reference overlap needed for reweighting. Use
the same orbital basis, electron counts, and walker representation for both
roles and the job. See [the role factories](../trot/trial/builders.py).

## Compression, pair sampling, and the archive

Compression selects a representation of the doubles **before propagation**.
Pair sampling controls the cost of **measuring** that representation on a
walker population. On a fresh CC input their behavior is

| Options | Doubles representation | Eligible block measurements |
| --- | --- | --- |
| Defaults | Dense | Deterministic |
| `compression=0.01` | Modes selected with a 1% relative discarded Frobenius norm tolerance | Pair sampler tuned after equilibration |
| `compression=0.01, pair_sampling=False` | Same retained modes | Deterministic |
| `pair_sampling=True` alone | Full-rank modes | Pair sampler tuned after equilibration |

A dense deterministic reference can be requested with
`compression=0, pair_sampling=False`. For real amplitudes and restricted
walkers, dense CISD uses the full spin-adapted $K$ matrix for RCCSD or the
combined alpha/beta $K$ matrix for UCCSD. Both can be built directly without
diagonalization. The dense PT estimator uses connected $T_2$. HF measurements
and a CISD estimator reweighted against a different guide are deterministic.
In the default CISD-guide/PT-estimator combination, a positive tolerance
enables sampling for PT. With paired energies both samplers are calibrated.
The run log reports the choice for each role.

To prepare compressed modes on a CPU and reuse them later, write the archive
during staging. This example uses a fresh cache name.

```python
from trot import AFQMC
from trot.staging import stage

stage(mycc, cache="cc_modes.h5", compression=0.01)
af = AFQMC.from_staged("cc_modes.h5")
energy, error = af.kernel(sample_dir="pt_samples")

deterministic = AFQMC.from_staged("cc_modes.h5", pair_sampling=False)
```

New CC archives store a canonical set of connected amplitudes in `trial/data`,
with doubles in occupied–virtual pair order. The CISD guide uses CI doubles
that include the disconnected singles product. PT-CCSD uses connected doubles,
so even the same tolerance can produce different guide and estimator modes.
Older CC-derived archives with untruncated CI coefficients can recover both.

During staging, requested modes are calculated on the host and stored under
`trial/derived`, keyed by the representation family and complete mode
configuration. Preparing a new selection from a file reads trial datasets.
A subsequent job loads its Hamiltonian and requested representations.
`setup()` can build missing modes from amplitudes. Keeping the raw amplitudes
allows new cutoffs without repeating CC. With `solver="auto"`, the host solver
checks the dense memory estimate and LAPACK workspace-index range. An inexact
selection can retry a failed dense allocation with Lanczos.

The common tolerance and sampling choice are recorded in the archive.
`from_staged()` accepts run-specific overrides. A new common tolerance
replaces saved mode selections, and explicit per-role settings take precedence.
The following example stages distinct tolerances for the guide and estimator
with pair sampling disabled.

```python
from trot import CcModeConfig

modes = dict(
    guide_modes=CcModeConfig(discarded_norm_target=0.10),
    estimator_modes=CcModeConfig(discarded_norm_target=0.03),
)
stage(mycc, cache="separate_modes.h5", pair_sampling=False, **modes)
```

`estimator="cisd"` applies `estimator_modes` to the CI coefficients.
`estimator="guide"` uses the guide's representation and measurement policy.
Prepared role objects carry their own operations. The older `cisd_workflow=`
entry point remains useful for configuring the CISD guide-energy sampler in
detail. Supplying it alone selects guide-energy measurement. It can also be
combined with an explicit projected estimator.

```python
from trot.cisd_workflow import CisdWorkflowConfig

workflow = CisdWorkflowConfig.pair_sampled(discarded_norm_target=0.01, solver="auto")
af = AFQMC(mycc, cache="guide_modes.h5", cisd_workflow=workflow)
af.prepare_cisd_trial_cache()
af = AFQMC.from_staged("guide_modes.h5", cisd_workflow=workflow)
energy, error = af.kernel(target_error=2.0e-4, sample_dir="guide_samples")
```

### How the sampler is tuned

The pair sampler sums a selected set of Cholesky contributions exactly (the
head) and samples walker–Cholesky pairs for the remainder (the tail).
Calibration evaluates deterministic population energies. By default the
allowed tail standard deviation is `target_tail_std_fraction=0.35` times the
spread of those energies. The tuner uses its pair-work estimate to choose
the head size and tail sample count. For a single calibration population,
CISD/UCISD can estimate the spread from independent walkers. PT needs at least
two populations or an explicit `target_tail_std_ha`.

`target_error` controls production stopping. The calibration limit is
independent of `target_error` and `n_blocks`. The legacy
`final_error_target_ha` and `final_error_sampling_fraction` fields are accepted
for input compatibility. See [local sampling on multiple devices](afqmc_runtime.md#local-pair-sampling)
for how the proposal is distributed after tuning.

## Size-consistent CCSD trials

The SC-CCSD trials are size-consistent forms of
$|\Psi_T\rangle = (1+\hat T_2)|\Phi'\rangle$ with $|\Phi'\rangle = e^{\hat T_1}|\Phi\rangle$,
built from the CCSD amplitudes with connected $\hat T_2$. For a walker
$\langle\phi|$, the occupied-space matrix $\mathbf N^{\rm NS}$ and its same- and
opposite-spin parts, $\mathbf N^{\rm NS} = \mathbf N^{\rm NS}_{ss} + \mathbf N^{\rm NS}_{os}$,
define four overlaps. The symmetric forms use the symmetric parts, for example
$\mathbf N = \tfrac12\big(\mathbf N^{\rm NS} + (\mathbf N^{\rm NS})^T\big)$.

| Kind | Overlap |
| --- | --- |
| `sc_ccsd` | $\Omega^{\rm SC} = \langle\phi\vert\Phi'\rangle\,\det(\mathbf I + 2\mathbf N/\langle\phi\vert\Phi'\rangle)^{1/2}$ |
| `sc_ccsd_ns` | $\Omega^{\rm SC;NS}$, the same with $\mathbf N^{\rm NS}$ |
| `sc_ccsd_ss` | $\Omega^{\rm SC;SS} = \langle\phi\vert\Phi'\rangle\,\det(\mathbf I + 2\mathbf N_{ss}/\langle\phi\vert\Phi'\rangle)^{1/2}\det(\mathbf I + 2\mathbf N_{os}/\langle\phi\vert\Phi'\rangle)^{1/2}$ |
| `sc_ccsd_ns_ss` | $\Omega^{\rm SC;NS,SS}$, the same with $\mathbf N^{\rm NS}_{ss}$ and $\mathbf N^{\rm NS}_{os}$ |

Each kind's force bias, $v_\gamma = v^0_\gamma + \mathrm{Tr}[\mathbf Y(\hat L_\gamma)]$ (with
$\mathbf Y_{ss} + \mathbf Y_{os}$ for the spin-separated kinds), and local energy
$\langle E\rangle$ are evaluated exactly for its overlap. Each kind can be the guide,
the projected estimator, or both. An SC-CCSD guide measures its own local
energy unless an estimator is named, and the same kind with the same modes in
both roles builds one trial. `make_guide` and `make_estimator` accept the same kinds.

```python
from trot import AFQMC

own = AFQMC(mycc, guide="sc_ccsd")
mixed = AFQMC(mycc, guide="sc_ccsd_ss", estimator="sc_ccsd")
pt = AFQMC(mycc, guide="sc_ccsd_ns", estimator="ptccsd")
cisd = AFQMC(mycc, estimator="sc_ccsd_ns_ss")  # CISD guide
```

RCCSD amplitudes require closed-shell restricted walkers. The two spin blocks
of each matrix are then equal, and each $\det(\cdots)^{1/2}$ is the determinant
of one spin block. UCCSD amplitudes
give an unrestricted trial for restricted or unrestricted walkers, with the
Hamiltonian in the alpha MO basis. The matrices are block diagonal in spin, so
each $\det(\cdots)^{1/2}$ is the product of the square roots of the
determinants of the two spin blocks. The beta orbitals `mo_coeff_b` are used as given and need not be
orthonormal in the alpha basis.

The force bias and local energy do not depend on the branch of a square root,
but the overlap ratio does. The propagation step continues every root from the
previous walker. The sign that keeps it continuous is absorbed into the new
walker by rescaling one occupied column, so the principal-root overlap of a
stored walker is its continued overlap. An unrestricted SC estimator keeps its
roots per walker in `PropState.branch`. The mixed-estimator block continues
them at every propagation step, stochastic reconfiguration copies them with their walkers,
and `dump_prop_state_npz` and `load_prop_state_npz` save and restore them.

The `compression`, `pair_sampling`, `guide_modes`, and `estimator_modes`
options apply as for CISD and PT-CCSD. Every kind stores the eigenmodes of the
same-spin and opposite-spin doubles, the `sc_ss` and `sc_os` records (`sc_uss`
and `sc_uos` for UCCSD) under `trial/derived`. Eigenvalues are float64 and,
under mixed precision, modes float32. The combined kinds use the sum of the
two, as $\mathbf N^{\rm NS} = \mathbf N^{\rm NS}_{ss} + \mathbf N^{\rm NS}_{os}$, so all
four kinds share one representation at any truncation. With compressed modes
and sampling enabled, an SC guide that controls the population tunes the
walker–Cholesky sampler of its block energy, and an SC estimator tunes the
component sampler that PT-CCSD estimators use. Dense SC trials are measured deterministically. For a guide
configured through `cisd_workflow`, `n_mode_chunks` applies the modes in that
many sequential chunks to bound memory. See
[SC-CCSD kernels](cc_measurements.md#size-consistent-ccsd-kernels).

### All four kinds from one trajectory

`estimator="sc_ccsd_all"` measures the energies of all four overlaps on the
walkers of one guide. With an SC guide, named or prebuilt, the guide's kind is
one of the four energies and controls the population, and the guide's own
local energy is not evaluated unless `measure_guide_energy=True`; the four SC
guides thus give all sixteen guide and energy combinations. With any other
guide, `sc_ccsd` controls the population. The
estimator uses an SC guide's mode records and Cholesky tensors, and its
doubles work per Cholesky vector is that of one spin-separated estimator. With
compressed modes and sampling enabled, it tunes one walker–Cholesky pair
sampler so that every kind meets the tail target.

```python
from trot import AFQMC
from trot.meas.sc_all import kind_results

af = AFQMC(mycc, guide="sc_ccsd_ss", estimator="sc_ccsd_all", compression=0.01)
energy, error = af.kernel()  # the guide's kind, sc_ccsd_ss
energies = kind_results(af.qmc_result, h0=float(af.job.ham_data.h0))
```

`kind_results` applies the driver's block cleanup and error analysis (Gamma
by default) to each kind's own production block energies. `make_estimator(staged, "sc_ccsd_all",
primary=...)` builds the estimator for a custom guide, with `primary` (default
`sc_ccsd`) naming the kind whose energy controls the population.

## Frozen natural orbitals

Trial-only frozen natural orbitals (FNOs) restrict the virtual space used for the
amplitudes. The Hamiltonian and walkers still span all spatial orbitals after
physical frozen-core removal. For UCCSD, alpha and beta can have different
retained counts. Keep both full MO rotation matrices, including the discarded
columns. PySCF orders the columns within each spin as core, occupied, retained
virtual, discarded virtual.

```python
from pyscf import cc, mp
from trot.staging import stage

ncore = 2
ump2 = mp.UMP2(mf, frozen=ncore).run()  # mf is a converged UHF object
frozen, mo_fno = ump2.make_fno(thresh=1.0e-3)
mycc = cc.UCCSD(mf, frozen=frozen, mo_coeff=mo_fno)
mycc.verbose = 5
mycc.kernel()
staged = stage(mycc, norb_frozen_core=ncore, cache="trial_fno.h5")
```

Staging preserves the two frozen-index lists. Their occupied prefixes must
match the common AFQMC frozen core for unrestricted trials. The Hamiltonian
uses the full alpha FNO basis, and the trial retains the full beta-to-alpha
rotation. The combined pair dimension is $o_\alpha v_\alpha + o_\beta v_\beta$,
with $o$ and $v$ counting active occupied and retained virtual orbitals. FNO
selection and subsequent compression of the pair matrix are independent.

For low-level PT-UCCSD construction, pass compact `t1a`, `t1b`, `t2aa`,
`t2ab`, `t2bb` and full `mo_coeff_b` to `make_ptuccsd_trial_data` or
`make_ptuccsd_thouless_mode_trial_data`. Use `t2_layout="pyscf"` for PySCF
arrays. Precomputed PT modes without amplitudes need
`nvir_t_outer=(discarded_alpha, discarded_beta)`. The legacy default is
`(0, 0)`. UCISD mode caches infer the retained space from the singles.

For restricted PT-CCSD, pass compact `t1`, `eigenvalues`, and `modes` to
`make_ptccsd_thouless_mode_trial_data` with
`nvir_t_outer=norb - nocc - nvir_fno`. A full `mo_t` or full-width `t1`
allows the factory to infer the outer count. For an older zero-padded mode
archive, keep the full singles and slice `modes[:, :, :nvir_fno]` using the
known retained count. This reuses the original decomposition.

## Implementation names

| Representation | Modules under `trot.trial` and `trot.meas` |
| --- | --- |
| Dense CISD | `cisd`, `ucisd` |
| CISD doubles modes | `cisd_modes`, `ucisd_modes` (combined spin pair matrix) |
| Dense Thouless PT estimator | `ptccsd`, `ptuccsd` |
| Thouless PT modes | `ptccsd_modes`, `ptuccsd_modes` |
| Size-consistent CCSD, dense and modes | `sc_ccsd`, `sc_uccsd`; shared measurement code in `trot.meas.sc_common`; all four kinds in `trot.meas.sc_all` |

UCISD retains spin-block contractions for cases such as unrestricted or
generalized walkers, complex inputs, and low-memory local energy. The factorized
exponential PT-UCCSD propagation guide also lives in `ptuccsd_modes`.
Historical imports through `cisd_k`, `ucisd_k`, `ucisd_k_modes`, `pt2ccsd`,
`pt2uccsd`, and `ptuccsd_thouless` resolve through the [module aliases](../trot/_module_aliases.py).
The tag `archive/pt-estimators-before-cleanup` contains the historical fixed-HF
PT estimator and dense exponential-guide experiments. For contraction details,
see [CC measurement kernels](cc_measurements.md).
