# Photonic Benchmarks

## Contents:
- [Overview](/README.md#overview)
- [Setup](/README.md#setup)
- [First Run Guide](/README.md#run-the-square-convergence-study)
- [Geometry used in the example studies](/README.md#reference-benchmark)
- [Current Findings](/README.md#curent-findings)
- [Framework Layout](/README.md#architecture)

## Overview
A Python framework under development for comparing rigorous
coupled-wave analysis (RCWA) solvers using a shared physical model, numerical settings and output conventions. 

The current benchmark compares:

- [FMMax](https://github.com/facebookresearch/fmmax)
- [S4](https://web.stanford.edu/group/fan/S4/)
- [MetaRCWA](https://github.com/RodionovSA/metarcwa)

The initial case is a periodic array of square-particle particles between two homogeneous layers. The solver adapter return total reflectance and transmittance for separate s- and p-polarised incident plane waves. The studies vary the number of retained Fourier harmonics, the real-space sampling resolution and the Fourier-factorisation formulations. 

## Setup

The development environment uses Ubuntu 22.04 under WSL 2, Linux x86-64, CPython 3.12.16 and uv 0.13.7. 

From the repository root, install the locked Python dependencies:

```bash
uv sync --locked
```

[`uv.lock`](uv.lock) records the Python package version and Git revisions, including FMMax, MetaRCWA, and its MetaShapes and DisperTorch dependencies.

### S4

The 3-solver benchmark also requires a seperate S4 installation. The development environment uses a locally patched `S4 1.1+benchmark.2` wheel for CPython 3.12 on Linux x86-64, linked against system OpenBLAS, FFTW, and CHOLMOD. The exact patch and build recipe are still being prepared for a new install test. See the [installation notes](docs/current_status.md#installation-limitation) for the current status. 

If you already have the compatible S4 wheel, install it into `.venv` after syncing:

```bash
uv pip install --python .venv/bin/python --no-deps /path/to/s4-1.1+benchmark.2-cp312-cp312-linux_x86_64.whl
.venv/bin/python -c "import S4, fmmax, metarcwa"
```

An exact `uv sync`, including `uv sync --locked` can remove the seperately installed S4 wheel.

## Run the square convergence study

For a first run, use Sampled Direct with the original square-particle model.

1. In [`src/config.yaml`](src/config.yaml), set `nx=ny=96`, use `float64` on the CPU and select circular truncation. The study sweeps `m=n` from 1 through 10.
2. Set the adapter formulations as indicated below in the respective solvers config file. The launcher supplies the study titles and output path. The adapter defaults select the formulations used in the calculation.

| Run | S4 `discretized_epsilon` | S4 `polarization_decomposition` | S4 `polarization_basis` | FMMax `formulation` | MetaRCWA `factorization` |
|---|---|---|---|---|---|
| Analytic Direct | `False` | `False` | `"Default"` | `"fft"` | `None` |
| Sampled Direct | `True` | `False` | `"Default"` | `"fft"` | `None` |
| Sampled Jones | `True` | `True` | `"Jones"` | `"jones"` | `Factorization(method="Jones")` |
| Sampled Normal | `True` | `True` | `"Normal"` | `"normal"` | `Factorization(method="Normal")` |
| Sampled Pol | `True` | `True` | `"Default"` | `"pol"` | `Factorization(method="Pol")` |

3. In [`studies/factorisation/sampled_direct.py`](studies/factorisation/sampled_direct.py) choose a fresh output directory such as `outputs/factorisation/direct/sampled_new/` to preserve the saved references results if you wish.

4. From the repository root, run:
```bash
 .venv/bin/python -m studies.factorisation.sampled_direct
```
The study then saves `square_convergence.csv` and `square_convergence.png.` The CSV records `Rs`, `Rp`, `Ts`, `Tp`, the requested and retained harmonic counts, and the formulation settings. The plot shows `Rs` against the actual number of retained harmonics.

The 96 x 96 setting controls the material raster in FMMax and MetaRCWA. S4 uses its own discretisation settings which you can control in the S4 config file. The solvers also interpret harmonic requests differently, so for comparisons at a matched basis, you should the retained harmonic pairs directly.

## Reference benchmark

![layered structure_with_square_particle](images/model_square_figure.svg)

| Property | Value |
|---|---|
| Square lattice period | 180 nm in both directions |
| Particle width and height | 60 nm × 60 nm |
| Homogeneous planarization layer thickness | 20 nm |
| Patterned layer thickness | 80 nm |
| Incidence-medium permittivity | 1 |
| Planarization and patterned-background permittivity | 2.25 |
| Particle and transmission-medium permittivity | 4 |
| Wavelength | 500 nm |
| Incidence angles | θ = 0 rad, φ = 0 rad |

All materials are lossless and nondispersive. The incidence and
transmission media are semi-infinite. The [original model](examples/model_square.py) and the [zero contrast control](examples/model_square_uniform.py) use the same geometry. But in the control, the square and its background both have relative permittivity of 2.25.

## Curent Findings
See the [discrepancy investigation](docs/square_discrepancy.md) and [current status](docs/current_status.md) for more detailed analysis, study history, open questions, and memory limitations.

![Sampled Direct convergence for the square-particle benchmark](outputs/factorisation/direct/sampled_2/square_convergence.png)

*Sampled Direct at 500 nm and normal incidence. FMMax and MetaRCWA use
the same 96 × 96 raster, while S4 uses its own internal sampling grid.
S4 predicts slightly lower reflectance over the tested harmonic range.*

- **Original offset.** S4 predicts slightly lower reflectance than FMMax and MetaRCWA for the patterned square on the original raster.
- **Real-space sampling.** At 81 identical retained harmonic pairs, refining the FMMax and MetaRCWA raster from 48 × 48 to 576 × 576 reduced the absolute Sampled Direct reflectance gap from S4 from about 0.08156 to 0.00501 percentage points. This suggests that real-space sampling contributes substantially to the discrepancy for this square-particle benchmark.
- **Zero-contrast control.** All five formulation sweeps were flat at R_s $\approx$ 0.01485315, within $2\times10^{-10}$ of the thin-film reference. MetaRCWA consistently gave a slightly higher value within that tolerance.
- **Fourier factorisation.** The studies compare Analytic Direct, Sampled Direct, Sampled Pol, Sampled Normal, and Sampled Jones. Matching the formulation families changes the finite-order results, and a residual gap remains on the original raster. Each solver constructs its interface treatment separately. How much of the Pol, Normal, and Jones gap remains after correcting the raster is still open.
## Architecture

![rough_architecture](/images/architecture.svg)

### Repository layout

| Path | Contents |
|---|---|
| [`examples/`](examples/) | Physical models for the original square and zero-contrast control |
| [`src/`](src/) | Shared configuration and solver adapters |
| [`studies/`](studies/) | Convergence, factorisation, and real-space resolution studies |
| [`outputs/`](outputs/) | Saved CSVs and figures |
| [`docs/`](docs/) | Investigation notes and project status |
| [`archive/`](archive/) | Earlier benchmarks, notebooks, and tests |