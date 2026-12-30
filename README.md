# Autonomous NMR Myelin Pulse Discovery

A modular, CPU-only forward NMR physics simulation and hardware-constrained RF pulse discovery pipeline for distinguishing **myelinated** from **demyelinated** white-matter tissue (thinned myelin sheath and loosened/swollen inter-lamellar water gaps).

## Features

- **Literature-grounded constants (`configs/physics_constants.yaml`):** Every default parameter carries its value, unit, literature range, and citation.
- **Dual execution profiles without code changes:**
  - `local_test` (`configs/local_test.yaml`): 4 periodic axons (`4.9 × 4.9 µm`), 2,000 spins, fast verification (`< 60 s`, `< 4 GB RAM`).
  - `cluster_prod` (`configs/cluster_prod.yaml`): 36 periodic axons (`18 × 18 µm`), 50,000 spins, multi-orientation sweeps.
- **Strict modular architecture (`src/myelin_nmr/`):**
  - `geometry/`: Discretization-free periodic 3D cylinders with explicit alternating lipid–water bilayer shells (`LIPID`, `MW_CYT`, `MW_EXT`).
  - `fields/`: Exact analytical multi-shell Wharton & Bowtell magnetostatic solver with radial anisotropic lipid tensor, Yablonskiy hop-in/hop-out hydration jump, chemical exchange offset, and periodic far-field dipole lookup table.
  - `diffusion/`: Three swappable ansatzes streaming chunked HDF5 `TrajectoryArchive` files:
    1. `bilayer_resolved`: Continuous bulk diffusion with exact ray–circle reflections + exact continuous-time Gillespie shell hopping (zero tunneling).
    2. `homogenized_sheath_mc`: Adaptive sub-stepped Monte Carlo inside a homogenized anisotropic sheath using Crick effective radial diffusivity.
    3. `markov_effective_medium`: Reduced 3-compartment continuous-time Markov exchange (no spatial walk).
  - `fid/`: Numba-accelerated Rodrigues Bloch integrator, swappable semi-solid lipid relaxation hooks (`NullHook`, `BlochMcConnellMTHook`, `ProvotorovIhMTHook` with super-Lorentzian lineshape & FFT spectral moments), hardware hard caps (`B1_max`, RF energy/SAR, duration, dwell time, receiver dead time), and 5 parameterized single-shot pulse families + baseline + 2-shot ihMT reference.
  - `verification/`: Independent Phase 2 verification suite covering analytical benchmarks, MSD/plateau, detailed balance, zero tunneling, 1 ns ray-bounce comparison, exact rotations, $T_1/T_2$, ihMT specificity, PD-normalization invariance, hardware cap enforcement, and qualitative myelinated-tissue dry run.
  - `experiments/`: Phase 3 multi-ansatz comparison and Phase 4 hardware-constrained pulse discovery with Seed-Swap, `2×` spin / `Δt/2` Convergence, and Cross-Ansatz anti-overfitting gates.
  - `reporting/`: Generates 6 publication-grade PNGs, self-contained `report/report.html` (base64 images + offline interactive Plotly sequence explorer), and `report/report.md` directly from `data/`.

## Installation

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

## Running the Pipeline

Run all phases end-to-end:

```bash
MPLBACKEND=Agg .venv/bin/python scripts/run_all.py --profile local_test
# For cluster scale:
MPLBACKEND=Agg .venv/bin/python scripts/run_all.py --profile cluster_prod
```

Or run individual phases:

```bash
MPLBACKEND=Agg .venv/bin/python scripts/run_verification.py --profile local_test
MPLBACKEND=Agg .venv/bin/python scripts/run_ansatz_comparison.py --profile local_test
MPLBACKEND=Agg .venv/bin/python scripts/run_pulse_discovery.py --profile local_test
MPLBACKEND=Agg .venv/bin/python scripts/regenerate_figures.py --profile local_test
```

Run the test suite:

```bash
MPLBACKEND=Agg .venv/bin/pytest -v
```

## Multi-Core Scaling & Google Cloud Batch (Spot)

All hot Numba loops (`bilayer_resolved`, `homogenized_sheath_mc`, `markov_effective_medium`, FID Bloch integration, and far-field/diagnostic grid field evaluation) run with `parallel=True` / `prange` using a deterministic per-spin SplitMix64 PRNG ([`prng.py`](src/myelin_nmr/diffusion/prng.py)), so results are bit-for-bit reproducible across thread counts. Control parallelism via `NUMBA_NUM_THREADS`:

```bash
NUMBA_NUM_THREADS=16 MPLBACKEND=Agg .venv/bin/python scripts/run_all.py --profile cluster_prod
```

To build the CPU-only container locally:

```bash
docker build -t myelin-nmr:latest .
docker run --rm -e NUMBA_NUM_THREADS=8 myelin-nmr:latest --profile local_test
```

To run `cluster_prod` on a low-cost **Spot Google Cloud Batch** VM (default `europe-west4`, `c2d-highcpu-16` — 16 vCPUs, 32 GB RAM), ensure billing and the required APIs (`batch.googleapis.com`, `cloudbuild.googleapis.com`, `artifactregistry.googleapis.com`, `storage.googleapis.com`, `logging.googleapis.com`) are enabled and an output GCS bucket exists, then run:

```bash
PROJECT_ID=your-gcp-project BUCKET=your-gcs-bucket ./cloud/submit_batch.sh
```

Override defaults with `REGION`, `REPO`, `PROFILE`, `MACHINE_TYPE`, `JOB_ID`, or `RUN_PREFIX`. The script builds via Cloud Build, submits [`cloud/batch_job.json.tmpl`](cloud/batch_job.json.tmpl) with `provisioningModel: "SPOT"`, mounts `gs://${BUCKET}` at `/mnt/gcs`, copies `data/` and `report/` to `gs://${BUCKET}/${RUN_PREFIX}/`, and prints the exact status and `gcloud storage cp -r` download commands.

## Repository Layout

```text
├── configs/
│   ├── physics_constants.yaml     # Literature-cited constants & hardware caps
│   ├── local_test.yaml            # Consumer CPU profile (<60s verify, <4GB RAM)
│   └── cluster_prod.yaml          # Full 3D CPU cluster profile
├── src/myelin_nmr/
│   ├── provenance.py              # SHA-256 geometry hash & HDF5 metadata
│   ├── config.py                  # Merged config loader & unit conversions
│   ├── geometry/                  # Canonical discretization-free axon ensembles
│   ├── fields/                    # Bilayer-resolved magnetostatic solver & I/O
│   ├── diffusion/                 # 3 interchangeable diffusion ansatzes & archive
│   ├── fid/                       # RF pulses, hardware caps, Provotorov ihMT, FID
│   ├── verification/              # Phase 2 independent verification suite
│   ├── experiments/               # Phase 3 ansatz matrix & Phase 4 pulse search
│   └── reporting/                 # Matplotlib PNGs, Plotly explorer, HTML/MD reports
├── scripts/                       # CLI entry points & single-script regenerator
├── tests/                         # Pytest unit & verification tests
├── data/                          # Raw HDF5/JSON/NPZ artifacts (with provenance)
└── report/                        # report.html, report.md, and report/figures/*.png
```
