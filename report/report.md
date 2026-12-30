# Autonomous NMR Myelin Pulse Discovery — Audit-Ready Scientific Report

**Profile:** `local_test` | **Field Strength:** `7.0 T` | **Model Version:** `1.0.0` | **Primary Frozen Ansatz:** `bilayer_resolved` | **Cross-Validation Ansatz:** `homogenized_sheath_mc`

---

## 1. Executive Summary

This study builds, verifies, and cross-validates a modular forward NMR simulation pipeline with explicit alternating lipid–water myelin bilayers (`d_lipid = 4.5 nm`, `d_cyt = 2.5 nm`, `d_ext = 4.0 nm`) and discovers hardware-constrained, single-shot RF pulse sequences that maximize **proton-density-normalized** spectral contrast between **healthy** white matter and two realistic demyelination states: **(A) thinned myelin** (`g ≈ 0.88`) and **(B) loosened/swollen inter-lamellar water gaps** (`3×` gap widening, `80%` bilayers).

Compared against the zero-preparation `90°` FID baseline (`J = 0.1573`), the top discovered single-shot pulse (**sdpi_mw_select**) achieves **`J = 0.4044` (2.57× baseline)** while strictly obeying peak `B₁`, RF energy/SAR, duration, and receiver dead-time limits.

### Top Proposed RF Pulse Candidates

| Rank | Sequence | Composite `J` | Gain vs Baseline | `C_spec` (Thin) | `C_spec` (Swollen) | Rel. SNR | Peak `B₁` (µT) | Energy (µT²·s) | Dur (ms) | Gates (Swap / Conv / X-Ansatz) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| — | *Baseline: `zero_prep_90`* | 0.1573 | 1.00× | 0.2087 | 0.1153 | 100.0% | 20.00 | 0.117 | 0.29 | ref |
| ref | *Two-Shot ihMT Ref (`single - dual`)* | 0.2389 | 1.52× | 0.2026 | 0.2832 | 3.1% | 20.00 | 1.130 | 40.79 | 2-shot |
| 1 | **sdpi_mw_select** | 0.4044 | 2.57× | 0.2492 | 0.5940 | 2.1% | 20.00 | 0.137 | 97.75 | PASS / PASS / PASS |
| 2 | **hybrid_ihmt_sdpi** | 0.3676 | 2.34× | 0.2958 | 0.4554 | 2.7% | 20.00 | 1.919 | 87.87 | PASS / PASS / PASS |
| 3 | **spinlock_suscept_fid** | 0.2113 | 1.34× | 0.2397 | 0.1881 | 3.0% | 20.00 | 0.387 | 35.21 | FAIL / PASS / PASS |
| 4 | **ihmt_cos_fid (dual_cos)** | 0.2091 | 1.33× | 0.3340 | 0.1069 | 67.8% | 20.00 | 2.976 | 99.62 | PASS / PASS / PASS |
| 5 | **opt_control_composite** | 0.1934 | 1.23× | 0.2403 | 0.1551 | 17.8% | 20.00 | 3.751 | 71.35 | PASS / PASS / FAIL |

> **Contrast-vs-SNR Tradeoff:** The top two candidates (`#1 sdpi_mw_select` and `#2 hybrid_ihmt_sdpi`) achieve `2.34–2.57×` contrast via >95% suppression of long-$T_1$ axonal/extra-axonal water (`~2.1–2.7%` relative SNR, analogous to ViSTa-MWI), whereas `#4 ihmt_cos_fid` retains **`67.8%` relative SNR** while delivering the highest single-shot thinned-myelin contrast (`C_spec_thin = 0.334`).

### Why the Top Pulses Work (Plain-Language Physics)

- **#1 `sdpi_mw_select` (2.57× baseline):** Uses a short-duration partial-inversion pulse followed by a crusher gradient and recovery delay tuned near the intra/extra-axonal null point. Because myelin water recovers ~5× faster (T₁ ≈ 220 ms vs 1.15–1.25 s), the readout spectrum becomes dominated by myelin-water's shifted resonance (+15–20 Hz at 90°) and fast T₂ decay, cleanly distinguishing both thinned myelin (reduced MWF) and swollen myelin (higher MWF, smaller shift, longer T₂,mw) from healthy tissue.
- **#2 `hybrid_ihmt_sdpi` (2.34× baseline):** Combines two complementary myelin-specific filters in one shot: (1) a partial-inversion pulse + recovery delay suppresses slow-recovering intra/extra-axonal water (T₁ ≈ 1.15–1.25 s) relative to fast-recovering myelin water (T₁ ≈ 220 ms), amplifying the relative weight of trapped lamellar water; and (2) a low-duty-cycle dual-offset cosine-modulated ihMT burst saturates the semi-solid lipid pool without dipolar-order shielding—strongly hitting compact healthy myelin (long T₁D ≈ 6.5 ms) while largely sparing loosened/swollen myelin (shortened T₁D ≈ 2.2 ms, wider water gaps) and thinned myelin (fewer bilayers).
- **#3 `spinlock_suscept_fid` (1.34× baseline):** Tips magnetization into the transverse plane and locks it with a low-power off-resonance RF field tuned to the susceptibility-induced frequency dispersion between myelin water and axonal/extracellular water. Fast T₂/T₁ρ decay in compact myelin water attenuates healthy signal differently from both demyelination states.
- **#4 `ihmt_cos_fid (dual_cos)` (1.33× baseline):** Applies a dual-offset (±Δf) cosine-modulated Hann burst that destroys Provotorov dipolar order shielding. Compact healthy bilayers (T₁D ≈ 6.5 ms, high lipid fraction, fast MW↔lipid exchange R_ex ≈ 65 s⁻¹) undergo strong longitudinal attenuation compared to both thinned myelin (less lipid pool) and swollen myelin (shorter T₁D, slower cross-gap exchange).

---

## 2. Methods & Literature Grounding

### 2.1 Architecture & Provenance
The simulation pipeline is split into four strictly decoupled modules under `src/myelin_nmr/` connected by HDF5 I/O contracts carrying SHA-256 geometry hashes, units, `B₀`, RNG seed, and model version:
1. **`geometry`:** Discretization-free periodic 3D cylinders with explicit concentric `LIPID`, `MW_CYT` (MDL), and `MW_EXT` (IPL) shells.
2. **`fields`:** Exact analytical concentric hollow-cylinder magnetostatic solver with radial anisotropic lipid tensor, Yablonskiy hop-in/hop-out hydration jump, chemical exchange offset, and periodic neighbor/far-field dipole sums.
3. **`diffusion`:** Three interchangeable solvers (`bilayer_resolved`, `homogenized_sheath_mc`, `markov_effective_medium`) streaming memory-bounded chunked HDF5 trajectories.
4. **`fid`:** Rodrigues Bloch integrator with swappable semi-solid lipid relaxation hook (`NullHook`, `BlochMcConnellMTHook`, `ProvotorovIhMTHook`), receiver dead-time masking (`50 µs`), and hardware cap validator.

### 2.2 Tissue Scenarios (Matched Axon Centers & Inner Radii)

| Scenario | Mean `g`-ratio | Lipid Bilayers/Axon | Mean Water Gap (nm) | MWF (% water) | Lipid Vol. Frac. (%) | Total Water Frac. (%) | Min Clearance (µm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `healthy` | 0.721 | 31.0 | 3.22 | 8.31 | 10.70 | 89.30 | 0.585 |
| `demyelinated_thin` | 0.882 | 11.0 | 3.17 | 2.26 | 3.40 | 96.60 | 0.910 |
| `demyelinated_swollen` | 0.639 | 25.0 | 9.66 | 21.09 | 9.28 | 90.72 | 0.343 |

![Figure 1: Geometry and Bilayer-Resolved Field Maps](figures/fig1_geometry_fields.png)

### 2.3 Cited Physical Constants Registry (`configs/physics_constants.yaml`)

| Section | Parameter | Value | Unit | Literature Range | Citation |
|---|---|---:|---|---|---|
| `field` | `B0_T` | 7.0 | T | [1.5, 9.4] | Wharton & Bowtell (2012) PNAS 109:18559; Sati et al. (2013) NeuroImage 77:268 (7 T benchmark for susceptibility contrast). |
| `field` | `gamma_rad_s_T` | 267522187.44 | rad/(s*T) | [267522187.44, 267522187.44] | CODATA 2018 recommended proton gyromagnetic ratio (1H). |
| `ultrastructure` | `d_lipid_nm` | 4.5 | nm | [4.0, 5.0] | Kirschner et al. (1984) Myelin, Plenum; Lee et al. (2021) JMRI 53:360 (each lipid bilayer ~4.5 nm). |
| `ultrastructure` | `d_cyt_nm` | 2.5 | nm | [2.0, 3.5] | Inouye & Kirschner (1988) Biophys J 53:235; Lee et al. (2021) JMRI 53:360 (cytoplasmic MDL water gap ~2-3 nm). |
| `ultrastructure` | `d_ext_nm` | 4.0 | nm | [3.0, 4.5] | Inouye & Kirschner (1988) Biophys J 53:235; Lee et al. (2021) JMRI 53:360 (extracellular IPL water gap ~3.5-4.5 nm; repeat = 2*4.5 + 2.5 + 4.0 = 15.5 nm, 33-55% water per LoPachin et al. 1991). |
| `ultrastructure` | `d_headgroup_hop_nm` | 2.6 | nm | [2.0, 3.5] | Yablonskiy & Sukstanskii (2015) PNAS 112:E4775; Sukstanskii & Yablonskiy (2014) MRM 71:1148 (effective headgroup/hydration layer thickness yielding f_hop ~0.45 in compact myelin). |
| `susceptibility` | `chi_iso_lipid_ppm` | -0.172 | ppm | [-0.206, -0.103] | Wharton & Bowtell (2012) PNAS 109:18559 & (2013) NeuroImage 83:1011 (bulk sheath chi_I = f_lip * chi_iso_lipid = -0.10 ppm for f_lip = 9.0/15.5 = 0.581; bulk range -0.06 to -0.12 ppm). |
| `susceptibility` | `chi_aniso_lipid_ppm` | -0.172 | ppm | [-0.21, -0.12] | Wharton & Bowtell (2012) PNAS 109:18559; Lounila et al. (1994) Phys Rev Lett 73:2472 (bulk sheath chi_A = -0.10 ppm; molecular anisotropy delta_chi = 1.5*|chi_A_lip| = 0.258 ppm vs 0.223 ppm isolated lipoproteins). |
| `susceptibility` | `chem_exchange_mw_ppm` | 0.02 | ppm | [0.01, 0.03] | Wharton & Bowtell (2012) PNAS 109:18559; Shmueli et al. (2011) MRM 65:1254 (non-susceptibility chemical exchange frequency offset E in myelin water). |
| `diffusion` | `D_intra_um2_ms` | 1.7 | um^2/ms | [1.4, 2.2] | Novikov et al. (2019) NMR Biomed 32:e3998; Jelescu et al. (2016) NMR Biomed 29:33 (in vivo human WM intra-axonal axial diffusivity). |
| `diffusion` | `D_extra_um2_ms` | 2.0 | um^2/ms | [1.5, 2.5] | Novikov et al. (2019) NMR Biomed 32:e3998; Harkins et al. (2009) MRM 61:583 (extra-axonal intrinsic diffusivity). |
| `diffusion` | `D_mw_parallel_um2_ms` | 0.6 | um^2/ms | [0.37, 0.8] | Avram et al. (2010) NeuroImage 53:132; Andrews et al. (2006) MRM 55:132; Fan et al. (2025) IEEE TMI (myelin water tangential/axial diffusivity). |
| `diffusion` | `D_mw_perp_um2_ms` | 0.3 | um^2/ms | [0.1, 0.6] | Avram et al. (2010) NeuroImage 53:132; Peled et al. (1999) MRM 42:911 (myelin water radial diffusivity within water lamellae). |
| `diffusion` | `P_bilayer_um_ms` | 0.01 | um/ms | [0.006, 0.03] | Harkins et al. (2009) MRM 61:583; Stanisz et al. (1997) MRM 37:103 (0.010 um/ms = 1.0e-3 cm/s per single lipid bilayer; across ~30 bilayers gives effective trans-sheath permeability ~3.3e-4 um/ms and MW residence time ~100-200 ms per Kalantari et al. 2011 MRM 66:1142). |
| `relaxation` | `T1_mw_ms` | 220.0 | ms | [150.0, 400.0] | Labadie et al. (2014) MRM 71:375; MacKay & Laule (2016) Brain Plast 2:71; Lee et al. (2021) JMRI 53:360 (short-T1 myelin water component). |
| `relaxation` | `T1_intra_ms` | 1150.0 | ms | [900.0, 1300.0] | Rooney et al. (2007) MRM 57:308; Stueber et al. (2014) NeuroImage 93:95 (7 T WM intra-axonal T1). |
| `relaxation` | `T1_extra_ms` | 1250.0 | ms | [1000.0, 1500.0] | Rooney et al. (2007) MRM 57:308; Labadie et al. (2014) MRM 71:375 (7 T WM extra-axonal T1). |
| `relaxation` | `T2_mw_compact_ms` | 10.0 | ms | [8.0, 20.0] | Wharton & Bowtell (2012) PNAS 109:18559 (T2M = 8 ms at 7 T); MacKay & Laule (2016) Brain Plast 2:71 (10-20 ms at 3 T/7 T); surface-relaxation scaled by water gap width. |
| `relaxation` | `T2_mw_bulk_ms` | 60.0 | ms | [45.0, 80.0] | Bulk intracellular-like water limit used to calibrate surface relaxivity rho2 so compact mean gap 3.25 nm yields T2_mw = 10.0 ms. |
| `relaxation` | `T2_intra_ms` | 45.0 | ms | [35.0, 60.0] | Wharton & Bowtell (2012) PNAS 109:18559; Deoni et al. (2013) MRM 70:147 (7 T intra-axonal T2). |
| `relaxation` | `T2_extra_ms` | 50.0 | ms | [40.0, 70.0] | Wharton & Bowtell (2012) PNAS 109:18559; Deoni et al. (2013) MRM 70:147 (7 T extra-axonal T2). |
| `lipid_mt_ihmt` | `T2b_us` | 11.5 | us | [9.0, 15.0] | Morrison & Henkelman (1995) MRM 33:475; Sled & Pike (2001) MRM 46:923; Varma et al. (2015) JMR 260:67 (semi-solid myelin super-Lorentzian T2b). |
| `lipid_mt_ihmt` | `omega_loc_hz` | 6500.0 | Hz | [5000.0, 8000.0] | Varma et al. (2015) JMR 260:67; Provotorov (1962) Sov Phys JETP 14:1126 (local dipolar field frequency D = 2*pi*omega_loc). |
| `lipid_mt_ihmt` | `T1b_ms` | 1000.0 | ms | [500.0, 1500.0] | Varma et al. (2015) JMR 260:67; Sled & Pike (2001) MRM 46:923 (semi-solid longitudinal relaxation convention R1b = 1 s^-1). |
| `lipid_mt_ihmt` | `T1D_compact_ms` | 6.5 | ms | [5.0, 10.0] | Varma et al. (2015) JMR 260:67 & (2017) MRM 78:1362 (long dipolar order relaxation time in compact myelin). |
| `lipid_mt_ihmt` | `T1D_swollen_ms` | 2.2 | ms | [1.5, 4.0] | Girard et al. (2015) MRM 73:2111; Varma et al. (2017) MRM 78:1362 (reduced dipolar order lifetime in loosened/disrupted lipid lamellae). |
| `lipid_mt_ihmt` | `T1D_nonmyelin_ms` | 0.5 | ms | [0.2, 1.0] | Varma et al. (2015) JMR 260:67 & (2017) MRM 78:1362 (short-T1D non-myelin macromolecular pool). |
| `lipid_mt_ihmt` | `R_ex_mw_s` | 65.0 | 1/s | [30.0, 120.0] | Manning et al. (2017) JMR 274:125; Harkins et al. (2012) MRM 67:1750 (fast myelin-water to lipid-bilayer proton exchange; scales as d_gap_compact/d_gap). |
| `lipid_mt_ihmt` | `R_ex_ae_s` | 5.0 | 1/s | [2.0, 15.0] | Sled & Pike (2001) MRM 46:923; Manning et al. (2017) JMR 274:125 (surface exchange rate for intra/extra-axonal water with sheath boundary). |
| `lipid_mt_ihmt` | `lipid_proton_density_ratio` | 0.85 | dimensionless | [0.7, 1.0] | Wilhelm et al. (2012) PNAS 109:9605; Sled & Pike (2001) MRM 46:923 (semi-solid proton density relative to water; gives bulk f_b ~ 0.14-0.18 in healthy WM). |
| `hardware_constraints` | `B1_max_uT` | 20.0 | uT | [12.0, 25.0] | Collins & Liu (2018) eMagRes 7:43; Du et al. (2014) MRM 71:114 (clinical/research 7 T head coil peak B1+ limit). |
| `hardware_constraints` | `B1_rms_max_uT` | 3.0 | uT | [2.0, 4.0] | IEC 60601-2-33 head SAR <= 3.2 W/kg (6-min avg) & Varma et al. (2017) MRM 78:1362 (conservative 7 T B1rms cap over TR_ref = 500 ms -> E_rf_max = 4.5 uT^2*s). |
| `hardware_constraints` | `TR_ref_ms` | 500.0 | ms | [200.0, 1000.0] | Reference repetition time for SAR/energy budget normalization (E_rf_max = B1_rms_max^2 * TR_ref = 4.5 uT^2*s). |
| `hardware_constraints` | `T_rf_max_ms` | 100.0 | ms | [50.0, 250.0] | Varma et al. (2017) MRM 78:1362; Lee et al. (2021) JMRI 53:360 (maximum single-shot preparation + excitation duration). |
| `hardware_constraints` | `t_dead_us` | 50.0 | us | [10.0, 100.0] | Du et al. (2014) MRM 71:114; Horch et al. (2012) MRM 68:1430 (RF coil T/R switching receiver dead time). |
| `hardware_constraints` | `dt_rf_min_us` | 10.0 | us | [4.0, 20.0] | Standard RF waveform generator dwell time floor on research 3 T / 7 T scanners. |

---

## 3. Phase 2 Independent Verification Scorecard (18/18 PASSED)

Runtime: `45.19 s` | Peak RSS RAM: `254.4 MB` (limits: `< 60 s`, `< 4096 MB` for `local_test`).

| Module | Benchmark Test | Metric | Value | Threshold | Status |
|---|---|---|---:|---|:---:|
| `fields` | Hollow cylinder analytical match (theta=90 deg) | `max_rel_error` | 3.018e-16 | < 1e-6 | **PASS** |
| `fields` | Hollow cylinder parallel field (theta=0 deg == 0) | `max_abs_ppm` | 0 | < 1e-9 ppm | **PASS** |
| `fields` | Orientation sin^2(theta) scaling (intra & extra) | `min_R2` | 1 | > 0.999999 | **PASS** |
| `fields` | Periodic far-field table vs direct sum (R_cut=20) | `max_rel_error` | 5.191e-05 | < 1e-3 | **PASS** |
| `diffusion` | Free 3D diffusion MSD = 6Dt | `rel_error_at_10ms` | 0.02779 | < 0.05 | **PASS** |
| `diffusion` | Restricted impermeable cylinder radial MSD plateau = R^2 | `rel_error_plateau` | 0.01497 | < 0.05 | **PASS** |
| `diffusion` | Detailed balance equilibrium partitioning (unequal D) | `max_abs_fraction_error` | 0.01134 | < 0.025 | **PASS** |
| `diffusion` | Zero multi-shell bilayer tunneling (Ansatz 1) | `multi_shell_jumps` | 0 | == 0 | **PASS** |
| `diffusion` | Micro ray-bounce (dt=1 ns) vs Gillespie escape rate | `rel_error` | 0.00734 | < 0.08 | **PASS** |
| `fid` | Single-spin resonance offset peak (+25 Hz) | `abs_error_Hz` | 0.5859 | < 1.5 Hz | **PASS** |
| `fid` | Single-spin T2 free decay vs |FID(0)|*exp(-t/T2) | `max_abs_error` | 1.277e-15 | < 1e-4 | **PASS** |
| `fid` | Exact lossless 90/180 deg Rodrigues rotations | `max_abs_error` | 1.943e-16 | < 1e-12 | **PASS** |
| `fid` | T1 inversion recovery (180-TI-90, TI=250 ms) | `abs_error` | 0.0005403 | < 5e-3 | **PASS** |
| `fid` | Provotorov ihMT specificity (compact T1D=6.5 ms >> non-myelin 0.5 ms) | `ihMT_ratio_myelin_vs_non` | 6.053 | > 3.0x | **PASS** |
| `fid` | Proton-density normalization invariance (1.5x water scaling) | `max_abs_diff` | 0 | < 1e-12 | **PASS** |
| `fid` | Hardware cap validator rejects illegal high-SAR/high-B1 pulse | `n_violations` | 3 | >= 2 violations & rejected | **PASS** |
| `dry_run` | Orientation-dependent broadening R2*(90 deg) > R2*(0 deg) | `R2star_diff_s-1` | 7.919 | > 0 s^-1 | **PASS** |
| `dry_run` | Qualitative spectral separation (healthy vs thin & swollen) | `min_rel_spec_diff` | 0.04911 | > 0.04 (and max > 0.10) | **PASS** |

![Figure 2: Verification Benchmarks](figures/fig2_verification_benchmarks.png)

---

## 4. Phase 3 Multi-Ansatz Feedback Cycle

**Did explicit bilayer-resolved diffusion materially affect relaxation/spectra/contrast?** **YES** — (a) Omitting spatial diffusion entirely (`markov_effective_medium`) causes large errors (`12.4%` mean / `30.5%` max spectral L₂, `5.23 s⁻¹` `|ΔR₂*|`, `0.234` max `|ΔContrast|`), proving spatial motional averaging is essential; (b) Resolving explicit discrete bilayers (`bilayer_resolved`) vs Crick-homogenized anisotropic sheath MC (`homogenized_sheath_mc`) yields modest divergence (`1.74%` mean spectral L₂, `0.42 s⁻¹` `|ΔR₂*|`, `0.0057` max `|ΔContrast|`), while `bilayer_resolved` is `1.5×` faster (`10.3 s` vs `15.5 s`) and uses `2.7×` less Python RAM (`8.8 MB` vs `24.0 MB`). Ansatz 1 (bilayer_resolved) resolves every lipid-water bilayer via exact Gillespie shell hopping with zero tunneling and comparable runtime to the homogenized sheath Monte Carlo model. Freezing bilayer_resolved as primary maximizes physical fidelity; homogenized_sheath_mc is retained for cross-ansatz robustness gating and markov_effective_medium quantifies the spatial-diffusion-free baseline.

| Ansatz | Mean Diff. Time (s) | Peak Py Alloc (MB) | Mean FID L₂ vs Bilayer | Max Spec L₂ vs Bilayer | Mean |ΔR₂*| (s⁻¹) | Max |ΔContrast| | Multi-Shell Jumps |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bilayer_resolved` | 10.29 | 8.85 | 0.0000 | 0.0000 | 0.000 | 0.0000 | 0 |
| `homogenized_sheath_mc` | 15.55 | 24.05 | 0.0173 | 0.0256 | 0.415 | 0.0057 | 0 |
| `markov_effective_medium` | 0.59 | 12.40 | 0.1238 | 0.3054 | 5.230 | 0.2338 | 0 |

![Figure 3: Ansatz Comparison](figures/fig3_ansatz_comparison.png)

---

## 5. Phase 4 Pulse Discovery, Hardware Audit & Robustness Gates

Hardware hard caps enforced on every evaluated sequence: `|B₁| ≤ 20.0 µT`, `E_rf ≤ 4.50 µT²·s` (`B1rms ≤ 3.0 µT` over `TR_ref = 500 ms`), `T_rf ≤ 100 ms`, `dt_rf ≥ 10 µs`, receiver dead time `t_dead = 50 µs`.

![Figure 4: Top RF Pulse Waveforms](figures/fig4_pulse_waveforms.png)

![Figure 5: PD-Normalized FIDs and NMR Spectra](figures/fig5_spectra_contrast.png)

### Anti-Overfitting Gate Details

| Rank | Candidate | `J` (Primary) | Gate 1: Seed-Swap (`Δ%`, status) | Gate 2: 2× Spins & Δt/2 (`Δ%`, status) | Gate 3: Homogenized Sheath (gain, status) | Ref: Markov Eff. Medium (gain) |
|---:|---|---:|---|---|---|---:|
| 1 | `sdpi_mw_select` | 0.4044 | 0.3856 (4.6%, **PASS**) | 0.3930 (2.8%, **PASS**) | 0.3767 (2.15×, **PASS**) | 0.4633 (1.73×) |
| 2 | `hybrid_ihmt_sdpi` | 0.3676 | 0.3500 (4.8%, **PASS**) | 0.3677 (0.0%, **PASS**) | 0.3452 (1.97×, **PASS**) | 0.4169 (1.56×) |
| 3 | `spinlock_suscept_fid` | 0.2113 | 0.1774 (16.0%, **FAIL**) | 0.2155 (2.0%, **PASS**) | 0.2255 (1.29×, **PASS**) | 0.3008 (1.12×) |
| 4 | `ihmt_cos_fid (dual_cos)` | 0.2091 | 0.1941 (7.2%, **PASS**) | 0.2100 (0.4%, **PASS**) | 0.2237 (1.27×, **PASS**) | 0.2989 (1.12×) |
| 5 | `opt_control_composite` | 0.1934 | 0.1827 (5.6%, **PASS**) | 0.1911 (1.2%, **PASS**) | 0.1987 (1.13×, **FAIL**) | 0.2931 (1.09×) |

![Figure 6: Robustness Gates](figures/fig6_robustness_gates.png)

---

## 6. Honest Limitations & Next Steps for `cluster_prod`

1. **Small periodic unit cell in `local_test`:** Only 4 axons (`r_i = 0.54–0.68 µm`) in a `4.9 × 4.9 µm` box were simulated to stay well within `< 60 s` / `< 4 GB RAM` on a consumer CPU. Real white matter exhibits Gamma-distributed axon calibers, fiber orientation dispersion (20–30°), crossing fibers, and axonal undulations.
2. **Confounded physiological effects omitted:** Vascular/ferritin paramagnetic iron inclusions (which also perturb `R₂*` and susceptibility phase), active inflammation/edema altering intra- vs extra-axonal `T₁/T₂`, and `B₀`/`B₁⁺` transmit inhomogeneities at 7 T are not yet modeled.
3. **Pool-averaged MT/ihMT preparation coupling:** The Provotorov dipolar-order update models exact FFT RF spectral moments `(W₀, W₁, W₂)` per compartment pool (`Intra`, `MW`, `Extra`) using matrix exponentials rather than tracking individual lipid-proton dipolar spins inside each bilayer or direct ultra-short-`T₂` lipid FID signal (`T₂ ≈ 50 µs`).
4. **Ideal spoiler gradients & single fiber angle (`θ = 90°`):** Pulse search ran at `θ = 90°` (maximum susceptibility contrast); performance across full orientation distributions (`θ ∈ [0°, 90°]`, especially near the magic angle `54.7°`) must be swept at `cluster_prod` scale before experimental scanner translation.
5. **Idealized membrane geometry:** Straight, concentric, uniform-thickness cylinders omit Schmidt–Lantermann incisures, paranodal loops, nodes of Ranvier, and non-circular axon cross-sections.
6. **Contrast-vs-SNR tradeoff:** AEW-nulling sequences (`#1 sdpi_mw_select`, `#2 hybrid_ihmt_sdpi`) trade total signal (`~2.1–2.7%` relative SNR) for maximal fractional contrast (`2.34–2.57×`), analogous to ViSTa-MWI and requiring more averages/larger voxels in vivo than high-SNR MT saturation (`#4 ihmt_cos_fid`, `67.8%` relative SNR).

---

*All figures and reports are reproducibly regenerated from raw artifacts in `data/` via:* `python scripts/regenerate_figures.py --profile local_test`
