"""Quantitative Phase 2 verification benchmarks for fields, diffusion, FID, and dry run."""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from myelin_nmr.config import SimConfig, load_config
from myelin_nmr.diffusion import (
    BilayerResolvedDiffusion,
    HomogenizedSheathDiffusion,
    MarkovEffectiveMediumDiffusion,
    run_micro_bilayer_raybounce,
)
from myelin_nmr.diffusion.interfaces import TrajectoryChunk
from myelin_nmr.fields import BilayerFieldModel, hollow_cylinder_field_over_b0, save_field_artifact
from myelin_nmr.fid import (
    HardwareConstraints,
    ProvotorovIhMTHook,
    build_ihmt_two_shot_ref,
    build_zero_prep_90,
    simulate_sequence,
    validate_sequence,
)
from myelin_nmr.fid.pulses import _delay_segment, _hard_pulse_segment, RFSequence
from myelin_nmr.geometry import (
    COMP_EXTRA,
    COMP_INTRA,
    COMP_MW,
    AxonCylinder,
    BilayerShell,
    PeriodicAxonEnsemble,
    SHELL_LIPID,
    build_scenario,
    build_tissue_suite,
    make_single_cylinder,
)


def _check_fields_analytical(cfg: SimConfig) -> tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    checks: List[Dict[str, Any]] = []
    # Single hollow cylinder with explicit multi-bilayer shell + exact concentric reference
    r_i, r_o = 1.0, 1.35
    ens90 = make_single_cylinder(r_i, r_o, theta_deg=90.0, box_size_um=12.0, n_repeats=1)
    # Build a cylinder with water gaps for MW evaluation vs exact shell sum
    ens_mw = make_single_cylinder(r_i, r_o, theta_deg=90.0, box_size_um=12.0, n_repeats=6)
    fm90 = BilayerFieldModel.from_config(ens90, cfg, periodic=False, include_hop=False)
    fm0 = BilayerFieldModel.from_config(ens90.with_theta(0.0), cfg, periodic=False, include_hop=False)
    chi_i = fm90.chi_iso
    chi_a = fm90.chi_aniso
    cx = cy = 6.0

    # Test points: intra-axonal + extra-axonal along phi = 0, 35, 90 deg
    r_intra = np.linspace(0.05, 0.95, 16)
    r_extra = np.linspace(1.42, 4.5, 24)
    phis = np.array([0.0, np.deg2rad(35.0), np.deg2rad(90.0)])
    xs_list, ys_list, c_list, k_list, g_list = [], [], [], [], []
    for phi in phis:
        for rr in r_intra:
            xs_list.append(cx + rr * np.cos(phi))
            ys_list.append(cy + rr * np.sin(phi))
            c_list.append(COMP_INTRA)
            k_list.append(0)
            g_list.append(0)
        for rr in r_extra:
            xs_list.append(cx + rr * np.cos(phi))
            ys_list.append(cy + rr * np.sin(phi))
            c_list.append(COMP_EXTRA)
            k_list.append(0)
            g_list.append(0)
    xs = np.asarray(xs_list)
    ys = np.asarray(ys_list)
    cs = np.asarray(c_list, np.int8)
    ks = np.asarray(k_list, np.int64)
    gs = np.asarray(g_list, np.int64)

    num_90 = fm90.eval_delta_b_over_b0(xs, ys, cs, ks, gs)
    ana_90 = hollow_cylinder_field_over_b0(
        xs - cx, ys - cy, r_i, r_o, chi_i, chi_a, np.deg2rad(90.0), include_lorentz_in_shell=False
    )
    rel_err_90 = float(np.max(np.abs(num_90 - ana_90)) / np.max(np.abs(ana_90)))
    checks.append(
        {
            "module": "fields",
            "test": "Hollow cylinder analytical match (theta=90 deg)",
            "metric": "max_rel_error",
            "value": rel_err_90,
            "threshold": "< 1e-6",
            "passed": rel_err_90 < 1.0e-6,
        }
    )

    num_0 = fm0.eval_delta_b_over_b0(xs, ys, cs, ks, gs)
    abs_err_0 = float(np.max(np.abs(num_0)) * 1.0e6)  # ppm
    checks.append(
        {
            "module": "fields",
            "test": "Hollow cylinder parallel field (theta=0 deg == 0)",
            "metric": "max_abs_ppm",
            "value": abs_err_0,
            "threshold": "< 1e-9 ppm",
            "passed": abs_err_0 < 1.0e-9,
        }
    )

    # Check sin^2(theta) scaling across angles
    thetas_deg = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])
    sin2 = np.sin(np.deg2rad(thetas_deg)) ** 2
    vals_in = []
    vals_ext = []
    for td in thetas_deg:
        fmt = BilayerFieldModel.from_config(ens90.with_theta(float(td)), cfg, periodic=False, include_hop=False)
        out = fmt.eval_delta_b_over_b0(
            np.array([cx, cx + 1.8]), np.array([cy, cy]),
            np.array([COMP_INTRA, COMP_EXTRA], np.int8), np.array([0, 0]), np.array([0, 0])
        )
        vals_in.append(out[0] * 1.0e6)
        vals_ext.append(out[1] * 1.0e6)
    vals_in = np.asarray(vals_in)
    vals_ext = np.asarray(vals_ext)
    # Linear R^2 against sin^2(theta)
    def _r2(y: np.ndarray, x: np.ndarray) -> float:
        slope = np.dot(x, y) / np.dot(x, x)
        pred = slope * x
        return float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2))
    r2_in = _r2(vals_in, sin2)
    r2_ext = _r2(vals_ext, sin2)
    checks.append(
        {
            "module": "fields",
            "test": "Orientation sin^2(theta) scaling (intra & extra)",
            "metric": "min_R2",
            "value": min(r2_in, r2_ext),
            "threshold": "> 0.999999",
            "passed": min(r2_in, r2_ext) > 0.999999,
        }
    )

    # Periodic wrap-around artifact check (healthy multi-axon ensemble: table vs direct rcut=20)
    ens_h = build_scenario(cfg, "healthy", theta_deg=90.0)
    fm_p = BilayerFieldModel.from_config(ens_h, cfg, periodic=True, include_hop=True)
    dists_test_x = np.linspace(0.2, ens_h.box_xy_um[0] - 0.2, 20)
    dists_test_y = np.linspace(0.2, ens_h.box_xy_um[1] - 0.2, 20)
    # Pick extra-axonal points safely outside all axons
    pts_x, pts_y = [], []
    flat = ens_h.flatten()
    for xv in dists_test_x:
        for yv in dists_test_y:
            ok = True
            for ka in range(flat.n_axons):
                dx = xv - flat.axon_xy[ka, 0]
                dy = yv - flat.axon_xy[ka, 1]
                dx -= flat.Lx * np.round(dx / flat.Lx)
                dy -= flat.Ly * np.round(dy / flat.Ly)
                if dx * dx + dy * dy < (flat.axon_ro[ka] + 0.1) ** 2:
                    ok = False
                    break
            if ok:
                pts_x.append(xv)
                pts_y.append(yv)
            if len(pts_x) >= 60:
                break
        if len(pts_x) >= 60:
            break
    px = np.asarray(pts_x)
    py = np.asarray(pts_y)
    pc = np.full(len(px), COMP_EXTRA, np.int8)
    pk = np.zeros(len(px), np.int64)
    pg = np.zeros(len(px), np.int64)
    fast_vals = fm_p.eval_delta_b_over_b0(px, py, pc, pk, pg)
    ref_vals = fm_p.eval_direct_sum_delta_b_over_b0(px, py, pc, pk, pg, rcut=20)
    wrap_rel = float(np.max(np.abs(fast_vals - ref_vals)) / max(np.max(np.abs(ref_vals)), 1e-12))
    checks.append(
        {
            "module": "fields",
            "test": "Periodic far-field table vs direct sum (R_cut=20)",
            "metric": "max_rel_error",
            "value": wrap_rel,
            "threshold": "< 1e-3",
            "passed": wrap_rel < 1.0e-3,
        }
    )

    # Radial profile data (along phi = 0) for plotting
    r_cut = np.linspace(0.0, 2.8, 281)
    prof_num = fm90.eval_delta_b_over_b0(
        cx + r_cut,
        np.full_like(r_cut, cy),
        np.where(r_cut < r_i, COMP_INTRA, np.where(r_cut > r_o, COMP_EXTRA, COMP_EXTRA)).astype(np.int8),
        np.zeros(len(r_cut), np.int64),
        np.zeros(len(r_cut), np.int64),
    ) * 1.0e6
    prof_ana = hollow_cylinder_field_over_b0(
        r_cut, np.zeros_like(r_cut), r_i, r_o, chi_i, chi_a, np.deg2rad(90.0), include_lorentz_in_shell=False
    ) * 1.0e6
    # Mask inside solid shell where prof_num wasn't sampled as lipid
    in_shell_mask = (r_cut >= r_i) & (r_cut <= r_o)
    prof_num[in_shell_mask] = np.nan

    # Also verify multi-bilayer MW positive shift at 90 deg vs intra negative shift
    fm_mw = BilayerFieldModel.from_config(ens_mw, cfg, periodic=False, include_hop=True)
    d_mw = fm_mw.sample_compartment_distributions(n_samples=1500, seed=7)
    mw_mean_90_hz = float(np.mean(d_mw["mw_hz"]))
    in_mean_90_hz = float(np.mean(d_mw["intra_hz"]))

    data = {
        "field_r_cut_um": r_cut,
        "field_prof_num_ppm": prof_num,
        "field_prof_ana_ppm": prof_ana,
        "field_thetas_deg": thetas_deg,
        "field_intra_vs_theta_ppm": vals_in,
        "field_extra_vs_theta_ppm": vals_ext,
        "field_mw_mean_90_hz": np.array([mw_mean_90_hz]),
        "field_intra_mean_90_hz": np.array([in_mean_90_hz]),
    }
    return checks, data


def _check_diffusion(cfg: SimConfig, tmp_dir: Path) -> tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    checks: List[Dict[str, Any]] = []
    # 1. Free 3D diffusion: MSD(t) = 6 D t
    D_free = 2.0
    n_free = 3000
    T_free = 10.0
    dt_free = 0.2
    n_steps = int(round(T_free / dt_free)) + 1
    rng = np.random.default_rng(cfg.rng_seed + 11)
    steps = rng.normal(0.0, np.sqrt(2.0 * D_free * dt_free), size=(n_free, n_steps - 1, 3))
    pos = np.concatenate([np.zeros((n_free, 1, 3)), np.cumsum(steps, axis=1)], axis=1)
    msd_free = np.mean(np.sum(pos**2, axis=2), axis=0)
    t_free = np.arange(n_steps) * dt_free
    msd_free_theory = 6.0 * D_free * t_free
    free_rel_err = float(np.abs(msd_free[-1] - msd_free_theory[-1]) / msd_free_theory[-1])
    checks.append(
        {
            "module": "diffusion",
            "test": "Free 3D diffusion MSD = 6Dt",
            "metric": "rel_error_at_10ms",
            "value": free_rel_err,
            "threshold": "< 0.05",
            "passed": free_rel_err < 0.05,
        }
    )

    # 2. Restricted impermeable cylinder: radial MSD plateaus at R^2
    R_cyl = 0.8
    ens_imp = PeriodicAxonEnsemble(
        name="imp_cyl",
        box_xy_um=(8.0, 8.0),
        box_z_um=40.0,
        theta_deg=90.0,
        axons=[AxonCylinder(4.0, 4.0, R_cyl, [BilayerShell(R_cyl, R_cyl + 0.05, SHELL_LIPID)])],
    )
    cfg_imp = load_config(profile=cfg.profile)
    cfg_imp.physics_raw["diffusion"]["P_bilayer_um_ms"]["value"] = 0.0
    cfg_imp.physics_raw["diffusion"]["D_intra_um2_ms"]["value"] = 1.7
    fm_imp = BilayerFieldModel.from_config(ens_imp, cfg_imp, periodic=False)
    # Run directly via _simulate_chunk_bilayer initialized strictly inside cylinder
    from myelin_nmr.diffusion.ansatz_bilayer import _simulate_chunk_bilayer
    flat_imp = ens_imp.flatten()
    n_r = 2500
    rr = R_cyl * np.sqrt(rng.uniform(0.0, 1.0, size=n_r))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_r)
    xs = 4.0 + rr * np.cos(phi)
    ys = 4.0 + rr * np.sin(phi)
    zs = np.full(n_r, 20.0)
    cs = np.full(n_r, COMP_INTRA, np.int8)
    ks = np.zeros(n_r, np.int64)
    gs = np.zeros(n_r, np.int64)
    T_r = 4.0
    dt_r = 0.1
    n_sr = int(round(T_r / dt_r)) + 1
    oc, _, _, _, op, mj_imp, _ = _simulate_chunk_bilayer(
        xs, ys, zs, cs, ks, gs, n_sr, dt_r, 0.005,
        1.7, 2.0, 0.6, 0.0,
        flat_imp.axon_xy, flat_imp.axon_ri, flat_imp.axon_ro, flat_imp.axon_lipid_area,
        flat_imp.axon_total_lipid_log, flat_imp.gap_offsets, flat_imp.gap_r_in,
        flat_imp.gap_r_out, flat_imp.gap_r_mid, flat_imp.gap_width_nm, flat_imp.gap_area,
        flat_imp.gap_cum_outer_log, flat_imp.gap_cum_inner_r2,
        flat_imp.Lx, flat_imp.Ly, flat_imp.Lz,
        fm_imp.sin2_t, fm_imp.chi_iso, fm_imp.chi_aniso, fm_imp.chem_ex_mw, fm_imp.d_hg_nm,
        fm_imp.omega0_rad_ms, fm_imp.bg_table, False, False, True, cfg.rng_seed + 31,
    )
    disp_xy = op[:, :, :2] - op[:, 0:1, :2]
    msd_cyl = np.mean(np.sum(disp_xy**2, axis=2), axis=0)
    t_cyl = np.arange(n_sr) * dt_r
    plateau_theory = R_cyl**2  # exact 2D disk equilibrium MSD = 2*(R^2/2) = R^2
    plateau_err = float(abs(np.mean(msd_cyl[-8:]) - plateau_theory) / plateau_theory)
    checks.append(
        {
            "module": "diffusion",
            "test": "Restricted impermeable cylinder radial MSD plateau = R^2",
            "metric": "rel_error_plateau",
            "value": plateau_err,
            "threshold": "< 0.05",
            "passed": plateau_err < 0.05 and int(np.sum(oc != COMP_INTRA)) == 0,
        }
    )

    # 3. Detailed balance / equilibrium partitioning across permeable bilayers (unequal D!)
    ens_h = build_scenario(cfg, "healthy", theta_deg=90.0)
    fm_h = BilayerFieldModel.from_config(ens_h, cfg, periodic=True)
    sim_bil = BilayerResolvedDiffusion()
    db_path = tmp_dir / "verify_db_healthy.h5"
    arch_db = sim_bil.run_to_archive(
        ens_h, fm_h, cfg, db_path, n_spins=2400, T_sim_ms=40.0, dt_ms=0.2, rng_seed=cfg.rng_seed + 71
    )
    traj_db = arch_db.load_all_in_memory()
    vf = ens_h.volume_fractions
    eq_targets = np.array([vf["f_intra_water"], vf["f_mw_water"], vf["f_extra_water"]])
    final_fracs = np.array([np.mean(traj_db.comp_id[:, -1] == c) for c in (COMP_INTRA, COMP_MW, COMP_EXTRA)])
    init_fracs = np.array([np.mean(traj_db.comp_id[:, 0] == c) for c in (COMP_INTRA, COMP_MW, COMP_EXTRA)])
    db_max_err = float(np.max(np.abs(final_fracs - eq_targets)))
    checks.append(
        {
            "module": "diffusion",
            "test": "Detailed balance equilibrium partitioning (unequal D)",
            "metric": "max_abs_fraction_error",
            "value": db_max_err,
            "threshold": "< 0.025",
            "passed": db_max_err < 0.025,
        }
    )

    # 4. Zero unphysical bilayer tunneling
    mj = int(arch_db.metadata["multi_shell_jumps"])
    checks.append(
        {
            "module": "diffusion",
            "test": "Zero multi-shell bilayer tunneling (Ansatz 1)",
            "metric": "multi_shell_jumps",
            "value": mj,
            "threshold": "== 0",
            "passed": mj == 0 and int(mj_imp) == 0,
        }
    )

    # 5. Micro-scale nanosecond ray-bounce agreement with Gillespie rate k = 2*P / d_gap
    # Use a wider single-gap slab (d = 20 nm = 0.020 um) with P = 0.15 um/ms so escape is measurable in 0.05 ms
    d_slab = 0.020
    P_test = 0.15
    D_test = 0.30
    T_slab = 0.04
    esc_micro, _ = run_micro_bilayer_raybounce(
        n_spins=4000, d_gap_um=d_slab, D_mw_perp=D_test, P_bilayer=P_test,
        T_ms=T_slab, dt_ns=1.0, rng_seed=cfg.rng_seed + 91,
    )
    k_gillespie = 2.0 * P_test / d_slab
    esc_theory = 1.0 - float(np.exp(-k_gillespie * T_slab))
    micro_rel_err = float(abs(esc_micro - esc_theory) / esc_theory)
    checks.append(
        {
            "module": "diffusion",
            "test": "Micro ray-bounce (dt=1 ns) vs Gillespie escape rate",
            "metric": "rel_error",
            "value": micro_rel_err,
            "threshold": "< 0.08",
            "passed": micro_rel_err < 0.08,
        }
    )

    # Detailed balance time series
    t_db = arch_db.time_axis_ms()
    frac_ts = np.vstack([np.mean(traj_db.comp_id == c, axis=0) for c in (COMP_INTRA, COMP_MW, COMP_EXTRA)])
    data = {
        "msd_free_t_ms": t_free,
        "msd_free_sim": msd_free,
        "msd_free_theory": msd_free_theory,
        "msd_cyl_t_ms": t_cyl,
        "msd_cyl_sim": msd_cyl,
        "msd_cyl_plateau": np.array([plateau_theory]),
        "db_t_ms": t_db,
        "db_frac_ts": frac_ts,
        "db_eq_targets": eq_targets,
        "db_init_fracs": init_fracs,
        "db_final_fracs": final_fracs,
        "micro_esc_sim": np.array([esc_micro]),
        "micro_esc_theory": np.array([esc_theory]),
    }
    return checks, data


def _check_fid_and_dryrun(cfg: SimConfig, tmp_dir: Path) -> tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    checks: List[Dict[str, Any]] = []
    g = cfg.gamma_rad_ms_uT
    b1_max = cfg.p("hardware_constraints", "B1_max_uT")

    # 1. Single-spin resonance offset (+25 Hz)
    f_off_hz = 25.0
    w_off = 2.0 * np.pi * f_off_hz * 1.0e-3
    n_t = 401
    dt = 0.2
    chunk_1 = TrajectoryChunk(
        0, 1,
        np.full((1, n_t), COMP_INTRA, np.int8),
        np.full((1, n_t), w_off, np.float32),
        np.zeros((1, n_t), np.float32),
        np.zeros((1, n_t), np.int16),
    )
    seq90 = build_zero_prep_90(cfg)
    res_off = simulate_sequence(chunk_1, seq90, cfg, lipid_model="none", dt_traj_ms=dt, n_fft=4096)
    peak_hz = float(res_off.freq_hz[int(np.argmax(res_off.spectrum_mag))])
    freq_err = abs(peak_hz - f_off_hz)
    checks.append(
        {
            "module": "fid",
            "test": "Single-spin resonance offset peak (+25 Hz)",
            "metric": "abs_error_Hz",
            "value": freq_err,
            "threshold": "< 1.5 Hz",
            "passed": freq_err < 1.5,
        }
    )

    # 2. Exact T2 decay (post-pulse free decay normalized by |FID(0)|)
    chunk_0 = TrajectoryChunk(
        0, 1,
        np.full((1, n_t), COMP_INTRA, np.int8),
        np.zeros((1, n_t), np.float32),
        np.zeros((1, n_t), np.float32),
        np.zeros((1, n_t), np.int16),
    )
    res_t2 = simulate_sequence(chunk_0, seq90, cfg, lipid_model="none", dt_traj_ms=dt)
    t2_i = cfg.p("relaxation", "T2_intra_ms")
    amp0 = float(np.abs(res_t2.fid_pd_norm[0]))
    t2_theory = amp0 * np.exp(-res_t2.time_ms / t2_i)
    t2_err = float(np.max(np.abs(np.abs(res_t2.fid_pd_norm) - t2_theory)))
    checks.append(
        {
            "module": "fid",
            "test": "Single-spin T2 free decay vs |FID(0)|*exp(-t/T2)",
            "metric": "max_abs_error",
            "value": t2_err,
            "threshold": "< 1e-4",
            "passed": t2_err < 1.0e-4,
        }
    )

    # 3. Exact 90 deg and 180 deg rotations (lossless) + T1 inversion recovery
    tau_ir = 250.0
    seq_ir = RFSequence(
        name="ir_180_90",
        family="test",
        segments=[
            _hard_pulse_segment(180.0, 0.0, b1_max, g, dt_ms=0.015, label="inv_180"),
            _delay_segment(tau_ir, "ti"),
            _hard_pulse_segment(90.0, 0.0, b1_max, g, dt_ms=0.015, label="read_90"),
        ],
    )
    t1_i = cfg.p("relaxation", "T1_intra_ms")
    res_ir = simulate_sequence(chunk_0, seq_ir, cfg, lipid_model="none", dt_traj_ms=dt)
    # Include exact first-order finite-pulse T2 damping factor during the 180° and 90° pulses
    dur_read = seq90.total_duration_ms
    dur_inv = seq_ir.segments[0].duration_ms
    ir_theory = -(1.0 - (1.0 + np.exp(-0.5 * dur_inv / t2_i)) * np.exp(-tau_ir / t1_i)) * np.exp(-0.5 * dur_read / t2_i)
    ir_err = abs(float(np.abs(res_ir.fid_pd_norm[0])) - abs(ir_theory))

    seq_180_90 = RFSequence(
        name="180_90",
        family="test",
        segments=[
            _hard_pulse_segment(180.0, 0.0, b1_max, g, dt_ms=0.015, label="inv_180"),
            _hard_pulse_segment(90.0, 0.0, b1_max, g, dt_ms=0.015, label="read_90"),
        ],
    )
    # Verify pure Rodrigues rotation angles with zero relaxation
    from myelin_nmr.fid.simulator import _rodrigues_step_batch
    mx_r, my_r, mz_r = np.zeros(1), np.zeros(1), np.ones(1)
    s90 = seq90.segments[0]
    _rodrigues_step_batch(
        mx_r, my_r, mz_r, np.zeros(1),
        np.ascontiguousarray(np.real(s90.b1_uT)), np.ascontiguousarray(np.imag(s90.b1_uT)),
        s90.dt_ms, g, np.zeros(1), np.zeros(1), np.ones(1),
    )
    err_90 = float(max(abs(mz_r[0]), abs(np.hypot(mx_r[0], my_r[0]) - 1.0)))
    s180 = seq_180_90.segments[0]
    mx_r, my_r, mz_r = np.zeros(1), np.zeros(1), np.ones(1)
    _rodrigues_step_batch(
        mx_r, my_r, mz_r, np.zeros(1),
        np.ascontiguousarray(np.real(s180.b1_uT)), np.ascontiguousarray(np.imag(s180.b1_uT)),
        s180.dt_ms, g, np.zeros(1), np.zeros(1), np.ones(1),
    )
    err_180 = float(max(abs(mz_r[0] + 1.0), abs(np.hypot(mx_r[0], my_r[0]))))
    rot_err = max(err_90, err_180)
    checks.append(
        {
            "module": "fid",
            "test": "Exact lossless 90/180 deg Rodrigues rotations",
            "metric": "max_abs_error",
            "value": rot_err,
            "threshold": "< 1e-12",
            "passed": rot_err < 1.0e-12,
        }
    )
    checks.append(
        {
            "module": "fid",
            "test": "T1 inversion recovery (180-TI-90, TI=250 ms)",
            "metric": "abs_error",
            "value": ir_err,
            "threshold": "< 5e-3",
            "passed": ir_err < 5.0e-3,
        }
    )

    # 4. Provotorov ihMT dipolar-order check (dual vs single in compact myelin vs non-myelin)
    hook = ProvotorovIhMTHook(cfg)
    s_dual, s_single = build_ihmt_two_shot_ref(cfg, n_pulses=12, t_pulse_ms=2.0, t_gap_ms=1.5, b1_peak_uT=16.0, offset_khz=7.0)
    from myelin_nmr.fid.simulator import _simulate_prep_pool_state, _tissue_mt_params
    p_myelin = _tissue_mt_params(cfg, "healthy", 0.22)
    p_non = _tissue_mt_params(cfg, "nonmyelin_test", 0.22)
    st_d_m = _simulate_prep_pool_state(s_dual, hook, cfg, p_myelin)[COMP_MW][0]
    st_s_m = _simulate_prep_pool_state(s_single, hook, cfg, p_myelin)[COMP_MW][0]
    st_d_n = _simulate_prep_pool_state(s_dual, hook, cfg, p_non)[COMP_MW][0]
    st_s_n = _simulate_prep_pool_state(s_single, hook, cfg, p_non)[COMP_MW][0]
    ihmt_myelin = float(st_s_m - st_d_m)
    ihmt_non = float(st_s_n - st_d_n)
    checks.append(
        {
            "module": "fid",
            "test": "Provotorov ihMT specificity (compact T1D=6.5 ms >> non-myelin 0.5 ms)",
            "metric": "ihMT_ratio_myelin_vs_non",
            "value": ihmt_myelin / max(ihmt_non, 1e-6),
            "threshold": "> 3.0x",
            "passed": (ihmt_myelin > 0.05) and (ihmt_myelin / max(ihmt_non, 1e-6) > 3.0),
        }
    )

    # 5. PD-normalization invariance unit check
    res_pd_1 = simulate_sequence(chunk_0, seq90, cfg, lipid_model="none", total_water_vol_frac=0.80, dt_traj_ms=dt)
    res_pd_2 = simulate_sequence(chunk_0, seq90, cfg, lipid_model="none", total_water_vol_frac=1.20, dt_traj_ms=dt)
    pd_diff = float(np.max(np.abs(res_pd_1.fid_pd_norm - res_pd_2.fid_pd_norm)))
    checks.append(
        {
            "module": "fid",
            "test": "Proton-density normalization invariance (1.5x water scaling)",
            "metric": "max_abs_diff",
            "value": pd_diff,
            "threshold": "< 1e-12",
            "passed": pd_diff < 1.0e-12,
        }
    )

    # 6. Hardware constraint validator rejects illegal pulse
    hw = HardwareConstraints.from_config(cfg)
    bad_seq = build_ihmt_two_shot_ref(cfg, n_pulses=40, t_pulse_ms=3.0, t_gap_ms=0.5, b1_peak_uT=30.0, offset_khz=7.0)[0]
    ok_bad, _, viols = validate_sequence(bad_seq, hw)
    checks.append(
        {
            "module": "fid",
            "test": "Hardware cap validator rejects illegal high-SAR/high-B1 pulse",
            "metric": "n_violations",
            "value": len(viols),
            "threshold": ">= 2 violations & rejected",
            "passed": (not ok_bad) and len(viols) >= 2,
        }
    )

    # 7. Qualitative end-to-end myelinated tissue dry run (0, 45, 90 deg)
    suite = build_tissue_suite(cfg, theta_deg=90.0)
    sim_bil = BilayerResolvedDiffusion()
    dry_fids: Dict[str, np.ndarray] = {}
    dry_specs: Dict[str, np.ndarray] = {}
    dry_freqs = None
    dry_time = None
    r2star_by_theta: Dict[float, float] = {}
    for th in (0.0, 45.0, 90.0):
        ens_t = suite["healthy"].with_theta(th)
        fm_t = BilayerFieldModel.from_config(ens_t, cfg, periodic=True)
        arch_t = sim_bil.run_to_archive(
            ens_t, fm_t, cfg, tmp_dir / f"dry_healthy_th{int(th)}.h5",
            n_spins=1500, T_sim_ms=60.0, dt_ms=0.2, rng_seed=cfg.rng_seed + 400 + int(th),
        )
        res_t = simulate_sequence(
            arch_t, seq90, cfg, bound_to_water_vol_ratio=ens_t.volume_fractions["bound_to_water_vol_ratio"]
        )
        dry_fids[f"healthy_th{int(th)}"] = np.abs(res_t.fid_pd_norm)
        dry_specs[f"healthy_th{int(th)}"] = res_t.spectrum_mag
        dry_freqs = res_t.freq_hz
        dry_time = res_t.time_ms
        # Fit effective R2* over 2-40 ms
        m_fit = (res_t.time_ms >= 2.0) & (res_t.time_ms <= 40.0)
        slope = np.polyfit(res_t.time_ms[m_fit], np.log(np.maximum(np.abs(res_t.fid_pd_norm[m_fit]), 1e-6)), 1)[0]
        r2star_by_theta[th] = float(-slope * 1000.0)  # s^-1

    # Also run thin & swollen at 90 deg
    for sc in ("demyelinated_thin", "demyelinated_swollen"):
        ens_s = suite[sc]
        fm_s = BilayerFieldModel.from_config(ens_s, cfg, periodic=True)
        arch_s = sim_bil.run_to_archive(
            ens_s, fm_s, cfg, tmp_dir / f"dry_{sc}_th90.h5",
            n_spins=1500, T_sim_ms=60.0, dt_ms=0.2, rng_seed=cfg.rng_seed + 500 + (1 if "thin" in sc else 2),
        )
        res_s = simulate_sequence(
            arch_s, seq90, cfg, bound_to_water_vol_ratio=ens_s.volume_fractions["bound_to_water_vol_ratio"]
        )
        dry_fids[f"{sc}_th90"] = np.abs(res_s.fid_pd_norm)
        dry_specs[f"{sc}_th90"] = res_s.spectrum_mag

    ori_broadened = r2star_by_theta[90.0] > r2star_by_theta[0.0]
    diff_thin = float(np.linalg.norm(dry_specs["healthy_th90"] - dry_specs["demyelinated_thin_th90"]) / np.linalg.norm(dry_specs["healthy_th90"]))
    diff_swollen = float(np.linalg.norm(dry_specs["healthy_th90"] - dry_specs["demyelinated_swollen_th90"]) / np.linalg.norm(dry_specs["healthy_th90"]))
    checks.append(
        {
            "module": "dry_run",
            "test": "Orientation-dependent broadening R2*(90 deg) > R2*(0 deg)",
            "metric": "R2star_diff_s-1",
            "value": r2star_by_theta[90.0] - r2star_by_theta[0.0],
            "threshold": "> 0 s^-1",
            "passed": ori_broadened,
        }
    )
    checks.append(
        {
            "module": "dry_run",
            "test": "Qualitative spectral separation (healthy vs thin & swollen)",
            "metric": "min_rel_spec_diff",
            "value": min(diff_thin, diff_swollen),
            "threshold": "> 0.04 (and max > 0.10)",
            "passed": (min(diff_thin, diff_swollen) > 0.04) and (max(diff_thin, diff_swollen) > 0.10),
        }
    )

    data: Dict[str, np.ndarray] = {
        "dry_time_ms": dry_time,
        "dry_freq_hz": dry_freqs,
        "ihmt_myelin_diff": np.array([ihmt_myelin]),
        "ihmt_nonmyelin_diff": np.array([ihmt_non]),
        "r2star_0_45_90": np.array([r2star_by_theta[0.0], r2star_by_theta[45.0], r2star_by_theta[90.0]]),
    }
    for k, v in dry_fids.items():
        data[f"fid_{k}"] = v
    for k, v in dry_specs.items():
        data[f"spec_{k}"] = v
    return checks, data


def run_full_verification(
    cfg: SimConfig, out_dir: Path | str = "data/verification", save_field_examples: bool = True
) -> Dict[str, Any]:
    """Execute complete Phase 2 verification suite and persist audit scorecard."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    checks_f, data_f = _check_fields_analytical(cfg)
    checks_d, data_d = _check_diffusion(cfg, tmp_dir)
    checks_s, data_s = _check_fid_and_dryrun(cfg, tmp_dir)

    if save_field_examples:
        f_dir = out_path.parent / "fields"
        suite = build_tissue_suite(cfg, theta_deg=90.0)
        for sc_name, ens in suite.items():
            fm = BilayerFieldModel.from_config(ens, cfg, periodic=True, include_hop=True)
            save_field_artifact(fm, cfg, f_dir / f"{sc_name}_theta90.h5")

    all_checks = []
    for c in checks_f + checks_d + checks_s:
        cc = dict(c)
        cc["passed"] = bool(cc["passed"])
        if isinstance(cc["value"], (np.floating, np.integer)):
            cc["value"] = float(cc["value"]) if isinstance(cc["value"], np.floating) else int(cc["value"])
        all_checks.append(cc)
    all_passed = bool(all(c["passed"] for c in all_checks))
    elapsed_s = float(time.perf_counter() - t0)
    peak_ram_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

    scorecard = {
        "profile": cfg.profile,
        "all_passed": all_passed,
        "n_passed": int(sum(1 for c in all_checks if c["passed"])),
        "n_total": int(len(all_checks)),
        "elapsed_s": elapsed_s,
        "peak_ram_mb": peak_ram_mb,
        "checks": all_checks,
    }
    with (out_path / "scorecard.json").open("w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2)

    all_data = {}
    all_data.update(data_f)
    all_data.update(data_d)
    all_data.update(data_s)
    np.savez_compressed(out_path / "verification_data.npz", **all_data)
    return scorecard
