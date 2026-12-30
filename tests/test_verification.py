"""Pytest suite for Phase 1 & Phase 2 independent module verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from myelin_nmr.config import load_config
from myelin_nmr.diffusion import BilayerResolvedDiffusion
from myelin_nmr.fields import BilayerFieldModel, hollow_cylinder_field_over_b0
from myelin_nmr.fid import (
    HardwareConstraints,
    build_ihmt_cos_fid,
    build_zero_prep_90,
    simulate_sequence,
    validate_sequence,
)
from myelin_nmr.geometry import COMP_EXTRA, COMP_INTRA, build_tissue_suite, make_single_cylinder
from myelin_nmr.verification import run_full_verification


def test_geometry_non_overlapping_all_scenarios():
    cfg = load_config("local_test")
    suite = build_tissue_suite(cfg)
    for name, ens in suite.items():
        ens.check_no_overlap(min_clearance_um=0.25)
        vf = ens.volume_fractions
        assert 0.0 < vf["MWF"] < 0.5, f"Unrealistic MWF in {name}: {vf['MWF']}"
        assert abs(vf["f_intra_water"] + vf["f_mw_water"] + vf["f_extra_water"] - 1.0) < 1e-12
    assert suite["healthy"].mean_g_ratio() < suite["demyelinated_thin"].mean_g_ratio()
    assert suite["demyelinated_swollen"].mean_gap_nm() > 2.5 * suite["healthy"].mean_gap_nm()


def test_fields_analytical_hollow_cylinder():
    cfg = load_config("local_test")
    ens = make_single_cylinder(1.0, 1.3, theta_deg=90.0, box_size_um=12.0, n_repeats=1)
    fm = BilayerFieldModel.from_config(ens, cfg, periodic=False, include_hop=False)
    cx = cy = 6.0
    xs = np.array([cx, cx + 0.5, cx + 1.8, cx + 1.8])
    ys = np.array([cy, cy, cy, cy + 1.8])
    cs = np.array([COMP_INTRA, COMP_INTRA, COMP_EXTRA, COMP_EXTRA], np.int8)
    ks = np.zeros(4, np.int64)
    gs = np.zeros(4, np.int64)
    num = fm.eval_delta_b_over_b0(xs, ys, cs, ks, gs)
    ana = hollow_cylinder_field_over_b0(
        xs - cx, ys - cy, 1.0, 1.3, fm.chi_iso, fm.chi_aniso, np.deg2rad(90.0), False
    )
    assert np.max(np.abs(num - ana)) / np.max(np.abs(ana)) < 1e-10


def test_hardware_constraints_enforcement():
    cfg = load_config("local_test")
    hw = HardwareConstraints.from_config(cfg)
    ok_base, _, v_base = validate_sequence(build_zero_prep_90(cfg), hw)
    assert ok_base and not v_base
    bad = build_ihmt_cos_fid(cfg, n_pulses=50, t_pulse_ms=2.5, t_gap_ms=0.5, b1_peak_uT=28.0)
    ok_bad, _, v_bad = validate_sequence(bad, hw)
    assert not ok_bad and len(v_bad) >= 2


def test_full_phase2_verification_suite(tmp_path: Path):
    cfg = load_config("local_test")
    sc = run_full_verification(cfg, out_dir=tmp_path / "ver", save_field_examples=False)
    assert sc["elapsed_s"] < 60.0
    assert sc["peak_ram_mb"] < 4096.0
    failed = [c for c in sc["checks"] if not c["passed"]]
    assert sc["all_passed"], f"Failed verification checks: {failed}"


def test_parallel_bilayer_determinism(tmp_path: Path):
    cfg = load_config("local_test")
    ens = build_tissue_suite(cfg)["healthy"]
    fm = BilayerFieldModel.from_config(ens, cfg, periodic=True, include_hop=True)
    sim = BilayerResolvedDiffusion()

    a1 = sim.run_to_archive(
        ens, fm, cfg, tmp_path / "run1.h5", n_spins=400, T_sim_ms=5.0, dt_ms=0.05, rng_seed=12345
    )
    a2 = sim.run_to_archive(
        ens, fm, cfg, tmp_path / "run2.h5", n_spins=400, T_sim_ms=5.0, dt_ms=0.05, rng_seed=12345
    )
    d1 = a1.load_all_in_memory()
    d2 = a2.load_all_in_memory()

    assert not np.isnan(d1.omega_rad_ms).any()
    assert not np.isnan(d1.gap_width_nm).any()
    assert np.array_equal(d1.comp_id, d2.comp_id)
    assert np.array_equal(d1.omega_rad_ms, d2.omega_rad_ms)
    assert np.array_equal(d1.gap_width_nm, d2.gap_width_nm)
    assert np.array_equal(d1.axon_idx, d2.axon_idx)

