"""Phase 4: Hardware-constrained myelinated vs demyelinated RF pulse discovery & robustness gates."""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from myelin_nmr.config import SimConfig
from myelin_nmr.diffusion import TrajectoryArchive, TrajectoryChunk, make_diffusion_simulator
from myelin_nmr.fields import BilayerFieldModel
from myelin_nmr.fid import (
    FIDResult,
    HardwareConstraints,
    RFSequence,
    build_hybrid_ihmt_sdpi,
    build_ihmt_cos_fid,
    build_ihmt_two_shot_ref,
    build_opt_control_composite,
    build_sdpi_mw_select,
    build_spinlock_suscept_fid,
    build_zero_prep_90,
    simulate_sequence,
    validate_sequence,
)
from myelin_nmr.geometry import build_tissue_suite


def compute_contrast_metrics(
    res_h: FIDResult,
    res_thin: FIDResult,
    res_swollen: FIDResult,
    eps_snr: float,
    w_thin: float = 0.45,
    w_swollen: float = 0.45,
    w_min: float = 0.10,
) -> Dict[str, float]:
    """Compute PD-normalized spectral contrast metrics against both demyelination states."""
    sh = res_h.spectrum_complex
    st = res_thin.spectrum_complex
    ss = res_swollen.spectrum_complex

    def _c_spec(a: np.ndarray, b: np.ndarray) -> float:
        num = float(np.linalg.norm(a - b))
        den = float(np.sqrt(0.5 * (np.linalg.norm(a) ** 2 + np.linalg.norm(b) ** 2) + eps_snr**2))
        return num / max(den, 1e-12)

    def _c_shape(a: np.ndarray, b: np.ndarray) -> float:
        # Unit-energy spectral shape divergence (invariant to overall amplitude scaling)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float(np.linalg.norm(a / na - b / nb))

    def _c_amp(a: np.ndarray, b: np.ndarray) -> float:
        ma = float(np.max(np.abs(a)))
        mb = float(np.max(np.abs(b)))
        return abs(ma - mb) / max(0.5 * (ma + mb) + 1e-6, 1e-12)

    c_thin = _c_spec(sh, st)
    c_swol = _c_spec(sh, ss)
    J = float(w_thin * c_thin + w_swollen * c_swol + w_min * min(c_thin, c_swol))

    return {
        "J_composite": J,
        "C_spec_thin": c_thin,
        "C_spec_swollen": c_swol,
        "C_shape_thin": _c_shape(sh, st),
        "C_shape_swollen": _c_shape(sh, ss),
        "C_amp_thin": _c_amp(sh, st),
        "C_amp_swollen": _c_amp(sh, ss),
        "snr_norm_healthy": float(np.linalg.norm(sh) / max(eps_snr / 0.05, 1e-12)),
    }


def _eval_seq_on_chunks(
    seq: RFSequence,
    chunks: Dict[str, TrajectoryChunk],
    dt_ms: float,
    b2w: Dict[str, float],
    wvfs: Dict[str, float],
    cfg: SimConfig,
    eps_snr: float,
    hw: HardwareConstraints,
) -> tuple[bool, Dict[str, float], Dict[str, FIDResult], Dict[str, float]]:
    ok, hw_metrics, _ = validate_sequence(seq, hw)
    if not ok:
        return False, {"J_composite": -1.0}, {}, hw_metrics
    ocfg = cfg.profile_cfg["optimization"]
    res_map: Dict[str, FIDResult] = {}
    for sc in ("healthy", "demyelinated_thin", "demyelinated_swollen"):
        res_map[sc] = simulate_sequence(
            chunks[sc], seq, cfg,
            bound_to_water_vol_ratio=b2w[sc],
            total_water_vol_frac=wvfs[sc],
            scenario=sc,
            dt_traj_ms=dt_ms,
            constraints=hw,
        )
    metrics = compute_contrast_metrics(
        res_map["healthy"], res_map["demyelinated_thin"], res_map["demyelinated_swollen"],
        eps_snr=eps_snr,
        w_thin=float(ocfg["w_thin"]),
        w_swollen=float(ocfg["w_swollen"]),
        w_min=float(ocfg["w_min"]),
    )
    return True, metrics, res_map, hw_metrics


def _optimize_family(
    name: str,
    builder: Callable[[np.ndarray], RFSequence],
    bounds: List[Tuple[float, float]],
    init_samples: List[np.ndarray],
    chunks: Dict[str, TrajectoryChunk],
    dt_ms: float,
    b2w: Dict[str, float],
    wvfs: Dict[str, float],
    cfg: SimConfig,
    eps_snr: float,
    hw: HardwareConstraints,
    max_evals: int,
) -> Tuple[RFSequence, Dict[str, float], Dict[str, float]]:
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)

    best_score = -1.0
    best_x = init_samples[0].copy()
    best_seq = builder(best_x)
    best_metrics: Dict[str, float] = {"J_composite": -1.0}
    best_hw: Dict[str, float] = {}

    def _eval(x_raw: np.ndarray) -> float:
        nonlocal best_score, best_x, best_seq, best_metrics, best_hw
        x = np.clip(x_raw, lo, hi)
        seq = builder(x)
        ok, met, _, hwm = _eval_seq_on_chunks(seq, chunks, dt_ms, b2w, wvfs, cfg, eps_snr, hw)
        if not ok:
            return 1.0  # hard rejection penalty
        score = met["J_composite"]
        if score > best_score:
            best_score = score
            best_x = x.copy()
            best_seq = seq
            best_metrics = met
            best_hw = hwm
        return -score

    # Stage 1: coarse grid / Latin-hypercube seeding
    for x0 in init_samples:
        _eval(np.asarray(x0, dtype=np.float64))

    # Stage 2: local derivative-free refinement (Powell) from best feasible seed
    if best_score > 0.0 and max_evals > 0:
        minimize(
            _eval,
            best_x,
            method="Nelder-Mead",
            options={"maxfev": int(max_evals), "xatol": 1e-2, "fatol": 1e-4},
        )
    return best_seq, best_metrics, best_hw


def _generate_traj_bundle(
    cfg: SimConfig,
    suite: Dict[str, Any],
    ansatz: str,
    out_dir: Path,
    tag: str,
    seed: int,
    n_spins: int | None = None,
    dt_ms: float | None = None,
) -> Tuple[Dict[str, TrajectoryChunk], float]:
    sim = make_diffusion_simulator(ansatz)
    chunks: Dict[str, TrajectoryChunk] = {}
    dt_out = 0.0
    for sc in ("healthy", "demyelinated_thin", "demyelinated_swollen"):
        ens = suite[sc]
        fm = BilayerFieldModel.from_config(ens, cfg, periodic=True, include_hop=True)
        arch: TrajectoryArchive = sim.run_to_archive(
            ens, fm, cfg, out_dir / f"{tag}_{ansatz}_{sc}.h5",
            n_spins=n_spins, dt_ms=dt_ms, rng_seed=seed + hash(sc) % 997,
        )
        chunks[sc] = arch.load_all_in_memory()
        dt_out = float(arch.metadata["dt_ms"])
    return chunks, dt_out


def run_pulse_discovery(
    cfg: SimConfig,
    primary_ansatz: str = "bilayer_resolved",
    secondary_ansatz: str = "homogenized_sheath_mc",
    tertiary_ansatz: str = "markov_effective_medium",
    out_dir: str | Path = "data/pulse_discovery",
) -> Dict[str, Any]:
    """Run Phase 4 hardware-constrained pulse discovery and anti-overfitting robustness gates."""
    t_start = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    traj_dir = out_path / "_traj"
    traj_dir.mkdir(parents=True, exist_ok=True)

    hw = HardwareConstraints.from_config(cfg)
    ocfg = cfg.profile_cfg["optimization"]
    dcfg = cfg.profile_cfg["diffusion"]
    eps_frac = float(cfg.profile_cfg["fid"]["snr_eps_fraction"])
    max_evals = int(ocfg["max_powell_evals"])

    suite = build_tissue_suite(cfg, theta_deg=float(cfg.profile_cfg["geometry"]["theta_deg_default"]))
    b2w = {sc: suite[sc].volume_fractions["bound_to_water_vol_ratio"] for sc in suite}
    wvfs = {sc: suite[sc].volume_fractions["f_water_total"] for sc in suite}

    # 1. Primary trajectories (frozen ansatz)
    chunks_prim, dt_prim = _generate_traj_bundle(
        cfg, suite, primary_ansatz, traj_dir, "primary", cfg.rng_seed + 5000
    )
    seq_base = build_zero_prep_90(cfg)
    res_base_h = simulate_sequence(
        chunks_prim["healthy"], seq_base, cfg,
        bound_to_water_vol_ratio=b2w["healthy"], total_water_vol_frac=wvfs["healthy"],
        scenario="healthy", dt_traj_ms=dt_prim, constraints=hw,
    )
    eps_snr = eps_frac * float(np.linalg.norm(res_base_h.spectrum_complex))
    _, met_base, res_base_map, hw_base = _eval_seq_on_chunks(
        seq_base, chunks_prim, dt_prim, b2w, wvfs, cfg, eps_snr, hw
    )

    # 2. Explicitly labeled two-shot ihMT reference
    s_dual, s_single = build_ihmt_two_shot_ref(cfg, n_pulses=12, t_pulse_ms=2.0, t_gap_ms=1.5, b1_peak_uT=15.0, offset_khz=7.0)
    ok_d, _, res_d, hw_d = _eval_seq_on_chunks(s_dual, chunks_prim, dt_prim, b2w, wvfs, cfg, eps_snr, hw)
    _, _, res_s, _ = _eval_seq_on_chunks(s_single, chunks_prim, dt_prim, b2w, wvfs, cfg, eps_snr, hw)
    # Build difference FIDResults for the two-shot reference
    diff_res: Dict[str, FIDResult] = {}
    for sc in ("healthy", "demyelinated_thin", "demyelinated_swollen"):
        rd, rs = res_d[sc], res_s[sc]
        diff_spec = rs.spectrum_complex - rd.spectrum_complex
        diff_res[sc] = FIDResult(
            sequence_name="ihmt_two_shot_ref", scenario=sc,
            time_ms=rd.time_ms, fid_complex=rs.fid_complex - rd.fid_complex,
            fid_pd_norm=rs.fid_pd_norm - rd.fid_pd_norm,
            fid_intra_norm=rs.fid_intra_norm - rd.fid_intra_norm,
            fid_mw_norm=rs.fid_mw_norm - rd.fid_mw_norm,
            fid_extra_norm=rs.fid_extra_norm - rd.fid_extra_norm,
            dead_time_mask=rd.dead_time_mask, freq_hz=rd.freq_hz,
            spectrum_complex=diff_spec, spectrum_mag=np.abs(diff_spec),
            total_water_volume_fraction=rd.total_water_volume_fraction, m0_water_ref=rd.m0_water_ref,
        )
    met_two_shot = compute_contrast_metrics(
        diff_res["healthy"], diff_res["demyelinated_thin"], diff_res["demyelinated_swollen"],
        eps_snr=eps_snr,
    )

    # 3. Optimize all 5 single-shot RF pulse families (strictly respecting hardware caps)
    rng = np.random.default_rng(cfg.rng_seed + 777)

    # Family A: SDPI (short-duration partial inversion AEW-nulling)
    def _b_sdpi(x: np.ndarray) -> RFSequence:
        return build_sdpi_mw_select(
            cfg, prep_flip_deg=float(x[0]), tau_rec_ms=float(x[1]),
            read_flip_deg=90.0, ex_offset_hz=float(x[2]), ex_dur_ms=float(x[3]),
        )
    sdpi_bounds = [(85.0, 145.0), (15.0, 92.0), (-20.0, 40.0), (0.3, 6.0)]
    sdpi_inits = [
        np.array([105.0, 65.0, 0.0, 0.3]),
        np.array([115.0, 75.0, 15.0, 3.0]),
        np.array([125.0, 85.0, 20.0, 4.0]),
        np.array([98.0, 45.0, 10.0, 2.0]),
        np.array([135.0, 90.0, 0.0, 0.3]),
        np.array([100.0, 80.0, 25.0, 5.0]),
    ]
    seq_sdpi, met_sdpi, hw_sdpi = _optimize_family(
        "sdpi_mw_select", _b_sdpi, sdpi_bounds, sdpi_inits,
        chunks_prim, dt_prim, b2w, wvfs, cfg, eps_snr, hw, max_evals,
    )

    # Family B: Dual-offset cosine-modulated ihMT burst
    def _b_ihmt(x: np.ndarray) -> RFSequence:
        return build_ihmt_cos_fid(
            cfg, n_pulses=int(round(x[0])), t_pulse_ms=float(x[1]), t_gap_ms=float(x[2]),
            b1_peak_uT=float(x[3]), offset_khz=float(x[4]), dual_mode="dual_cos",
        )
    ihmt_bounds = [(4.0, 24.0), (1.0, 3.5), (0.5, 4.0), (6.0, 20.0), (3.0, 12.0)]
    ihmt_inits = [
        np.array([12.0, 2.0, 1.5, 16.0, 7.0]),
        np.array([16.0, 2.5, 1.5, 18.0, 6.0]),
        np.array([10.0, 2.0, 1.0, 19.5, 5.0]),
        np.array([18.0, 2.0, 2.0, 15.0, 4.5]),
        np.array([8.0, 3.0, 1.5, 18.5, 8.0]),
        np.array([20.0, 1.8, 1.2, 16.5, 5.5]),
    ]
    seq_ihmt, met_ihmt, hw_ihmt = _optimize_family(
        "ihmt_cos_fid", _b_ihmt, ihmt_bounds, ihmt_inits,
        chunks_prim, dt_prim, b2w, wvfs, cfg, eps_snr, hw, max_evals,
    )

    # Family C: Hybrid partial-inversion + dual-offset ihMT burst
    def _b_hyb(x: np.ndarray) -> RFSequence:
        return build_hybrid_ihmt_sdpi(
            cfg, prep_flip_deg=float(x[0]), tau_pre_ms=float(x[1]),
            n_pulses=int(round(x[2])), t_pulse_ms=float(x[3]), t_gap_ms=float(x[4]),
            b1_peak_uT=float(x[5]), offset_khz=float(x[6]), tau_post_ms=float(x[7]),
        )
    hyb_bounds = [(90.0, 150.0), (0.0, 40.0), (4.0, 16.0), (1.0, 2.5), (0.5, 2.5), (8.0, 20.0), (3.0, 10.0), (0.0, 40.0)]
    hyb_inits = [
        np.array([115.0, 25.0, 10.0, 2.0, 1.5, 18.0, 5.5, 20.0]),
        np.array([125.0, 35.0, 12.0, 2.0, 1.2, 17.0, 5.0, 10.0]),
        np.array([105.0, 15.0, 14.0, 1.8, 1.0, 18.5, 4.5, 30.0]),
        np.array([135.0, 30.0, 8.0, 2.2, 1.5, 19.0, 6.0, 25.0]),
        np.array([110.0, 38.0, 10.0, 1.8, 1.0, 16.0, 4.0, 20.0]),
        np.array([120.0, 20.0, 12.0, 2.0, 1.0, 18.0, 6.5, 18.0]),
    ]
    seq_hyb, met_hyb, hw_hyb = _optimize_family(
        "hybrid_ihmt_sdpi", _b_hyb, hyb_bounds, hyb_inits,
        chunks_prim, dt_prim, b2w, wvfs, cfg, eps_snr, hw, max_evals,
    )

    # Family D: Off-resonance low-power spin-lock / T1rho
    def _b_sl(x: np.ndarray) -> RFSequence:
        return build_spinlock_suscept_fid(
            cfg, sl_dur_ms=float(x[0]), sl_b1_uT=float(x[1]),
            sl_offset_hz=float(x[2]), read_flip_deg=90.0,
        )
    sl_bounds = [(5.0, 65.0), (0.5, 10.0), (-60.0, 60.0)]
    sl_inits = [
        np.array([25.0, 3.0, 15.0]),
        np.array([40.0, 4.5, -15.0]),
        np.array([35.0, 2.0, 0.0]),
        np.array([50.0, 6.0, 25.0]),
        np.array([20.0, 8.0, -25.0]),
        np.array([55.0, 3.5, 10.0]),
    ]
    seq_sl, met_sl, hw_sl = _optimize_family(
        "spinlock_suscept_fid", _b_sl, sl_bounds, sl_inits,
        chunks_prim, dt_prim, b2w, wvfs, cfg, eps_snr, hw, max_evals,
    )

    # Family E: Multi-segment amplitude/frequency-modulated composite waveform (exact FFT MT moments)
    def _b_oc(x: np.ndarray) -> RFSequence:
        amps = x[:6]
        freqs = x[6:12]
        return build_opt_control_composite(
            cfg, amp_vec=amps, freq_hz_vec=freqs,
            seg_dur_ms=float(x[12]), delay_ms=float(x[13]), prep_flip_deg=float(x[14]),
        )
    oc_bounds = ([(0.0, 20.0)] * 6) + ([(-6000.0, 6000.0)] * 6) + [(1.0, 3.5), (5.0, 65.0), (0.0, 140.0)]
    oc_inits = [
        np.array([15.0, 12.0, 15.0, 12.0, 15.0, 12.0, 5000.0, -5000.0, 5000.0, -5000.0, 5000.0, -5000.0, 2.0, 45.0, 115.0]),
        np.array([18.0, 18.0, 14.0, 14.0, 18.0, 18.0, 4000.0, -4000.0, 4500.0, -4500.0, 4000.0, -4000.0, 1.8, 30.0, 105.0]),
        np.array([14.0, 16.0, 14.0, 16.0, 14.0, 16.0, 5500.0, -5500.0, 5500.0, -5500.0, 5500.0, -5500.0, 2.5, 55.0, 120.0]),
        np.array([10.0, 15.0, 18.0, 18.0, 15.0, 10.0, 3500.0, -3500.0, 3500.0, -3500.0, 3500.0, -3500.0, 2.0, 20.0, 95.0]),
    ]
    for _ in range(2):
        r_a = rng.uniform(6.0, 17.0, size=6)
        r_f = rng.uniform(3000.0, 5500.0, size=6) * np.array([1, -1, 1, -1, 1, -1])
        oc_inits.append(np.concatenate([r_a, r_f, [2.0, float(rng.uniform(25.0, 55.0)), float(rng.uniform(95.0, 130.0))]]))
    seq_oc, met_oc, hw_oc = _optimize_family(
        "opt_control_composite", _b_oc, oc_bounds, oc_inits,
        chunks_prim, dt_prim, b2w, wvfs, cfg, eps_snr, hw, max_evals,
    )

    candidates: List[Tuple[RFSequence, Dict[str, float], Dict[str, float]]] = [
        (seq_hyb, met_hyb, hw_hyb),
        (seq_sdpi, met_sdpi, hw_sdpi),
        (seq_ihmt, met_ihmt, hw_ihmt),
        (seq_oc, met_oc, hw_oc),
        (seq_sl, met_sl, hw_sl),
    ]
    # Filter only valid feasible candidates and rank by composite J score
    candidates = [c for c in candidates if c[1].get("J_composite", -1.0) > 0.0]
    candidates.sort(key=lambda item: item[1]["J_composite"], reverse=True)

    # 4. Generate anti-overfitting robustness datasets:
    # Gate 1: Seed-swap (independent RNG seed)
    seed_swap = cfg.rng_seed + int(ocfg["seed_swap_offset"])
    chunks_swap, dt_swap = _generate_traj_bundle(
        cfg, suite, primary_ansatz, traj_dir, "seedswap", seed_swap
    )
    # Gate 2: Convergence (2x spin count AND dt / 2)
    chunks_conv, dt_conv = _generate_traj_bundle(
        cfg, suite, primary_ansatz, traj_dir, "conv2x", cfg.rng_seed + 15000,
        n_spins=int(dcfg["n_spins_convergence"]),
        dt_ms=float(dcfg["dt_convergence_ms"]),
    )
    # Gate 3: Cross-ansatz (secondary homogenized_sheath_mc + tertiary markov_effective_medium)
    chunks_cross2, dt_cross2 = _generate_traj_bundle(
        cfg, suite, secondary_ansatz, traj_dir, "cross2", cfg.rng_seed + 25000
    )
    chunks_cross3, dt_cross3 = _generate_traj_bundle(
        cfg, suite, tertiary_ansatz, traj_dir, "cross3", cfg.rng_seed + 35000
    )

    # Baseline scores on all validation bundles
    def _base_J(ch: Dict[str, TrajectoryChunk], dt_c: float) -> Tuple[float, float]:
        rh = simulate_sequence(
            ch["healthy"], seq_base, cfg,
            bound_to_water_vol_ratio=b2w["healthy"], total_water_vol_frac=wvfs["healthy"],
            scenario="healthy", dt_traj_ms=dt_c, constraints=hw,
        )
        ep = eps_frac * float(np.linalg.norm(rh.spectrum_complex))
        _, mb, _, _ = _eval_seq_on_chunks(seq_base, ch, dt_c, b2w, wvfs, cfg, ep, hw)
        return mb["J_composite"], ep

    j_base_orig = met_base["J_composite"]
    j_base_swap, eps_swap = _base_J(chunks_swap, dt_swap)
    j_base_conv, eps_conv = _base_J(chunks_conv, dt_conv)
    j_base_c2, eps_c2 = _base_J(chunks_cross2, dt_cross2)
    j_base_c3, eps_c3 = _base_J(chunks_cross3, dt_cross3)

    # Evaluate every top candidate across all 3 anti-overfitting gates + save waveforms/FIDs/spectra
    ranked_records: List[Dict[str, Any]] = []
    saved_np: Dict[str, np.ndarray] = {}

    def _save_bundle(tag: str, res_m: Dict[str, FIDResult], seq: RFSequence) -> None:
        wf = seq.flattened_waveform(dt_plot_ms=0.05)
        saved_np[f"{tag}__wf_t"] = wf["time_ms"]
        saved_np[f"{tag}__wf_re"] = wf["b1_real_uT"]
        saved_np[f"{tag}__wf_im"] = wf["b1_imag_uT"]
        for sc in ("healthy", "demyelinated_thin", "demyelinated_swollen"):
            r = res_m[sc]
            saved_np[f"{tag}__{sc}__t"] = r.time_ms
            saved_np[f"{tag}__{sc}__fid"] = r.fid_pd_norm
            saved_np[f"{tag}__{sc}__f"] = r.freq_hz
            saved_np[f"{tag}__{sc}__spec"] = r.spectrum_complex
            saved_np[f"{tag}__{sc}__mw_fid"] = r.fid_mw_norm

    _save_bundle("baseline", res_base_map, seq_base)
    _save_bundle("ihmt_two_shot_ref", diff_res, s_dual)

    for rank_idx, (seq, met_orig, hw_m) in enumerate(candidates, start=1):
        _, _, res_orig, _ = _eval_seq_on_chunks(seq, chunks_prim, dt_prim, b2w, wvfs, cfg, eps_snr, hw)
        _, met_swap, _, _ = _eval_seq_on_chunks(seq, chunks_swap, dt_swap, b2w, wvfs, cfg, eps_swap, hw)
        _, met_conv, _, _ = _eval_seq_on_chunks(seq, chunks_conv, dt_conv, b2w, wvfs, cfg, eps_conv, hw)
        _, met_c2, _, _ = _eval_seq_on_chunks(seq, chunks_cross2, dt_cross2, b2w, wvfs, cfg, eps_c2, hw)
        _, met_c3, _, _ = _eval_seq_on_chunks(seq, chunks_cross3, dt_cross3, b2w, wvfs, cfg, eps_c3, hw)

        j_o = met_orig["J_composite"]
        j_sw = met_swap["J_composite"]
        j_cv = met_conv["J_composite"]
        j_c2 = met_c2["J_composite"]
        j_c3 = met_c3["J_composite"]

        gain_orig = j_o / max(j_base_orig, 1e-12)
        gain_c2 = j_c2 / max(j_base_c2, 1e-12)
        gain_c3 = j_c3 / max(j_base_c3, 1e-12)

        rel_swap = abs(j_sw - j_o) / max(j_o, 1e-12)
        rel_conv = abs(j_cv - j_o) / max(j_o, 1e-12)

        gate_swap = (rel_swap < 0.15) and (j_sw > j_base_swap)
        gate_conv = (rel_conv < 0.12) and (j_cv > j_base_conv)
        gate_cross = (gain_c2 >= 0.70 * gain_orig) and (j_c2 > 1.2 * j_base_c2)

        tag = f"cand{rank_idx}_{seq.family}"
        _save_bundle(tag, res_orig, seq)

        ranked_records.append(
            {
                "rank": rank_idx,
                "tag": tag,
                "name": seq.name,
                "family": seq.family,
                "description": seq.description,
                "params": seq.params,
                "hardware": hw_m,
                "metrics": met_orig,
                "gain_over_baseline": gain_orig,
                "gates": {
                    "seed_swap": {
                        "J_val": j_sw,
                        "J_baseline": j_base_swap,
                        "rel_change": rel_swap,
                        "passed": bool(gate_swap),
                    },
                    "convergence_2x_dt2": {
                        "J_val": j_cv,
                        "J_baseline": j_base_conv,
                        "rel_change": rel_conv,
                        "passed": bool(gate_conv),
                    },
                    "cross_ansatz_homogenized": {
                        "J_val": j_c2,
                        "J_baseline": j_base_c2,
                        "gain_over_baseline": gain_c2,
                        "passed": bool(gate_cross),
                    },
                    "cross_ansatz_markov_ref": {
                        "J_val": j_c3,
                        "J_baseline": j_base_c3,
                        "gain_over_baseline": gain_c3,
                    },
                    "all_required_passed": bool(gate_swap and gate_conv and gate_cross),
                },
            }
        )

    elapsed_s = float(time.perf_counter() - t_start)
    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

    summary = {
        "profile": cfg.profile,
        "primary_ansatz": primary_ansatz,
        "secondary_ansatz": secondary_ansatz,
        "tertiary_ansatz": tertiary_ansatz,
        "theta_deg": float(cfg.profile_cfg["geometry"]["theta_deg_default"]),
        "eps_snr": eps_snr,
        "elapsed_s": elapsed_s,
        "peak_rss_mb": peak_rss_mb,
        "hardware_caps": {
            "B1_max_uT": hw.B1_max_uT,
            "B1_rms_max_uT": hw.B1_rms_max_uT,
            "TR_ref_ms": hw.TR_ref_ms,
            "E_rf_max_uT2_s": hw.E_rf_max_uT2_s,
            "T_rf_max_ms": hw.T_rf_max_ms,
            "t_dead_us": hw.t_dead_us,
            "dt_rf_min_us": hw.dt_rf_min_us,
        },
        "geometry_summaries": {sc: suite[sc].summary() for sc in suite},
        "baseline": {
            "name": seq_base.name,
            "description": seq_base.description,
            "hardware": hw_base,
            "metrics": met_base,
            "J_swap": j_base_swap,
            "J_conv": j_base_conv,
            "J_cross2": j_base_c2,
            "J_cross3": j_base_c3,
        },
        "two_shot_ref": {
            "name": "ihmt_two_shot_ref (single - dual difference)",
            "description": "Explicit two-shot reference subtracting dual-offset ihMT from power-matched single-offset MT.",
            "hardware_per_shot": hw_d,
            "metrics": met_two_shot,
            "gain_over_baseline": met_two_shot["J_composite"] / max(j_base_orig, 1e-12),
        },
        "candidates": ranked_records,
    }
    with (out_path / "results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(out_path / "waveforms_and_spectra.npz", **saved_np)
    return summary
