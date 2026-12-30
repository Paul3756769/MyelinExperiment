"""Numba-accelerated Bloch + Provotorov MT/ihMT FID & NMR spectrum simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from numba import njit, prange

from myelin_nmr.config import SimConfig
from myelin_nmr.diffusion.interfaces import TrajectoryArchive, TrajectoryChunk
from myelin_nmr.geometry.model import COMP_EXTRA, COMP_INTRA, COMP_MW
from .lipid_relaxation import LipidRelaxationHook, make_lipid_hook
from .pulses import HardwareConstraints, RFSequence


@dataclass
class FIDResult:
    """Output of a forward NMR simulation (PD-normalized & raw complex FID + spectrum)."""

    sequence_name: str
    scenario: str
    time_ms: np.ndarray  # raw readout axis starting at 0 (end of excitation)
    fid_complex: np.ndarray  # raw water signal (scaled by total_water_vol_frac)
    fid_pd_norm: np.ndarray  # PD-normalized FID (M(t) / M0_water)
    fid_intra_norm: np.ndarray
    fid_mw_norm: np.ndarray
    fid_extra_norm: np.ndarray
    dead_time_mask: np.ndarray  # True where time_ms >= t_dead_ms
    freq_hz: np.ndarray
    spectrum_complex: np.ndarray  # FFT of dead-time-masked PD-normalized FID
    spectrum_mag: np.ndarray
    total_water_volume_fraction: float
    m0_water_ref: float


@njit(parallel=True, cache=True)
def _rodrigues_step_batch(
    mx: np.ndarray,
    my: np.ndarray,
    mz: np.ndarray,
    omega_rad_ms: np.ndarray,
    b1_re_uT: np.ndarray,
    b1_im_uT: np.ndarray,
    dt_rf_ms: float,
    gamma_rad_ms_uT: float,
    inv_t1: np.ndarray,
    inv_t2: np.ndarray,
    m0_eq: np.ndarray,
) -> None:
    """Exact Rodrigues rotation + T1/T2 relaxation for an ensemble of spins during an RF pulse."""
    n_spins = mx.shape[0]
    n_rf = b1_re_uT.shape[0]
    for s in prange(n_spins):
        x = mx[s]
        y = my[s]
        z = mz[s]
        wz = omega_rad_ms[s]
        e1 = np.exp(-inv_t1[s] * dt_rf_ms)
        e2 = np.exp(-inv_t2[s] * dt_rf_ms)
        eq = m0_eq[s]
        for k in range(n_rf):
            wx = gamma_rad_ms_uT * b1_re_uT[k]
            wy = gamma_rad_ms_uT * b1_im_uT[k]
            wmag = np.sqrt(wx * wx + wy * wy + wz * wz)
            if wmag > 1.0e-12:
                ang = wmag * dt_rf_ms
                ca = np.cos(ang)
                sa = np.sin(ang)
                ux = wx / wmag
                uy = wy / wmag
                uz = wz / wmag
                dot = ux * x + uy * y + uz * z
                cx = uy * z - uz * y
                cy = uz * x - ux * z
                cz = ux * y - uy * x
                nx = x * ca + cx * sa + ux * dot * (1.0 - ca)
                ny = y * ca + cy * sa + uy * dot * (1.0 - ca)
                nz = z * ca + cz * sa + uz * dot * (1.0 - ca)
                x, y, z = nx, ny, nz
            x *= e2
            y *= e2
            z = z * e1 + eq * (1.0 - e1)
        mx[s] = x
        my[s] = y
        mz[s] = z


@njit(parallel=True, cache=True)
def _acquire_fid_chunk(
    mx0: np.ndarray,
    my0: np.ndarray,
    mz0: np.ndarray,
    comp_traj: np.ndarray,
    omega_traj: np.ndarray,
    gap_traj: np.ndarray,
    start_step: int,
    n_acq: int,
    dt_ms: float,
    inv_t2_intra: float,
    inv_t2_extra: float,
    inv_t2_mw_bulk: float,
    two_rho2_nm_ms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate complex FID during free evolution using deterministic block reduction."""
    n_spins = mx0.shape[0]
    n_max = comp_traj.shape[1]
    n_blocks = min(n_spins, 64) if n_spins > 0 else 1

    b_fid_re = np.zeros((n_blocks, n_acq), dtype=np.float64)
    b_fid_im = np.zeros((n_blocks, n_acq), dtype=np.float64)
    b_fi_re = np.zeros((n_blocks, n_acq), dtype=np.float64)
    b_fi_im = np.zeros((n_blocks, n_acq), dtype=np.float64)
    b_fm_re = np.zeros((n_blocks, n_acq), dtype=np.float64)
    b_fm_im = np.zeros((n_blocks, n_acq), dtype=np.float64)
    b_fe_re = np.zeros((n_blocks, n_acq), dtype=np.float64)
    b_fe_im = np.zeros((n_blocks, n_acq), dtype=np.float64)

    for b in prange(n_blocks):
        s_start = (b * n_spins) // n_blocks
        s_end = ((b + 1) * n_spins) // n_blocks
        for s in range(s_start, s_end):
            x = mx0[s]
            y = my0[s]
            for k in range(n_acq):
                idx = start_step + k
                if idx >= n_max:
                    idx = n_max - 1
                c = comp_traj[s, idx]
                if c == COMP_INTRA:
                    b_fi_re[b, k] += x
                    b_fi_im[b, k] += y
                elif c == COMP_MW:
                    b_fm_re[b, k] += x
                    b_fm_im[b, k] += y
                else:
                    b_fe_re[b, k] += x
                    b_fe_im[b, k] += y
                b_fid_re[b, k] += x
                b_fid_im[b, k] += y

                if k < n_acq - 1:
                    if c == COMP_INTRA:
                        r2 = inv_t2_intra
                    elif c == COMP_EXTRA:
                        r2 = inv_t2_extra
                    else:
                        gw = gap_traj[s, idx]
                        if gw < 0.5:
                            gw = 0.5
                        r2 = inv_t2_mw_bulk + two_rho2_nm_ms / gw
                    e2 = np.exp(-r2 * dt_ms)
                    idx_next = min(idx + 1, n_max - 1)
                    w_avg = 0.5 * (omega_traj[s, idx] + omega_traj[s, idx_next])
                    dphi = w_avg * dt_ms
                    cp = np.cos(dphi)
                    sp = np.sin(dphi)
                    nx = (x * cp - y * sp) * e2
                    ny = (x * sp + y * cp) * e2
                    x, y = nx, ny

    fid_re = np.zeros(n_acq, dtype=np.float64)
    fid_im = np.zeros(n_acq, dtype=np.float64)
    fi_re = np.zeros(n_acq, dtype=np.float64)
    fi_im = np.zeros(n_acq, dtype=np.float64)
    fm_re = np.zeros(n_acq, dtype=np.float64)
    fm_im = np.zeros(n_acq, dtype=np.float64)
    fe_re = np.zeros(n_acq, dtype=np.float64)
    fe_im = np.zeros(n_acq, dtype=np.float64)
    for b in range(n_blocks):
        for k in range(n_acq):
            fid_re[k] += b_fid_re[b, k]
            fid_im[k] += b_fid_im[b, k]
            fi_re[k] += b_fi_re[b, k]
            fi_im[k] += b_fi_im[b, k]
            fm_re[k] += b_fm_re[b, k]
            fm_im[k] += b_fm_im[b, k]
            fe_re[k] += b_fe_re[b, k]
            fe_im[k] += b_fe_im[b, k]

    return fid_re, fid_im, fi_re, fi_im, fm_re, fm_im, fe_re, fe_im


def _compute_spectrum(
    fid_pd_norm: np.ndarray,
    dt_ms: float,
    t_dead_ms: float,
    n_fft: int,
    apodization: str = "none",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_ms = np.arange(len(fid_pd_norm), dtype=np.float64) * dt_ms
    mask = t_ms >= (t_dead_ms - 1.0e-12)
    sig = np.zeros(len(fid_pd_norm), dtype=np.complex128)
    sig[mask] = fid_pd_norm[mask]
    if apodization == "hann":
        win = np.hanning(int(np.sum(mask)))
        sig[mask] *= win
    spec = np.fft.fftshift(np.fft.fft(sig, n=n_fft)) * dt_ms
    freqs_hz = np.fft.fftshift(np.fft.fftfreq(n_fft, d=dt_ms * 1.0e-3))
    return mask, freqs_hz, spec, np.abs(spec)


def _tissue_mt_params(
    cfg: SimConfig, scenario: str, bound_to_water_vol_ratio: float
) -> Dict[str, float]:
    rho_pd = cfg.p("lipid_mt_ihmt", "lipid_proton_density_ratio")
    f_b_total = rho_pd * bound_to_water_vol_ratio
    if scenario == "demyelinated_swollen":
        t1d_ms = cfg.p("lipid_mt_ihmt", "T1D_swollen_ms")
        gap_scale = 1.0 / float(cfg.profile_cfg["geometry"]["swollen_gap_multiplier"])
    elif scenario == "nonmyelin_test":
        t1d_ms = cfg.p("lipid_mt_ihmt", "T1D_nonmyelin_ms")
        gap_scale = 1.0
    else:
        t1d_ms = cfg.p("lipid_mt_ihmt", "T1D_compact_ms")
        gap_scale = 1.0
    r_ex_mw_ms = (cfg.p("lipid_mt_ihmt", "R_ex_mw_s") * gap_scale) * 1.0e-3
    r_ex_ae_ms = cfg.p("lipid_mt_ihmt", "R_ex_ae_s") * 1.0e-3
    return {
        "f_b": float(f_b_total),
        "T1D_ms": float(t1d_ms),
        "R_ex_mw_ms": float(r_ex_mw_ms),
        "R_ex_ae_ms": float(r_ex_ae_ms),
    }


def _simulate_prep_pool_state(
    seq: RFSequence,
    hook: LipidRelaxationHook,
    cfg: SimConfig,
    mt_params: Dict[str, float],
) -> Dict[str, Tuple[float, float]]:
    """Pre-compute effective longitudinal scaling (mz_scale) per pool during prep segments.

    Each compartment pool (intra, mw, extra) couples to its adjacent semi-solid lipid pool
    under the sequence's exact RF saturation moments (W0, W1, W2) and T1/T1D dynamics.
    This gives fast, exact, unconditionally stable MT/ihMT preparation weights!
    """
    g = cfg.gamma_rad_ms_uT
    f_b = mt_params["f_b"]
    t1d = mt_params["T1D_ms"]
    # Compartment-specific bound-pool coupling weights
    pools = {
        COMP_INTRA: (1.0 / cfg.p("relaxation", "T1_intra_ms"), mt_params["R_ex_ae_ms"], max(f_b * 0.5, 1e-6)),
        COMP_MW: (1.0 / cfg.p("relaxation", "T1_mw_ms"), mt_params["R_ex_mw_ms"], max(f_b, 1e-6)),
        COMP_EXTRA: (1.0 / cfg.p("relaxation", "T1_extra_ms"), mt_params["R_ex_ae_ms"], max(f_b * 0.5, 1e-6)),
    }
    # State vector per pool: (mz_w_mt_factor, mz_b, s_d)
    # Note: pure Bloch T1 recovery/rotation is handled spin-by-spin inside the loop;
    # here we track the *differential* MT attenuation factor relative to NullHook!
    state = {c: (1.0, 1.0, 0.0) for c in pools}
    null_state = {c: 1.0 for c in pools}
    for seg in seq.segments[:-1]:
        W0, W1, W2 = hook.compute_rf_rates_per_ms(seg, g)
        if seg.kind == "pulse" and seg.mt_mode != "none":
            for c, (r1w, rex, fb_c) in pools.items():
                mw, mb, sd = state[c]
                mw_n, mb_n, sd_n = hook.propagate_segment_z(
                    mw, mb, sd, seg.duration_ms, r1w, rex, fb_c, t1d, W0, W1, W2
                )
                state[c] = (mw_n, mb_n, sd_n)
                e1 = float(np.exp(-r1w * seg.duration_ms))
                null_state[c] = null_state[c] * e1 + (1.0 - e1)
        elif seg.kind == "delay":
            for c, (r1w, rex, fb_c) in pools.items():
                mw, mb, sd = state[c]
                mw_n, mb_n, sd_n = hook.propagate_segment_z(
                    mw, mb, sd, seg.duration_ms, r1w, rex, fb_c, t1d, 0.0, 0.0, 0.0
                )
                state[c] = (mw_n, mb_n, sd_n)
                e1 = float(np.exp(-r1w * seg.duration_ms))
                null_state[c] = null_state[c] * e1 + (1.0 - e1)
    return {c: (state[c][0], null_state[c]) for c in pools}


def simulate_sequence(
    archive: TrajectoryArchive | TrajectoryChunk,
    seq: RFSequence,
    cfg: SimConfig,
    lipid_model: str | None = None,
    bound_to_water_vol_ratio: float | None = None,
    total_water_vol_frac: float = 1.0,
    scenario: str = "healthy",
    n_fft: int | None = None,
    apodization: str | None = None,
    m0_water_ref: float | None = None,
    constraints: HardwareConstraints | None = None,
    dt_traj_ms: float | None = None,
) -> FIDResult:
    """Simulate an arbitrary RF sequence on a diffusion TrajectoryArchive or TrajectoryChunk."""
    fcfg = cfg.profile_cfg["fid"]
    hw = HardwareConstraints.from_config(cfg) if constraints is None else constraints
    hook_name = str(fcfg["lipid_model"] if lipid_model is None else lipid_model)
    hook = make_lipid_hook(hook_name, cfg)
    n_fft_eff = int(fcfg["n_fft"] if n_fft is None else n_fft)
    apod = str(fcfg["apodization"] if apodization is None else apodization)
    g = cfg.gamma_rad_ms_uT

    if isinstance(archive, TrajectoryArchive):
        meta = archive.metadata
        dt_ms = float(meta["dt_ms"])
        n_spins = int(meta["n_spins"])
        n_steps = int(meta["n_steps"])
        total_wvf = float(meta["total_water_volume_fraction"])
        scen = str(meta["scenario"])
        chunks = archive.iter_chunks()
    else:
        assert dt_traj_ms is not None, "dt_traj_ms required when passing TrajectoryChunk"
        dt_ms = float(dt_traj_ms)
        n_spins = int(archive.comp_id.shape[0])
        n_steps = int(archive.comp_id.shape[1])
        total_wvf = float(total_water_vol_frac)
        scen = scenario
        chunks = [archive]  # type: ignore[assignment]

    if bound_to_water_vol_ratio is None:
        # Realistic fallback if not passed explicitly
        bound_to_water_vol_ratio = 0.20 if scen == "healthy" else (0.09 if scen == "demyelinated_thin" else 0.14)

    mt_params = _tissue_mt_params(cfg, scen, float(bound_to_water_vol_ratio))

    inv_t1_i = 1.0 / cfg.p("relaxation", "T1_intra_ms")
    inv_t1_m = 1.0 / cfg.p("relaxation", "T1_mw_ms")
    inv_t1_e = 1.0 / cfg.p("relaxation", "T1_extra_ms")
    inv_t2_i = 1.0 / cfg.p("relaxation", "T2_intra_ms")
    inv_t2_e = 1.0 / cfg.p("relaxation", "T2_extra_ms")
    inv_t2_mb = 1.0 / cfg.p("relaxation", "T2_mw_bulk_ms")
    two_rho2 = 2.0 * cfg.rho2_nm_per_ms

    # Total readout samples capped by available trajectory length and T_fid_ms
    T_fid = float(fcfg["T_fid_ms"])
    n_acq = min(n_steps, int(round(T_fid / dt_ms)) + 1)

    fid_re = np.zeros(n_acq, dtype=np.float64)
    fid_im = np.zeros(n_acq, dtype=np.float64)
    fi_re = np.zeros(n_acq, dtype=np.float64)
    fi_im = np.zeros(n_acq, dtype=np.float64)
    fm_re = np.zeros(n_acq, dtype=np.float64)
    fm_im = np.zeros(n_acq, dtype=np.float64)
    fe_re = np.zeros(n_acq, dtype=np.float64)
    fe_im = np.zeros(n_acq, dtype=np.float64)

    # Precompute MT/ihMT longitudinal factors per pool for preparation segments
    mt_active = hook.name != "none" and len(seq.segments) > 1
    prep_mt_factors = (
        _simulate_prep_pool_state(seq, hook, cfg, mt_params) if mt_active else None
    )

    for chunk in chunks:
        c_n = chunk.comp_id.shape[0]
        mx = np.zeros(c_n, dtype=np.float64)
        my = np.zeros(c_n, dtype=np.float64)
        mz = np.ones(c_n, dtype=np.float64)
        m0_eq = np.ones(c_n, dtype=np.float64)

        # Compartment-dependent relaxation arrays updated after delays
        t_cur_ms = 0.0
        for seg_idx, seg in enumerate(seq.segments):
            k_step = min(int(round(t_cur_ms / dt_ms)), n_steps - 1)
            c_now = chunk.comp_id[:, k_step]
            w_now = chunk.omega_rad_ms[:, k_step].astype(np.float64)
            gw_now = chunk.gap_width_nm[:, k_step].astype(np.float64)

            inv_t1 = np.where(c_now == COMP_INTRA, inv_t1_i, np.where(c_now == COMP_MW, inv_t1_m, inv_t1_e))
            inv_t2 = np.where(
                c_now == COMP_INTRA,
                inv_t2_i,
                np.where(c_now == COMP_MW, inv_t2_mb + two_rho2 / np.maximum(gw_now, 0.5), inv_t2_e),
            )

            is_last_read = seg_idx == len(seq.segments) - 1
            if seg.kind == "pulse" and seg.n_samples > 0:
                if seg.mt_mode in ("dual_offset", "single_offset") and not is_last_read:
                    # High-offset MT/ihMT burst: treat water pool longitudinal relaxation accurately
                    # while avoiding aliasing; MT saturation applied via exact Provotorov weights below
                    if abs(seg.mt_offset_hz) > 500.0:
                        e1 = np.exp(-inv_t1 * seg.duration_ms)
                        mz = mz * e1 + m0_eq * (1.0 - e1)
                        e2 = np.exp(-inv_t2 * seg.duration_ms)
                        mx *= e2
                        my *= e2
                    else:
                        _rodrigues_step_batch(
                            mx, my, mz, w_now,
                            np.ascontiguousarray(np.real(seg.b1_uT)),
                            np.ascontiguousarray(np.imag(seg.b1_uT)),
                            seg.dt_ms, g, inv_t1, inv_t2, m0_eq,
                        )
                else:
                    # Apply differential MT attenuation right before final read excitation!
                    if is_last_read and prep_mt_factors is not None:
                        for cid in (COMP_INTRA, COMP_MW, COMP_EXTRA):
                            mw_mt, mw_null = prep_mt_factors[cid]
                            ratio = float(np.clip(mw_mt / max(mw_null, 1e-6), 0.0, 1.5))
                            mask_c = c_now == cid
                            mz[mask_c] *= ratio
                    _rodrigues_step_batch(
                        mx, my, mz, w_now,
                        np.ascontiguousarray(np.real(seg.b1_uT)),
                        np.ascontiguousarray(np.imag(seg.b1_uT)),
                        seg.dt_ms, g, inv_t1, inv_t2, m0_eq,
                    )
                if seg.spoiler_after:
                    mx.fill(0.0)
                    my.fill(0.0)
            elif seg.kind == "delay" and seg.duration_ms > 0.0:
                e1 = np.exp(-inv_t1 * seg.duration_ms)
                e2 = np.exp(-inv_t2 * seg.duration_ms)
                mz = mz * e1 + m0_eq * (1.0 - e1)
                mx *= e2
                my *= e2
                if seg.spoiler_after:
                    mx.fill(0.0)
                    my.fill(0.0)
            # Advance clock only up to the available trajectory window
            t_cur_ms = min(t_cur_ms + seg.duration_ms, (n_steps - 1) * dt_ms)

        # Free induction acquisition starts at t = 0 (immediately post-excitation).
        # Trajectory indices start at 0 so readout always gets full T_fid length with fresh dynamics.
        r0, i0, ir, ii, mr, mi, er, ei = _acquire_fid_chunk(
            mx, my, mz,
            chunk.comp_id, chunk.omega_rad_ms, chunk.gap_width_nm,
            0, n_acq, dt_ms,
            inv_t2_i, inv_t2_e, inv_t2_mb, two_rho2,
        )
        fid_re += r0
        fid_im += i0
        fi_re += ir
        fi_im += ii
        fm_re += mr
        fm_im += mi
        fe_re += er
        fe_im += ei

    # Raw water magnetization scaled by water volume fraction; PD-normalized divides by M0_water!
    m0_ref = float(n_spins * total_wvf) if m0_water_ref is None else float(m0_water_ref)
    scale_raw = total_wvf / float(n_spins)
    fid_pd_norm = (fid_re + 1j * fid_im) / float(n_spins)
    fid_raw = (fid_re + 1j * fid_im) * scale_raw
    # If caller supplies external m0_water_ref (e.g., proton density check), honor it strictly
    if m0_water_ref is not None:
        fid_pd_norm = fid_raw / max(m0_ref, 1e-30) * float(n_spins)

    fi_norm = (fi_re + 1j * fi_im) / float(n_spins)
    fm_norm = (fm_re + 1j * fm_im) / float(n_spins)
    fe_norm = (fe_re + 1j * fe_im) / float(n_spins)

    time_ms = np.arange(n_acq, dtype=np.float64) * dt_ms
    mask, freq_hz, spec, spec_mag = _compute_spectrum(
        fid_pd_norm, dt_ms, hw.t_dead_ms, n_fft_eff, apodization=apod
    )

    return FIDResult(
        sequence_name=seq.name,
        scenario=scen,
        time_ms=time_ms,
        fid_complex=fid_raw,
        fid_pd_norm=fid_pd_norm,
        fid_intra_norm=fi_norm,
        fid_mw_norm=fm_norm,
        fid_extra_norm=fe_norm,
        dead_time_mask=mask,
        freq_hz=freq_hz,
        spectrum_complex=spec,
        spectrum_mag=spec_mag,
        total_water_volume_fraction=total_wvf,
        m0_water_ref=float(n_spins * total_wvf),
    )
