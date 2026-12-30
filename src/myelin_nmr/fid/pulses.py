"""RF pulse representations, hardware hard caps, and parameterized sequence families."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

from myelin_nmr.config import SimConfig


@dataclass(frozen=True)
class HardwareConstraints:
    """Realistic clinical/research RF hardware and safety hard caps."""

    B1_max_uT: float = 20.0
    B1_rms_max_uT: float = 3.0
    TR_ref_ms: float = 500.0
    T_rf_max_ms: float = 100.0
    t_dead_us: float = 50.0
    dt_rf_min_us: float = 10.0

    @property
    def E_rf_max_uT2_s(self) -> float:
        """Maximum allowed integrated RF energy per shot (uT^2 * s)."""
        return (self.B1_rms_max_uT**2) * (self.TR_ref_ms * 1.0e-3)

    @property
    def t_dead_ms(self) -> float:
        return self.t_dead_us * 1.0e-3

    @classmethod
    def from_config(cls, cfg: SimConfig) -> "HardwareConstraints":
        return cls(
            B1_max_uT=cfg.p("hardware_constraints", "B1_max_uT"),
            B1_rms_max_uT=cfg.p("hardware_constraints", "B1_rms_max_uT"),
            TR_ref_ms=cfg.p("hardware_constraints", "TR_ref_ms"),
            T_rf_max_ms=cfg.p("hardware_constraints", "T_rf_max_ms"),
            t_dead_us=cfg.p("hardware_constraints", "t_dead_us"),
            dt_rf_min_us=cfg.p("hardware_constraints", "dt_rf_min_us"),
        )


@dataclass
class RFSegment:
    """One segment of an RF pulse sequence (either an RF waveform or a delay)."""

    kind: str  # "pulse" or "delay"
    dt_ms: float
    duration_ms: float
    b1_uT: np.ndarray  # complex128 (M,) envelope for "pulse"; empty for "delay"
    label: str = ""
    spoiler_after: bool = False  # ideal crusher gradient zeroing transverse Mxy after segment
    # Optional metadata enabling exact analytical Provotorov saturation rates for high-freq bursts
    mt_mode: str = "waveform"  # "waveform", "single_offset", "dual_offset", "none"
    mt_offset_hz: float = 0.0
    mt_b1_rms_uT: float = 0.0

    @property
    def n_samples(self) -> int:
        return len(self.b1_uT) if self.kind == "pulse" else 0

    @property
    def peak_b1_uT(self) -> float:
        if self.kind != "pulse" or len(self.b1_uT) == 0:
            return 0.0
        return float(np.max(np.abs(self.b1_uT)))

    @property
    def energy_uT2_s(self) -> float:
        if self.kind != "pulse" or len(self.b1_uT) == 0:
            return 0.0
        return float(np.sum(np.abs(self.b1_uT) ** 2) * self.dt_ms * 1.0e-3)


@dataclass
class RFSequence:
    """Complete ordered RF preparation + readout sequence."""

    name: str
    family: str
    segments: List[RFSegment]
    description: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    is_two_shot_ref: bool = False

    @property
    def total_duration_ms(self) -> float:
        return float(sum(s.duration_ms for s in self.segments))

    @property
    def peak_b1_uT(self) -> float:
        return max((s.peak_b1_uT for s in self.segments), default=0.0)

    @property
    def energy_uT2_s(self) -> float:
        return float(sum(s.energy_uT2_s for s in self.segments))

    @property
    def b1_rms_over_tr_uT(self) -> float:
        return float(np.sqrt(self.energy_uT2_s / 0.5))  # default 500 ms TR_ref

    def flattened_waveform(self, dt_plot_ms: float = 0.05) -> Dict[str, np.ndarray]:
        """Return concatenated time axis (ms) and complex B1(t) (uT) for plotting."""
        t_list: List[np.ndarray] = []
        b_list: List[np.ndarray] = []
        t0 = 0.0
        for seg in self.segments:
            if seg.kind == "pulse" and seg.n_samples > 0:
                stride = max(1, int(round(dt_plot_ms / seg.dt_ms)))
                idx = np.arange(0, seg.n_samples, stride)
                if idx[-1] != seg.n_samples - 1:
                    idx = np.append(idx, seg.n_samples - 1)
                t_list.append(t0 + (idx + 0.5) * seg.dt_ms)
                b_list.append(seg.b1_uT[idx])
            else:
                t_list.append(np.array([t0, t0 + seg.duration_ms]))
                b_list.append(np.array([0.0 + 0.0j, 0.0 + 0.0j]))
            t0 += seg.duration_ms
        if not t_list:
            return {"time_ms": np.zeros(1), "b1_real_uT": np.zeros(1), "b1_imag_uT": np.zeros(1)}
        t_all = np.concatenate(t_list)
        b_all = np.concatenate(b_list)
        return {
            "time_ms": t_all,
            "b1_real_uT": np.real(b_all),
            "b1_imag_uT": np.imag(b_all),
            "b1_abs_uT": np.abs(b_all),
        }


def validate_sequence(
    seq: RFSequence, constraints: HardwareConstraints
) -> Tuple[bool, Dict[str, float], List[str]]:
    """Enforce realistic RF hardware caps; reject physically impossible pulses."""
    peak = seq.peak_b1_uT
    energy = seq.energy_uT2_s
    dur = seq.total_duration_ms
    b1_rms = float(np.sqrt(energy / max(constraints.TR_ref_ms * 1.0e-3, 1e-12)))
    min_dt_us = min(
        (s.dt_ms * 1000.0 for s in seq.segments if s.kind == "pulse" and s.n_samples > 0),
        default=constraints.dt_rf_min_us,
    )
    violations: List[str] = []
    if peak > constraints.B1_max_uT + 1.0e-9:
        violations.append(f"peak |B1| {peak:.2f} uT > {constraints.B1_max_uT:.2f} uT")
    if energy > constraints.E_rf_max_uT2_s + 1.0e-9:
        violations.append(
            f"RF energy {energy:.3f} uT^2*s > {constraints.E_rf_max_uT2_s:.3f} uT^2*s"
        )
    if dur > constraints.T_rf_max_ms + 1.0e-9:
        violations.append(f"duration {dur:.2f} ms > {constraints.T_rf_max_ms:.2f} ms")
    if min_dt_us < constraints.dt_rf_min_us - 1.0e-9:
        violations.append(f"step dt {min_dt_us:.2f} us < {constraints.dt_rf_min_us:.2f} us")
    if not np.isfinite(energy) or not np.isfinite(peak):
        violations.append("non-finite RF amplitude")

    metrics = {
        "peak_b1_uT": peak,
        "energy_uT2_s": energy,
        "b1_rms_uT": b1_rms,
        "duration_ms": dur,
        "min_dt_rf_us": min_dt_us,
        "t_dead_us": constraints.t_dead_us,
        "peak_util_frac": peak / constraints.B1_max_uT,
        "energy_util_frac": energy / constraints.E_rf_max_uT2_s,
        "dur_util_frac": dur / constraints.T_rf_max_ms,
    }
    return (len(violations) == 0), metrics, violations


def _hard_pulse_segment(
    flip_deg: float,
    phase_rad: float,
    b1_uT: float,
    gamma_rad_ms_uT: float,
    dt_ms: float = 0.010,
    label: str = "hard",
    spoiler_after: bool = False,
) -> RFSegment:
    angle = np.deg2rad(flip_deg)
    omega1 = gamma_rad_ms_uT * b1_uT
    dur_ms = abs(angle) / omega1 if omega1 > 0 else 0.01
    n = max(1, int(np.ceil(dur_ms / dt_ms)))
    dt_eff = dur_ms / n
    if dt_eff < 0.010:
        n = max(1, int(np.floor(dur_ms / 0.010)))
        dt_eff = dur_ms / n if n > 0 else 0.010
        b1_eff = abs(angle) / (gamma_rad_ms_uT * max(dur_ms, 1e-9))
    else:
        b1_eff = b1_uT
    amp = np.full(n, b1_eff * np.exp(1j * phase_rad), dtype=np.complex128)
    return RFSegment(
        kind="pulse",
        dt_ms=float(dt_eff),
        duration_ms=float(n * dt_eff),
        b1_uT=amp,
        label=label,
        spoiler_after=spoiler_after,
        mt_mode="none",
    )


def _sinc_gauss_selective_pulse(
    flip_deg: float,
    freq_offset_hz: float,
    dur_ms: float,
    phase_rad: float,
    dt_ms: float,
    gamma_rad_ms_uT: float,
    label: str = "sel_ex",
) -> RFSegment:
    n = max(2, int(round(dur_ms / dt_ms)))
    dt_eff = dur_ms / n
    t = (np.arange(n) + 0.5) * dt_eff
    u = (t - 0.5 * dur_ms) / (0.5 * dur_ms)
    env = np.exp(-2.2 * u * u) * (0.54 + 0.46 * np.cos(np.pi * u))
    env_int = float(np.sum(env) * dt_eff)
    target_area = np.deg2rad(flip_deg) / gamma_rad_ms_uT
    b1_amp = env * (target_area / max(env_int, 1e-12))
    phase = phase_rad + 2.0 * np.pi * (freq_offset_hz * 1.0e-3) * (t - 0.5 * dur_ms)
    return RFSegment(
        kind="pulse",
        dt_ms=float(dt_eff),
        duration_ms=float(n * dt_eff),
        b1_uT=(b1_amp * np.exp(1j * phase)).astype(np.complex128),
        label=label,
        spoiler_after=False,
        mt_mode="none",
    )


def _delay_segment(dur_ms: float, label: str = "delay") -> RFSegment:
    return RFSegment(
        kind="delay",
        dt_ms=max(dur_ms, 0.0),
        duration_ms=max(dur_ms, 0.0),
        b1_uT=np.zeros(0, dtype=np.complex128),
        label=label,
        mt_mode="none",
    )


def _ihmt_burst_segments(
    n_pulses: int,
    t_pulse_ms: float,
    t_gap_ms: float,
    b1_peak_uT: float,
    offset_khz: float,
    dual_mode: str = "dual_cos",  # "dual_cos", "single_pos", "single_neg"
    dt_ms: float = 0.015,
) -> List[RFSegment]:
    """Create cosine-modulated or single-offset Hann MT/ihMT preparation burst."""
    segs: List[RFSegment] = []
    n = max(4, int(round(t_pulse_ms / dt_ms)))
    dt_eff = t_pulse_ms / n
    t = (np.arange(n) + 0.5) * dt_eff
    hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / t_pulse_ms))
    off_khz = float(offset_khz)
    if dual_mode == "dual_cos":
        carrier = np.cos(2.0 * np.pi * off_khz * (t - 0.5 * t_pulse_ms))
        b1_wf = (b1_peak_uT * hann * carrier).astype(np.complex128)
        mt_mode = "dual_offset"
    elif dual_mode == "single_pos":
        # Match RMS power of dual-offset cosine pulse (factor 1/sqrt(2))
        carrier = np.exp(+1j * 2.0 * np.pi * off_khz * (t - 0.5 * t_pulse_ms)) / np.sqrt(2.0)
        b1_wf = (b1_peak_uT * hann * carrier).astype(np.complex128)
        mt_mode = "single_offset"
    else:
        carrier = np.exp(-1j * 2.0 * np.pi * off_khz * (t - 0.5 * t_pulse_ms)) / np.sqrt(2.0)
        b1_wf = (b1_peak_uT * hann * carrier).astype(np.complex128)
        mt_mode = "single_offset"

    b1_rms = float(np.sqrt(np.mean(np.abs(b1_wf) ** 2)))
    for p in range(n_pulses):
        segs.append(
            RFSegment(
                kind="pulse",
                dt_ms=float(dt_eff),
                duration_ms=float(n * dt_eff),
                b1_uT=b1_wf.copy(),
                label=f"ihmt_{p}",
                spoiler_after=(p == n_pulses - 1),
                mt_mode=mt_mode,
                mt_offset_hz=off_khz * 1000.0,
                mt_b1_rms_uT=b1_rms,
            )
        )
        if p < n_pulses - 1 and t_gap_ms > 0.0:
            segs.append(_delay_segment(t_gap_ms, label=f"gap_{p}"))
    return segs


def build_zero_prep_90(cfg: SimConfig) -> RFSequence:
    """Zero-preparation baseline: single hard 90 deg excitation pulse."""
    g = cfg.gamma_rad_ms_uT
    b1 = cfg.p("hardware_constraints", "B1_max_uT")
    seg = _hard_pulse_segment(90.0, 0.0, b1, g, dt_ms=0.015, label="ex_90")
    return RFSequence(
        name="zero_prep_90",
        family="baseline",
        segments=[seg],
        description="Free-induction baseline: hard 90° excitation pulse at B1_max with no preparation.",
        params={"flip_deg": 90.0, "b1_uT": b1},
    )


def build_ihmt_cos_fid(
    cfg: SimConfig,
    n_pulses: int = 12,
    t_pulse_ms: float = 2.0,
    t_gap_ms: float = 1.5,
    b1_peak_uT: float = 16.0,
    offset_khz: float = 7.0,
    dual_mode: str = "dual_cos",
    ex_offset_hz: float = 0.0,
    ex_dur_ms: float = 0.30,
) -> RFSequence:
    """Dual-offset cosine-modulated ihMT saturation burst + spoiler + read pulse."""
    g = cfg.gamma_rad_ms_uT
    b1_max = cfg.p("hardware_constraints", "B1_max_uT")
    segs = _ihmt_burst_segments(
        int(n_pulses), float(t_pulse_ms), float(t_gap_ms),
        float(b1_peak_uT), float(offset_khz), dual_mode=dual_mode,
    )
    if abs(ex_offset_hz) > 1.0 and ex_dur_ms > 0.5:
        segs.append(_sinc_gauss_selective_pulse(90.0, ex_offset_hz, ex_dur_ms, 0.0, 0.02, g, "read_sel"))
    else:
        segs.append(_hard_pulse_segment(90.0, 0.0, b1_max, g, dt_ms=0.015, label="read_90"))
    return RFSequence(
        name=f"ihmt_cos_fid ({dual_mode})",
        family="ihmt_cos_fid",
        segments=segs,
        description="Low-duty-cycle dual-offset cosine-modulated ihMT burst exploiting long lipid dipolar order T1D.",
        params={
            "n_pulses": int(n_pulses),
            "t_pulse_ms": float(t_pulse_ms),
            "t_gap_ms": float(t_gap_ms),
            "b1_peak_uT": float(b1_peak_uT),
            "offset_khz": float(offset_khz),
            "dual_mode": dual_mode,
            "ex_offset_hz": float(ex_offset_hz),
            "ex_dur_ms": float(ex_dur_ms),
        },
    )


def build_sdpi_mw_select(
    cfg: SimConfig,
    prep_flip_deg: float = 112.0,
    tau_rec_ms: float = 65.0,
    read_flip_deg: float = 90.0,
    ex_offset_hz: float = 0.0,
    ex_dur_ms: float = 0.30,
) -> RFSequence:
    """Short-Duration Partial-Inversion (SDPI) AEW-nulling myelin-water-selective sequence."""
    g = cfg.gamma_rad_ms_uT
    b1_max = cfg.p("hardware_constraints", "B1_max_uT")
    segs = [
        _hard_pulse_segment(float(prep_flip_deg), 0.0, b1_max, g, dt_ms=0.015, label="prep_inv", spoiler_after=True),
        _delay_segment(float(tau_rec_ms), label="tau_rec"),
    ]
    if abs(ex_offset_hz) > 1.0 and ex_dur_ms > 0.5:
        segs.append(_sinc_gauss_selective_pulse(float(read_flip_deg), ex_offset_hz, ex_dur_ms, 0.0, 0.02, g, "read_sel"))
    else:
        segs.append(_hard_pulse_segment(float(read_flip_deg), 0.0, b1_max, g, dt_ms=0.015, label="read"))
    return RFSequence(
        name="sdpi_mw_select",
        family="sdpi_mw_select",
        segments=segs,
        description="Partial inversion + crusher + recovery delay nulling long-T1 AEW while preserving fast-recovering short-T1 myelin water.",
        params={
            "prep_flip_deg": float(prep_flip_deg),
            "tau_rec_ms": float(tau_rec_ms),
            "read_flip_deg": float(read_flip_deg),
            "ex_offset_hz": float(ex_offset_hz),
            "ex_dur_ms": float(ex_dur_ms),
        },
    )


def build_hybrid_ihmt_sdpi(
    cfg: SimConfig,
    prep_flip_deg: float = 115.0,
    tau_pre_ms: float = 35.0,
    n_pulses: int = 8,
    t_pulse_ms: float = 2.0,
    t_gap_ms: float = 1.5,
    b1_peak_uT: float = 17.0,
    offset_khz: float = 6.5,
    tau_post_ms: float = 25.0,
    ex_offset_hz: float = 0.0,
    ex_dur_ms: float = 0.30,
) -> RFSequence:
    """Hybrid sequence: partial inversion + dual-offset ihMT burst + recovery + read."""
    g = cfg.gamma_rad_ms_uT
    b1_max = cfg.p("hardware_constraints", "B1_max_uT")
    segs = [
        _hard_pulse_segment(float(prep_flip_deg), 0.0, b1_max, g, dt_ms=0.015, label="prep_inv", spoiler_after=True),
    ]
    if tau_pre_ms > 0.05:
        segs.append(_delay_segment(float(tau_pre_ms), label="tau_pre"))
    if n_pulses > 0 and b1_peak_uT > 0.1:
        segs.extend(
            _ihmt_burst_segments(
                int(n_pulses), float(t_pulse_ms), float(t_gap_ms),
                float(b1_peak_uT), float(offset_khz), dual_mode="dual_cos",
            )
        )
    if tau_post_ms > 0.05:
        segs.append(_delay_segment(float(tau_post_ms), label="tau_post"))
    if abs(ex_offset_hz) > 1.0 and ex_dur_ms > 0.5:
        segs.append(_sinc_gauss_selective_pulse(90.0, ex_offset_hz, ex_dur_ms, 0.0, 0.02, g, "read_sel"))
    else:
        segs.append(_hard_pulse_segment(90.0, 0.0, b1_max, g, dt_ms=0.015, label="read_90"))
    return RFSequence(
        name="hybrid_ihmt_sdpi",
        family="hybrid_ihmt_sdpi",
        segments=segs,
        description="Combined partial-inversion AEW-suppression with dual-offset ihMT saturation targeting both short-T1 MW and long-T1D lipid bilayers.",
        params={
            "prep_flip_deg": float(prep_flip_deg),
            "tau_pre_ms": float(tau_pre_ms),
            "n_pulses": int(n_pulses),
            "t_pulse_ms": float(t_pulse_ms),
            "t_gap_ms": float(t_gap_ms),
            "b1_peak_uT": float(b1_peak_uT),
            "offset_khz": float(offset_khz),
            "tau_post_ms": float(tau_post_ms),
            "ex_offset_hz": float(ex_offset_hz),
            "ex_dur_ms": float(ex_dur_ms),
        },
    )


def build_spinlock_suscept_fid(
    cfg: SimConfig,
    sl_dur_ms: float = 25.0,
    sl_b1_uT: float = 3.5,
    sl_offset_hz: float = 20.0,
    read_flip_deg: float = 90.0,
) -> RFSequence:
    """Off-resonance low-power spin-lock / susceptibility-tuned T1rho prep + excitation."""
    g = cfg.gamma_rad_ms_uT
    b1_max = cfg.p("hardware_constraints", "B1_max_uT")
    dt = 0.05
    n = max(4, int(round(sl_dur_ms / dt)))
    dt_eff = sl_dur_ms / n
    t = (np.arange(n) + 0.5) * dt_eff
    env = np.ones(n, dtype=np.float64)
    # Smooth 0.5 ms ramps
    ramp = max(1, int(round(0.5 / dt_eff)))
    if 2 * ramp < n:
        r_up = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp))
        env[:ramp] = r_up
        env[-ramp:] = r_up[::-1]
    phase = 2.0 * np.pi * (sl_offset_hz * 1.0e-3) * t
    sl_seg = RFSegment(
        kind="pulse",
        dt_ms=float(dt_eff),
        duration_ms=float(n * dt_eff),
        b1_uT=(sl_b1_uT * env * np.exp(1j * phase)).astype(np.complex128),
        label="spinlock",
        spoiler_after=True,
        mt_mode="single_offset",
        mt_offset_hz=float(sl_offset_hz),
        mt_b1_rms_uT=float(np.sqrt(np.mean((sl_b1_uT * env) ** 2))),
    )
    segs = [
        _hard_pulse_segment(90.0, np.pi / 2.0, b1_max, g, dt_ms=0.015, label="tip_down"),
        sl_seg,
        _hard_pulse_segment(float(read_flip_deg), 0.0, b1_max, g, dt_ms=0.015, label="read"),
    ]
    return RFSequence(
        name="spinlock_suscept_fid",
        family="spinlock_suscept_fid",
        segments=segs,
        description="Tip-down + off-resonance spin-lock/T1rho preparation exploiting susceptibility shift and fast MW relaxation dispersion.",
        params={
            "sl_dur_ms": float(sl_dur_ms),
            "sl_b1_uT": float(sl_b1_uT),
            "sl_offset_hz": float(sl_offset_hz),
            "read_flip_deg": float(read_flip_deg),
        },
    )


def build_opt_control_composite(
    cfg: SimConfig,
    amp_vec: np.ndarray,
    freq_hz_vec: np.ndarray,
    seg_dur_ms: float = 2.0,
    delay_ms: float = 25.0,
    prep_flip_deg: float = 105.0,
    read_flip_deg: float = 90.0,
) -> RFSequence:
    """Parameterized multi-segment composite optimal-control pulse with crusher & delay."""
    g = cfg.gamma_rad_ms_uT
    b1_max = cfg.p("hardware_constraints", "B1_max_uT")
    segs: List[RFSegment] = []
    if abs(prep_flip_deg) > 1.0:
        segs.append(
            _hard_pulse_segment(float(prep_flip_deg), 0.0, b1_max, g, dt_ms=0.015, label="oc_prep", spoiler_after=True)
        )
    if delay_ms > 0.05:
        segs.append(_delay_segment(float(delay_ms), label="oc_delay"))
    dt = 0.05
    n_sub = max(2, int(round(seg_dur_ms / dt)))
    dt_eff = seg_dur_ms / n_sub
    b1_pieces = []
    for a, f_hz in zip(amp_vec, freq_hz_vec):
        a_clip = float(np.clip(a, 0.0, b1_max))
        t = (np.arange(n_sub) + 0.5) * dt_eff
        b1_pieces.append((a_clip * np.exp(1j * 2.0 * np.pi * (float(f_hz) * 1.0e-3) * t)).astype(np.complex128))
    b1_all = np.concatenate(b1_pieces)
    b1_rms = float(np.sqrt(np.mean(np.abs(b1_all) ** 2)))
    f_mean = float(np.mean(np.abs(freq_hz_vec)))
    segs.append(
        RFSegment(
            kind="pulse",
            dt_ms=float(dt_eff),
            duration_ms=float(len(b1_all) * dt_eff),
            b1_uT=b1_all,
            label="oc_composite",
            spoiler_after=True,
            mt_mode="waveform",
            mt_offset_hz=f_mean,
            mt_b1_rms_uT=b1_rms,
        )
    )
    segs.append(_hard_pulse_segment(float(read_flip_deg), 0.0, b1_max, g, dt_ms=0.015, label="oc_read"))
    return RFSequence(
        name="opt_control_composite",
        family="opt_control_composite",
        segments=segs,
        description="Free-form multi-segment amplitude/frequency-modulated composite waveform optimized directly against hardware caps.",
        params={
            "amp_vec": [float(v) for v in amp_vec],
            "freq_hz_vec": [float(v) for v in freq_hz_vec],
            "seg_dur_ms": float(seg_dur_ms),
            "delay_ms": float(delay_ms),
            "prep_flip_deg": float(prep_flip_deg),
            "read_flip_deg": float(read_flip_deg),
        },
    )


def build_ihmt_two_shot_ref(
    cfg: SimConfig,
    n_pulses: int = 12,
    t_pulse_ms: float = 2.0,
    t_gap_ms: float = 1.5,
    b1_peak_uT: float = 16.0,
    offset_khz: float = 7.0,
) -> Tuple[RFSequence, RFSequence]:
    """Explicit two-shot reference pair (dual-offset vs power-matched single-offset)."""
    s_dual = build_ihmt_cos_fid(cfg, n_pulses, t_pulse_ms, t_gap_ms, b1_peak_uT, offset_khz, "dual_cos")
    s_single = build_ihmt_cos_fid(cfg, n_pulses, t_pulse_ms, t_gap_ms, b1_peak_uT, offset_khz, "single_pos")
    s_dual.name = "ihmt_two_shot_ref (dual)"
    s_single.name = "ihmt_two_shot_ref (single)"
    s_dual.is_two_shot_ref = True
    s_single.is_two_shot_ref = True
    return s_dual, s_single
