"""Swappable semi-solid lipid relaxation & MT/ihMT Provotorov hooks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np
from scipy.linalg import expm

from myelin_nmr.config import SimConfig
from .pulses import RFSegment


def super_lorentzian_lineshape(
    freq_hz: np.ndarray | float,
    T2b_us: float = 11.5,
    magic_cutoff: float = 0.05,
    n_u: int = 512,
) -> np.ndarray:
    """Normalized super-Lorentzian absorption lineshape g_SL(freq_hz) in seconds (1/Hz).

    Integrates over cos(theta_n) in [0, 1] with smooth regularization around the
    magic angle |3u^2 - 1| = 0 so g_SL(0) is finite and integral g_SL(f) df = 1.
    """
    f = np.atleast_1d(np.asarray(freq_hz, dtype=np.float64))
    T2b_s = T2b_us * 1.0e-6
    u = (np.arange(n_u, dtype=np.float64) + 0.5) / n_u
    denom = np.maximum(np.abs(3.0 * u * u - 1.0), magic_cutoff)  # (n_u,)
    pref = np.sqrt(2.0 / np.pi) * (T2b_s / denom)  # (n_u,)
    arg = (2.0 * np.pi * f[:, None] * T2b_s) / denom[None, :]
    g = np.mean(pref[None, :] * np.exp(-2.0 * arg * arg), axis=1)
    # Normalize over [-200 kHz, 200 kHz] reference grid
    return g


def _super_lorentzian_norm_factor(T2b_us: float, magic_cutoff: float = 0.05) -> float:
    f_grid = np.linspace(-250000.0, 250000.0, 4001)
    g = super_lorentzian_lineshape(f_grid, T2b_us=T2b_us, magic_cutoff=magic_cutoff)
    return float(np.trapezoid(g, f_grid))


class LipidRelaxationHook(ABC):
    """Abstract interface for coupled water <-> semi-solid lipid relaxation physics."""

    name: str = "base"

    @abstractmethod
    def compute_rf_rates_per_ms(
        self, seg: RFSegment, gamma_rad_ms_uT: float
    ) -> Tuple[float, float, float]:
        """Return Provotorov RF saturation moments (W0, W1, W2) in 1/ms for an RF segment."""

    @abstractmethod
    def propagate_segment_z(
        self,
        mz_w: float,
        mz_b: float,
        s_d: float,
        dt_ms: float,
        R1_w_ms: float,
        R_ex_ms: float,
        f_b: float,
        T1D_ms: float,
        W0_ms: float,
        W1_ms: float,
        W2_ms: float,
    ) -> Tuple[float, float, float]:
        """Advance coupled longitudinal water, bound, and dipolar states over dt_ms."""


class NullHook(LipidRelaxationHook):
    """Pure Bloch hook (no semi-solid lipid pool or magnetization transfer)."""

    name = "none"

    def compute_rf_rates_per_ms(
        self, seg: RFSegment, gamma_rad_ms_uT: float
    ) -> Tuple[float, float, float]:
        return (0.0, 0.0, 0.0)

    def propagate_segment_z(
        self,
        mz_w: float,
        mz_b: float,
        s_d: float,
        dt_ms: float,
        R1_w_ms: float,
        R_ex_ms: float,
        f_b: float,
        T1D_ms: float,
        W0_ms: float,
        W1_ms: float,
        W2_ms: float,
    ) -> Tuple[float, float, float]:
        e1 = float(np.exp(-R1_w_ms * dt_ms))
        return (mz_w * e1 + (1.0 - e1), mz_b, 0.0)


class BlochMcConnellMTHook(LipidRelaxationHook):
    """Two-pool MT without dipolar order (T1D -> 0 limit)."""

    name = "bloch_mcconnell_mt"

    def __init__(self, cfg: SimConfig) -> None:
        self.T2b_us = cfg.p("lipid_mt_ihmt", "T2b_us")
        self.omega_loc_hz = cfg.p("lipid_mt_ihmt", "omega_loc_hz")
        self.R1b_ms = 1.0 / cfg.p("lipid_mt_ihmt", "T1b_ms")
        self._norm = _super_lorentzian_norm_factor(self.T2b_us)

    def _g_sl(self, freq_hz: float | np.ndarray) -> np.ndarray:
        return super_lorentzian_lineshape(freq_hz, T2b_us=self.T2b_us) / self._norm

    def compute_rf_rates_per_ms(
        self, seg: RFSegment, gamma_rad_ms_uT: float
    ) -> Tuple[float, float, float]:
        if seg.kind != "pulse" or seg.mt_mode == "none" or seg.n_samples == 0:
            return (0.0, 0.0, 0.0)
        if seg.mt_mode in ("dual_offset", "single_offset"):
            g_val = float(self._g_sl(seg.mt_offset_hz)[0])
            w1 = gamma_rad_ms_uT * seg.mt_b1_rms_uT
            # W0 [1/ms] = 1000 * pi * (w1 [rad/ms])^2 * g_SL [1/Hz]
            W0 = 1000.0 * np.pi * (w1 * w1) * g_val
            return (W0, 0.0, 0.0)
        # Fallback: FFT power spectrum
        b1 = seg.b1_uT
        n_fft = max(256, 2 ** int(np.ceil(np.log2(len(b1) * 4))))
        spec = np.fft.fftshift(np.fft.fft(b1, n=n_fft))
        pwr = np.abs(spec) ** 2
        pwr_sum = float(np.sum(pwr))
        if pwr_sum <= 1e-30:
            return (0.0, 0.0, 0.0)
        freqs_hz = np.fft.fftshift(np.fft.fftfreq(n_fft, d=seg.dt_ms * 1.0e-3))
        b1_rms2 = float(np.mean(np.abs(b1) ** 2))
        s_norm = pwr / pwr_sum
        g_vals = self._g_sl(freqs_hz)
        W0 = 1000.0 * np.pi * (gamma_rad_ms_uT**2) * b1_rms2 * float(np.sum(s_norm * g_vals))
        return (W0, 0.0, 0.0)

    def propagate_segment_z(
        self,
        mz_w: float,
        mz_b: float,
        s_d: float,
        dt_ms: float,
        R1_w_ms: float,
        R_ex_ms: float,
        f_b: float,
        T1D_ms: float,
        W0_ms: float,
        W1_ms: float,
        W2_ms: float,
    ) -> Tuple[float, float, float]:
        if f_b <= 1.0e-12 or dt_ms <= 0.0:
            e1 = float(np.exp(-R1_w_ms * dt_ms))
            return (mz_w * e1 + (1.0 - e1), mz_b, 0.0)
        # Coupled 2-pool matrix in normalized magnetizations (mw = Mz_w / M0_w, mb = Mz_b / M0_b)
        k_wb = R_ex_ms
        k_bw = R_ex_ms / max(f_b, 1e-6)
        A = np.array(
            [
                [-(R1_w_ms + k_wb), k_wb],
                [k_bw, -(self.R1b_ms + k_bw + W0_ms)],
            ],
            dtype=np.float64,
        )
        c = np.array([R1_w_ms, self.R1b_ms], dtype=np.float64)
        x0 = np.array([mz_w, mz_b], dtype=np.float64)
        # Exact affine step via augmented 3x3 matrix exponential
        M = np.zeros((3, 3), dtype=np.float64)
        M[:2, :2] = A * dt_ms
        M[:2, 2] = c * dt_ms
        y = expm(M) @ np.array([x0[0], x0[1], 1.0])
        return (float(y[0]), float(y[1]), 0.0)


class ProvotorovIhMTHook(LipidRelaxationHook):
    """Generalized Provotorov MT + dipolar order (T1D) hook for ihMT physics."""

    name = "provotorov_ihmt"

    def __init__(self, cfg: SimConfig) -> None:
        self.T2b_us = cfg.p("lipid_mt_ihmt", "T2b_us")
        self.omega_loc_hz = cfg.p("lipid_mt_ihmt", "omega_loc_hz")
        self.R1b_ms = 1.0 / cfg.p("lipid_mt_ihmt", "T1b_ms")
        self._norm = _super_lorentzian_norm_factor(self.T2b_us)

    def _g_sl(self, freq_hz: float | np.ndarray) -> np.ndarray:
        return super_lorentzian_lineshape(freq_hz, T2b_us=self.T2b_us) / self._norm

    def compute_rf_rates_per_ms(
        self, seg: RFSegment, gamma_rad_ms_uT: float
    ) -> Tuple[float, float, float]:
        if seg.kind != "pulse" or seg.mt_mode == "none" or seg.n_samples == 0:
            return (0.0, 0.0, 0.0)
        if seg.mt_mode == "dual_offset":
            f0 = abs(seg.mt_offset_hz)
            g_val = float(self._g_sl(f0)[0])
            w1 = gamma_rad_ms_uT * seg.mt_b1_rms_uT
            W0 = 1000.0 * np.pi * (w1 * w1) * g_val
            x = f0 / self.omega_loc_hz
            # W1 cancels identically by ±f0 symmetry!
            return (W0, 0.0, (x * x) * W0)
        if seg.mt_mode == "single_offset":
            f0 = seg.mt_offset_hz
            g_val = float(self._g_sl(f0)[0])
            w1 = gamma_rad_ms_uT * seg.mt_b1_rms_uT
            W0 = 1000.0 * np.pi * (w1 * w1) * g_val
            x = f0 / self.omega_loc_hz
            return (W0, x * W0, (x * x) * W0)
        # General waveform: compute exact FFT spectral power moments
        b1 = seg.b1_uT
        n_fft = max(256, 2 ** int(np.ceil(np.log2(len(b1) * 4))))
        spec = np.fft.fftshift(np.fft.fft(b1, n=n_fft))
        pwr = np.abs(spec) ** 2
        pwr_sum = float(np.sum(pwr))
        if pwr_sum <= 1e-30:
            return (0.0, 0.0, 0.0)
        freqs_hz = np.fft.fftshift(np.fft.fftfreq(n_fft, d=seg.dt_ms * 1.0e-3))
        b1_rms2 = float(np.mean(np.abs(b1) ** 2))
        s_norm = pwr / pwr_sum
        g_vals = self._g_sl(freqs_hz)
        x_vals = freqs_hz / self.omega_loc_hz
        scale = 1000.0 * np.pi * (gamma_rad_ms_uT**2) * b1_rms2
        W0 = scale * float(np.sum(s_norm * g_vals))
        W1 = scale * float(np.sum(s_norm * g_vals * x_vals))
        W2 = scale * float(np.sum(s_norm * g_vals * x_vals * x_vals))
        return (W0, W1, W2)

    def propagate_segment_z(
        self,
        mz_w: float,
        mz_b: float,
        s_d: float,
        dt_ms: float,
        R1_w_ms: float,
        R_ex_ms: float,
        f_b: float,
        T1D_ms: float,
        W0_ms: float,
        W1_ms: float,
        W2_ms: float,
    ) -> Tuple[float, float, float]:
        if f_b <= 1.0e-12 or dt_ms <= 0.0:
            e1 = float(np.exp(-R1_w_ms * dt_ms))
            return (mz_w * e1 + (1.0 - e1), mz_b, 0.0)
        k_wb = R_ex_ms
        k_bw = R_ex_ms / max(f_b, 1e-6)
        R1D_ms = 1.0 / max(T1D_ms, 0.05)
        # Normalized state: [Mz_w / M0_w, Mz_b / M0_b, S_D / M0_b]
        M = np.zeros((4, 4), dtype=np.float64)
        # d(mw)/dt = R1_w*(1 - mw) + k_wb*(mb - mw)
        M[0, 0] = -(R1_w_ms + k_wb) * dt_ms
        M[0, 1] = k_wb * dt_ms
        M[0, 3] = R1_w_ms * dt_ms
        # d(mb)/dt = R1_b*(1 - mb) + k_bw*(mw - mb) - W0*mb - W1*sd
        M[1, 0] = k_bw * dt_ms
        M[1, 1] = -(self.R1b_ms + k_bw + W0_ms) * dt_ms
        M[1, 2] = -W1_ms * dt_ms
        M[1, 3] = self.R1b_ms * dt_ms
        # d(sd)/dt = -R1D*sd - W1*mb - W2*sd
        M[2, 1] = -W1_ms * dt_ms
        M[2, 2] = -(R1D_ms + W2_ms) * dt_ms
        y = expm(M) @ np.array([mz_w, mz_b, s_d, 1.0], dtype=np.float64)
        return (float(y[0]), float(y[1]), float(y[2]))


def make_lipid_hook(name: str, cfg: SimConfig) -> LipidRelaxationHook:
    if name == "none":
        return NullHook()
    if name == "bloch_mcconnell_mt":
        return BlochMcConnellMTHook(cfg)
    if name == "provotorov_ihmt":
        return ProvotorovIhMTHook(cfg)
    raise ValueError(f"Unknown lipid relaxation hook '{name}'")
