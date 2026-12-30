"""Strict I/O contracts for chunked diffusion trajectories and swappable diffusion ansatzes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Tuple

import h5py
import numpy as np

from myelin_nmr.config import SimConfig
from myelin_nmr.fields.solver import BilayerFieldModel
from myelin_nmr.geometry.model import PeriodicAxonEnsemble
from myelin_nmr.provenance import ProvenanceMetadata


@dataclass
class TrajectoryChunk:
    """One memory-bounded chunk of spin trajectories."""

    spin_start: int
    spin_end: int
    comp_id: np.ndarray  # (C, T) int8
    omega_rad_ms: np.ndarray  # (C, T) float32
    gap_width_nm: np.ndarray  # (C, T) float32
    axon_idx: np.ndarray  # (C, T) int16
    pos_xyz: np.ndarray | None = None  # optional (C, T, 3) float32


class TrajectoryArchive:
    """Disk-backed HDF5 archive of spin trajectories with chunked streaming reader."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @property
    def provenance(self) -> ProvenanceMetadata:
        with h5py.File(self.path, "r") as f:
            return ProvenanceMetadata.read_from_h5(f)

    @property
    def metadata(self) -> Dict[str, object]:
        with h5py.File(self.path, "r") as f:
            return {
                "n_spins": int(f.attrs["n_spins"]),
                "n_steps": int(f.attrs["n_steps"]),
                "dt_ms": float(f.attrs["dt_ms"]),
                "T_sim_ms": float(f.attrs["T_sim_ms"]),
                "ansatz": str(f.attrs["ansatz"]),
                "scenario": str(f.attrs["scenario"]),
                "theta_deg": float(f.attrs["theta_deg"]),
                "chunk_size": int(f.attrs["chunk_size"]),
                "total_water_volume_fraction": float(f.attrs["total_water_volume_fraction"]),
                "multi_shell_jumps": int(f.attrs["multi_shell_jumps"]),
                "bilayer_crossings": int(f.attrs["bilayer_crossings"]),
            }

    def time_axis_ms(self) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            return np.asarray(f["time_ms"], dtype=np.float64)

    def iter_chunks(self, chunk_size: int | None = None) -> Iterator[TrajectoryChunk]:
        with h5py.File(self.path, "r") as f:
            n_spins = int(f.attrs["n_spins"])
            cs = int(f.attrs["chunk_size"] if chunk_size is None else chunk_size)
            has_pos = "pos_xyz" in f
            for s0 in range(0, n_spins, cs):
                s1 = min(s0 + cs, n_spins)
                pos = np.asarray(f["pos_xyz"][s0:s1]) if has_pos else None
                yield TrajectoryChunk(
                    spin_start=s0,
                    spin_end=s1,
                    comp_id=np.asarray(f["comp_id"][s0:s1]),
                    omega_rad_ms=np.asarray(f["omega_rad_ms"][s0:s1]),
                    gap_width_nm=np.asarray(f["gap_width_nm"][s0:s1]),
                    axon_idx=np.asarray(f["axon_idx"][s0:s1]),
                    pos_xyz=pos,
                )

    def load_all_in_memory(self) -> TrajectoryChunk:
        """Load full archive into RAM (safe for local_test profile)."""
        with h5py.File(self.path, "r") as f:
            pos = np.asarray(f["pos_xyz"]) if "pos_xyz" in f else None
            return TrajectoryChunk(
                spin_start=0,
                spin_end=int(f.attrs["n_spins"]),
                comp_id=np.asarray(f["comp_id"]),
                omega_rad_ms=np.asarray(f["omega_rad_ms"]),
                gap_width_nm=np.asarray(f["gap_width_nm"]),
                axon_idx=np.asarray(f["axon_idx"]),
                pos_xyz=pos,
            )


def create_archive_writer(
    path: str | Path,
    provenance: ProvenanceMetadata,
    n_spins: int,
    n_steps: int,
    dt_ms: float,
    chunk_size: int,
    ansatz_name: str,
    scenario: str,
    theta_deg: float,
    total_water_volume_fraction: float,
    save_positions: bool = False,
) -> h5py.File:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f = h5py.File(out_path, "w")
    provenance.attach_to_h5(f)
    f.attrs["n_spins"] = int(n_spins)
    f.attrs["n_steps"] = int(n_steps)
    f.attrs["dt_ms"] = float(dt_ms)
    f.attrs["T_sim_ms"] = float((n_steps - 1) * dt_ms)
    f.attrs["chunk_size"] = int(chunk_size)
    f.attrs["ansatz"] = str(ansatz_name)
    f.attrs["scenario"] = str(scenario)
    f.attrs["theta_deg"] = float(theta_deg)
    f.attrs["total_water_volume_fraction"] = float(total_water_volume_fraction)
    f.attrs["multi_shell_jumps"] = 0
    f.attrs["bilayer_crossings"] = 0
    time_ms = np.arange(n_steps, dtype=np.float64) * dt_ms
    f.create_dataset("time_ms", data=time_ms)
    c_rows = min(chunk_size, n_spins)
    f.create_dataset(
        "comp_id", shape=(n_spins, n_steps), dtype=np.int8, chunks=(c_rows, n_steps)
    )
    f.create_dataset(
        "omega_rad_ms", shape=(n_spins, n_steps), dtype=np.float32, chunks=(c_rows, n_steps)
    )
    f.create_dataset(
        "gap_width_nm", shape=(n_spins, n_steps), dtype=np.float32, chunks=(c_rows, n_steps)
    )
    f.create_dataset(
        "axon_idx", shape=(n_spins, n_steps), dtype=np.int16, chunks=(c_rows, n_steps)
    )
    if save_positions:
        f.create_dataset(
            "pos_xyz",
            shape=(n_spins, n_steps, 3),
            dtype=np.float32,
            chunks=(c_rows, n_steps, 3),
        )
    return f


def sample_equilibrium_water_spins(
    ensemble: PeriodicAxonEnsemble,
    n_spins: int,
    seed: int,
    use_homogenized_sheath: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample equilibrium spin initial conditions weighted strictly by water volume.

    Returns: (x, y, z, comp_id, axon_idx, gap_idx).
    """
    rng = np.random.default_rng(seed)
    flat = ensemble.flatten()
    vf = ensemble.volume_fractions
    probs = np.array([vf["f_intra_water"], vf["f_mw_water"], vf["f_extra_water"]], dtype=np.float64)
    probs /= probs.sum()
    comp_ids = rng.choice(3, size=n_spins, p=probs).astype(np.int8)

    xs = np.zeros(n_spins, dtype=np.float64)
    ys = np.zeros(n_spins, dtype=np.float64)
    zs = rng.uniform(0.0, flat.Lz, size=n_spins)
    axon_idxs = np.full(n_spins, -1, dtype=np.int64)
    gap_idxs = np.zeros(n_spins, dtype=np.int64)

    n_ax = flat.n_axons
    # INTRA
    idx_i = np.where(comp_ids == 0)[0]
    if idx_i.size > 0:
        a_intra = np.pi * flat.axon_ri**2
        ki = rng.choice(n_ax, size=idx_i.size, p=a_intra / a_intra.sum())
        rr = flat.axon_ri[ki] * np.sqrt(rng.uniform(0.0, 1.0, size=idx_i.size))
        phi = rng.uniform(0.0, 2.0 * np.pi, size=idx_i.size)
        xs[idx_i] = (flat.axon_xy[ki, 0] + rr * np.cos(phi)) % flat.Lx
        ys[idx_i] = (flat.axon_xy[ki, 1] + rr * np.sin(phi)) % flat.Ly
        axon_idxs[idx_i] = ki

    # MW
    idx_m = np.where(comp_ids == 1)[0]
    if idx_m.size > 0:
        if use_homogenized_sheath:
            # Uniformly distributed in sheath water volume per axon
            a_mw_ax = np.array([ax.mw_area_um2 for ax in ensemble.axons], dtype=np.float64)
            km = rng.choice(n_ax, size=idx_m.size, p=a_mw_ax / a_mw_ax.sum())
            ri = flat.axon_ri[km]
            ro = flat.axon_ro[km]
            u = rng.uniform(0.0, 1.0, size=idx_m.size)
            rr = np.sqrt(ri * ri + u * (ro * ro - ri * ri))
            phi = rng.uniform(0.0, 2.0 * np.pi, size=idx_m.size)
            xs[idx_m] = (flat.axon_xy[km, 0] + rr * np.cos(phi)) % flat.Lx
            ys[idx_m] = (flat.axon_xy[km, 1] + rr * np.sin(phi)) % flat.Ly
            axon_idxs[idx_m] = km
            # Map radial position to nearest gap index
            for m_i in range(idx_m.size):
                k = int(km[m_i])
                g0, g1 = int(flat.gap_offsets[k]), int(flat.gap_offsets[k + 1])
                r_val = rr[m_i]
                g_rel = int(np.argmin(np.abs(flat.gap_r_mid[g0:g1] - r_val)))
                gap_idxs[idx_m[m_i]] = g_rel
        else:
            p_g = flat.gap_area / flat.gap_area.sum()
            gg = rng.choice(flat.gap_area.shape[0], size=idx_m.size, p=p_g)
            km = np.searchsorted(flat.gap_offsets[1:], gg, side="right")
            gm = gg - flat.gap_offsets[km]
            rm = flat.gap_r_mid[gg]
            phi = rng.uniform(0.0, 2.0 * np.pi, size=idx_m.size)
            xs[idx_m] = (flat.axon_xy[km, 0] + rm * np.cos(phi)) % flat.Lx
            ys[idx_m] = (flat.axon_xy[km, 1] + rm * np.sin(phi)) % flat.Ly
            axon_idxs[idx_m] = km
            gap_idxs[idx_m] = gm

    # EXTRA
    idx_e = np.where(comp_ids == 2)[0]
    if idx_e.size > 0:
        xe_list, ye_list = [], []
        batch = max(idx_e.size * 2, 1024)
        while len(xe_list) < idx_e.size:
            cx = rng.uniform(0.0, flat.Lx, size=batch)
            cy = rng.uniform(0.0, flat.Ly, size=batch)
            ok = np.ones(batch, dtype=bool)
            for k in range(n_ax):
                dx = cx - flat.axon_xy[k, 0]
                dy = cy - flat.axon_xy[k, 1]
                dx -= flat.Lx * np.round(dx / flat.Lx)
                dy -= flat.Ly * np.round(dy / flat.Ly)
                ok &= (dx * dx + dy * dy) > (flat.axon_ro[k] ** 2)
            xe_list.extend(cx[ok].tolist())
            ye_list.extend(cy[ok].tolist())
        xs[idx_e] = np.asarray(xe_list[: idx_e.size], dtype=np.float64)
        ys[idx_e] = np.asarray(ye_list[: idx_e.size], dtype=np.float64)

    return xs, ys, zs, comp_ids, axon_idxs, gap_idxs


class DiffusionSimulator(ABC):
    """Abstract base class for interchangeable diffusion modeling ansatzes."""

    ansatz_name: str = "base"

    @abstractmethod
    def run_to_archive(
        self,
        ensemble: PeriodicAxonEnsemble,
        field_model: BilayerFieldModel,
        cfg: SimConfig,
        output_path: str | Path,
        n_spins: int | None = None,
        T_sim_ms: float | None = None,
        dt_ms: float | None = None,
        rng_seed: int | None = None,
        chunk_size: int | None = None,
        save_positions: bool | None = None,
    ) -> TrajectoryArchive:
        """Simulate diffusion trajectories and stream them to a chunked HDF5 archive."""


def make_diffusion_simulator(ansatz_name: str) -> DiffusionSimulator:
    """Factory returning a diffusion simulator by ansatz name."""
    from .ansatz_bilayer import BilayerResolvedDiffusion
    from .ansatz_markov import MarkovEffectiveMediumDiffusion
    from .ansatz_substep import HomogenizedSheathDiffusion

    mapping = {
        "bilayer_resolved": BilayerResolvedDiffusion,
        "homogenized_sheath_mc": HomogenizedSheathDiffusion,
        "markov_effective_medium": MarkovEffectiveMediumDiffusion,
    }
    if ansatz_name not in mapping:
        raise ValueError(
            f"Unknown diffusion ansatz '{ansatz_name}'. Choose from {list(mapping)}"
        )
    return mapping[ansatz_name]()
