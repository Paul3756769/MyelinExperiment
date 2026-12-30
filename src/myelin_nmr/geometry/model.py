"""Discretization-free representation of periodic 3D axons with explicit lipid-water bilayers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np

from myelin_nmr.provenance import compute_sha256_arrays

# Compartment IDs used across geometry, fields, diffusion, and fid modules
COMP_INTRA = 0
COMP_MW = 1
COMP_EXTRA = 2
COMP_LIPID = 3

# Explicit shell kinds inside a myelin sheath
SHELL_LIPID = 0
SHELL_MW_CYT = 1  # Cytoplasmic water gap (MDL)
SHELL_MW_EXT = 2  # Extracellular water gap (IPL)


@dataclass(frozen=True)
class BilayerShell:
    """One concentric cylindrical shell (either a lipid bilayer or a water lamella)."""

    r_in_um: float
    r_out_um: float
    kind: int  # SHELL_LIPID, SHELL_MW_CYT, or SHELL_MW_EXT

    @property
    def thickness_um(self) -> float:
        return self.r_out_um - self.r_in_um

    @property
    def thickness_nm(self) -> float:
        return (self.r_out_um - self.r_in_um) * 1000.0

    @property
    def area_um2(self) -> float:
        return np.pi * (self.r_out_um**2 - self.r_in_um**2)

    @property
    def r_mid_um(self) -> float:
        return 0.5 * (self.r_in_um + self.r_out_um)


@dataclass
class AxonCylinder:
    """Canonical analytical cylinder with alternating explicit lipid-water shells.

    Extensible to future axial undulations (amplitude/wavelength) and variable thickness.
    """

    center_x_um: float
    center_y_um: float
    r_inner_um: float
    shells: List[BilayerShell] = field(default_factory=list)
    undulation_amp_um: float = 0.0
    undulation_wavelength_um: float = 0.0

    @property
    def r_outer_um(self) -> float:
        return self.shells[-1].r_out_um if self.shells else self.r_inner_um

    @property
    def g_ratio(self) -> float:
        return self.r_inner_um / self.r_outer_um if self.r_outer_um > 0 else 1.0

    @property
    def n_lipid_bilayers(self) -> int:
        return sum(1 for s in self.shells if s.kind == SHELL_LIPID)

    @property
    def n_water_gaps(self) -> int:
        return sum(1 for s in self.shells if s.kind != SHELL_LIPID)

    @property
    def lipid_area_um2(self) -> float:
        return sum(s.area_um2 for s in self.shells if s.kind == SHELL_LIPID)

    @property
    def mw_area_um2(self) -> float:
        return sum(s.area_um2 for s in self.shells if s.kind != SHELL_LIPID)

    @property
    def intra_area_um2(self) -> float:
        return np.pi * self.r_inner_um**2

    @property
    def mean_gap_nm(self) -> float:
        gaps = [s.thickness_nm for s in self.shells if s.kind != SHELL_LIPID]
        return float(np.mean(gaps)) if gaps else 0.0

    @property
    def lipid_volume_fraction_in_sheath(self) -> float:
        sheath_area = np.pi * (self.r_outer_um**2 - self.r_inner_um**2)
        return self.lipid_area_um2 / sheath_area if sheath_area > 0 else 0.0


@dataclass
class FlattenedGeometry:
    """Contiguous NumPy arrays ready for Numba-compiled field and diffusion kernels."""

    Lx: float
    Ly: float
    Lz: float
    theta_rad: float
    n_axons: int
    axon_xy: np.ndarray  # (n_axons, 2) float64
    axon_ri: np.ndarray  # (n_axons,) float64
    axon_ro: np.ndarray  # (n_axons,) float64
    axon_lipid_area: np.ndarray  # (n_axons,) float64
    axon_f_lip_sheath: np.ndarray  # (n_axons,) float64
    # All shells flattened (lipid + water)
    shell_offsets: np.ndarray  # (n_axons + 1,) int64
    shell_r_in: np.ndarray  # (M,) float64
    shell_r_out: np.ndarray  # (M,) float64
    shell_kind: np.ndarray  # (M,) int8
    # Water gap arrays indexed by local gap m in [0, n_gaps_k - 1]
    gap_offsets: np.ndarray  # (n_axons + 1,) int64
    gap_r_in: np.ndarray  # (G,) float64
    gap_r_out: np.ndarray  # (G,) float64
    gap_r_mid: np.ndarray  # (G,) float64
    gap_width_nm: np.ndarray  # (G,) float64
    gap_area: np.ndarray  # (G,) float64
    gap_kind: np.ndarray  # (G,) int8
    # Exact cumulative lipid sums for each gap m (in [0, n_gaps_k - 1])
    # cum_outer_log[gap_offset + m] = sum_{j lipid outside gap m} ln(r_out_j / r_in_j)
    # cum_inner_r2[gap_offset + m]  = sum_{j lipid inside gap m} (r_out_j^2 - r_in_j^2)
    gap_cum_outer_log: np.ndarray  # (G,) float64
    gap_cum_inner_r2: np.ndarray  # (G,) float64
    # Intra-axonal total sum_{all lipid j} ln(r_out_j / r_in_j)
    axon_total_lipid_log: np.ndarray  # (n_axons,) float64
    # Effective mean lipid bilayer thickness & repeat period for homogenized ansatzes
    axon_mean_repeat_half_um: np.ndarray  # (n_axons,) float64
    axon_mean_gap_nm: np.ndarray  # (n_axons,) float64
    axon_n_lipid: np.ndarray  # (n_axons,) int64


@dataclass
class PeriodicAxonEnsemble:
    """Canonical discretization-free periodic 3D bundle of myelinated axons."""

    name: str
    box_xy_um: Tuple[float, float]
    box_z_um: float
    theta_deg: float
    axons: List[AxonCylinder]
    scenario_meta: Dict[str, object] = field(default_factory=dict)

    @property
    def box_area_um2(self) -> float:
        return self.box_xy_um[0] * self.box_xy_um[1]

    @property
    def total_areas_um2(self) -> Dict[str, float]:
        a_intra = sum(a.intra_area_um2 for a in self.axons)
        a_mw = sum(a.mw_area_um2 for a in self.axons)
        a_lip = sum(a.lipid_area_um2 for a in self.axons)
        a_extra = self.box_area_um2 - (a_intra + a_mw + a_lip)
        if a_extra < 0:
            raise ValueError(
                f"Overlapping/overpacked axons in '{self.name}': extra area = {a_extra:.4f} um^2"
            )
        return {"intra": a_intra, "mw": a_mw, "extra": a_extra, "lipid": a_lip}

    @property
    def volume_fractions(self) -> Dict[str, float]:
        areas = self.total_areas_um2
        tot = self.box_area_um2
        water = areas["intra"] + areas["mw"] + areas["extra"]
        return {
            "f_intra_total": areas["intra"] / tot,
            "f_mw_total": areas["mw"] / tot,
            "f_extra_total": areas["extra"] / tot,
            "f_lipid_total": areas["lipid"] / tot,
            "f_water_total": water / tot,
            "f_intra_water": areas["intra"] / water if water > 0 else 0.0,
            "f_mw_water": areas["mw"] / water if water > 0 else 0.0,
            "f_extra_water": areas["extra"] / water if water > 0 else 0.0,
            "MWF": areas["mw"] / water if water > 0 else 0.0,
            "bound_to_water_vol_ratio": areas["lipid"] / water if water > 0 else 0.0,
        }

    def minimum_clearance_um(self) -> float:
        """Minimum periodic center-to-center surface clearance between any two axons."""
        n = len(self.axons)
        if n <= 1:
            return min(self.box_xy_um) - 2.0 * (self.axons[0].r_outer_um if n == 1 else 0.0)
        Lx, Ly = self.box_xy_um
        min_gap = float("inf")
        for i in range(n):
            ai = self.axons[i]
            for j in range(i + 1, n):
                aj = self.axons[j]
                dx = ai.center_x_um - aj.center_x_um
                dy = ai.center_y_um - aj.center_y_um
                dx -= Lx * np.round(dx / Lx)
                dy -= Ly * np.round(dy / Ly)
                dist = float(np.hypot(dx, dy))
                gap = dist - (ai.r_outer_um + aj.r_outer_um)
                min_gap = min(min_gap, gap)
        return min_gap

    def check_no_overlap(self, min_clearance_um: float = 0.0) -> None:
        gap = self.minimum_clearance_um()
        if gap < min_clearance_um:
            raise ValueError(
                f"Axon clearance violation in '{self.name}': min gap {gap:.4f} um < {min_clearance_um:.4f} um"
            )

    def mean_g_ratio(self) -> float:
        return float(np.mean([a.g_ratio for a in self.axons])) if self.axons else 1.0

    def mean_n_lipid_bilayers(self) -> float:
        return float(np.mean([a.n_lipid_bilayers for a in self.axons])) if self.axons else 0.0

    def mean_gap_nm(self) -> float:
        gaps = [a.mean_gap_nm for a in self.axons if a.n_water_gaps > 0]
        return float(np.mean(gaps)) if gaps else 0.0

    def summary(self) -> Dict[str, object]:
        vf = self.volume_fractions
        return {
            "name": self.name,
            "box_xy_um": list(self.box_xy_um),
            "theta_deg": float(self.theta_deg),
            "n_axons": len(self.axons),
            "mean_g_ratio": self.mean_g_ratio(),
            "mean_n_lipid_bilayers": self.mean_n_lipid_bilayers(),
            "mean_gap_nm": self.mean_gap_nm(),
            "min_clearance_um": self.minimum_clearance_um(),
            **vf,
            "scenario_meta": self.scenario_meta,
        }

    def flatten(self) -> FlattenedGeometry:
        n = len(self.axons)
        axon_xy = np.zeros((n, 2), dtype=np.float64)
        axon_ri = np.zeros(n, dtype=np.float64)
        axon_ro = np.zeros(n, dtype=np.float64)
        axon_lipid_area = np.zeros(n, dtype=np.float64)
        axon_f_lip_sheath = np.zeros(n, dtype=np.float64)
        axon_total_lipid_log = np.zeros(n, dtype=np.float64)
        axon_mean_repeat_half_um = np.zeros(n, dtype=np.float64)
        axon_mean_gap_nm = np.zeros(n, dtype=np.float64)
        axon_n_lipid = np.zeros(n, dtype=np.int64)

        shell_offsets = np.zeros(n + 1, dtype=np.int64)
        gap_offsets = np.zeros(n + 1, dtype=np.int64)

        s_rin: List[float] = []
        s_rout: List[float] = []
        s_kind: List[int] = []

        g_rin: List[float] = []
        g_rout: List[float] = []
        g_rmid: List[float] = []
        g_wnm: List[float] = []
        g_area: List[float] = []
        g_kind: List[int] = []
        g_cum_outer_log: List[float] = []
        g_cum_inner_r2: List[float] = []

        for k, ax in enumerate(self.axons):
            axon_xy[k, 0] = ax.center_x_um
            axon_xy[k, 1] = ax.center_y_um
            axon_ri[k] = ax.r_inner_um
            axon_ro[k] = ax.r_outer_um
            axon_lipid_area[k] = ax.lipid_area_um2
            axon_f_lip_sheath[k] = ax.lipid_volume_fraction_in_sheath
            axon_mean_gap_nm[k] = ax.mean_gap_nm
            axon_n_lipid[k] = ax.n_lipid_bilayers

            # Per-shell cumulative lipid sums
            lip_logs = [
                float(np.log(s.r_out_um / s.r_in_um)) if s.kind == SHELL_LIPID else 0.0
                for s in ax.shells
            ]
            lip_r2s = [
                float(s.r_out_um**2 - s.r_in_um**2) if s.kind == SHELL_LIPID else 0.0
                for s in ax.shells
            ]
            total_log = float(sum(lip_logs))
            axon_total_lipid_log[k] = total_log
            sheath_t = ax.r_outer_um - ax.r_inner_um
            axon_mean_repeat_half_um[k] = (
                sheath_t / ax.n_lipid_bilayers if ax.n_lipid_bilayers > 0 else 0.0
            )

            prefix_r2 = 0.0
            prefix_log = 0.0
            for idx, s in enumerate(ax.shells):
                s_rin.append(s.r_in_um)
                s_rout.append(s.r_out_um)
                s_kind.append(s.kind)
                if s.kind == SHELL_LIPID:
                    prefix_r2 += lip_r2s[idx]
                    prefix_log += lip_logs[idx]
                else:
                    g_rin.append(s.r_in_um)
                    g_rout.append(s.r_out_um)
                    g_rmid.append(s.r_mid_um)
                    g_wnm.append(s.thickness_nm)
                    g_area.append(s.area_um2)
                    g_kind.append(s.kind)
                    g_cum_inner_r2.append(prefix_r2)
                    g_cum_outer_log.append(max(total_log - prefix_log, 0.0))

            shell_offsets[k + 1] = len(s_rin)
            gap_offsets[k + 1] = len(g_rin)

        return FlattenedGeometry(
            Lx=float(self.box_xy_um[0]),
            Ly=float(self.box_xy_um[1]),
            Lz=float(self.box_z_um),
            theta_rad=float(np.deg2rad(self.theta_deg)),
            n_axons=n,
            axon_xy=axon_xy,
            axon_ri=axon_ri,
            axon_ro=axon_ro,
            axon_lipid_area=axon_lipid_area,
            axon_f_lip_sheath=axon_f_lip_sheath,
            shell_offsets=shell_offsets,
            shell_r_in=np.asarray(s_rin, dtype=np.float64),
            shell_r_out=np.asarray(s_rout, dtype=np.float64),
            shell_kind=np.asarray(s_kind, dtype=np.int8),
            gap_offsets=gap_offsets,
            gap_r_in=np.asarray(g_rin, dtype=np.float64),
            gap_r_out=np.asarray(g_rout, dtype=np.float64),
            gap_r_mid=np.asarray(g_rmid, dtype=np.float64),
            gap_width_nm=np.asarray(g_wnm, dtype=np.float64),
            gap_area=np.asarray(g_area, dtype=np.float64),
            gap_kind=np.asarray(g_kind, dtype=np.int8),
            gap_cum_outer_log=np.asarray(g_cum_outer_log, dtype=np.float64),
            gap_cum_inner_r2=np.asarray(g_cum_inner_r2, dtype=np.float64),
            axon_total_lipid_log=axon_total_lipid_log,
            axon_mean_repeat_half_um=axon_mean_repeat_half_um,
            axon_mean_gap_nm=axon_mean_gap_nm,
            axon_n_lipid=axon_n_lipid,
        )

    def geometry_hash(self) -> str:
        """Deterministic SHA-256 hash of canonical geometry (excluding orientation theta)."""
        flat = self.flatten()
        header = (
            f"v1|{self.name}|{self.box_xy_um[0]:.9f}|{self.box_xy_um[1]:.9f}|"
            f"{self.box_z_um:.9f}|{flat.n_axons}"
        )
        return compute_sha256_arrays(
            flat.axon_xy,
            flat.axon_ri,
            flat.shell_r_in,
            flat.shell_r_out,
            flat.shell_kind.astype(np.int64),
            header=header,
        )

    def with_theta(self, theta_deg: float) -> "PeriodicAxonEnsemble":
        return PeriodicAxonEnsemble(
            name=self.name,
            box_xy_um=self.box_xy_um,
            box_z_um=self.box_z_um,
            theta_deg=float(theta_deg),
            axons=self.axons,
            scenario_meta=dict(self.scenario_meta),
        )

    def save_h5(self, path: str | Path) -> None:
        flat = self.flatten()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f.attrs["name"] = self.name
            f.attrs["box_xy_um"] = np.asarray(self.box_xy_um, dtype=np.float64)
            f.attrs["box_z_um"] = float(self.box_z_um)
            f.attrs["theta_deg"] = float(self.theta_deg)
            f.attrs["geometry_hash"] = self.geometry_hash()
            f.attrs["scenario_meta_json"] = json.dumps(self.scenario_meta, sort_keys=True)
            f.create_dataset("axon_xy", data=flat.axon_xy)
            f.create_dataset("axon_ri", data=flat.axon_ri)
            f.create_dataset("shell_offsets", data=flat.shell_offsets)
            f.create_dataset("shell_r_in", data=flat.shell_r_in)
            f.create_dataset("shell_r_out", data=flat.shell_r_out)
            f.create_dataset("shell_kind", data=flat.shell_kind)

    @classmethod
    def load_h5(cls, path: str | Path) -> "PeriodicAxonEnsemble":
        with h5py.File(path, "r") as f:
            name = str(f.attrs["name"])
            box_xy = tuple(float(v) for v in f.attrs["box_xy_um"])
            box_z = float(f.attrs["box_z_um"])
            theta_deg = float(f.attrs["theta_deg"])
            meta = json.loads(str(f.attrs["scenario_meta_json"]))
            axon_xy = np.asarray(f["axon_xy"])
            axon_ri = np.asarray(f["axon_ri"])
            shell_offsets = np.asarray(f["shell_offsets"])
            s_rin = np.asarray(f["shell_r_in"])
            s_rout = np.asarray(f["shell_r_out"])
            s_kind = np.asarray(f["shell_kind"])
        axons: List[AxonCylinder] = []
        for k in range(len(axon_ri)):
            shells = [
                BilayerShell(float(s_rin[j]), float(s_rout[j]), int(s_kind[j]))
                for j in range(int(shell_offsets[k]), int(shell_offsets[k + 1]))
            ]
            axons.append(
                AxonCylinder(
                    center_x_um=float(axon_xy[k, 0]),
                    center_y_um=float(axon_xy[k, 1]),
                    r_inner_um=float(axon_ri[k]),
                    shells=shells,
                )
            )
        return cls(
            name=name,
            box_xy_um=box_xy,  # type: ignore[arg-type]
            box_z_um=box_z,
            theta_deg=theta_deg,
            axons=axons,
            scenario_meta=meta,
        )
