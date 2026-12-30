"""Numba-accelerated bilayer-resolved periodic magnetostatic field solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from numba import njit, prange

from myelin_nmr.config import SimConfig
from myelin_nmr.geometry.model import (
    COMP_EXTRA,
    COMP_INTRA,
    COMP_LIPID,
    COMP_MW,
    FlattenedGeometry,
    PeriodicAxonEnsemble,
)


@njit(cache=True)
def _bilinear_periodic(table: np.ndarray, x: float, y: float, Lx: float, Ly: float) -> float:
    ny, nx = table.shape
    fx = ((x % Lx) / Lx) * nx
    fy = ((y % Ly) / Ly) * ny
    i0 = int(np.floor(fx)) % nx
    j0 = int(np.floor(fy)) % ny
    i1 = (i0 + 1) % nx
    j1 = (j0 + 1) % ny
    tx = fx - np.floor(fx)
    ty = fy - np.floor(fy)
    v00 = table[j0, i0]
    v10 = table[j0, i1]
    v01 = table[j1, i0]
    v11 = table[j1, i1]
    return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)


@njit(cache=True)
def _dipole_sum_near(
    x: float,
    y: float,
    exclude_axon: int,
    axon_xy: np.ndarray,
    axon_lipid_area: np.ndarray,
    Lx: float,
    Ly: float,
    coeff_ext: float,
) -> float:
    """Analytical dipole sum over primary + immediate periodic shell (nx, ny in {-1, 0, 1})."""
    total = 0.0
    n_ax = axon_xy.shape[0]
    inv_pi = 1.0 / np.pi
    for k in range(n_ax):
        ax_x = axon_xy[k, 0]
        ax_y = axon_xy[k, 1]
        a_over_pi = axon_lipid_area[k] * inv_pi
        for nx in range(-1, 2):
            sx = ax_x + nx * Lx
            dx = x - sx
            dx2 = dx * dx
            for ny in range(-1, 2):
                if k == exclude_axon and nx == 0 and ny == 0:
                    continue
                sy = ax_y + ny * Ly
                dy = y - sy
                dy2 = dy * dy
                r2 = dx2 + dy2
                if r2 > 1.0e-20:
                    total += a_over_pi * (dx2 - dy2) / (r2 * r2)
    return coeff_ext * total


@njit(cache=True)
def _dipole_sum_direct(
    x: float,
    y: float,
    exclude_axon: int,
    axon_xy: np.ndarray,
    axon_lipid_area: np.ndarray,
    Lx: float,
    Ly: float,
    coeff_ext: float,
    rcut: int,
    skip_near: bool,
) -> float:
    """Direct periodic image dipole sum within circular cutoff nx^2 + ny^2 <= rcut^2."""
    total = 0.0
    n_ax = axon_xy.shape[0]
    rcut2 = rcut * rcut
    inv_pi = 1.0 / np.pi
    for nx in range(-rcut, rcut + 1):
        nx2 = nx * nx
        for ny in range(-rcut, rcut + 1):
            if nx2 + ny * ny > rcut2:
                continue
            if skip_near and (-1 <= nx <= 1) and (-1 <= ny <= 1):
                continue
            ox = nx * Lx
            oy = ny * Ly
            for k in range(n_ax):
                if k == exclude_axon and nx == 0 and ny == 0:
                    continue
                dx = x - (axon_xy[k, 0] + ox)
                dy = y - (axon_xy[k, 1] + oy)
                dx2 = dx * dx
                dy2 = dy * dy
                r2 = dx2 + dy2
                if r2 > 1.0e-20:
                    total += (axon_lipid_area[k] * inv_pi) * (dx2 - dy2) / (r2 * r2)
    return coeff_ext * total


@njit(parallel=True, cache=True)
def _build_far_bg_table(
    n_grid: int,
    axon_xy: np.ndarray,
    axon_lipid_area: np.ndarray,
    Lx: float,
    Ly: float,
    coeff_ext: float,
    rcut: int,
) -> np.ndarray:
    """Precompute smooth far-field periodic image table (excludes {-1,0,1}^2)."""
    table = np.zeros((n_grid, n_grid), dtype=np.float64)
    if rcut <= 1 or coeff_ext == 0.0:
        return table
    dx_g = Lx / n_grid
    dy_g = Ly / n_grid
    for j in prange(n_grid):
        y = j * dy_g
        for i in range(n_grid):
            x = i * dx_g
            table[j, i] = _dipole_sum_direct(
                x, y, -1, axon_xy, axon_lipid_area, Lx, Ly, coeff_ext, rcut, True
            )
    return table


@njit(cache=True)
def eval_field_point(
    x: float,
    y: float,
    comp_id: int,
    axon_idx: int,
    gap_idx: int,  # local gap index in [0, n_gaps_k - 1] when comp_id == COMP_MW
    axon_xy: np.ndarray,
    axon_ri: np.ndarray,
    axon_ro: np.ndarray,
    axon_lipid_area: np.ndarray,
    axon_total_lipid_log: np.ndarray,
    gap_offsets: np.ndarray,
    gap_cum_outer_log: np.ndarray,
    gap_cum_inner_r2: np.ndarray,
    gap_width_nm: np.ndarray,
    Lx: float,
    Ly: float,
    sin2_t: float,
    chi_iso: float,
    chi_aniso: float,
    chem_ex_mw: float,
    d_hg_nm: float,
    bg_table: np.ndarray,
    periodic: bool,
    include_hop: bool,
) -> float:
    """Evaluate exact bilayer-resolved delta_B / B0 (dimensionless) at one spin state."""
    coeff_ext = (0.5 * chi_iso + 0.125 * chi_aniso) * sin2_t
    val = 0.0
    if comp_id == COMP_INTRA:
        val = 0.75 * chi_aniso * sin2_t * axon_total_lipid_log[axon_idx]
        if periodic:
            val += _dipole_sum_near(x, y, axon_idx, axon_xy, axon_lipid_area, Lx, Ly, coeff_ext)
            val += _bilinear_periodic(bg_table, x, y, Lx, Ly)
        return val

    if comp_id == COMP_MW:
        dx = x - axon_xy[axon_idx, 0]
        dy = y - axon_xy[axon_idx, 1]
        if periodic:
            dx -= Lx * np.round(dx / Lx)
            dy -= Ly * np.round(dy / Ly)
        r2 = dx * dx + dy * dy
        if r2 > 1.0e-20:
            cos2_phi = (dx * dx) / r2
            cos_2phi = (dx * dx - dy * dy) / r2
        else:
            cos2_phi = 1.0
            cos_2phi = 1.0
        g_glob = gap_offsets[axon_idx] + gap_idx
        val = 0.75 * chi_aniso * sin2_t * gap_cum_outer_log[g_glob]
        if r2 > 1.0e-20:
            val += coeff_ext * cos_2phi * (gap_cum_inner_r2[g_glob] / r2)
        if include_hop:
            w_nm = gap_width_nm[g_glob]
            f_hop = d_hg_nm / (d_hg_nm + w_nm)
            db_jump = (1.0 / 3.0) * (chi_iso - 0.5 * chi_aniso) - (
                chi_iso + 0.5 * chi_aniso
            ) * sin2_t * cos2_phi
            val += f_hop * db_jump
        val += chem_ex_mw
        if periodic:
            val += _dipole_sum_near(x, y, axon_idx, axon_xy, axon_lipid_area, Lx, Ly, coeff_ext)
            val += _bilinear_periodic(bg_table, x, y, Lx, Ly)
        return val

    # COMP_EXTRA
    if periodic:
        val = _dipole_sum_near(x, y, -1, axon_xy, axon_lipid_area, Lx, Ly, coeff_ext)
        val += _bilinear_periodic(bg_table, x, y, Lx, Ly)
    else:
        # Single/non-periodic exterior sum over all axons
        inv_pi = 1.0 / np.pi
        for k in range(axon_xy.shape[0]):
            dx = x - axon_xy[k, 0]
            dy = y - axon_xy[k, 1]
            r2 = dx * dx + dy * dy
            if r2 > 1.0e-20:
                val += (axon_lipid_area[k] * inv_pi) * (dx * dx - dy * dy) / (r2 * r2)
        val *= coeff_ext
    return val


@njit(cache=True)
def eval_omega_point(
    x: float,
    y: float,
    comp_id: int,
    axon_idx: int,
    gap_idx: int,
    axon_xy: np.ndarray,
    axon_ri: np.ndarray,
    axon_ro: np.ndarray,
    axon_lipid_area: np.ndarray,
    axon_total_lipid_log: np.ndarray,
    gap_offsets: np.ndarray,
    gap_cum_outer_log: np.ndarray,
    gap_cum_inner_r2: np.ndarray,
    gap_width_nm: np.ndarray,
    Lx: float,
    Ly: float,
    sin2_t: float,
    chi_iso: float,
    chi_aniso: float,
    chem_ex_mw: float,
    d_hg_nm: float,
    omega0_rad_ms: float,
    bg_table: np.ndarray,
    periodic: bool,
    include_hop: bool,
) -> float:
    return omega0_rad_ms * eval_field_point(
        x,
        y,
        comp_id,
        axon_idx,
        gap_idx,
        axon_xy,
        axon_ri,
        axon_ro,
        axon_lipid_area,
        axon_total_lipid_log,
        gap_offsets,
        gap_cum_outer_log,
        gap_cum_inner_r2,
        gap_width_nm,
        Lx,
        Ly,
        sin2_t,
        chi_iso,
        chi_aniso,
        chem_ex_mw,
        d_hg_nm,
        bg_table,
        periodic,
        include_hop,
    )


@njit(cache=True)
def eval_field_batch(
    xs: np.ndarray,
    ys: np.ndarray,
    comp_ids: np.ndarray,
    axon_idxs: np.ndarray,
    gap_idxs: np.ndarray,
    axon_xy: np.ndarray,
    axon_ri: np.ndarray,
    axon_ro: np.ndarray,
    axon_lipid_area: np.ndarray,
    axon_total_lipid_log: np.ndarray,
    gap_offsets: np.ndarray,
    gap_cum_outer_log: np.ndarray,
    gap_cum_inner_r2: np.ndarray,
    gap_width_nm: np.ndarray,
    Lx: float,
    Ly: float,
    sin2_t: float,
    chi_iso: float,
    chi_aniso: float,
    chem_ex_mw: float,
    d_hg_nm: float,
    bg_table: np.ndarray,
    periodic: bool,
    include_hop: bool,
) -> np.ndarray:
    n = xs.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = eval_field_point(
            xs[i],
            ys[i],
            comp_ids[i],
            axon_idxs[i],
            gap_idxs[i],
            axon_xy,
            axon_ri,
            axon_ro,
            axon_lipid_area,
            axon_total_lipid_log,
            gap_offsets,
            gap_cum_outer_log,
            gap_cum_inner_r2,
            gap_width_nm,
            Lx,
            Ly,
            sin2_t,
            chi_iso,
            chi_aniso,
            chem_ex_mw,
            d_hg_nm,
            bg_table,
            periodic,
            include_hop,
        )
    return out


@njit(parallel=True, cache=True)
def _eval_diag_grid_jit(
    n_grid: int,
    axon_xy: np.ndarray,
    axon_ri: np.ndarray,
    axon_ro: np.ndarray,
    axon_lipid_area: np.ndarray,
    axon_total_lipid_log: np.ndarray,
    gap_offsets: np.ndarray,
    gap_r_in: np.ndarray,
    gap_r_out: np.ndarray,
    gap_cum_outer_log: np.ndarray,
    gap_cum_inner_r2: np.ndarray,
    gap_width_nm: np.ndarray,
    shell_offsets: np.ndarray,
    shell_r_in: np.ndarray,
    shell_r_out: np.ndarray,
    shell_kind: np.ndarray,
    Lx: float,
    Ly: float,
    sin2_t: float,
    chi_iso: float,
    chi_aniso: float,
    chem_ex_mw: float,
    d_hg_nm: float,
    bg_table: np.ndarray,
    periodic: bool,
    include_hop: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 2D diagnostic field grid (delta_B / B0 in ppm) and compartment map."""
    field_ppm = np.zeros((n_grid, n_grid), dtype=np.float64)
    comp_map = np.full((n_grid, n_grid), COMP_EXTRA, dtype=np.int8)
    n_ax = axon_xy.shape[0]
    coeff_ext = (0.5 * chi_iso + 0.125 * chi_aniso) * sin2_t

    for j in prange(n_grid):
        y = (j + 0.5) * Ly / n_grid
        for i in range(n_grid):
            x = (i + 0.5) * Lx / n_grid
            found_k = -1
            comp = COMP_EXTRA
            gap_local = 0
            r_found = 0.0
            dx_f = 0.0
            dy_f = 0.0
            for k in range(n_ax):
                dx = x - axon_xy[k, 0]
                dy = y - axon_xy[k, 1]
                if periodic:
                    dx -= Lx * np.round(dx / Lx)
                    dy -= Ly * np.round(dy / Ly)
                r = np.sqrt(dx * dx + dy * dy)
                if r < axon_ri[k]:
                    found_k = k
                    comp = COMP_INTRA
                    r_found = r
                    dx_f = dx
                    dy_f = dy
                    break
                elif r <= axon_ro[k]:
                    found_k = k
                    r_found = r
                    dx_f = dx
                    dy_f = dy
                    # Find shell (water gap or lipid bilayer)
                    s0 = shell_offsets[k]
                    s1 = shell_offsets[k + 1]
                    comp = COMP_LIPID
                    g_cnt = 0
                    for s in range(s0, s1):
                        if shell_r_in[s] <= r <= shell_r_out[s]:
                            if shell_kind[s] == 0:
                                comp = COMP_LIPID
                            else:
                                comp = COMP_MW
                                gap_local = g_cnt
                            break
                        if shell_kind[s] != 0:
                            g_cnt += 1
                    break

            comp_map[j, i] = comp
            if comp == COMP_LIPID:
                # Inside a solid lipid bilayer: continuum + Lorentz jump
                r2 = dx_f * dx_f + dy_f * dy_f
                cos2_phi = (dx_f * dx_f) / r2 if r2 > 1e-20 else 1.0
                cos_2phi = (dx_f * dx_f - dy_f * dy_f) / r2 if r2 > 1e-20 else 1.0
                # Sum lipid outside and inside r_found
                outer_log = 0.0
                inner_r2 = 0.0
                s0 = shell_offsets[found_k]
                s1 = shell_offsets[found_k + 1]
                for s in range(s0, s1):
                    if shell_kind[s] == 0:
                        if shell_r_in[s] >= r_found:
                            outer_log += np.log(shell_r_out[s] / shell_r_in[s])
                        elif shell_r_out[s] <= r_found:
                            inner_r2 += shell_r_out[s] ** 2 - shell_r_in[s] ** 2
                        else:
                            outer_log += np.log(shell_r_out[s] / r_found)
                            inner_r2 += r_found * r_found - shell_r_in[s] ** 2
                val = 0.75 * chi_aniso * sin2_t * outer_log
                if r2 > 1e-20:
                    val += coeff_ext * cos_2phi * (inner_r2 / r2)
                if include_hop:
                    val += (1.0 / 3.0) * (chi_iso - 0.5 * chi_aniso) - (
                        chi_iso + 0.5 * chi_aniso
                    ) * sin2_t * cos2_phi
                if periodic:
                    val += _dipole_sum_near(
                        x, y, found_k, axon_xy, axon_lipid_area, Lx, Ly, coeff_ext
                    )
                    val += _bilinear_periodic(bg_table, x, y, Lx, Ly)
                field_ppm[j, i] = val * 1.0e6
            else:
                val = eval_field_point(
                    x,
                    y,
                    comp,
                    max(found_k, 0),
                    gap_local,
                    axon_xy,
                    axon_ri,
                    axon_ro,
                    axon_lipid_area,
                    axon_total_lipid_log,
                    gap_offsets,
                    gap_cum_outer_log,
                    gap_cum_inner_r2,
                    gap_width_nm,
                    Lx,
                    Ly,
                    sin2_t,
                    chi_iso,
                    chi_aniso,
                    chem_ex_mw,
                    d_hg_nm,
                    bg_table,
                    periodic,
                    include_hop,
                )
                field_ppm[j, i] = val * 1.0e6
    return field_ppm, comp_map


@dataclass
class BilayerFieldModel:
    """Precomputed magnetostatic field model tied to a canonical PeriodicAxonEnsemble."""

    ensemble: PeriodicAxonEnsemble
    flat: FlattenedGeometry
    chi_iso: float  # dimensionless (ppm * 1e-6)
    chi_aniso: float
    chem_ex_mw: float
    d_hg_nm: float
    omega0_rad_ms: float
    freq_per_ppm_hz: float
    sin2_t: float
    periodic: bool
    include_hop: bool
    rcut: int
    bg_table: np.ndarray

    @classmethod
    def from_config(
        cls,
        ensemble: PeriodicAxonEnsemble,
        cfg: SimConfig,
        periodic: bool = True,
        include_hop: bool = True,
        rcut_override: int | None = None,
        bg_size_override: int | None = None,
    ) -> "BilayerFieldModel":
        flat = ensemble.flatten()
        fcfg = cfg.profile_cfg["fields"]
        rcut = int(fcfg["periodic_rcut"] if rcut_override is None else rcut_override)
        bg_n = int(fcfg["bg_table_size"] if bg_size_override is None else bg_size_override)
        chi_iso = cfg.p("susceptibility", "chi_iso_lipid_ppm") * 1.0e-6
        chi_aniso = cfg.p("susceptibility", "chi_aniso_lipid_ppm") * 1.0e-6
        chem_ex = cfg.p("susceptibility", "chem_exchange_mw_ppm") * 1.0e-6
        d_hg_nm = cfg.p("ultrastructure", "d_headgroup_hop_nm")
        sin2_t = float(np.sin(flat.theta_rad) ** 2)
        coeff_ext = (0.5 * chi_iso + 0.125 * chi_aniso) * sin2_t
        if periodic and rcut > 1:
            bg_table = _build_far_bg_table(
                bg_n, flat.axon_xy, flat.axon_lipid_area, flat.Lx, flat.Ly, coeff_ext, rcut
            )
        else:
            bg_table = np.zeros((2, 2), dtype=np.float64)
        return cls(
            ensemble=ensemble,
            flat=flat,
            chi_iso=chi_iso,
            chi_aniso=chi_aniso,
            chem_ex_mw=chem_ex,
            d_hg_nm=d_hg_nm,
            omega0_rad_ms=cfg.omega0_rad_ms,
            freq_per_ppm_hz=cfg.freq_per_ppm_hz,
            sin2_t=sin2_t,
            periodic=periodic,
            include_hop=include_hop,
            rcut=rcut,
            bg_table=bg_table,
        )

    def eval_delta_b_over_b0(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        comp_ids: np.ndarray,
        axon_idxs: np.ndarray,
        gap_idxs: np.ndarray,
    ) -> np.ndarray:
        f = self.flat
        return eval_field_batch(
            np.asarray(xs, dtype=np.float64),
            np.asarray(ys, dtype=np.float64),
            np.asarray(comp_ids, dtype=np.int8),
            np.asarray(axon_idxs, dtype=np.int64),
            np.asarray(gap_idxs, dtype=np.int64),
            f.axon_xy,
            f.axon_ri,
            f.axon_ro,
            f.axon_lipid_area,
            f.axon_total_lipid_log,
            f.gap_offsets,
            f.gap_cum_outer_log,
            f.gap_cum_inner_r2,
            f.gap_width_nm,
            f.Lx,
            f.Ly,
            self.sin2_t,
            self.chi_iso,
            self.chi_aniso,
            self.chem_ex_mw,
            self.d_hg_nm,
            self.bg_table,
            self.periodic,
            self.include_hop,
        )

    def eval_direct_sum_delta_b_over_b0(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        comp_ids: np.ndarray,
        axon_idxs: np.ndarray,
        gap_idxs: np.ndarray,
        rcut: int = 20,
    ) -> np.ndarray:
        """Reference direct periodic sum (no interpolation table) for wrap-around verification."""
        f = self.flat
        coeff_ext = (0.5 * self.chi_iso + 0.125 * self.chi_aniso) * self.sin2_t
        out = np.empty(len(xs), dtype=np.float64)
        for i in range(len(xs)):
            x = float(xs[i])
            y = float(ys[i])
            c = int(comp_ids[i])
            k = int(axon_idxs[i])
            g = int(gap_idxs[i])
            if c == COMP_INTRA:
                val = 0.75 * self.chi_aniso * self.sin2_t * f.axon_total_lipid_log[k]
                val += _dipole_sum_direct(
                    x, y, k, f.axon_xy, f.axon_lipid_area, f.Lx, f.Ly, coeff_ext, rcut, False
                )
            elif c == COMP_MW:
                dx = x - f.axon_xy[k, 0]
                dy = y - f.axon_xy[k, 1]
                dx -= f.Lx * np.round(dx / f.Lx)
                dy -= f.Ly * np.round(dy / f.Ly)
                r2 = dx * dx + dy * dy
                cos2_phi = (dx * dx) / r2 if r2 > 1e-20 else 1.0
                cos_2phi = (dx * dx - dy * dy) / r2 if r2 > 1e-20 else 1.0
                gg = int(f.gap_offsets[k]) + g
                val = 0.75 * self.chi_aniso * self.sin2_t * f.gap_cum_outer_log[gg]
                if r2 > 1e-20:
                    val += coeff_ext * cos_2phi * (f.gap_cum_inner_r2[gg] / r2)
                if self.include_hop:
                    w = f.gap_width_nm[gg]
                    f_hop = self.d_hg_nm / (self.d_hg_nm + w)
                    db_jump = (1.0 / 3.0) * (self.chi_iso - 0.5 * self.chi_aniso) - (
                        self.chi_iso + 0.5 * self.chi_aniso
                    ) * self.sin2_t * cos2_phi
                    val += f_hop * db_jump
                val += self.chem_ex_mw
                val += _dipole_sum_direct(
                    x, y, k, f.axon_xy, f.axon_lipid_area, f.Lx, f.Ly, coeff_ext, rcut, False
                )
            else:
                val = _dipole_sum_direct(
                    x, y, -1, f.axon_xy, f.axon_lipid_area, f.Lx, f.Ly, coeff_ext, rcut, False
                )
            out[i] = val
        return out

    def compute_diagnostic_grid(self, n_grid: int = 160) -> Dict[str, np.ndarray]:
        """Compute 2D diagnostic map of delta_B / B0 (ppm) and compartment IDs."""
        f = self.flat
        field_ppm, comp_map = _eval_diag_grid_jit(
            n_grid,
            f.axon_xy,
            f.axon_ri,
            f.axon_ro,
            f.axon_lipid_area,
            f.axon_total_lipid_log,
            f.gap_offsets,
            f.gap_r_in,
            f.gap_r_out,
            f.gap_cum_outer_log,
            f.gap_cum_inner_r2,
            f.gap_width_nm,
            f.shell_offsets,
            f.shell_r_in,
            f.shell_r_out,
            f.shell_kind,
            f.Lx,
            f.Ly,
            self.sin2_t,
            self.chi_iso,
            self.chi_aniso,
            self.chem_ex_mw,
            self.d_hg_nm,
            self.bg_table,
            self.periodic,
            self.include_hop,
        )
        xs = (np.arange(n_grid) + 0.5) * f.Lx / n_grid
        ys = (np.arange(n_grid) + 0.5) * f.Ly / n_grid
        return {"x_um": xs, "y_um": ys, "field_ppm": field_ppm, "comp_map": comp_map}

    def sample_compartment_distributions(
        self, n_samples: int = 4000, seed: int = 42
    ) -> Dict[str, np.ndarray]:
        """Sample exact local frequency shift (Hz) distributions per water compartment."""
        rng = np.random.default_rng(seed)
        f = self.flat
        vf = self.ensemble.volume_fractions
        n_ax = f.n_axons

        # Intra-axonal
        intra_areas = np.pi * f.axon_ri**2
        p_ax_i = intra_areas / intra_areas.sum()
        ki = rng.choice(n_ax, size=n_samples, p=p_ax_i)
        rr = f.axon_ri[ki] * np.sqrt(rng.uniform(0.0, 1.0, size=n_samples))
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)
        xi = (f.axon_xy[ki, 0] + rr * np.cos(phi)) % f.Lx
        yi = (f.axon_xy[ki, 1] + rr * np.sin(phi)) % f.Ly
        db_i = self.eval_delta_b_over_b0(
            xi, yi, np.full(n_samples, COMP_INTRA, np.int8), ki, np.zeros(n_samples, np.int64)
        )

        # Myelin water (exact volume-weighted across every water gap!)
        n_gaps_total = f.gap_area.shape[0]
        p_g = f.gap_area / f.gap_area.sum()
        gg = rng.choice(n_gaps_total, size=n_samples, p=p_g)
        km = np.searchsorted(f.gap_offsets[1:], gg, side="right")
        gm = gg - f.gap_offsets[km]
        rm = f.gap_r_mid[gg]
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)
        xm = (f.axon_xy[km, 0] + rm * np.cos(phi)) % f.Lx
        ym = (f.axon_xy[km, 1] + rm * np.sin(phi)) % f.Ly
        db_m = self.eval_delta_b_over_b0(
            xm, ym, np.full(n_samples, COMP_MW, np.int8), km, gm
        )

        # Extra-axonal (rejection sampling inside periodic box)
        xe_list, ye_list = [], []
        while len(xe_list) < n_samples:
            cand_x = rng.uniform(0.0, f.Lx, size=n_samples)
            cand_y = rng.uniform(0.0, f.Ly, size=n_samples)
            ok = np.ones(n_samples, dtype=bool)
            for k in range(n_ax):
                dx = cand_x - f.axon_xy[k, 0]
                dy = cand_y - f.axon_xy[k, 1]
                dx -= f.Lx * np.round(dx / f.Lx)
                dy -= f.Ly * np.round(dy / f.Ly)
                ok &= (dx * dx + dy * dy) > (f.axon_ro[k] ** 2)
            xe_list.extend(cand_x[ok].tolist())
            ye_list.extend(cand_y[ok].tolist())
        xe = np.asarray(xe_list[:n_samples], dtype=np.float64)
        ye = np.asarray(ye_list[:n_samples], dtype=np.float64)
        db_e = self.eval_delta_b_over_b0(
            xe, ye, np.full(n_samples, COMP_EXTRA, np.int8), np.zeros(n_samples, np.int64), np.zeros(n_samples, np.int64)
        )

        scale_hz = self.freq_per_ppm_hz * 1.0e6
        return {
            "intra_hz": db_i * scale_hz,
            "mw_hz": db_m * scale_hz,
            "extra_hz": db_e * scale_hz,
            "intra_ppm": db_i * 1.0e6,
            "mw_ppm": db_m * 1.0e6,
            "extra_ppm": db_e * 1.0e6,
            "intra_rad_ms": db_i * self.omega0_rad_ms,
            "mw_rad_ms": db_m * self.omega0_rad_ms,
            "extra_rad_ms": db_e * self.omega0_rad_ms,
            "mwf": np.array([vf["MWF"]]),
        }
