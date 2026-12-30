"""Ansatz 2: Homogenized anisotropic sheath Monte Carlo with adaptive sub-stepping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit, prange

from myelin_nmr.config import SimConfig
from myelin_nmr.fields.solver import BilayerFieldModel, eval_omega_point
from myelin_nmr.geometry.model import COMP_EXTRA, COMP_INTRA, COMP_MW, PeriodicAxonEnsemble
from myelin_nmr.provenance import ProvenanceMetadata
from .ansatz_bilayer import _ray_circle_first_hit
from .interfaces import (
    DiffusionSimulator,
    TrajectoryArchive,
    create_archive_writer,
    sample_equilibrium_water_spins,
)
from .prng import rand_normal, rand_normal_pair, rand_u01, seed_spin_state


@njit(cache=True)
def _nearest_gap_index(r: float, g0: int, g1: int, gap_r_mid: np.ndarray) -> int:
    best = 0
    best_d = 1.0e30
    for idx in range(g0, g1):
        d = abs(gap_r_mid[idx] - r)
        if d < best_d:
            best_d = d
            best = idx - g0
    return best


@njit(parallel=True, cache=True)
def _simulate_chunk_homogenized(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    comp_ids: np.ndarray,
    axon_idxs: np.ndarray,
    gap_idxs: np.ndarray,
    n_steps: int,
    dt_ms: float,
    dt_sub_target_ms: float,
    D_intra: float,
    D_extra: float,
    D_mw_par: float,
    D_mw_perp: float,
    P_bilayer: float,
    axon_xy: np.ndarray,
    axon_ri: np.ndarray,
    axon_ro: np.ndarray,
    axon_f_lip_sheath: np.ndarray,
    axon_mean_repeat_half_um: np.ndarray,
    axon_mean_gap_nm: np.ndarray,
    axon_lipid_area: np.ndarray,
    axon_total_lipid_log: np.ndarray,
    gap_offsets: np.ndarray,
    gap_r_mid: np.ndarray,
    gap_width_nm: np.ndarray,
    gap_cum_outer_log: np.ndarray,
    gap_cum_inner_r2: np.ndarray,
    Lx: float,
    Ly: float,
    Lz: float,
    sin2_t: float,
    chi_iso: float,
    chi_aniso: float,
    chem_ex_mw: float,
    d_hg_nm: float,
    omega0_rad_ms: float,
    bg_table: np.ndarray,
    periodic: bool,
    include_hop: bool,
    record_pos: bool,
    rng_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    n_spins = xs.shape[0]
    n_ax = axon_xy.shape[0]
    n_sub = max(1, int(np.ceil(dt_ms / dt_sub_target_ms)))
    dt_s = dt_ms / n_sub

    sig_i = np.sqrt(2.0 * D_intra * dt_s)
    sig_e = np.sqrt(2.0 * D_extra * dt_s)

    # Precompute Crick effective radial diffusivity per axon
    D_sh_perp = np.empty(n_ax, dtype=np.float64)
    f_w_sheath = np.empty(n_ax, dtype=np.float64)
    for ka in range(n_ax):
        d_b = axon_mean_repeat_half_um[ka]
        if d_b > 0.0 and P_bilayer > 0.0:
            D_sh_perp[ka] = 1.0 / (1.0 / D_mw_perp + 1.0 / (P_bilayer * d_b))
        else:
            D_sh_perp[ka] = D_mw_perp
        f_w_sheath[ka] = max(1.0 - axon_f_lip_sheath[ka], 0.05)

    out_comp = np.empty((n_spins, n_steps), dtype=np.int8)
    out_omega = np.empty((n_spins, n_steps), dtype=np.float32)
    out_gap = np.empty((n_spins, n_steps), dtype=np.float32)
    out_ax = np.empty((n_spins, n_steps), dtype=np.int16)
    out_pos = np.empty((n_spins, n_steps, 3), dtype=np.float32) if record_pos else np.empty((1, 1, 3), dtype=np.float32)
    cr_arr = np.zeros(n_spins, dtype=np.int64)

    for i in prange(n_spins):
        rng_s = seed_spin_state(rng_seed, i)
        cr_i = 0
        x = xs[i]
        y = ys[i]
        z = zs[i]
        c = int(comp_ids[i])
        k = int(axon_idxs[i])
        g = int(gap_idxs[i])

        out_comp[i, 0] = c
        out_ax[i, 0] = k
        out_gap[i, 0] = axon_mean_gap_nm[k] if c == COMP_MW else 0.0
        out_omega[i, 0] = eval_omega_point(
            x, y, c, max(k, 0), g, axon_xy, axon_ri, axon_ro, axon_lipid_area,
            axon_total_lipid_log, gap_offsets, gap_cum_outer_log, gap_cum_inner_r2,
            gap_width_nm, Lx, Ly, sin2_t, chi_iso, chi_aniso, chem_ex_mw, d_hg_nm,
            omega0_rad_ms, bg_table, periodic, include_hop,
        )
        if record_pos:
            out_pos[i, 0, 0] = x
            out_pos[i, 0, 1] = y
            out_pos[i, 0, 2] = z

        for step in range(1, n_steps):
            for _sub in range(n_sub):
                t_rem = dt_s
                guard = 0
                while t_rem > 1.0e-12 and guard < 64:
                    guard += 1
                    if c == COMP_INTRA:
                        sq_f = np.sqrt(t_rem / dt_s)
                        rn0, rn1, rng_s = rand_normal_pair(rng_s)
                        rn2, rng_s = rand_normal(rng_s)
                        dx_s = sig_i * sq_f * rn0
                        dy_s = sig_i * sq_f * rn1
                        dz_s = sig_i * sq_f * rn2
                        cx = axon_xy[k, 0]
                        cy = axon_xy[k, 1]
                        R = axon_ri[k]
                        lx = x - cx
                        ly = y - cy
                        if periodic:
                            lx -= Lx * np.round(lx / Lx)
                            ly -= Ly * np.round(ly / Ly)
                        th = _ray_circle_first_hit(lx, ly, dx_s, dy_s, 0.0, 0.0, R, True)
                        if th < 0.0:
                            lx += dx_s
                            ly += dy_s
                            rr = np.sqrt(lx * lx + ly * ly)
                            if rr >= R:
                                sc = (R * 0.9995) / rr
                                lx *= sc
                                ly *= sc
                            x = (cx + lx) % Lx
                            y = (cy + ly) % Ly
                            z = (z + dz_s) % Lz
                            t_rem = 0.0
                        else:
                            hx = lx + th * dx_s
                            hy = ly + th * dy_s
                            hr = np.sqrt(hx * hx + hy * hy)
                            nx_r = hx / hr if hr > 1e-20 else 1.0
                            ny_r = hy / hr if hr > 1e-20 else 0.0
                            z = (z + th * dz_s) % Lz
                            p_cross = min(
                                0.95,
                                P_bilayer * np.sqrt(np.pi * t_rem / D_intra) * f_w_sheath[k],
                            )
                            u_c, rng_s = rand_u01(rng_s)
                            if u_c < p_cross:
                                c = COMP_MW
                                r_in_s = axon_ri[k] + 0.002 * (axon_ro[k] - axon_ri[k])
                                x = (cx + r_in_s * nx_r) % Lx
                                y = (cy + r_in_s * ny_r) % Ly
                                g = _nearest_gap_index(r_in_s, gap_offsets[k], gap_offsets[k + 1], gap_r_mid)
                                t_rem *= (1.0 - th)
                                cr_i += 1
                            else:
                                rem_dx = (1.0 - th) * dx_s
                                rem_dy = (1.0 - th) * dy_s
                                dot = rem_dx * nx_r + rem_dy * ny_r
                                nlx = hx + (rem_dx - 2.0 * dot * nx_r)
                                nly = hy + (rem_dy - 2.0 * dot * ny_r)
                                if nlx * nlx + nly * nly < R * R:
                                    x = (cx + nlx) % Lx
                                    y = (cy + nly) % Ly
                                    z = (z + (1.0 - th) * dz_s) % Lz
                                    t_rem = 0.0
                                else:
                                    x = (cx + (R * 0.998) * nx_r) % Lx
                                    y = (cy + (R * 0.998) * ny_r) % Ly
                                    t_rem *= (1.0 - th)

                    elif c == COMP_EXTRA:
                        sq_f = np.sqrt(t_rem / dt_s)
                        rn0, rn1, rng_s = rand_normal_pair(rng_s)
                        rn2, rng_s = rand_normal(rng_s)
                        dx_s = sig_e * sq_f * rn0
                        dy_s = sig_e * sq_f * rn1
                        dz_s = sig_e * sq_f * rn2
                        best_t = 2.0
                        best_k = -1
                        best_cx = 0.0
                        best_cy = 0.0
                        for ka in range(n_ax):
                            cx = axon_xy[ka, 0]
                            cy = axon_xy[ka, 1]
                            if periodic:
                                ddx = x - cx
                                ddy = y - cy
                                cx = x - (ddx - Lx * np.round(ddx / Lx))
                                cy = y - (ddy - Ly * np.round(ddy / Ly))
                            th = _ray_circle_first_hit(
                                x, y, dx_s, dy_s, cx, cy, axon_ro[ka], False
                            )
                            if 0.0 <= th < best_t:
                                best_t = th
                                best_k = ka
                                best_cx = cx
                                best_cy = cy
                        if best_k < 0:
                            x = (x + dx_s) % Lx
                            y = (y + dy_s) % Ly
                            z = (z + dz_s) % Lz
                            t_rem = 0.0
                        else:
                            hx = x + best_t * dx_s
                            hy = y + best_t * dy_s
                            lx = hx - best_cx
                            ly = hy - best_cy
                            hr = np.sqrt(lx * lx + ly * ly)
                            nx_r = lx / hr if hr > 1e-20 else 1.0
                            ny_r = ly / hr if hr > 1e-20 else 0.0
                            R = axon_ro[best_k]
                            z = (z + best_t * dz_s) % Lz
                            p_cross = min(
                                0.95,
                                P_bilayer * np.sqrt(np.pi * t_rem / D_extra) * f_w_sheath[best_k],
                            )
                            u_c, rng_s = rand_u01(rng_s)
                            if u_c < p_cross:
                                c = COMP_MW
                                k = best_k
                                r_out_s = axon_ro[k] - 0.002 * (axon_ro[k] - axon_ri[k])
                                x = (axon_xy[k, 0] + r_out_s * nx_r) % Lx
                                y = (axon_xy[k, 1] + r_out_s * ny_r) % Ly
                                g = _nearest_gap_index(r_out_s, gap_offsets[k], gap_offsets[k + 1], gap_r_mid)
                                t_rem *= (1.0 - best_t)
                                cr_i += 1
                            else:
                                rem_dx = (1.0 - best_t) * dx_s
                                rem_dy = (1.0 - best_t) * dy_s
                                dot = rem_dx * nx_r + rem_dy * ny_r
                                cand_x = best_cx + (R * 1.001) * nx_r + (rem_dx - 2.0 * dot * nx_r)
                                cand_y = best_cy + (R * 1.001) * ny_r + (rem_dy - 2.0 * dot * ny_r)
                                inside_any = False
                                for ka in range(n_ax):
                                    ddx = cand_x - axon_xy[ka, 0]
                                    ddy = cand_y - axon_xy[ka, 1]
                                    if periodic:
                                        ddx -= Lx * np.round(ddx / Lx)
                                        ddy -= Ly * np.round(ddy / Ly)
                                    if ddx * ddx + ddy * ddy <= axon_ro[ka] * axon_ro[ka]:
                                        inside_any = True
                                        break
                                if not inside_any:
                                    x = cand_x % Lx
                                    y = cand_y % Ly
                                    z = (z + (1.0 - best_t) * dz_s) % Lz
                                    t_rem = 0.0
                                else:
                                    x = (best_cx + (R * 1.002) * nx_r) % Lx
                                    y = (best_cy + (R * 1.002) * ny_r) % Ly
                                    t_rem *= (1.0 - best_t)

                    else:
                        # Homogenized anisotropic sheath in cylindrical coordinates (r, phi, z)
                        Dr = D_sh_perp[k]
                        Ri = axon_ri[k]
                        Ro = axon_ro[k]
                        lx = x - axon_xy[k, 0]
                        ly = y - axon_xy[k, 1]
                        if periodic:
                            lx -= Lx * np.round(lx / Lx)
                            ly -= Ly * np.round(ly / Ly)
                        r = np.sqrt(lx * lx + ly * ly)
                        if r < Ri:
                            r = Ri + 1.0e-5
                        elif r > Ro:
                            r = Ro - 1.0e-5
                        phi = np.arctan2(ly, lx)

                        # Radial drift (cylindrical Jacobian D_r / r) + stochastic radial step
                        rn0, rn1, rng_s = rand_normal_pair(rng_s)
                        rn2, rng_s = rand_normal(rng_s)
                        dr = (Dr / r) * t_rem + np.sqrt(2.0 * Dr * t_rem) * rn0
                        dphi = (np.sqrt(2.0 * D_mw_par * t_rem) * rn1) / r
                        dz_s = np.sqrt(2.0 * D_mw_par * t_rem) * rn2
                        phi += dphi
                        z = (z + dz_s) % Lz
                        rn = r + dr
                        p_exit = min(0.95, P_bilayer * np.sqrt(np.pi * t_rem / Dr))
                        if rn <= Ri:
                            u_e, rng_s = rand_u01(rng_s)
                            if u_e < p_exit:
                                c = COMP_INTRA
                                r_new = Ri * 0.998
                                x = (axon_xy[k, 0] + r_new * np.cos(phi)) % Lx
                                y = (axon_xy[k, 1] + r_new * np.sin(phi)) % Ly
                                cr_i += 1
                            else:
                                rn = Ri + min(Ri - rn, 0.5 * (Ro - Ri))
                                x = (axon_xy[k, 0] + rn * np.cos(phi)) % Lx
                                y = (axon_xy[k, 1] + rn * np.sin(phi)) % Ly
                                g = _nearest_gap_index(rn, gap_offsets[k], gap_offsets[k + 1], gap_r_mid)
                            t_rem = 0.0
                        elif rn >= Ro:
                            u_e, rng_s = rand_u01(rng_s)
                            if u_e < p_exit:
                                c = COMP_EXTRA
                                r_new = Ro * 1.002
                                x = (axon_xy[k, 0] + r_new * np.cos(phi)) % Lx
                                y = (axon_xy[k, 1] + r_new * np.sin(phi)) % Ly
                                cr_i += 1
                            else:
                                rn = Ro - min(rn - Ro, 0.5 * (Ro - Ri))
                                x = (axon_xy[k, 0] + rn * np.cos(phi)) % Lx
                                y = (axon_xy[k, 1] + rn * np.sin(phi)) % Ly
                                g = _nearest_gap_index(rn, gap_offsets[k], gap_offsets[k + 1], gap_r_mid)
                            t_rem = 0.0
                        else:
                            x = (axon_xy[k, 0] + rn * np.cos(phi)) % Lx
                            y = (axon_xy[k, 1] + rn * np.sin(phi)) % Ly
                            g = _nearest_gap_index(rn, gap_offsets[k], gap_offsets[k + 1], gap_r_mid)
                            t_rem = 0.0

            out_comp[i, step] = c
            out_ax[i, step] = k
            out_gap[i, step] = axon_mean_gap_nm[k] if c == COMP_MW else 0.0
            out_omega[i, step] = eval_omega_point(
                x, y, c, max(k, 0), g, axon_xy, axon_ri, axon_ro, axon_lipid_area,
                axon_total_lipid_log, gap_offsets, gap_cum_outer_log, gap_cum_inner_r2,
                gap_width_nm, Lx, Ly, sin2_t, chi_iso, chi_aniso, chem_ex_mw, d_hg_nm,
                omega0_rad_ms, bg_table, periodic, include_hop,
            )
            if record_pos:
                out_pos[i, step, 0] = x
                out_pos[i, step, 1] = y
                out_pos[i, step, 2] = z

        cr_arr[i] = cr_i

    crossings = int(np.sum(cr_arr))
    return out_comp, out_omega, out_gap, out_ax, out_pos, crossings


class HomogenizedSheathDiffusion(DiffusionSimulator):
    """Ansatz 2: Homogenized anisotropic myelin sheath MC with Crick radial diffusivity."""

    ansatz_name = "homogenized_sheath_mc"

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
        dcfg = cfg.profile_cfg["diffusion"]
        n_s = int(dcfg["n_spins"] if n_spins is None else n_spins)
        T = float(dcfg["T_sim_ms"] if T_sim_ms is None else T_sim_ms)
        dt = float(dcfg["dt_ms"] if dt_ms is None else dt_ms)
        seed = int(cfg.rng_seed if rng_seed is None else rng_seed)
        cs = int(dcfg["chunk_size"] if chunk_size is None else chunk_size)
        rec_pos = bool(dcfg.get("save_positions", False) if save_positions is None else save_positions)

        n_steps = int(round(T / dt)) + 1
        flat = ensemble.flatten()
        vf = ensemble.volume_fractions
        xs, ys, zs, comp_ids, axon_idxs, gap_idxs = sample_equilibrium_water_spins(
            ensemble, n_s, seed, use_homogenized_sheath=True
        )

        # Keep sub-step small enough for both unbiased bulk reflection and p_exit < 0.25 in sheath
        min_r = float(np.min(flat.axon_ri)) if flat.n_axons > 0 else 1.0
        D_max = max(cfg.p("diffusion", "D_intra_um2_ms"), cfg.p("diffusion", "D_extra_um2_ms"))
        P_bil = cfg.p("diffusion", "P_bilayer_um_ms")
        D_mw_par = cfg.p("diffusion", "D_mw_parallel_um2_ms")
        D_mw_perp = cfg.p("diffusion", "D_mw_perp_um2_ms")
        d_b_min = float(np.min(flat.axon_mean_repeat_half_um)) if flat.n_axons > 0 else 0.007
        D_sh_min = 1.0 / (1.0 / D_mw_perp + 1.0 / max(P_bil * d_b_min, 1e-12))
        dt_sub_p = (0.20 / max(P_bil, 1e-12)) ** 2 * D_sh_min / np.pi
        dt_sub_r = (0.20 * min_r) ** 2 / (2.0 * D_max)
        dt_sub_target = min(dt, max(0.004, min(dt_sub_p, dt_sub_r)))

        prov = ProvenanceMetadata(
            module="diffusion",
            model_version=cfg.model_version,
            profile=cfg.profile,
            B0_T=cfg.B0_T,
            geometry_hash=ensemble.geometry_hash(),
            rng_seed=seed,
            extra={
                "ansatz": self.ansatz_name,
                "scenario": ensemble.name,
                "theta_deg": float(ensemble.theta_deg),
                "n_spins": n_s,
                "T_sim_ms": T,
                "dt_ms": dt,
                "dt_sub_target_ms": float(dt_sub_target),
            },
        )
        h5 = create_archive_writer(
            output_path,
            prov,
            n_s,
            n_steps,
            dt,
            cs,
            self.ansatz_name,
            ensemble.name,
            float(ensemble.theta_deg),
            float(vf["f_water_total"]),
            save_positions=rec_pos,
        )
        total_cross = 0
        try:
            for c_idx, s0 in enumerate(range(0, n_s, cs)):
                s1 = min(s0 + cs, n_s)
                oc, oo, og, oa, op, cr = _simulate_chunk_homogenized(
                    xs[s0:s1], ys[s0:s1], zs[s0:s1], comp_ids[s0:s1],
                    axon_idxs[s0:s1], gap_idxs[s0:s1],
                    n_steps, dt, dt_sub_target,
                    cfg.p("diffusion", "D_intra_um2_ms"),
                    cfg.p("diffusion", "D_extra_um2_ms"),
                    D_mw_par, D_mw_perp, P_bil,
                    flat.axon_xy, flat.axon_ri, flat.axon_ro,
                    flat.axon_f_lip_sheath, flat.axon_mean_repeat_half_um,
                    flat.axon_mean_gap_nm, flat.axon_lipid_area,
                    flat.axon_total_lipid_log, flat.gap_offsets, flat.gap_r_mid,
                    flat.gap_width_nm, flat.gap_cum_outer_log, flat.gap_cum_inner_r2,
                    flat.Lx, flat.Ly, flat.Lz,
                    field_model.sin2_t, field_model.chi_iso, field_model.chi_aniso,
                    field_model.chem_ex_mw, field_model.d_hg_nm, field_model.omega0_rad_ms,
                    field_model.bg_table, field_model.periodic, field_model.include_hop,
                    rec_pos, seed + 2017 * (c_idx + 1),
                )
                h5["comp_id"][s0:s1] = oc
                h5["omega_rad_ms"][s0:s1] = oo
                h5["gap_width_nm"][s0:s1] = og
                h5["axon_idx"][s0:s1] = oa
                if rec_pos:
                    h5["pos_xyz"][s0:s1] = op
                total_cross += int(cr)
            h5.attrs["bilayer_crossings"] = int(total_cross)
        finally:
            h5.close()
        return TrajectoryArchive(output_path)
