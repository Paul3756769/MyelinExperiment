"""Ansatz 1: Bilayer-resolved diffusion with exact ray-circle reflections & Gillespie shell hopping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit, prange

from myelin_nmr.config import SimConfig
from myelin_nmr.fields.solver import BilayerFieldModel, eval_omega_point
from myelin_nmr.geometry.model import (
    COMP_EXTRA,
    COMP_INTRA,
    COMP_MW,
    PeriodicAxonEnsemble,
)
from myelin_nmr.provenance import ProvenanceMetadata
from .interfaces import (
    DiffusionSimulator,
    TrajectoryArchive,
    create_archive_writer,
    sample_equilibrium_water_spins,
)
from .prng import rand_normal, rand_normal_pair, rand_u01, seed_spin_state


@njit(cache=True)
def _ray_circle_first_hit(
    x0: float,
    y0: float,
    vx: float,
    vy: float,
    cx: float,
    cy: float,
    R: float,
    from_inside: bool,
) -> float:
    """Return smallest t in (0, 1] where (x0+t*vx, y0+t*vy) hits circle (cx, cy, R), else -1."""
    ox = x0 - cx
    oy = y0 - cy
    a = vx * vx + vy * vy
    if a <= 1.0e-24:
        return -1.0
    b = ox * vx + oy * vy
    c = ox * ox + oy * oy - R * R
    disc = b * b - a * c
    if disc < 0.0:
        return -1.0
    sq = np.sqrt(disc)
    if from_inside:
        # Exiting circle: larger positive root
        t = (-b + sq) / a
        if 0.0 < t <= 1.0:
            return t
        if t <= 0.0 and c > 0.0:
            return 0.0
        return -1.0
    else:
        # Entering circle: smaller positive root (only if heading inward: b < 0)
        if b >= 0.0:
            return -1.0
        t = (-b - sq) / a
        if 0.0 < t <= 1.0:
            return t
        if c <= 0.0:
            return 0.0
        return -1.0


@njit(parallel=True, cache=True)
def _simulate_chunk_bilayer(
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
    P_bilayer: float,
    axon_xy: np.ndarray,
    axon_ri: np.ndarray,
    axon_ro: np.ndarray,
    axon_lipid_area: np.ndarray,
    axon_total_lipid_log: np.ndarray,
    gap_offsets: np.ndarray,
    gap_r_in: np.ndarray,
    gap_r_out: np.ndarray,
    gap_r_mid: np.ndarray,
    gap_width_nm: np.ndarray,
    gap_area: np.ndarray,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Run bilayer-resolved diffusion for a chunk of spins in parallel."""
    n_spins = xs.shape[0]
    n_ax = axon_xy.shape[0]
    n_sub = max(1, int(np.ceil(dt_ms / dt_sub_target_ms)))
    dt_s = dt_ms / n_sub

    sig_i = np.sqrt(2.0 * D_intra * dt_s)
    sig_e = np.sqrt(2.0 * D_extra * dt_s)

    out_comp = np.empty((n_spins, n_steps), dtype=np.int8)
    out_omega = np.empty((n_spins, n_steps), dtype=np.float32)
    out_gap = np.empty((n_spins, n_steps), dtype=np.float32)
    out_ax = np.empty((n_spins, n_steps), dtype=np.int16)
    out_pos = np.empty((n_spins, n_steps, 3), dtype=np.float32) if record_pos else np.empty((1, 1, 3), dtype=np.float32)

    mj_arr = np.zeros(n_spins, dtype=np.int64)
    cr_arr = np.zeros(n_spins, dtype=np.int64)
    two_pi = 2.0 * np.pi

    for i in prange(n_spins):
        rng_s = seed_spin_state(rng_seed, i)
        mj_i = 0
        cr_i = 0
        x = xs[i]
        y = ys[i]
        z = zs[i]
        c = int(comp_ids[i])
        k = int(axon_idxs[i])
        g = int(gap_idxs[i])

        # Record initial state (step 0)
        out_comp[i, 0] = c
        out_ax[i, 0] = k
        if c == COMP_MW:
            out_gap[i, 0] = gap_width_nm[gap_offsets[k] + g]
        else:
            out_gap[i, 0] = 0.0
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
                        frac = t_rem / dt_s
                        sq_f = np.sqrt(frac)
                        rn0, rn1, rng_s = rand_normal_pair(rng_s)
                        rn2, rng_s = rand_normal(rng_s)
                        dx_s = sig_i * sq_f * rn0
                        dy_s = sig_i * sq_f * rn1
                        dz_s = sig_i * sq_f * rn2
                        cx = axon_xy[k, 0]
                        cy = axon_xy[k, 1]
                        R = axon_ri[k]
                        # Shift x,y into local frame centered on axon k
                        lx = x - cx
                        ly = y - cy
                        if periodic:
                            lx -= Lx * np.round(lx / Lx)
                            ly -= Ly * np.round(ly / Ly)
                        th = _ray_circle_first_hit(lx, ly, dx_s, dy_s, 0.0, 0.0, R, True)
                        if th < 0.0:
                            lx += dx_s
                            ly += dy_s
                            # Numerical safeguard against floating-point overshoot
                            rr = np.sqrt(lx * lx + ly * ly)
                            if rr >= R:
                                scale = (R * 0.9995) / rr
                                lx *= scale
                                ly *= scale
                            x = (cx + lx) % Lx
                            y = (cy + ly) % Ly
                            z = (z + dz_s) % Lz
                            t_rem = 0.0
                        else:
                            # Hit inner membrane at fraction th
                            hx = lx + th * dx_s
                            hy = ly + th * dy_s
                            hr = np.sqrt(hx * hx + hy * hy)
                            nx_r = hx / hr if hr > 1e-20 else 1.0
                            ny_r = hy / hr if hr > 1e-20 else 0.0
                            z = (z + th * dz_s) % Lz
                            p_cross = min(0.95, P_bilayer * np.sqrt(np.pi * t_rem / D_intra))
                            u_c, rng_s = rand_u01(rng_s)
                            if (gap_offsets[k + 1] > gap_offsets[k]) and (u_c < p_cross):
                                # Enter innermost water gap m = 0
                                c = COMP_MW
                                g = 0
                                rm = gap_r_mid[gap_offsets[k]]
                                x = (cx + rm * nx_r) % Lx
                                y = (cy + rm * ny_r) % Ly
                                t_rem *= (1.0 - th)
                                cr_i += 1
                            else:
                                # Specular reflection off inner wall (remain inside)
                                rem_dx = (1.0 - th) * dx_s
                                rem_dy = (1.0 - th) * dy_s
                                dot = rem_dx * nx_r + rem_dy * ny_r
                                refl_dx = rem_dx - 2.0 * dot * nx_r
                                refl_dy = rem_dy - 2.0 * dot * ny_r
                                nlx = hx + refl_dx
                                nly = hy + refl_dy
                                nrr = np.sqrt(nlx * nlx + nly * nly)
                                if nrr < R:
                                    x = (cx + nlx) % Lx
                                    y = (cy + nly) % Ly
                                    z = (z + (1.0 - th) * dz_s) % Lz
                                    t_rem = 0.0
                                else:
                                    # Push slightly inside and continue remaining step fraction
                                    x = (cx + (R * 0.998) * nx_r) % Lx
                                    y = (cy + (R * 0.998) * ny_r) % Ly
                                    t_rem *= (1.0 - th)

                    elif c == COMP_EXTRA:
                        frac = t_rem / dt_s
                        sq_f = np.sqrt(frac)
                        rn0, rn1, rng_s = rand_normal_pair(rng_s)
                        rn2, rng_s = rand_normal(rng_s)
                        dx_s = sig_e * sq_f * rn0
                        dy_s = sig_e * sq_f * rn1
                        dz_s = sig_e * sq_f * rn2
                        # Find earliest hit among all axons (nearest periodic image)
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
                            p_cross = min(0.95, P_bilayer * np.sqrt(np.pi * t_rem / D_extra))
                            n_gaps_k = gap_offsets[best_k + 1] - gap_offsets[best_k]
                            u_c, rng_s = rand_u01(rng_s)
                            if n_gaps_k > 0 and u_c < p_cross:
                                c = COMP_MW
                                k = best_k
                                g = n_gaps_k - 1
                                rm = gap_r_mid[gap_offsets[k] + g]
                                x = (axon_xy[k, 0] + rm * nx_r) % Lx
                                y = (axon_xy[k, 1] + rm * ny_r) % Ly
                                t_rem *= (1.0 - best_t)
                                cr_i += 1
                            else:
                                # Specular reflection back into extra-axonal space
                                rem_dx = (1.0 - best_t) * dx_s
                                rem_dy = (1.0 - best_t) * dy_s
                                dot = rem_dx * nx_r + rem_dy * ny_r
                                refl_dx = rem_dx - 2.0 * dot * nx_r
                                refl_dy = rem_dy - 2.0 * dot * ny_r
                                # Push slightly outside boundary and check safety
                                cand_x = best_cx + (R * 1.001) * nx_r + refl_dx
                                cand_y = best_cy + (R * 1.001) * ny_r + refl_dy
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
                        # COMP_MW: continuous tangential/axial diffusion + exact Gillespie shell hopping
                        g0 = gap_offsets[k]
                        n_gaps_k = gap_offsets[k + 1] - g0
                        gg = g0 + g
                        area_g = gap_area[gg]
                        r_in_g = gap_r_in[gg]
                        r_out_g = gap_r_out[gg]
                        r_mid_g = gap_r_mid[gg]

                        # Exact detailed-balance hopping rates across inner and outer bilayers
                        if g == 0:
                            r_int_in = axon_ri[k]
                        else:
                            r_int_in = 0.5 * (gap_r_out[gg - 1] + r_in_g)
                        if g == n_gaps_k - 1:
                            r_int_out = axon_ro[k]
                        else:
                            r_int_out = 0.5 * (r_out_g + gap_r_in[gg + 1])

                        k_in = P_bilayer * (two_pi * r_int_in) / area_g
                        k_out = P_bilayer * (two_pi * r_int_out) / area_g
                        k_tot = k_in + k_out

                        # Draw waiting time to next bilayer crossing
                        u, rng_s = rand_u01(rng_s)
                        if u < 1.0e-15:
                            u = 1.0e-15
                        tau = -np.log(u) / k_tot if k_tot > 0.0 else 1.0e30
                        dt_adv = min(tau, t_rem)

                        # Diffuse tangentially (phi) and axially (z) on cylindrical surface
                        sq_a = np.sqrt(2.0 * D_mw_par * dt_adv)
                        lx = x - axon_xy[k, 0]
                        ly = y - axon_xy[k, 1]
                        if periodic:
                            lx -= Lx * np.round(lx / Lx)
                            ly -= Ly * np.round(ly / Ly)
                        rn_p, rn_z, rng_s = rand_normal_pair(rng_s)
                        phi = np.arctan2(ly, lx) + (sq_a * rn_p) / r_mid_g
                        z = (z + sq_a * rn_z) % Lz
                        t_rem -= dt_adv

                        if tau <= dt_adv + 1.0e-15:
                            cr_i += 1
                            g_prev = g
                            u_d, rng_s = rand_u01(rng_s)
                            if u_d * k_tot < k_in:
                                if g == 0:
                                    # Cross into intra-axonal space
                                    c = COMP_INTRA
                                    r_new = axon_ri[k] * 0.998
                                    x = (axon_xy[k, 0] + r_new * np.cos(phi)) % Lx
                                    y = (axon_xy[k, 1] + r_new * np.sin(phi)) % Ly
                                else:
                                    g -= 1
                                    if abs(g - g_prev) > 1:
                                        mj_i += 1
                                    rm_new = gap_r_mid[g0 + g]
                                    x = (axon_xy[k, 0] + rm_new * np.cos(phi)) % Lx
                                    y = (axon_xy[k, 1] + rm_new * np.sin(phi)) % Ly
                            else:
                                if g == n_gaps_k - 1:
                                    # Cross into extra-axonal space
                                    c = COMP_EXTRA
                                    r_new = axon_ro[k] * 1.002
                                    x = (axon_xy[k, 0] + r_new * np.cos(phi)) % Lx
                                    y = (axon_xy[k, 1] + r_new * np.sin(phi)) % Ly
                                else:
                                    g += 1
                                    if abs(g - g_prev) > 1:
                                        mj_i += 1
                                    rm_new = gap_r_mid[g0 + g]
                                    x = (axon_xy[k, 0] + rm_new * np.cos(phi)) % Lx
                                    y = (axon_xy[k, 1] + rm_new * np.sin(phi)) % Ly
                        else:
                            x = (axon_xy[k, 0] + r_mid_g * np.cos(phi)) % Lx
                            y = (axon_xy[k, 1] + r_mid_g * np.sin(phi)) % Ly

            out_comp[i, step] = c
            out_ax[i, step] = k
            if c == COMP_MW:
                out_gap[i, step] = gap_width_nm[gap_offsets[k] + g]
            else:
                out_gap[i, step] = 0.0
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

        mj_arr[i] = mj_i
        cr_arr[i] = cr_i

    multi_shell_jumps = int(np.sum(mj_arr))
    crossings = int(np.sum(cr_arr))
    return out_comp, out_omega, out_gap, out_ax, out_pos, multi_shell_jumps, crossings


@njit(parallel=True, cache=True)
def run_micro_bilayer_raybounce(
    n_spins: int,
    d_gap_um: float,
    D_mw_perp: float,
    P_bilayer: float,
    T_ms: float,
    dt_ns: float,
    rng_seed: int,
) -> tuple[float, int]:
    """Explicit nanosecond 1D ray-bounce micro-simulation inside a single water gap.

    Verifies that the Gillespie hopping rate k = 2*P_bilayer / d_gap matches direct
    nanosecond Brownian collisions against permeable lipid bilayers with zero tunneling.
    """
    dt_ms = dt_ns * 1.0e-6
    n_steps = int(round(T_ms / dt_ms))
    sig = np.sqrt(2.0 * D_mw_perp * dt_ms)
    p_cross = P_bilayer * np.sqrt(np.pi * dt_ms / D_mw_perp)
    esc_arr = np.zeros(n_spins, dtype=np.int64)
    for i in prange(n_spins):
        rng_s = seed_spin_state(rng_seed, i)
        u0, rng_s = rand_u01(rng_s)
        x = u0 * d_gap_um
        local_esc = 0
        for _step in range(n_steps):
            rn, rng_s = rand_normal(rng_s)
            dx = sig * rn
            nx = x + dx
            if nx <= 0.0:
                u_c, rng_s = rand_u01(rng_s)
                if u_c < p_cross:
                    local_esc = 1
                    break
                nx = -nx
                if nx >= d_gap_um:
                    nx = 0.5 * d_gap_um
            elif nx >= d_gap_um:
                u_c, rng_s = rand_u01(rng_s)
                if u_c < p_cross:
                    local_esc = 1
                    break
                nx = 2.0 * d_gap_um - nx
                if nx <= 0.0:
                    nx = 0.5 * d_gap_um
            x = nx
        esc_arr[i] = local_esc
    escaped = int(np.sum(esc_arr))
    return float(escaped) / float(n_spins), escaped


class BilayerResolvedDiffusion(DiffusionSimulator):
    """Ansatz 1: Exact bilayer-resolved diffusion (continuous bulk + Gillespie shell hopping)."""

    ansatz_name = "bilayer_resolved"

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
            ensemble, n_s, seed, use_homogenized_sheath=False
        )

        # Sub-step size ensures radial sigma_sub <= 0.25 * min(r_i) for unbiased reflection
        min_r = float(np.min(flat.axon_ri)) if flat.n_axons > 0 else 1.0
        D_max = max(cfg.p("diffusion", "D_intra_um2_ms"), cfg.p("diffusion", "D_extra_um2_ms"))
        dt_sub_target = min(dt, max(0.005, (0.20 * min_r) ** 2 / (2.0 * D_max)))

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

        D_intra = cfg.p("diffusion", "D_intra_um2_ms")
        D_extra = cfg.p("diffusion", "D_extra_um2_ms")
        D_mw_par = cfg.p("diffusion", "D_mw_parallel_um2_ms")
        P_bil = cfg.p("diffusion", "P_bilayer_um_ms")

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
        total_multi = 0
        total_cross = 0
        try:
            for c_idx, s0 in enumerate(range(0, n_s, cs)):
                s1 = min(s0 + cs, n_s)
                oc, oo, og, oa, op, mj, cr = _simulate_chunk_bilayer(
                    xs[s0:s1], ys[s0:s1], zs[s0:s1], comp_ids[s0:s1],
                    axon_idxs[s0:s1], gap_idxs[s0:s1],
                    n_steps, dt, dt_sub_target,
                    D_intra, D_extra, D_mw_par, P_bil,
                    flat.axon_xy, flat.axon_ri, flat.axon_ro, flat.axon_lipid_area,
                    flat.axon_total_lipid_log, flat.gap_offsets, flat.gap_r_in,
                    flat.gap_r_out, flat.gap_r_mid, flat.gap_width_nm, flat.gap_area,
                    flat.gap_cum_outer_log, flat.gap_cum_inner_r2,
                    flat.Lx, flat.Ly, flat.Lz,
                    field_model.sin2_t, field_model.chi_iso, field_model.chi_aniso,
                    field_model.chem_ex_mw, field_model.d_hg_nm, field_model.omega0_rad_ms,
                    field_model.bg_table, field_model.periodic, field_model.include_hop,
                    rec_pos, seed + 1009 * (c_idx + 1),
                )
                h5["comp_id"][s0:s1] = oc
                h5["omega_rad_ms"][s0:s1] = oo
                h5["gap_width_nm"][s0:s1] = og
                h5["axon_idx"][s0:s1] = oa
                if rec_pos:
                    h5["pos_xyz"][s0:s1] = op
                total_multi += int(mj)
                total_cross += int(cr)
            h5.attrs["multi_shell_jumps"] = int(total_multi)
            h5.attrs["bilayer_crossings"] = int(total_cross)
        finally:
            h5.close()
        return TrajectoryArchive(output_path)
