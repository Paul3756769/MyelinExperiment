"""Ansatz 3: Reduced 3-compartment continuous-time Markov effective-medium exchange."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit, prange

from myelin_nmr.config import SimConfig
from myelin_nmr.fields.solver import BilayerFieldModel
from myelin_nmr.geometry.model import COMP_EXTRA, COMP_INTRA, COMP_MW, PeriodicAxonEnsemble
from myelin_nmr.provenance import ProvenanceMetadata
from .interfaces import DiffusionSimulator, TrajectoryArchive, create_archive_writer
from .prng import rand_int, rand_u01, seed_spin_state


@njit(parallel=True, cache=True)
def _simulate_markov_chunk(
    n_spins: int,
    n_steps: int,
    dt_ms: float,
    p_intra: float,
    p_mw: float,
    k_i_to_m: float,
    k_m_to_i: float,
    k_m_to_e: float,
    k_e_to_m: float,
    omega_i_pool: np.ndarray,
    omega_m_pool: np.ndarray,
    omega_e_pool: np.ndarray,
    mean_gap_nm: float,
    rng_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    n_i = omega_i_pool.shape[0]
    n_m = omega_m_pool.shape[0]
    n_e = omega_e_pool.shape[0]

    out_comp = np.empty((n_spins, n_steps), dtype=np.int8)
    out_omega = np.empty((n_spins, n_steps), dtype=np.float32)
    out_gap = np.empty((n_spins, n_steps), dtype=np.float32)
    out_ax = np.full((n_spins, n_steps), -1, dtype=np.int16)
    cr_arr = np.zeros(n_spins, dtype=np.int64)

    for s in prange(n_spins):
        rng_s = seed_spin_state(rng_seed, s)
        cr_s = 0
        u0, rng_s = rand_u01(rng_s)
        if u0 < p_intra:
            c = COMP_INTRA
            ri, rng_s = rand_int(rng_s, n_i)
            w = omega_i_pool[ri]
            gw = 0.0
        elif u0 < p_intra + p_mw:
            c = COMP_MW
            ri, rng_s = rand_int(rng_s, n_m)
            w = omega_m_pool[ri]
            gw = mean_gap_nm
        else:
            c = COMP_EXTRA
            ri, rng_s = rand_int(rng_s, n_e)
            w = omega_e_pool[ri]
            gw = 0.0

        out_comp[s, 0] = c
        out_omega[s, 0] = w
        out_gap[s, 0] = gw

        for t in range(1, n_steps):
            t_rem = dt_ms
            while t_rem > 1.0e-12:
                if c == COMP_INTRA:
                    rate = k_i_to_m
                elif c == COMP_MW:
                    rate = k_m_to_i + k_m_to_e
                else:
                    rate = k_e_to_m
                if rate <= 0.0:
                    break
                u, rng_s = rand_u01(rng_s)
                if u < 1.0e-15:
                    u = 1.0e-15
                tau = -np.log(u) / rate
                if tau >= t_rem:
                    break
                t_rem -= tau
                cr_s += 1
                if c == COMP_INTRA:
                    c = COMP_MW
                    ri, rng_s = rand_int(rng_s, n_m)
                    w = omega_m_pool[ri]
                    gw = mean_gap_nm
                elif c == COMP_EXTRA:
                    c = COMP_MW
                    ri, rng_s = rand_int(rng_s, n_m)
                    w = omega_m_pool[ri]
                    gw = mean_gap_nm
                else:
                    u_b, rng_s = rand_u01(rng_s)
                    if u_b * rate < k_m_to_i:
                        c = COMP_INTRA
                        ri, rng_s = rand_int(rng_s, n_i)
                        w = omega_i_pool[ri]
                        gw = 0.0
                    else:
                        c = COMP_EXTRA
                        ri, rng_s = rand_int(rng_s, n_e)
                        w = omega_e_pool[ri]
                        gw = 0.0
            out_comp[s, t] = c
            out_omega[s, t] = w
            out_gap[s, t] = gw
        cr_arr[s] = cr_s

    crossings = int(np.sum(cr_arr))
    return out_comp, out_omega, out_gap, out_ax, crossings


class MarkovEffectiveMediumDiffusion(DiffusionSimulator):
    """Ansatz 3: Pure 3-compartment Markov exchange (no spatial random walk)."""

    ansatz_name = "markov_effective_medium"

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

        n_steps = int(round(T / dt)) + 1
        vf = ensemble.volume_fractions
        f_i = max(vf["f_intra_water"], 1e-8)
        f_m = max(vf["f_mw_water"], 1e-8)
        f_e = max(vf["f_extra_water"], 1e-8)

        # Series-resistance effective half-sheath exchange rates preserving exact detailed balance
        P_bil = cfg.p("diffusion", "P_bilayer_um_ms")
        mean_ri = float(np.mean([a.r_inner_um for a in ensemble.axons]))
        mean_n_lip = max(ensemble.mean_n_lipid_bilayers(), 1.0)
        k_i_to_m = 4.0 * P_bil / (mean_n_lip * mean_ri)
        k_m_to_i = k_i_to_m * (f_i / f_m)
        # Outer boundary scales similarly with r_o / r_i and volume ratio
        mean_ro = float(np.mean([a.r_outer_um for a in ensemble.axons]))
        k_e_to_m = 4.0 * P_bil / (mean_n_lip * mean_ro) * (f_i / f_e) * (mean_ro / mean_ri)
        k_m_to_e = k_e_to_m * (f_e / f_m)

        dists = field_model.sample_compartment_distributions(n_samples=6000, seed=seed + 503)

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
                "k_i_to_m_per_ms": float(k_i_to_m),
                "k_m_to_i_per_ms": float(k_m_to_i),
                "k_m_to_e_per_ms": float(k_m_to_e),
                "k_e_to_m_per_ms": float(k_e_to_m),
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
            save_positions=False,
        )
        total_cross = 0
        try:
            for c_idx, s0 in enumerate(range(0, n_s, cs)):
                s1 = min(s0 + cs, n_s)
                oc, oo, og, oa, cr = _simulate_markov_chunk(
                    s1 - s0, n_steps, dt,
                    vf["f_intra_water"], vf["f_mw_water"],
                    k_i_to_m, k_m_to_i, k_m_to_e, k_e_to_m,
                    dists["intra_rad_ms"], dists["mw_rad_ms"], dists["extra_rad_ms"],
                    ensemble.mean_gap_nm(), seed + 3001 * (c_idx + 1),
                )
                h5["comp_id"][s0:s1] = oc
                h5["omega_rad_ms"][s0:s1] = oo
                h5["gap_width_nm"][s0:s1] = og
                h5["axon_idx"][s0:s1] = oa
                total_cross += int(cr)
            h5.attrs["bilayer_crossings"] = int(total_cross)
        finally:
            h5.close()
        return TrajectoryArchive(output_path)
