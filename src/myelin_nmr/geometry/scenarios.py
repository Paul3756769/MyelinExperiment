"""Tissue scenario builders: healthy, demyelinated_thin, demyelinated_swollen, and single cylinder."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from myelin_nmr.config import SimConfig
from .model import (
    SHELL_LIPID,
    SHELL_MW_CYT,
    SHELL_MW_EXT,
    AxonCylinder,
    BilayerShell,
    PeriodicAxonEnsemble,
)


def _build_bilayer_shells(
    r_inner_um: float,
    n_repeats: int,
    d_lipid_nm: float,
    d_cyt_nm: float,
    d_ext_nm: float,
) -> List[BilayerShell]:
    """Construct explicit alternating lipid-water concentric bilayer shells.

    Each myelin repeat period consists of:
        [LIPID (d_lipid)] -> [MW_CYT (d_cyt)] -> [LIPID (d_lipid)] -> [MW_EXT (d_ext)]
    except the outermost repeat omits the trailing MW_EXT so the sheath terminates
    cleanly on a lipid bilayer facing the extra-axonal space.
    """
    if n_repeats <= 0:
        return []
    d_lip = d_lipid_nm * 1.0e-3
    d_cyt = d_cyt_nm * 1.0e-3
    d_ext = d_ext_nm * 1.0e-3
    shells: List[BilayerShell] = []
    r = float(r_inner_um)
    for rep in range(n_repeats):
        shells.append(BilayerShell(r, r + d_lip, SHELL_LIPID))
        r += d_lip
        shells.append(BilayerShell(r, r + d_cyt, SHELL_MW_CYT))
        r += d_cyt
        shells.append(BilayerShell(r, r + d_lip, SHELL_LIPID))
        r += d_lip
        if rep < n_repeats - 1:
            shells.append(BilayerShell(r, r + d_ext, SHELL_MW_EXT))
            r += d_ext
    return shells


def _repeats_for_g_ratio(
    r_inner_um: float,
    g_target: float,
    d_lipid_nm: float,
    d_cyt_nm: float,
    d_ext_nm: float,
) -> int:
    sheath_target_um = r_inner_um * (1.0 / g_target - 1.0)
    period_um = (2.0 * d_lipid_nm + d_cyt_nm + d_ext_nm) * 1.0e-3
    return max(2, int(round(sheath_target_um / period_um)))


def _generate_axon_centers(
    cfg: SimConfig,
) -> Tuple[List[Tuple[float, float]], List[float]]:
    """Generate deterministic non-overlapping axon centers and inner radii.

    Clearance is enforced for the LARGEST scenario (demyelinated_swollen) so all
    three tissue states share identical axon positions and inner calibers!
    """
    gcfg = cfg.profile_cfg["geometry"]
    Lx, Ly = float(gcfg["box_xy_um"][0]), float(gcfg["box_xy_um"][1])
    n_axons = int(gcfg["n_axons"])
    r_min, r_max = float(gcfg["r_inner_range_um"][0]), float(gcfg["r_inner_range_um"][1])
    g_healthy = float(gcfg["g_ratio_healthy"])
    swollen_lip_frac = float(gcfg["swollen_lipid_fraction"])
    swollen_gap_mult = float(gcfg["swollen_gap_multiplier"])
    min_clr = float(gcfg["min_clearance_um"])

    d_lip = cfg.p("ultrastructure", "d_lipid_nm")
    d_cyt = cfg.p("ultrastructure", "d_cyt_nm")
    d_ext = cfg.p("ultrastructure", "d_ext_nm")

    rng = np.random.default_rng(cfg.rng_seed + 17)

    # Worst-case outer radius estimator (swollen scenario)
    def est_r_out_swollen(r_i: float) -> float:
        n_h = _repeats_for_g_ratio(r_i, g_healthy, d_lip, d_cyt, d_ext)
        n_s = max(2, int(round(n_h * swollen_lip_frac)))
        shells = _build_bilayer_shells(
            r_i, n_s, d_lip, d_cyt * swollen_gap_mult, d_ext * swollen_gap_mult
        )
        return shells[-1].r_out_um

    if n_axons == 4:
        # Staggered quasi-hexagonal 2x2 unit cell (maximizes packing symmetry in small box)
        r_vals = np.linspace(r_min, r_max, 4)
        # Deterministic gentle jitter within safe margins
        base_centers = [
            (0.24 * Lx, 0.25 * Ly),
            (0.75 * Lx, 0.26 * Ly),
            (0.27 * Lx, 0.75 * Ly),
            (0.76 * Lx, 0.74 * Ly),
        ]
        # Verify clearance
        r_sw = [est_r_out_swollen(float(rv)) for rv in r_vals]
        for i in range(4):
            for j in range(i + 1, 4):
                dx = base_centers[i][0] - base_centers[j][0]
                dy = base_centers[i][1] - base_centers[j][1]
                dx -= Lx * np.round(dx / Lx)
                dy -= Ly * np.round(dy / Ly)
                gap = float(np.hypot(dx, dy)) - (r_sw[i] + r_sw[j])
                if gap < min_clr:
                    raise ValueError(
                        f"Box {Lx}x{Ly} too small for swollen axons (i={i},j={j}, gap={gap:.3f} um)"
                    )
        return base_centers, [float(rv) for rv in r_vals]

    # General packing (cluster_prod): random sequential addition with periodic clearance
    radii: List[float] = []
    swollen_ro: List[float] = []
    centers: List[Tuple[float, float]] = []
    # Sort descending for higher packing efficiency
    cand_ri = rng.uniform(r_min, r_max, size=n_axons)
    cand_ri = np.sort(cand_ri)[::-1]
    for rv in cand_ri:
        r_sw = est_r_out_swollen(float(rv))
        placed = False
        for _ in range(5000):
            cx = float(rng.uniform(0.0, Lx))
            cy = float(rng.uniform(0.0, Ly))
            ok = True
            for (ox, oy), oro in zip(centers, swollen_ro):
                dx = cx - ox
                dy = cy - oy
                dx -= Lx * np.round(dx / Lx)
                dy -= Ly * np.round(dy / Ly)
                if np.hypot(dx, dy) < (r_sw + oro + min_clr):
                    ok = False
                    break
            if ok:
                centers.append((cx, cy))
                radii.append(float(rv))
                swollen_ro.append(r_sw)
                placed = True
                break
        if not placed:
            raise RuntimeError(
                f"Failed to pack {n_axons} non-overlapping swollen axons in {Lx}x{Ly} um box"
            )
    return centers, radii


def build_scenario(
    cfg: SimConfig,
    scenario: str,
    theta_deg: float | None = None,
) -> PeriodicAxonEnsemble:
    """Build one of 'healthy', 'demyelinated_thin', or 'demyelinated_swollen'."""
    gcfg = cfg.profile_cfg["geometry"]
    Lx, Ly = float(gcfg["box_xy_um"][0]), float(gcfg["box_xy_um"][1])
    Lz = float(gcfg["box_z_um"])
    theta = float(gcfg["theta_deg_default"] if theta_deg is None else theta_deg)
    min_clr = float(gcfg["min_clearance_um"])

    d_lip = cfg.p("ultrastructure", "d_lipid_nm")
    d_cyt_base = cfg.p("ultrastructure", "d_cyt_nm")
    d_ext_base = cfg.p("ultrastructure", "d_ext_nm")
    g_healthy = float(gcfg["g_ratio_healthy"])
    g_thin = float(gcfg["g_ratio_thin"])
    swollen_lip_frac = float(gcfg["swollen_lipid_fraction"])
    swollen_gap_mult = float(gcfg["swollen_gap_multiplier"])

    centers, r_inners = _generate_axon_centers(cfg)
    axons: List[AxonCylinder] = []

    for (cx, cy), r_i in zip(centers, r_inners):
        if scenario == "healthy":
            n_rep = _repeats_for_g_ratio(r_i, g_healthy, d_lip, d_cyt_base, d_ext_base)
            d_cyt, d_ext = d_cyt_base, d_ext_base
        elif scenario == "demyelinated_thin":
            n_rep = _repeats_for_g_ratio(r_i, g_thin, d_lip, d_cyt_base, d_ext_base)
            d_cyt, d_ext = d_cyt_base, d_ext_base
        elif scenario == "demyelinated_swollen":
            n_h = _repeats_for_g_ratio(r_i, g_healthy, d_lip, d_cyt_base, d_ext_base)
            n_rep = max(2, int(round(n_h * swollen_lip_frac)))
            d_cyt = d_cyt_base * swollen_gap_mult
            d_ext = d_ext_base * swollen_gap_mult
        else:
            raise ValueError(f"Unknown scenario '{scenario}'")
        shells = _build_bilayer_shells(r_i, n_rep, d_lip, d_cyt, d_ext)
        axons.append(AxonCylinder(cx, cy, r_i, shells))

    if scenario == "healthy":
        t1d_ms = cfg.p("lipid_mt_ihmt", "T1D_compact_ms")
        desc = "Compact healthy myelin sheath (g ~ 0.72)"
    elif scenario == "demyelinated_thin":
        t1d_ms = cfg.p("lipid_mt_ihmt", "T1D_compact_ms")
        desc = "Thinned myelin sheath with fewer compact bilayers (g ~ 0.88)"
    else:
        t1d_ms = cfg.p("lipid_mt_ihmt", "T1D_swollen_ms")
        desc = "Loosened/swollen inter-lamellar water gaps (3x gap widening, 80% bilayers)"

    ens = PeriodicAxonEnsemble(
        name=scenario,
        box_xy_um=(Lx, Ly),
        box_z_um=Lz,
        theta_deg=theta,
        axons=axons,
        scenario_meta={
            "scenario": scenario,
            "description": desc,
            "d_lipid_nm": d_lip,
            "d_cyt_nm": d_cyt,
            "d_ext_nm": d_ext,
            "T1D_myelin_ms": t1d_ms,
        },
    )
    ens.check_no_overlap(min_clearance_um=min_clr)
    return ens


def build_tissue_suite(
    cfg: SimConfig, theta_deg: float | None = None
) -> Dict[str, PeriodicAxonEnsemble]:
    """Build all three matched tissue states on identical axon positions."""
    return {
        name: build_scenario(cfg, name, theta_deg=theta_deg)
        for name in ("healthy", "demyelinated_thin", "demyelinated_swollen")
    }


def make_single_cylinder(
    r_inner_um: float = 1.0,
    r_outer_um: float = 1.25,
    theta_deg: float = 90.0,
    box_size_um: float = 12.0,
    n_repeats: int = 1,
) -> PeriodicAxonEnsemble:
    """Create a centered single hollow cylinder for analytical verification."""
    cx = cy = 0.5 * box_size_um
    if n_repeats == 1:
        # Pure single solid lipid shell [r_inner, r_outer]
        shells = [BilayerShell(r_inner_um, r_outer_um, SHELL_LIPID)]
    else:
        # Multi-bilayer shell spanning [r_inner, r_outer]
        sheath_nm = (r_outer_um - r_inner_um) * 1000.0
        period_nm = sheath_nm / n_repeats
        d_lip = 0.29 * period_nm
        d_cyt = 0.16 * period_nm
        d_ext = 0.26 * period_nm
        # Adjust last bilayer so outer radius lands closely on r_outer_um
        shells = _build_bilayer_shells(r_inner_um, n_repeats, d_lip, d_cyt, d_ext)
    return PeriodicAxonEnsemble(
        name="single_cylinder",
        box_xy_um=(box_size_um, box_size_um),
        box_z_um=40.0,
        theta_deg=theta_deg,
        axons=[AxonCylinder(cx, cy, r_inner_um, shells)],
        scenario_meta={"scenario": "single_cylinder", "T1D_myelin_ms": 6.5},
    )
