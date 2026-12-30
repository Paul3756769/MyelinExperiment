"""Exact analytical Wharton & Bowtell (2012) hollow-cylinder field formulas."""

from __future__ import annotations

import numpy as np


def bilayer_jump_delta_b_over_b0(
    chi_iso: float,
    chi_aniso: float,
    sin2_theta: float,
    cos_phi: float,
) -> float | np.ndarray:
    """Local field jump delta_B / B0 inside a lipid bilayer relative to water gap.

    Includes Lorentz sphere correction (1/3 M) and radial boundary jump (Delta H_r = -M_r)
    for radial tensor chi = diag(chi_iso + chi_aniso, chi_iso - chi_aniso/2, chi_iso - chi_aniso/2).
    """
    return (1.0 / 3.0) * (chi_iso - 0.5 * chi_aniso) - (
        chi_iso + 0.5 * chi_aniso
    ) * sin2_theta * (cos_phi * cos_phi)


def hollow_cylinder_field_over_b0(
    dx: np.ndarray | float,
    dy: np.ndarray | float,
    r_inner: float,
    r_outer: float,
    chi_iso: float,
    chi_aniso: float,
    theta_rad: float,
    include_lorentz_in_shell: bool = True,
    chem_exchange_in_shell: float = 0.0,
) -> np.ndarray:
    """Exact analytical delta_B / B0 for an infinite hollow cylinder centered at (0, 0).

    Cylinder axis is z; B0 = B0 * (sin(theta), 0, cos(theta)).
    Susceptibility tensor in (r, phi, z): diag(chi_I + chi_A, chi_I - chi_A/2, chi_I - chi_A/2).
    All susceptibilities are dimensionless (e.g., -0.10e-6 for -0.10 ppm).
    """
    dx_a = np.asarray(dx, dtype=np.float64)
    dy_a = np.asarray(dy, dtype=np.float64)
    r2 = dx_a * dx_a + dy_a * dy_a
    r = np.sqrt(np.maximum(r2, 1.0e-30))
    sin2_t = float(np.sin(theta_rad) ** 2)
    cos_phi = np.ones_like(r, dtype=np.float64)
    np.divide(dx_a, r, out=cos_phi, where=r2 > 0.0)
    cos_2phi = np.ones_like(r, dtype=np.float64)
    np.divide(dx_a * dx_a - dy_a * dy_a, r2, out=cos_2phi, where=r2 > 0.0)

    out = np.zeros_like(r, dtype=np.float64)
    inside = r < r_inner
    outside = r > r_outer
    shell = (~inside) & (~outside)

    # Interior (r < r_i)
    out[inside] = 0.75 * chi_aniso * sin2_t * np.log(r_outer / r_inner)

    # Exterior (r > r_o)
    coeff_ext = (0.5 * chi_iso + 0.125 * chi_aniso) * sin2_t
    out[outside] = coeff_ext * cos_2phi[outside] * (r_outer**2 - r_inner**2) / r2[outside]

    # Inside shell (r_i <= r <= r_o)
    if np.any(shell):
        rs = r[shell]
        r2s = r2[shell]
        c2p = cos_2phi[shell]
        cp = cos_phi[shell]
        val = (
            0.75 * chi_aniso * sin2_t * np.log(r_outer / rs)
            + coeff_ext * c2p * (1.0 - (r_inner**2) / r2s)
            + chem_exchange_in_shell
        )
        if include_lorentz_in_shell:
            val = val + bilayer_jump_delta_b_over_b0(chi_iso, chi_aniso, sin2_t, cp)
        out[shell] = val

    return out


def single_cylinder_radial_profile(
    r_values: np.ndarray,
    phi_rad: float,
    r_inner: float,
    r_outer: float,
    chi_iso: float,
    chi_aniso: float,
    theta_rad: float,
    include_lorentz_in_shell: bool = True,
) -> np.ndarray:
    """Convenience helper for radial cuts at fixed azimuth phi_rad."""
    dx = r_values * np.cos(phi_rad)
    dy = r_values * np.sin(phi_rad)
    return hollow_cylinder_field_over_b0(
        dx,
        dy,
        r_inner,
        r_outer,
        chi_iso,
        chi_aniso,
        theta_rad,
        include_lorentz_in_shell=include_lorentz_in_shell,
    )
