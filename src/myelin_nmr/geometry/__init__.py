"""Canonical geometry package (discretization-free periodic axon ensembles)."""

from .model import (
    COMP_EXTRA,
    COMP_INTRA,
    COMP_LIPID,
    COMP_MW,
    SHELL_LIPID,
    SHELL_MW_CYT,
    SHELL_MW_EXT,
    AxonCylinder,
    BilayerShell,
    PeriodicAxonEnsemble,
)
from .scenarios import build_scenario, build_tissue_suite, make_single_cylinder

__all__ = [
    "COMP_INTRA",
    "COMP_MW",
    "COMP_EXTRA",
    "COMP_LIPID",
    "SHELL_LIPID",
    "SHELL_MW_CYT",
    "SHELL_MW_EXT",
    "BilayerShell",
    "AxonCylinder",
    "PeriodicAxonEnsemble",
    "build_scenario",
    "build_tissue_suite",
    "make_single_cylinder",
]
