"""Magnetostatic field perturbation solver with explicit lipid-bilayer resolution."""

from .analytical import (
    bilayer_jump_delta_b_over_b0,
    hollow_cylinder_field_over_b0,
    single_cylinder_radial_profile,
)
from .io import load_field_artifact, save_field_artifact
from .solver import (
    BilayerFieldModel,
    eval_field_batch,
    eval_field_point,
    eval_omega_point,
)

__all__ = [
    "BilayerFieldModel",
    "bilayer_jump_delta_b_over_b0",
    "hollow_cylinder_field_over_b0",
    "single_cylinder_radial_profile",
    "eval_field_point",
    "eval_omega_point",
    "eval_field_batch",
    "save_field_artifact",
    "load_field_artifact",
]
