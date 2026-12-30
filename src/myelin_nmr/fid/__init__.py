"""FID simulation, RF pulse sequences, hardware caps, and lipid relaxation hooks."""

from .lipid_relaxation import (
    BlochMcConnellMTHook,
    LipidRelaxationHook,
    NullHook,
    ProvotorovIhMTHook,
    make_lipid_hook,
    super_lorentzian_lineshape,
)
from .pulses import (
    HardwareConstraints,
    RFSegment,
    RFSequence,
    build_hybrid_ihmt_sdpi,
    build_ihmt_cos_fid,
    build_ihmt_two_shot_ref,
    build_opt_control_composite,
    build_sdpi_mw_select,
    build_spinlock_suscept_fid,
    build_zero_prep_90,
    validate_sequence,
)
from .simulator import FIDResult, simulate_sequence

__all__ = [
    "HardwareConstraints",
    "RFSegment",
    "RFSequence",
    "validate_sequence",
    "build_zero_prep_90",
    "build_ihmt_cos_fid",
    "build_sdpi_mw_select",
    "build_hybrid_ihmt_sdpi",
    "build_spinlock_suscept_fid",
    "build_opt_control_composite",
    "build_ihmt_two_shot_ref",
    "LipidRelaxationHook",
    "NullHook",
    "BlochMcConnellMTHook",
    "ProvotorovIhMTHook",
    "make_lipid_hook",
    "super_lorentzian_lineshape",
    "FIDResult",
    "simulate_sequence",
]
