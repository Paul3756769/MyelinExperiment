"""Configuration loader merging physics_constants.yaml and resource profile YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


@dataclass
class SimConfig:
    """Merged physics constants (with provenance) and execution profile settings."""

    profile: str
    model_version: str
    rng_seed: int
    physics_raw: Dict[str, Any]
    profile_cfg: Dict[str, Any]

    def p(self, section: str, key: str) -> float:
        """Return numeric value for a literature-grounded physics constant."""
        return float(self.physics_raw[section][key]["value"])

    def p_entry(self, section: str, key: str) -> Dict[str, Any]:
        """Return full entry dict (value, unit, range, citation)."""
        return dict(self.physics_raw[section][key])

    @property
    def B0_T(self) -> float:
        return self.p("field", "B0_T")

    @property
    def gamma_rad_s_T(self) -> float:
        return self.p("field", "gamma_rad_s_T")

    @property
    def gamma_rad_ms_uT(self) -> float:
        # rad/(s*T) * 1e-3 (s/ms) * 1e-6 (T/uT) = rad/(ms*uT)
        return self.gamma_rad_s_T * 1.0e-9

    @property
    def omega0_rad_ms(self) -> float:
        return self.gamma_rad_s_T * self.B0_T * 1.0e-3

    @property
    def freq_per_ppm_hz(self) -> float:
        return (self.gamma_rad_s_T * self.B0_T * 1.0e-6) / (2.0 * np.pi)

    @property
    def rho2_nm_per_ms(self) -> float:
        """Calibrated myelin water surface relaxivity rho2 (nm/ms).

        1 / T2_mw(d_gap) = 1 / T2_bulk + 2 * rho2 / d_gap
        Calibrated so compact mean water gap (d_cyt + d_ext)/2 yields T2_mw_compact_ms.
        """
        t2_c = self.p("relaxation", "T2_mw_compact_ms")
        t2_b = self.p("relaxation", "T2_mw_bulk_ms")
        d_mean_nm = 0.5 * (
            self.p("ultrastructure", "d_cyt_nm") + self.p("ultrastructure", "d_ext_nm")
        )
        return 0.5 * d_mean_nm * (1.0 / t2_c - 1.0 / t2_b)

    def t2_mw_ms(self, gap_width_nm: float | np.ndarray) -> float | np.ndarray:
        """Gap-width-dependent myelin water T2 (ms) via surface relaxation."""
        t2_b = self.p("relaxation", "T2_mw_bulk_ms")
        return 1.0 / (1.0 / t2_b + 2.0 * self.rho2_nm_per_ms / np.maximum(gap_width_nm, 0.5))

    def f_hop(self, gap_width_nm: float | np.ndarray) -> float | np.ndarray:
        """Yablonskiy hop-in/hop-out hydration fraction inside a water gap."""
        d_hg = self.p("ultrastructure", "d_headgroup_hop_nm")
        return d_hg / (d_hg + np.maximum(gap_width_nm, 0.0))

    def flat_physics_table(self) -> list[dict[str, Any]]:
        """Return rows of all cited physics constants for reporting."""
        rows: list[dict[str, Any]] = []
        for section, entries in self.physics_raw.items():
            if not isinstance(entries, dict):
                continue
            for key, spec in entries.items():
                if isinstance(spec, dict) and "value" in spec:
                    rows.append(
                        {
                            "section": section,
                            "name": key,
                            "value": spec["value"],
                            "unit": spec.get("unit", ""),
                            "range": spec.get("range", []),
                            "citation": spec.get("citation", ""),
                        }
                    )
        return rows


def load_config(
    profile: str = "local_test",
    physics_path: Path | str | None = None,
    profile_path: Path | str | None = None,
    B0_T_override: float | None = None,
) -> SimConfig:
    """Load merged physics constants and profile YAML configuration."""
    p_path = Path(physics_path) if physics_path else CONFIG_DIR / "physics_constants.yaml"
    c_path = Path(profile_path) if profile_path else CONFIG_DIR / f"{profile}.yaml"

    with p_path.open("r", encoding="utf-8") as f:
        physics_raw = yaml.safe_load(f)
    with c_path.open("r", encoding="utf-8") as f:
        profile_cfg = yaml.safe_load(f)

    if B0_T_override is not None:
        physics_raw["field"]["B0_T"]["value"] = float(B0_T_override)

    return SimConfig(
        profile=str(profile_cfg["profile"]),
        model_version=str(physics_raw.get("model_version", "1.0.0")),
        rng_seed=int(profile_cfg.get("rng_seed", 20261229)),
        physics_raw=physics_raw,
        profile_cfg=profile_cfg,
    )
