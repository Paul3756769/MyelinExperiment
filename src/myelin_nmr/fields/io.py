"""HDF5 I/O contract for magnetostatic field artifacts with provenance metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import h5py
import numpy as np

from myelin_nmr.config import SimConfig
from myelin_nmr.provenance import ProvenanceMetadata
from .solver import BilayerFieldModel


def save_field_artifact(
    model: BilayerFieldModel,
    cfg: SimConfig,
    path: str | Path,
    diag_grid_size: int | None = None,
    n_dist_samples: int = 3000,
) -> Path:
    """Save field solver tables, 2D diagnostic grid, and compartment histograms to HDF5."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_grid = int(
        cfg.profile_cfg["fields"]["diag_grid_size"]
        if diag_grid_size is None
        else diag_grid_size
    )
    diag = model.compute_diagnostic_grid(n_grid=n_grid)
    dists = model.sample_compartment_distributions(n_samples=n_dist_samples, seed=cfg.rng_seed + 101)

    prov = ProvenanceMetadata(
        module="fields",
        model_version=cfg.model_version,
        profile=cfg.profile,
        B0_T=cfg.B0_T,
        geometry_hash=model.ensemble.geometry_hash(),
        rng_seed=cfg.rng_seed,
        extra={
            "scenario": model.ensemble.name,
            "theta_deg": float(model.ensemble.theta_deg),
            "periodic": bool(model.periodic),
            "include_hop": bool(model.include_hop),
            "rcut": int(model.rcut),
            "chi_iso_lipid_ppm": model.chi_iso * 1.0e6,
            "chi_aniso_lipid_ppm": model.chi_aniso * 1.0e6,
            "chem_exchange_mw_ppm": model.chem_ex_mw * 1.0e6,
        },
    )

    with h5py.File(out_path, "w") as f:
        prov.attach_to_h5(f)
        f.create_dataset("bg_table", data=model.bg_table)
        g_diag = f.create_group("diagnostic_grid")
        g_diag.create_dataset("x_um", data=diag["x_um"])
        g_diag.create_dataset("y_um", data=diag["y_um"])
        g_diag.create_dataset("field_ppm", data=diag["field_ppm"])
        g_diag.create_dataset("comp_map", data=diag["comp_map"])

        g_dist = f.create_group("compartment_distributions")
        for k, v in dists.items():
            g_dist.create_dataset(k, data=v)
    return out_path


def load_field_artifact(path: str | Path) -> Dict[str, object]:
    """Load saved field artifact arrays and provenance metadata from HDF5."""
    with h5py.File(path, "r") as f:
        prov = ProvenanceMetadata.read_from_h5(f)
        result: Dict[str, object] = {
            "provenance": prov,
            "bg_table": np.asarray(f["bg_table"]),
            "diagnostic_grid": {
                k: np.asarray(f["diagnostic_grid"][k]) for k in f["diagnostic_grid"].keys()
            },
            "compartment_distributions": {
                k: np.asarray(f["compartment_distributions"][k])
                for k in f["compartment_distributions"].keys()
            },
        }
    return result
