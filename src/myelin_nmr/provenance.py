"""Provenance metadata and strict HDF5 serialization helpers."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict

import h5py
import numpy as np

CANONICAL_UNITS: Dict[str, str] = {
    "length": "um",
    "time": "ms",
    "angle": "rad",
    "omega": "rad/ms",
    "frequency": "Hz",
    "B1": "uT",
    "B0": "T",
    "susceptibility": "dimensionless (input config in ppm)",
    "diffusivity": "um^2/ms",
    "permeability": "um/ms",
}


@dataclass
class ProvenanceMetadata:
    """Audit metadata attached to every saved simulation artifact."""

    module: str
    model_version: str
    profile: str
    B0_T: float
    geometry_hash: str
    rng_seed: int
    units: Dict[str, str] = field(default_factory=lambda: dict(CANONICAL_UNITS))
    created_utc: str = field(
        default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat()
    )
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "ProvenanceMetadata":
        data = json.loads(raw)
        return cls(**data)

    def attach_to_h5(self, h5_obj: h5py.Group | h5py.File) -> None:
        h5_obj.attrs["provenance_json"] = self.to_json()
        h5_obj.attrs["model_version"] = self.model_version
        h5_obj.attrs["profile"] = self.profile
        h5_obj.attrs["B0_T"] = float(self.B0_T)
        h5_obj.attrs["geometry_hash"] = self.geometry_hash
        h5_obj.attrs["rng_seed"] = int(self.rng_seed)

    @classmethod
    def read_from_h5(cls, h5_obj: h5py.Group | h5py.File) -> "ProvenanceMetadata":
        return cls.from_json(str(h5_obj.attrs["provenance_json"]))


def compute_sha256_arrays(*arrays: np.ndarray, header: str = "") -> str:
    """Compute deterministic SHA-256 hex digest over arrays and header string."""
    h = hashlib.sha256()
    if header:
        h.update(header.encode("utf-8"))
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()
