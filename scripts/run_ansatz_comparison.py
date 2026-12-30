#!/usr/bin/env python3
"""Run Phase 3 multi-ansatz comparison and save divergence matrix."""

from __future__ import annotations

import argparse
import sys

from myelin_nmr.config import load_config
from myelin_nmr.experiments import run_ansatz_comparison


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 multi-ansatz feedback comparison")
    parser.add_argument("--profile", default="local_test", choices=["local_test", "cluster_prod"])
    parser.add_argument("--out-dir", default="data/ansatz_comparison")
    args = parser.parse_args()

    cfg = load_config(args.profile)
    summary = run_ansatz_comparison(cfg, out_dir=args.out_dir)
    print(f"=== Phase 3 Ansatz Comparison ({args.profile}) ===")
    for row in summary["matrix"]:
        print(
            f"  {row['ansatz']:25s} | t={row['mean_diffusion_time_s']:.2f}s | "
            f"alloc={row['max_python_alloc_mb']:.1f}MB | "
            f"FID_L2={row['mean_fid_rel_l2_vs_bilayer']:.4f} | "
            f"Spec_L2={row['mean_spec_rel_l2_vs_bilayer']:.4f} | "
            f"max_dJ={row['max_contrast_diff_vs_bilayer']:.4f}"
        )
    print(
        f"Bilayer diffusion materially affected? {summary['bilayer_diffusion_materially_affected']} | "
        f"Frozen primary: {summary['primary_frozen_ansatz']} | "
        f"Cross-val secondary: {summary['secondary_crossval_ansatz']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
