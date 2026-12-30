#!/usr/bin/env python3
"""End-to-end runner: Phase 2 verification -> Phase 3 ansatz -> Phase 4 discovery -> report."""

from __future__ import annotations

import argparse
import sys
import time

from myelin_nmr.config import load_config
from myelin_nmr.experiments import run_ansatz_comparison, run_pulse_discovery
from myelin_nmr.reporting import build_all_figures_and_reports
from myelin_nmr.verification import run_full_verification


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full myelin NMR pulse discovery pipeline")
    parser.add_argument("--profile", default="local_test", choices=["local_test", "cluster_prod"])
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_config(args.profile)

    print(f"[1/4] Phase 2 Verification ({args.profile})...")
    sc = run_full_verification(cfg, out_dir="data/verification", save_field_examples=True)
    if not sc["all_passed"]:
        print(f"ABORT: Phase 2 verification failed ({sc['n_passed']}/{sc['n_total']})")
        return 1
    print(f"      PASS ({sc['n_passed']}/{sc['n_total']}) in {sc['elapsed_s']:.2f}s")

    print(f"[2/4] Phase 3 Multi-Ansatz Comparison...")
    anz = run_ansatz_comparison(cfg, out_dir="data/ansatz_comparison")
    print(
        f"      Done. Frozen primary: {anz['primary_frozen_ansatz']} | "
        f"bilayer mattered: {anz['bilayer_diffusion_materially_affected']}"
    )

    print(f"[3/4] Phase 4 Pulse Discovery & Anti-Overfitting Gates...")
    pd_res = run_pulse_discovery(
        cfg,
        primary_ansatz=anz["primary_frozen_ansatz"],
        secondary_ansatz=anz["secondary_crossval_ansatz"],
        tertiary_ansatz=anz["tertiary_reference_ansatz"],
        out_dir="data/pulse_discovery",
    )
    top = pd_res["candidates"][0]
    print(
        f"      Top candidate: {top['name']} (J={top['metrics']['J_composite']:.4f}, "
        f"{top['gain_over_baseline']:.2f}x baseline)"
    )

    print(f"[4/4] Generating figures, static HTML report, and Markdown report...")
    build_all_figures_and_reports(profile=args.profile)
    print(f"Completed full pipeline in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
