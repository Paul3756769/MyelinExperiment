#!/usr/bin/env python3
"""Run Phase 2 independent verification suite and save scorecard."""

from __future__ import annotations

import argparse
import json
import sys

from myelin_nmr.config import load_config
from myelin_nmr.verification import run_full_verification


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2 NMR myelin verification suite")
    parser.add_argument("--profile", default="local_test", choices=["local_test", "cluster_prod"])
    parser.add_argument("--out-dir", default="data/verification")
    args = parser.parse_args()

    cfg = load_config(args.profile)
    sc = run_full_verification(cfg, out_dir=args.out_dir, save_field_examples=True)
    print(f"=== Phase 2 Verification ({args.profile}) ===")
    for c in sc["checks"]:
        status = "PASS" if c["passed"] else "FAIL"
        print(f"  [{status}] {c['module']:8s} | {c['test']} -> {c['metric']}={c['value']:.4g} (req {c['threshold']})")
    print(
        f"Summary: {sc['n_passed']}/{sc['n_total']} passed | "
        f"time={sc['elapsed_s']:.2f}s | peak_RAM={sc['peak_ram_mb']:.1f} MB"
    )
    return 0 if sc["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
