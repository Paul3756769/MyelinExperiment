#!/usr/bin/env python3
"""Run Phase 4 hardware-constrained RF pulse discovery and anti-overfitting gates."""

from __future__ import annotations

import argparse
import sys

from myelin_nmr.config import load_config
from myelin_nmr.experiments import run_pulse_discovery


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4 NMR myelin RF pulse discovery")
    parser.add_argument("--profile", default="local_test", choices=["local_test", "cluster_prod"])
    parser.add_argument("--out-dir", default="data/pulse_discovery")
    args = parser.parse_args()

    cfg = load_config(args.profile)
    res = run_pulse_discovery(cfg, out_dir=args.out_dir)
    print(f"=== Phase 4 Pulse Discovery ({args.profile}) ===")
    b = res["baseline"]
    print(
        f"  [BASE] {b['name']:24s} | J={b['metrics']['J_composite']:.4f} "
        f"(thin={b['metrics']['C_spec_thin']:.4f}, swol={b['metrics']['C_spec_swollen']:.4f})"
    )
    ts = res["two_shot_ref"]
    print(
        f"  [2SH ] {ts['name'][:24]:24s} | J={ts['metrics']['J_composite']:.4f} "
        f"(gain={ts['gain_over_baseline']:.2f}x)"
    )
    for c in res["candidates"]:
        m = c["metrics"]
        g = c["gates"]
        gs = "P" if g["seed_swap"]["passed"] else "F"
        gc = "P" if g["convergence_2x_dt2"]["passed"] else "F"
        gx = "P" if g["cross_ansatz_homogenized"]["passed"] else "F"
        print(
            f"  [#{c['rank']}  ] {c['family']:24s} | J={m['J_composite']:.4f} ({c['gain_over_baseline']:.2f}x) "
            f"| thin={m['C_spec_thin']:.4f} swol={m['C_spec_swollen']:.4f} "
            f"| gates[swap={gs},conv={gc},xanz={gx}]"
        )
    print(f"Elapsed: {res['elapsed_s']:.2f}s | peak_RAM: {res['peak_rss_mb']:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
