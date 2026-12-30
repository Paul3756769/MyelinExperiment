#!/usr/bin/env python3
"""Single script to regenerate ALL figures, report/report.html, and report/report.md from data/."""

from __future__ import annotations

import argparse
import sys

from myelin_nmr.reporting import build_all_figures_and_reports


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate all figures and audit-ready reports")
    parser.add_argument("--profile", default="local_test", choices=["local_test", "cluster_prod"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--report-dir", default="report")
    args = parser.parse_args()

    out = build_all_figures_and_reports(
        profile=args.profile, data_dir=args.data_dir, report_dir=args.report_dir
    )
    print("Regenerated:")
    for k, v in out.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
