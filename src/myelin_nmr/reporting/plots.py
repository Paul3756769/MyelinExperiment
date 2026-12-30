"""Publication-grade Matplotlib figures + interactive Plotly HTML fragments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from myelin_nmr.fields.io import load_field_artifact

# Consistent colorblind-friendly scientific palette
COL_HEALTHY = "#1b4f72"
COL_THIN = "#d35400"
COL_SWOLLEN = "#1e8449"
COL_BASE = "#7f8c8d"
COL_BILAYER = "#1b4f72"
COL_HOMOG = "#c0392b"
COL_MARKOV = "#8e44ad"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    }
)


def make_fig1_geometry_fields(data_dir: Path, fig_dir: Path) -> Path:
    """Fig 1: 2D local field maps (healthy vs thin vs swollen) + frequency histograms."""
    scenarios = [
        ("healthy", "Healthy Compact (g≈0.72)"),
        ("demyelinated_thin", "Thinned Myelin (g≈0.88)"),
        ("demyelinated_swollen", "Swollen Gaps (3× widening)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0))
    vmin, vmax = -0.18, 0.18

    for col, (sc, title) in enumerate(scenarios):
        art = load_field_artifact(data_dir / "fields" / f"{sc}_theta90.h5")
        dg = art["diagnostic_grid"]
        dist = art["compartment_distributions"]
        x = dg["x_um"]
        y = dg["y_um"]
        f_ppm = dg["field_ppm"]

        ax_map = axes[0, col]
        im = ax_map.imshow(
            f_ppm,
            extent=[x[0], x[-1], y[0], y[-1]],
            origin="lower",
            cmap="RdBu_r",
            vmin=vmin,
            vmax=vmax,
        )
        ax_map.set_title(title)
        ax_map.set_xlabel("x (µm)")
        if col == 0:
            ax_map.set_ylabel("y (µm)")
        if col == 2:
            cb = fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04)
            cb.set_label("ΔB / B₀ (ppm)")

        ax_hist = axes[1, col]
        bins = np.linspace(-35.0, 55.0, 48)
        ax_hist.hist(dist["intra_hz"], bins=bins, density=True, alpha=0.55, color=COL_HEALTHY, label="Intra-axonal")
        ax_hist.hist(dist["mw_hz"], bins=bins, density=True, alpha=0.55, color=COL_THIN, label="Myelin water")
        ax_hist.hist(dist["extra_hz"], bins=bins, density=True, alpha=0.45, color=COL_SWOLLEN, label="Extra-axonal")
        ax_hist.set_xlabel("Frequency shift Δf (Hz) at 7 T")
        if col == 0:
            ax_hist.set_ylabel("Probability density")
        ax_hist.set_title(f"θ = 90° Compartments (MWF={float(dist['mwf'][0])*100:.1f}%)")
        ax_hist.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Figure 1. Bilayer-Resolved Magnetostatic Field Maps (θ = 90°, B₀ = 7 T) & Compartment Frequency Distributions",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = fig_dir / "fig1_geometry_fields.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig2_verification(data_dir: Path, fig_dir: Path) -> Path:
    """Fig 2: Analytical field match, sin²θ, free/restricted MSD, detailed balance, dry run."""
    d = np.load(data_dir / "verification" / "verification_data.npz")
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.2))

    # (0,0) Radial field cut vs Wharton & Bowtell analytical
    ax = axes[0, 0]
    ax.plot(d["field_r_cut_um"], d["field_prof_ana_ppm"], "k-", lw=2.0, label="Analytical (W&B 2012)")
    ax.plot(d["field_r_cut_um"][::4], d["field_prof_num_ppm"][::4], "o", ms=3.5, color=COL_THIN, label="Solver")
    ax.set_title("Hollow Cylinder Radial Profile (φ=0°, θ=90°)")
    ax.set_xlabel("Radius r (µm)")
    ax.set_ylabel("ΔB / B₀ (ppm)")
    ax.legend()

    # (0,1) sin^2(theta) scaling
    ax = axes[0, 1]
    sin2 = np.sin(np.deg2rad(d["field_thetas_deg"])) ** 2
    ax.plot(sin2, d["field_intra_vs_theta_ppm"], "o-", color=COL_HEALTHY, label="Intra-axonal")
    ax.plot(sin2, d["field_extra_vs_theta_ppm"], "s--", color=COL_SWOLLEN, label="Extra-axonal (r=1.8 µm)")
    ax.set_title("Orientation Scaling vs sin²θ")
    ax.set_xlabel("sin²θ")
    ax.set_ylabel("ΔB / B₀ (ppm)")
    ax.legend()

    # (0,2) Free & Restricted MSD
    ax = axes[0, 2]
    ax.plot(d["msd_cyl_t_ms"], d["msd_cyl_sim"], lw=2.0, color=COL_HEALTHY, label="Cylinder sim (R=0.8 µm)")
    ax.axhline(float(d["msd_cyl_plateau"][0]), ls="--", color=COL_THIN, lw=1.6, label="Exact plateau R²=0.64")
    ax.set_title("Restricted Cylinder Radial MSD")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("⟨Δr⊥²⟩ (µm²)")
    ax.legend()

    # (1,0) Detailed balance partitioning
    ax = axes[1, 0]
    t_db = d["db_t_ms"]
    eq = d["db_eq_targets"]
    labels = ["Intra", "Myelin Water", "Extra"]
    cols = [COL_HEALTHY, COL_THIN, COL_SWOLLEN]
    for i in range(3):
        ax.plot(t_db, d["db_frac_ts"][i], color=cols[i], lw=1.8, label=f"{labels[i]} (sim)")
        ax.axhline(eq[i], color=cols[i], ls=":", lw=1.3, label=f"{labels[i]} (eq)")
    ax.set_title("Detailed Balance Partitioning (Unequal D)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Water spin fraction")
    ax.legend(ncol=2, fontsize=7.5)

    # (1,1) Orientation-dependent FID dry run
    ax = axes[1, 1]
    t_d = d["dry_time_ms"]
    r2s = d["r2star_0_45_90"]
    ax.semilogy(t_d, np.maximum(d["fid_healthy_th0"], 1e-4), color="#3498db", lw=1.8, label=f"Healthy θ=0° (R₂*={r2s[0]:.1f} s⁻¹)")
    ax.semilogy(t_d, np.maximum(d["fid_healthy_th45"], 1e-4), color="#e67e22", lw=1.8, label=f"Healthy θ=45° (R₂*={r2s[1]:.1f} s⁻¹)")
    ax.semilogy(t_d, np.maximum(d["fid_healthy_th90"], 1e-4), color=COL_HEALTHY, lw=1.8, label=f"Healthy θ=90° (R₂*={r2s[2]:.1f} s⁻¹)")
    ax.set_title("Healthy WM Orientation FID Decay (7 T)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("|FID| (PD-normalized)")
    ax.set_ylim(0.05, 1.1)
    ax.legend()

    # (1,2) Qualitative dry run spectrum (Healthy vs Thin vs Swollen)
    ax = axes[1, 2]
    f = d["dry_freq_hz"]
    mf = np.abs(f) <= 120.0
    ax.plot(f[mf], d["spec_healthy_th90"][mf], color=COL_HEALTHY, lw=2.0, label="Healthy (90°)")
    ax.plot(f[mf], d["spec_demyelinated_thin_th90"][mf], color=COL_THIN, lw=1.8, ls="--", label="Thinned (90°)")
    ax.plot(f[mf], d["spec_demyelinated_swollen_th90"][mf], color=COL_SWOLLEN, lw=1.8, ls=":", label="Swollen (90°)")
    ax.set_title("Zero-Prep Baseline Spectra (θ=90°)")
    ax.set_xlabel("Frequency offset (Hz)")
    ax.set_ylabel("|S(f)| (PD-normalized)")
    ax.legend()

    fig.suptitle(
        "Figure 2. Phase 2 Independent Verification Suite: Analytical Benchmarks & Qualitative Myelin Signatures",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = fig_dir / "fig2_verification_benchmarks.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig3_ansatz_comparison(data_dir: Path, fig_dir: Path) -> Path:
    """Fig 3: Side-by-side ansatz comparison (FID, spectrum, runtime, L2 divergence)."""
    with (data_dir / "ansatz_comparison" / "summary.json").open("r", encoding="utf-8") as f:
        summ = json.load(f)
    arr = np.load(data_dir / "ansatz_comparison" / "ansatz_waveforms.npz")
    t = arr["time_ms"]
    freq = arr["freq_hz"]
    mf = np.abs(freq) <= 120.0

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    ans_style = [
        ("bilayer_resolved", "Ansatz 1: Bilayer-Resolved", COL_BILAYER, "-"),
        ("homogenized_sheath_mc", "Ansatz 2: Homogenized Sheath MC", COL_HOMOG, "--"),
        ("markov_effective_medium", "Ansatz 3: Markov Eff. Medium", COL_MARKOV, ":"),
    ]

    # Healthy FID (zero prep, 90 deg)
    ax = axes[0, 0]
    for key, label, col, ls in ans_style:
        y = np.abs(arr[f"{key}__th90__healthy__zero_prep_90__fid"])
        ax.plot(t, y, color=col, ls=ls, lw=1.9, label=label)
    ax.set_title("Healthy FID Decay (Zero-Prep 90°, θ=90°)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("|FID| (PD-normalized)")
    ax.legend()

    # Healthy spectrum (zero prep, 90 deg)
    ax = axes[0, 1]
    for key, label, col, ls in ans_style:
        y = np.abs(arr[f"{key}__th90__healthy__zero_prep_90__spec"])
        ax.plot(freq[mf], y[mf], color=col, ls=ls, lw=1.9, label=label)
    ax.set_title("Healthy NMR Spectrum (Zero-Prep 90°, θ=90°)")
    ax.set_xlabel("Frequency offset (Hz)")
    ax.set_ylabel("|S(f)| (PD-normalized)")
    ax.legend()

    # Runtime bar chart
    ax = axes[1, 0]
    names = [r["ansatz"].replace("_", "\n") for r in summ["matrix"]]
    times = [r["mean_diffusion_time_s"] for r in summ["matrix"]]
    bars = ax.bar(names, times, color=[COL_BILAYER, COL_HOMOG, COL_MARKOV], width=0.55)
    for b, tv in zip(bars, times):
        ax.text(b.get_x() + b.get_width() / 2, tv + 0.025 * max(times), f"{tv:.2f}s", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(times) * 1.20)
    ax.set_title("Mean Diffusion Runtime per Scenario")
    ax.set_ylabel("Wall-clock time (s)")

    # Divergence vs Ansatz 1
    ax = axes[1, 1]
    x = np.arange(len(summ["matrix"]))
    w = 0.27
    fid_d = [r["mean_fid_rel_l2_vs_bilayer"] * 100.0 for r in summ["matrix"]]
    spec_d = [r["mean_spec_rel_l2_vs_bilayer"] * 100.0 for r in summ["matrix"]]
    cj_d = [r["max_contrast_diff_vs_bilayer"] * 100.0 for r in summ["matrix"]]
    ax.bar(x - w, fid_d, width=w, color="#2980b9", label="Mean FID L₂ (%)")
    ax.bar(x, spec_d, width=w, color="#e67e22", label="Mean Spec L₂ (%)")
    ax.bar(x + w, cj_d, width=w, color="#16a085", label="Max |ΔContrast| (×100)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title("Divergence vs Bilayer-Resolved Reference")
    ax.set_ylabel("Divergence (%)")
    ax.legend()

    fig.suptitle(
        "Figure 3. Phase 3 Multi-Ansatz Feedback Cycle: Accuracy, Speed, and Divergence Matrix",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = fig_dir / "fig3_ansatz_comparison.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig4_pulse_waveforms(data_dir: Path, fig_dir: Path) -> Path:
    """Fig 4: Top discovered RF waveforms B1(t) + hardware utilization bars."""
    with (data_dir / "pulse_discovery" / "results.json").open("r", encoding="utf-8") as f:
        res = json.load(f)
    arr = np.load(data_dir / "pulse_discovery" / "waveforms_and_spectra.npz")
    cands = res["candidates"][:4]
    n_c = len(cands)

    fig, axes = plt.subplots(n_c, 2, figsize=(12.6, 2.8 * n_c), squeeze=False)
    for i, c in enumerate(cands):
        tag = c["tag"]
        wt = arr[f"{tag}__wf_t"]
        wre = arr[f"{tag}__wf_re"]
        wim = arr[f"{tag}__wf_im"]
        wabs = np.hypot(wre, wim)

        ax_w = axes[i, 0]
        ax_w.plot(wt, wre, lw=1.0, color=COL_HEALTHY, alpha=0.85, label="Re(B₁)")
        ax_w.plot(wt, wim, lw=1.0, color=COL_THIN, alpha=0.75, label="Im(B₁)")
        ax_w.plot(wt, wabs, lw=0.8, color="k", alpha=0.35, ls="--", label="|B₁|")
        ax_w.set_title(f"#{c['rank']} {c['name']}  |  J = {c['metrics']['J_composite']:.3f} ({c['gain_over_baseline']:.2f}× base)")
        ax_w.set_ylabel("B₁ (µT)")
        ax_w.set_ylim(-22, 22)
        if i == n_c - 1:
            ax_w.set_xlabel("Time (ms)")
        if i == 0:
            ax_w.legend(loc="upper right", ncol=3, fontsize=8)

        ax_h = axes[i, 1]
        hw = c["hardware"]
        metrics = ["Peak |B₁|\n/ 20 µT", "RF Energy\n/ 4.5 µT²·s", "Duration\n/ 100 ms"]
        vals = [hw["peak_util_frac"] * 100.0, hw["energy_util_frac"] * 100.0, hw["dur_util_frac"] * 100.0]
        cols = ["#27ae60" if v <= 100.0 else "#c0392b" for v in vals]
        bars = ax_h.barh(metrics, vals, color=cols, height=0.52)
        ax_h.axvline(100.0, color="k", ls="--", lw=1.2)
        ax_h.set_xlim(0, 118)
        for b, v in zip(bars, vals):
            ax_h.text(min(v + 2, 102), b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)
        ax_h.set_title("Hardware Cap Utilization (≤100% PASS)")
        if i == n_c - 1:
            ax_h.set_xlabel("% of hard cap")

    fig.suptitle(
        "Figure 4. Top Discovered Single-Shot RF Pulse Waveforms & Hardware Cap Audit",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = fig_dir / "fig4_pulse_waveforms.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig5_spectra_contrast(data_dir: Path, fig_dir: Path) -> Path:
    """Fig 5: PD-normalized FIDs and NMR spectra comparing baseline vs top 2 pulses."""
    with (data_dir / "pulse_discovery" / "results.json").open("r", encoding="utf-8") as f:
        res = json.load(f)
    arr = np.load(data_dir / "pulse_discovery" / "waveforms_and_spectra.npz")

    panels = [("baseline", f"Baseline: {res['baseline']['name']} (J={res['baseline']['metrics']['J_composite']:.3f})")]
    for c in res["candidates"][:2]:
        panels.append((c["tag"], f"#{c['rank']} {c['name']} (J={c['metrics']['J_composite']:.3f}, {c['gain_over_baseline']:.2f}×)"))

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6))
    for col, (tag, title) in enumerate(panels):
        t = arr[f"{tag}__healthy__t"]
        freq = arr[f"{tag}__healthy__f"]
        mf = np.abs(freq) <= 120.0

        ax_f = axes[0, col]
        ax_f.plot(t, np.abs(arr[f"{tag}__healthy__fid"]), color=COL_HEALTHY, lw=2.0, label="Healthy")
        ax_f.plot(t, np.abs(arr[f"{tag}__demyelinated_thin__fid"]), color=COL_THIN, lw=1.8, ls="--", label="Thinned")
        ax_f.plot(t, np.abs(arr[f"{tag}__demyelinated_swollen__fid"]), color=COL_SWOLLEN, lw=1.8, ls=":", label="Swollen")
        ax_f.set_title(title, fontsize=9.8)
        ax_f.set_xlabel("Time (ms)")
        if col == 0:
            ax_f.set_ylabel("|FID(t)| (PD-normalized)")
        ax_f.legend()

        ax_s = axes[1, col]
        ax_s.plot(freq[mf], np.abs(arr[f"{tag}__healthy__spec"])[mf], color=COL_HEALTHY, lw=2.0, label="Healthy")
        ax_s.plot(freq[mf], np.abs(arr[f"{tag}__demyelinated_thin__spec"])[mf], color=COL_THIN, lw=1.8, ls="--", label="Thinned")
        ax_s.plot(freq[mf], np.abs(arr[f"{tag}__demyelinated_swollen__spec"])[mf], color=COL_SWOLLEN, lw=1.8, ls=":", label="Swollen")
        ax_s.set_xlabel("Frequency offset (Hz)")
        if col == 0:
            ax_s.set_ylabel("|S(f)| (PD-normalized)")
        ax_s.legend()

    fig.suptitle(
        "Figure 5. Proton-Density-Normalized FIDs & NMR Spectra: Healthy vs Thinned vs Swollen Myelin (θ = 90°, 7 T)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = fig_dir / "fig5_spectra_contrast.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig6_robustness_gates(data_dir: Path, fig_dir: Path) -> Path:
    """Fig 6: Robustness comparison across Primary, Seed-Swap, 2x Convergence, and Cross-Ansatz."""
    with (data_dir / "pulse_discovery" / "results.json").open("r", encoding="utf-8") as f:
        res = json.load(f)
    cands = res["candidates"]
    base = res["baseline"]

    labels = ["Baseline\n(zero_prep)"] + [f"#{c['rank']}\n{c['family'].replace('_', ' ')}" for c in cands]
    j_prim = [base["metrics"]["J_composite"]] + [c["metrics"]["J_composite"] for c in cands]
    j_swap = [base["J_swap"]] + [c["gates"]["seed_swap"]["J_val"] for c in cands]
    j_conv = [base["J_conv"]] + [c["gates"]["convergence_2x_dt2"]["J_val"] for c in cands]
    j_c2 = [base["J_cross2"]] + [c["gates"]["cross_ansatz_homogenized"]["J_val"] for c in cands]
    j_c3 = [base["J_cross3"]] + [c["gates"]["cross_ansatz_markov_ref"]["J_val"] for c in cands]

    x = np.arange(len(labels))
    w = 0.16
    fig, ax = plt.subplots(figsize=(12.6, 5.4))
    ax.bar(x - 2 * w, j_prim, width=w, color=COL_BILAYER, label="Primary (bilayer)")
    ax.bar(x - 1 * w, j_swap, width=w, color="#2980b9", label="Gate 1: Seed-Swap")
    ax.bar(x, j_conv, width=w, color="#16a085", label="Gate 2: 2× Spins & Δt/2")
    ax.bar(x + 1 * w, j_c2, width=w, color=COL_HOMOG, label="Gate 3: Homogenized Sheath")
    ax.bar(x + 2 * w, j_c3, width=w, color=COL_MARKOV, label="Ref: Markov Eff. Medium")

    ax.axhline(res["two_shot_ref"]["metrics"]["J_composite"], ls="--", color="#34495e", lw=1.3,
               label=f"Two-shot ihMT ref (J={res['two_shot_ref']['metrics']['J_composite']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("PD-Normalized Composite Contrast Score J")
    ax.set_title("Figure 6. Anti-Overfitting Robustness Gates: Seed-Swap, Numerical Convergence, and Cross-Ansatz Validation")
    ax.legend(ncol=3, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    out = fig_dir / "fig6_robustness_gates.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_interactive_plotly_html(data_dir: Path) -> str:
    """Create interactive Plotly widget inspecting RF waveforms, FIDs, and NMR spectra."""
    with (data_dir / "pulse_discovery" / "results.json").open("r", encoding="utf-8") as f:
        res = json.load(f)
    arr = np.load(data_dir / "pulse_discovery" / "waveforms_and_spectra.npz")

    tags = [("baseline", "Baseline (zero_prep_90)")] + [
        (c["tag"], f"#{c['rank']} {c['name']} ({c['gain_over_baseline']:.2f}×)") for c in res["candidates"][:4]
    ]

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("RF Waveform B₁(t) [µT]", "PD-Normalized |FID(t)|", "PD-Normalized |Spectrum(f)|"),
        horizontal_spacing=0.07,
    )

    visibility_groups = []
    trace_idx = 0
    for ti, (tag, label) in enumerate(tags):
        vis = ti == 1 if len(tags) > 1 else True  # show top discovered pulse by default
        start = trace_idx
        wt = arr[f"{tag}__wf_t"]
        wre = arr[f"{tag}__wf_re"]
        wim = arr[f"{tag}__wf_im"]
        fig.add_trace(go.Scatter(x=wt, y=wre, mode="lines", name="Re(B₁)", line=dict(color=COL_HEALTHY, width=1.5), visible=vis), row=1, col=1)
        fig.add_trace(go.Scatter(x=wt, y=wim, mode="lines", name="Im(B₁)", line=dict(color=COL_THIN, width=1.2), visible=vis), row=1, col=1)
        trace_idx += 2

        t = arr[f"{tag}__healthy__t"]
        freq = arr[f"{tag}__healthy__f"]
        mf = np.abs(freq) <= 130.0
        for sc, slbl, col, dash in [
            ("healthy", "Healthy", COL_HEALTHY, "solid"),
            ("demyelinated_thin", "Thinned", COL_THIN, "dash"),
            ("demyelinated_swollen", "Swollen", COL_SWOLLEN, "dot"),
        ]:
            fig.add_trace(
                go.Scatter(
                    x=t, y=np.abs(arr[f"{tag}__{sc}__fid"]), mode="lines",
                    name=f"{slbl} FID", line=dict(color=col, width=2, dash=dash), visible=vis,
                ),
                row=1, col=2,
            )
            fig.add_trace(
                go.Scatter(
                    x=freq[mf], y=np.abs(arr[f"{tag}__{sc}__spec"])[mf], mode="lines",
                    name=f"{slbl} Spec", line=dict(color=col, width=2, dash=dash), visible=vis,
                ),
                row=1, col=3,
            )
            trace_idx += 2
        visibility_groups.append((label, start, trace_idx))

    buttons = []
    for label, s, e in visibility_groups:
        mask = [False] * trace_idx
        for k in range(s, e):
            mask[k] = True
        buttons.append(dict(label=label, method="update", args=[{"visible": mask}, {"title": f"Interactive Sequence Explorer — {label}"}]))

    fig.update_layout(
        title=f"Interactive Sequence Explorer — {tags[1][1] if len(tags) > 1 else tags[0][1]}",
        updatemenus=[dict(active=1 if len(tags) > 1 else 0, buttons=buttons, x=0.0, y=1.18, xanchor="left", yanchor="top")],
        height=440,
        template="plotly_white",
        legend=dict(orientation="h", y=-0.22),
        margin=dict(l=45, r=20, t=95, b=75),
    )
    fig.update_xaxes(title_text="Time (ms)", row=1, col=1)
    fig.update_xaxes(title_text="Time (ms)", row=1, col=2)
    fig.update_xaxes(title_text="Frequency offset (Hz)", row=1, col=3)
    fig.update_yaxes(title_text="B₁ (µT)", row=1, col=1)
    fig.update_yaxes(title_text="|FID|", row=1, col=2)
    fig.update_yaxes(title_text="|S(f)|", row=1, col=3)

    return fig.to_html(full_html=False, include_plotlyjs=True, config={"responsive": True})
