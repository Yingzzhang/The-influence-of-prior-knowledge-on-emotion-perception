# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _try_import_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "Arial"
    matplotlib.rcParams["font.sans-serif"] = ["Arial"]
    matplotlib.rcParams["font.size"] = 21
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["axes.titlesize"] = 28
    matplotlib.rcParams["axes.labelsize"] = 25
    matplotlib.rcParams["xtick.labelsize"] = 22
    matplotlib.rcParams["ytick.labelsize"] = 22
    matplotlib.rcParams["legend.fontsize"] = 22
    import matplotlib.pyplot as plt
    return plt


SWEEP_LABELS: dict[str, str] = {
    "cue_attention_scale": "attention_scale\n(attention-like at clear)",
    "cue_attention_beta": "attention_beta",
    "cue_lambda_scale": "lambda_scale\n(conceptual pull at high)",
    "cue_readout_scale": "readout_scale",
}

COLORS = {"None": "#2166AC", "Medium": "#B2182B", "High": "#4DAF4A"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--results_dir", type=str, default="")
    parser.add_argument("--report_json", type=str, default="")
    parser.add_argument("--per_run_json", type=str, default="")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    results_dir = (
        Path(args.results_dir).resolve()
        if str(args.results_dir).strip()
        else project_root / "results" / "phase2_model2_sweep"
    )
    report_json = (
        Path(args.report_json).resolve()
        if str(args.report_json).strip()
        else results_dir / "sweep_report.json"
    )
    per_run_json = (
        Path(args.per_run_json).resolve()
        if str(args.per_run_json).strip()
        else results_dir / "sweep_per_run.json"
    )

    if not report_json.exists():
        raise FileNotFoundError("Missing sweep_report.json. Run 06_phase2_model2_sweep.py first.")

    report: dict[str, Any] = json.loads(report_json.read_text(encoding="utf-8"))
    sweep_summary = report.get("sweep_summary", {})
    noise_labels = report.get("noise_labels", ["None", "Medium", "High"])
    default_config = report.get("default_config", {})

    per_run: list[dict[str, Any]] = []
    if per_run_json.exists():
        per_run = json.loads(per_run_json.read_text(encoding="utf-8"))
    run_lookup: dict[tuple[str, float], dict[str, Any]] = {}
    for r in per_run:
        pn = r.get("sweep_param", "")
        pv = float(r.get("param_value", 0))
        run_lookup[(pn, pv)] = {
            "cue_pass": bool(r.get("cue_main_effect_pass", False)),
            "noise_pass": bool(r.get("noise_main_effect_pass", False)),
            "pattern": str(r.get("pattern_label", "other")),
        }

    if not sweep_summary:
        raise ValueError("No sweep_summary found")

    plt = _try_import_matplotlib()
    plt.style.use("seaborn-v0_8-whitegrid")

    params = list(sweep_summary.keys())
    n = len(params)
    FS_T = 23
    FS_A = 21
    FS_H = 26

    param_info: dict[str, dict[str, Any]] = {}
    all_v_shape = 0
    all_total = 0

    for param_name in params:
        pd = sweep_summary[param_name]
        values = pd["values"]
        ef_none = pd["effects_None"]
        ef_med = pd["effects_Medium"]
        ef_high = pd["effects_High"]
        ucs = pd["u_contrast"]
        pats = pd["pattern_label"]

        v_vals = []
        no_v_vals = []
        best_balanced: dict[str, Any] | None = None
        best_score = -999.0
        worst_flat: dict[str, Any] | None = None
        worst_score = 999.0

        for i, v in enumerate(values):
            is_v = (pats[i] == "v_shape")
            none_ef = ef_none[i]
            high_ef = ef_high[i]
            med_ef = ef_med[i]
            uc = ucs[i]
            balance = high_ef - none_ef
            score = uc + 0.5 * balance

            if is_v:
                v_vals.append(v)
                if score > best_score:
                    best_score = score
                    best_balanced = {
                        "value": v, "none": none_ef, "medium": med_ef,
                        "high": high_ef, "u_contrast": uc, "balance": balance,
                    }
            else:
                no_v_vals.append(v)

            abs_uc = abs(uc)
            if abs_uc < worst_score:
                worst_score = abs_uc
                worst_flat = {
                    "value": v, "none": none_ef, "medium": med_ef,
                    "high": high_ef, "u_contrast": uc, "balance": balance,
                }

        if best_balanced is None and v_vals:
            _, best_balanced = max(
                ((ucs[i], {
                    "value": values[i], "none": ef_none[i], "medium": ef_med[i],
                    "high": ef_high[i], "u_contrast": ucs[i],
                    "balance": ef_high[i] - ef_none[i],
                }) for i, v in enumerate(values) if pats[i] == "v_shape"),
                key=lambda x: x[0],
            )

        param_info[param_name] = {
            "values": values,
            "effects": (ef_none, ef_med, ef_high),
            "ucs": ucs,
            "pats": pats,
            "v_vals": v_vals,
            "no_v_vals": no_v_vals,
            "best_balanced": best_balanced,
            "worst_flat": worst_flat,
            "total": len(values),
        }
        all_v_shape += len(v_vals)
        all_total += len(values)

    # ---------------------------------------------------------------
    # Figure 1: ablation range strips + U-contrast lines
    # ---------------------------------------------------------------
    fig, axes = plt.subplots(2, n, figsize=(4.6 * n, 8.6), dpi=220)
    if n == 1:
        axes = axes.reshape(2, 1)

    for ci, param_name in enumerate(params):
        info = param_info[param_name]
        values = info["values"]
        ef_none, ef_med, ef_high = info["effects"]
        ucs = info["ucs"]
        pats = info["pats"]
        dv = default_config.get(param_name)
        v_vals = info["v_vals"]

        # ---- Row 1: ablation strip ----
        ax1 = axes[0, ci]
        y_center = 0.0
        if v_vals:
            ax1.axvspan(min(v_vals), max(v_vals), alpha=0.12, color="#2E7D32", zorder=0)

        for i, v in enumerate(values):
            if pats[i] == "v_shape":
                color = "#2E7D32"; marker = "s"; size = 72
            else:
                color = "#999999"; marker = "o"; size = 48
            ax1.scatter(v, y_center, color=color, marker=marker, s=size,
                        zorder=5, edgecolors="white", linewidths=0.5)

        ax1.set_ylim(-1, 1)
        ax1.set_yticks([])
        ax1.set_xlabel(SWEEP_LABELS.get(param_name, param_name), fontsize=FS_T - 0.5)
        ax1.tick_params(labelsize=FS_A - 1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.spines["left"].set_visible(False)
        rate_text = f"V: {len(v_vals)}/{info['total']}"
        ax1.text(0.98, 0.85, rate_text, transform=ax1.transAxes,
                 fontsize=FS_A, ha="right", va="top",
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.85))

        # ---- Row 2: U-contrast ----
        ax2 = axes[1, ci]
        ax2.plot(values, ucs, marker="D", color="#5E3C99", linewidth=2.3,
                 markersize=7, label="U-contrast", zorder=4)
        ax2.plot(values, ef_none, marker=".", color=COLORS["None"],
                 linewidth=0.8, markersize=3, alpha=0.5, zorder=2)
        ax2.plot(values, ef_med, marker=".", color=COLORS["Medium"],
                 linewidth=0.8, markersize=3, alpha=0.5, zorder=2)
        ax2.plot(values, ef_high, marker=".", color=COLORS["High"],
                 linewidth=0.8, markersize=3, alpha=0.5, zorder=2)
        ax2.axhline(0.0, color="black", linewidth=0.6, alpha=0.4)
        if dv is not None:
            ax2.axvline(dv, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)
        if v_vals:
            ax2.axvspan(min(v_vals), max(v_vals), alpha=0.08, color="#2E7D32", zorder=0)

        for i, v in enumerate(values):
            if pats[i] == "v_shape":
                lbl, clr = "V", "#2E7D32"
            else:
                lbl, clr = "", "#AAAAAA"
            if lbl:
                ax2.annotate(lbl, (v, ucs[i]), textcoords="offset points",
                            xytext=(0, 6), ha="center", fontsize=FS_A,
                            color=clr, fontweight="bold")

        ax2.set_xlabel(SWEEP_LABELS.get(param_name, param_name), fontsize=FS_T)
        if ci == 0:
            ax2.set_ylabel("U-contrast\n(+ effects, faint)", fontsize=FS_T)
        ax2.tick_params(labelsize=FS_T - 1)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    summary_text = (
        "green sq = V-shape   gray o = other   |   "
        "Global V rate: {}/{} = {:.0f}%"
    ).format(all_v_shape, all_total, 100.0 * all_v_shape / max(1, all_total))
    fig.text(0.5, 0.005, summary_text, ha="center", fontsize=FS_A + 0.5,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.9))

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    out1 = results_dir / "sweep_ablation.png"
    fig.savefig(out1, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    for ext in ["jpg", "tiff"]:
        fig.savefig(out1.with_suffix("." + ext), bbox_inches="tight", facecolor="white")
    print("Wrote: {}".format(out1))

    # ---------------------------------------------------------------
    # Figure 2: Ablation extremes - best V vs worst flat
    # ---------------------------------------------------------------
    fig2, axes2 = plt.subplots(1, n, figsize=(4.5 * n, 5.1), dpi=220)
    if n == 1:
        axes2 = [axes2]

    pnames_short = ["attention\nscale", "attention\nbeta", "lambda\nscale", "readout\nscale"]

    for ci, param_name in enumerate(params):
        info = param_info[param_name]
        best = info["best_balanced"]
        worst = info["worst_flat"]
        ax = axes2[ci]
        x_positions = [0, 1, 2]
        xt_labels = noise_labels

        if best:
            ax.plot(x_positions, [best["none"], best["medium"], best["high"]],
                    marker="o", color="#2E7D32", linewidth=2.2, markersize=8,
                    label=f"Best V ({best['value']})", zorder=5)
        if worst:
            ax.plot(x_positions, [worst["none"], worst["medium"], worst["high"]],
                    marker="s", color="#B2182B", linewidth=1.8, markersize=7,
                    linestyle="--",
                    label=f"Worst/flat ({worst['value']})", zorder=4)

        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.4)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(xt_labels, fontsize=FS_T)
        ax.set_title(pnames_short[ci] if ci < len(pnames_short) else param_name, fontsize=FS_H)
        ax.tick_params(labelsize=FS_T - 1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ci == 0:
            ax.set_ylabel("Conceptual Effect", fontsize=FS_T + 1)
        ax.legend(frameon=False, fontsize=FS_A, loc="best")

    fig2.tight_layout()
    out2 = results_dir / "sweep_ablation_extremes.png"
    fig2.savefig(out2, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    for ext in ["jpg", "tiff"]:
        fig2.savefig(out2.with_suffix("." + ext), bbox_inches="tight", facecolor="white")
    print("Wrote: {}".format(out2))

    # ---------------------------------------------------------------
    # Figure 3: V-shape rate stacked bar
    # ---------------------------------------------------------------
    fig3, ax_bar = plt.subplots(figsize=(8.8, 3.4), dpi=220)
    rates = []
    for param_name in params:
        info = param_info[param_name]
        rates.append((len(info["v_vals"]), info["total"] - len(info["v_vals"])))

    left = [0] * n
    labels = ["V-shape", "other"]
    bar_colors = ["#4DAF4A", "#DDDDDD"]
    for j in range(2):
        vals = [rates[i][j] for i in range(n)]
        ax_bar.barh(range(n), vals, left=left, color=bar_colors[j],
                    edgecolor="white", linewidth=0.5, label=labels[j], height=0.55)
        for i in range(n):
            if vals[i] > 0:
                ax_bar.text(left[i] + vals[i] / 2, i, str(vals[i]),
                           ha="center", va="center", fontsize=FS_T, fontweight="bold")
            left[i] += vals[i]
    ax_bar.set_yticks(range(n))
    ax_bar.set_yticklabels(["attention_scale", "attention_beta", "lambda_scale", "readout_scale"],
                           fontsize=FS_T)
    ax_bar.set_xlim(0, max(left) + 0.5)
    ax_bar.legend(frameon=False, fontsize=FS_T - 1, loc="lower right", ncol=2)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.set_xlabel("Number of sweep points", fontsize=FS_T + 1)
    fig3.tight_layout()
    out3 = results_dir / "sweep_vshape_rate.png"
    fig3.savefig(out3, bbox_inches="tight", facecolor="white")
    plt.close(fig3)
    for ext in ["jpg", "tiff"]:
        fig3.savefig(out3.with_suffix("." + ext), bbox_inches="tight", facecolor="white")
    print("Wrote: {}".format(out3))

    # ---------------------------------------------------------------
    # Figure 4: V-shape vs other pie chart (all sweep runs pooled)
    # ---------------------------------------------------------------
    fig4, ax4 = plt.subplots(figsize=(6.3, 5.6), dpi=220)
    pie_labels = ["V-shape", "Other"]
    pie_sizes = [all_v_shape, all_total - all_v_shape]
    pie_colors = ["#2166AC", "#999999"]
    explode = (0.05, 0.02)
    wedges, texts, autotexts = ax4.pie(
        pie_sizes, labels=pie_labels, autopct="%1.0f%%", startangle=90,
        colors=pie_colors, explode=explode, textprops={"fontsize": FS_T},
    )
    for at in autotexts:
        at.set_fontweight("bold"); at.set_fontsize(FS_H)
    ax4.set_title("Model 2 Sweep Pattern Distribution", fontsize=FS_H, fontweight="bold")
    fig4.tight_layout()
    out4 = results_dir / "sweep_pattern_pie.png"
    fig4.savefig(out4, bbox_inches="tight", facecolor="white")
    plt.close(fig4)
    for ext in ["jpg", "tiff"]:
        fig4.savefig(out4.with_suffix("." + ext), bbox_inches="tight", facecolor="white")
    print("Wrote: {}".format(out4))

    # ---------------------------------------------------------------
    # Figure 5: Pooled accuracy (SEM across all sweep runs)
    # ---------------------------------------------------------------
    acc_pool = {}
    eff_pool = {}

    NLS = noise_labels
    for mode in ["intrinsic", "emotion_cue"]:
        for nl in NLS:
            vals = []
            for r in per_run:
                d = r.get("accuracy", {})
                if isinstance(d, dict) and (mode + "|" + nl) in d:
                    vals.append(float(d[mode + "|" + nl]))
            n = len(vals)
            mean = float("nan") if n == 0 else float(sum(vals) / n)
            sem = 0.0
            if n > 1:
                std = 0.0
                for v in vals:
                    std += (v - mean) ** 2
                std = (std / (n - 1)) ** 0.5
                sem = std / (n ** 0.5)
            acc_pool[(mode, nl)] = {"mean": mean, "sem": sem, "n": n}

    for nl in NLS:
        vals = []
        for r in per_run:
            d = r.get("conceptual_effect", {})
            if isinstance(d, dict) and nl in d:
                vals.append(float(d[nl]))
        n = len(vals)
        mean = float("nan") if n == 0 else float(sum(vals) / n)
        sem = 0.0
        if n > 1:
            std = 0.0
            for v in vals:
                std += (v - mean) ** 2
            std = (std / (n - 1)) ** 0.5
            sem = std / (n ** 0.5)
        eff_pool[nl] = {"mean": mean, "sem": sem, "n": n}

    C_INTR2 = "#2166AC"
    C_CUE2 = "#B2182B"
    C_EFF2 = "#1B7837"

    x = np.arange(len(NLS), dtype=np.float64)
    xt_clean = NLS
    MS = 11
    LW = 3.0
    CS = 7
    EW = 2.2
    FS_L = 27
    FS_T2 = 24
    FS_G = 23
    FS_A2 = 21

    # -- accuracy panel --
    fig5, ax_acc = plt.subplots(figsize=(7.4, 5.6), dpi=220)
    for mode, label, color in [("intrinsic", "Intrinsic", C_INTR2), ("emotion_cue", "Emotion Cue", C_CUE2)]:
        means = [float(acc_pool[(mode, nl)]["mean"]) for nl in NLS]
        sems = [float(acc_pool[(mode, nl)]["sem"]) for nl in NLS]
        ax_acc.plot(x, means, marker="o", markersize=MS, linewidth=LW, color=color, label=label)
        ax_acc.errorbar(x, means, yerr=sems, fmt="none", ecolor=color,
                        elinewidth=EW, capsize=CS, alpha=0.9)
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(xt_clean, fontsize=FS_T2)
    ax_acc.set_ylim(0.0, 1.0)
    ax_acc.set_xlabel("Noise Level", fontsize=FS_L)
    ax_acc.set_ylabel("Accuracy", fontsize=FS_L)
    ax_acc.tick_params(labelsize=FS_T2)
    ax_acc.legend(frameon=True, fontsize=FS_G, loc="upper right",
                  fancybox=False, edgecolor="#cccccc")
    ax_acc.spines["top"].set_visible(False)
    ax_acc.spines["right"].set_visible(False)
    fig5.tight_layout()
    out5 = results_dir / "sweep_pooled_accuracy.png"
    fig5.savefig(out5, bbox_inches="tight", facecolor="white")
    plt.close(fig5)
    for ext in ["jpg", "tiff"]:
        fig5.savefig(out5.with_suffix("." + ext), bbox_inches="tight", facecolor="white")
    print("Wrote: {}".format(out5))

    # ---------------------------------------------------------------
    # Figure 6: Pooled conceptual effect (SEM across all sweep runs)
    # ---------------------------------------------------------------
    fig6, ax_eff = plt.subplots(figsize=(7.4, 5.6), dpi=220)
    eff_m = [float(eff_pool[nl]["mean"]) for nl in NLS]
    eff_s = [float(eff_pool[nl]["sem"]) for nl in NLS]
    ax_eff.axhline(0.0, color="#555555", linewidth=1.4, alpha=0.8, zorder=1)
    ax_eff.plot(x, eff_m, marker="D", markersize=MS, linewidth=LW, color=C_EFF2, zorder=3)
    ax_eff.errorbar(x, eff_m, yerr=eff_s, fmt="none", ecolor=C_EFF2,
                    elinewidth=EW, capsize=CS, alpha=0.9, zorder=3)
    ax_eff.set_xticks(x)
    ax_eff.set_xticklabels(xt_clean, fontsize=FS_T2)
    ax_eff.set_xlabel("Noise Level", fontsize=FS_L)
    ax_eff.set_ylabel("Conceptual Effect\n(Emotion Cue \u2212 Intrinsic)", fontsize=FS_L)
    ax_eff.tick_params(labelsize=FS_T2)
    ax_eff.spines["top"].set_visible(False)
    ax_eff.spines["right"].set_visible(False)
    yl, yh = ax_eff.get_ylim()
    ax_eff.set_ylim(min(yl, -0.04), yh + 0.04)
    fig6.tight_layout()
    out6 = results_dir / "sweep_pooled_conceptual_effect.png"
    fig6.savefig(out6, bbox_inches="tight", facecolor="white")
    plt.close(fig6)
    for ext in ["jpg", "tiff"]:
        fig6.savefig(out6.with_suffix("." + ext), bbox_inches="tight", facecolor="white")
    print("Wrote: {}".format(out6))

    # ---------------------------------------------------------------
    # Save pooled summary CSV
    # ---------------------------------------------------------------
    pool_csv = results_dir / "sweep_pooled_summary.csv"
    with pool_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "mode", "noise_level", "mean", "sem", "n_runs"])
        for mode in ["intrinsic", "emotion_cue"]:
            for nl in NLS:
                d = acc_pool[(mode, nl)]
                w.writerow(["accuracy", mode, nl, d["mean"], d["sem"], d["n"]])
        for nl in NLS:
            d = eff_pool[nl]
            w.writerow(["conceptual_effect", "emotion-intrinsic", nl, d["mean"], d["sem"], d["n"]])
    print("Wrote: {}".format(pool_csv))

    # ---------------------------------------------------------------
    # Console summary table
    # ---------------------------------------------------------------
    print("\n" + "=" * 72)
    print("V-SHAPE ABLATION SUMMARY")
    print("=" * 72)
    for param_name in params:
        info = param_info[param_name]
        vv = info["v_vals"]
        nv = info["no_v_vals"]
        best = info["best_balanced"]
        print(f"\n--- {param_name} ---")
        print(f"  V-shape region: {vv if vv else 'none'}")
        print(f"  No-V region: {nv if nv else 'none'}")
        if best:
            print(f"  Best balanced V: val={best['value']} "
                  f"effects=({best['none']:.4f}, {best['medium']:.4f}, {best['high']:.4f}) "
                  f"U-contrast={best['u_contrast']:.4f} balance={best['balance']:.4f}")
    print(f"\nGlobal V-shape rate: {all_v_shape}/{all_total} = {100*all_v_shape/max(1,all_total):.0f}%")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

