# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _noise_order() -> list[str]:
    return ["None", "Medium", "High"]


def _mean_sem(values: list[float]) -> tuple[float, float, int]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(np.mean(arr))
    if n == 1:
        return mean, 0.0, 1
    sem = float(np.std(arr, ddof=1) / math.sqrt(n))
    return mean, sem, n


def _read_rows(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def _as_float(row: dict[str, Any], key: str) -> float:
    return float(row[key])


def _as_bool(row: dict[str, Any], key: str) -> bool:
    return str(row.get(key, "")).strip().lower() == "true"


def _read_summary_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--results_dir", type=str, default="")
    parser.add_argument("--samples_csv", type=str, default="")
    parser.add_argument("--summary_json", type=str, default="")
    parser.add_argument("--filter_accuracy_range_pass", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--control_label", type=str, default="Control")
    parser.add_argument("--emotion_label", type=str, default="Emotion")
    parser.add_argument("--show_cutoff_in_xtick", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    results_dir = (
        Path(args.results_dir).resolve()
        if str(args.results_dir).strip()
        else project_root / "results" / "phase2_model1_random_sampling"
    )
    samples_csv = (
        Path(args.samples_csv).resolve()
        if str(args.samples_csv).strip()
        else results_dir / "model1_random_samples.csv"
    )
    summary_json = (
        Path(args.summary_json).resolve()
        if str(args.summary_json).strip()
        else results_dir / "model1_random_summary.json"
    )
    if not samples_csv.exists():
        raise FileNotFoundError(f"Missing model1 samples csv: {samples_csv}")

    rows = _read_rows(samples_csv)
    if not rows:
        raise ValueError(f"No rows found in {samples_csv}")

    if bool(args.filter_accuracy_range_pass):
        used_rows = [row for row in rows if _as_bool(row, "accuracy_range_pass")]
    else:
        used_rows = list(rows)
    if not used_rows:
        raise ValueError("No rows remain after filtering by accuracy_range_pass")

    summary = _read_summary_json(summary_json)
    noise_levels = list(summary.get("noise_labels") or _noise_order())
    cutoff_cycles = [float(v) for v in (summary.get("cutoff_cycles") or [0.0, 24.0, 8.0])]
    if len(noise_levels) != 3:
        noise_levels = _noise_order()
    if len(cutoff_cycles) != 3:
        cutoff_cycles = [0.0, 24.0, 8.0]
    x_tick_labels = list(noise_levels)
    if bool(args.show_cutoff_in_xtick):
        x_tick_labels = [
            f"{label}\n({cutoff:g})" for label, cutoff in zip(noise_levels, cutoff_cycles)
        ]
    acc_keys = {
        "intrinsic": {
            "None": "acc_intrinsic_none",
            "Medium": "acc_intrinsic_medium",
            "High": "acc_intrinsic_high",
        },
        "emotion_cue": {
            "None": "acc_emotion_none",
            "Medium": "acc_emotion_medium",
            "High": "acc_emotion_high",
        },
    }
    effect_keys = {
        "None": "effect_none",
        "Medium": "effect_medium",
        "High": "effect_high",
    }

    accuracy_summary_rows: list[list[Any]] = []
    effect_summary_rows: list[list[Any]] = []
    accuracy_stats: dict[tuple[str, str], dict[str, Any]] = {}
    effect_stats: dict[str, dict[str, Any]] = {}

    for mode in ["intrinsic", "emotion_cue"]:
        for noise in noise_levels:
            vals = [_as_float(row, acc_keys[mode][noise]) for row in used_rows]
            mean, sem, n = _mean_sem(vals)
            accuracy_stats[(mode, noise)] = {"mean": mean, "sem": sem, "n": n}
            accuracy_summary_rows.append([mode, noise, mean, sem, n])

    for noise in noise_levels:
        vals = [_as_float(row, effect_keys[noise]) for row in used_rows]
        mean, sem, n = _mean_sem(vals)
        effect_stats[noise] = {"mean": mean, "sem": sem, "n": n}
        effect_summary_rows.append([noise, mean, sem, n])

    # --- count pattern distribution for pie chart ---
    pattern_counter = Counter()
    for row in used_rows:
        lbl = str(row.get("pattern_label", "other"))
        pattern_counter[lbl] += 1

    plt = _try_import_matplotlib()
    plt.style.use("seaborn-v0_8-whitegrid")
    x = np.arange(len(noise_levels), dtype=np.float64)
    xt_clean = noise_levels

    C_INTR = "#2166AC"
    C_CUE = "#B2182B"
    C_EFF = "#1B7837"
    MS = 11
    LW = 3.0
    CS = 7
    EW = 2.2
    FS_L = 27
    FS_T = 24
    FS_G = 23
    FS_A = 21

    # -- accuracy panel --
    fig1, ax1 = plt.subplots(figsize=(7.4, 5.6), dpi=220)
    for mode, label, color in [
        ("intrinsic", str(args.control_label), C_INTR),
        ("emotion_cue", str(args.emotion_label), C_CUE),
    ]:
        m = [float(accuracy_stats[(mode, n)]["mean"]) for n in noise_levels]
        s = [float(accuracy_stats[(mode, n)]["sem"]) for n in noise_levels]
        ax1.plot(x, m, marker="o", markersize=MS, linewidth=LW, color=color, label=label)
        ax1.errorbar(x, m, yerr=s, fmt="none", ecolor=color,
                     elinewidth=EW, capsize=CS, alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xt_clean, fontsize=FS_T)
    ax1.set_ylim(0.30, 0.82)
    ax1.set_xlabel("Noise Level", fontsize=FS_L)
    ax1.set_ylabel("Accuracy", fontsize=FS_L)
    ax1.tick_params(labelsize=FS_T)
    ax1.legend(frameon=True, fontsize=FS_G, loc="upper right",
               fancybox=False, edgecolor="#cccccc")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    y1l, y1h = ax1.get_ylim()
    ax1.set_ylim(y1l, y1h + 0.04)
    fig1.tight_layout()

    # -- effect panel --
    fig2, ax2 = plt.subplots(figsize=(7.4, 5.6), dpi=220)
    em = [float(effect_stats[n]["mean"]) for n in noise_levels]
    es = [float(effect_stats[n]["sem"]) for n in noise_levels]
    ax2.axhline(0.0, color="#555555", linewidth=1.4, alpha=0.8, zorder=1)
    ax2.plot(x, em, marker="D", markersize=MS, linewidth=LW, color=C_EFF, zorder=3)
    ax2.errorbar(x, em, yerr=es, fmt="none", ecolor=C_EFF,
                 elinewidth=EW, capsize=CS, alpha=0.9, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xt_clean, fontsize=FS_T)
    ax2.set_xlabel("Noise Level", fontsize=FS_L)
    ax2.set_ylabel("Conceptual Effect\n(Emotion Cue \u2212 Intrinsic)", fontsize=FS_L)
    ax2.tick_params(labelsize=FS_T)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    y2l, y2h = ax2.get_ylim()
    ax2.set_ylim(min(y2l, -0.04), y2h + 0.04)
    fig2.tight_layout()

    out_acc_png = results_dir / "model1_random_accuracy_plot.png"
    out_eff_png = results_dir / "model1_random_conceptual_effect_plot.png"
    out_acc_jpg = results_dir / "model1_random_accuracy_plot.jpg"
    out_acc_tiff = results_dir / "model1_random_accuracy_plot.tiff"
    fig1.savefig(out_acc_png, bbox_inches="tight", facecolor="white")
    fig1.savefig(out_acc_jpg, bbox_inches="tight", facecolor="white")
    fig1.savefig(out_acc_tiff, bbox_inches="tight", facecolor="white")
    out_eff_jpg = results_dir / "model1_random_conceptual_effect_plot.jpg"
    out_eff_tiff = results_dir / "model1_random_conceptual_effect_plot.tiff"
    fig2.savefig(out_eff_png, bbox_inches="tight", facecolor="white")
    fig2.savefig(out_eff_jpg, bbox_inches="tight", facecolor="white")
    fig2.savefig(out_eff_tiff, bbox_inches="tight", facecolor="white")
    plt.close(fig1)
    plt.close(fig2)

    # -- pattern distribution pie chart --
    fig3, ax3 = plt.subplots(figsize=(6.3, 5.6), dpi=220)
    pie_order = [("linear_increase", "Linear Increase", "#B2182B"),
                 ("v_shape", "V-shape", "#2166AC"),
                 ("other", "Other", "#999999")]
    sizes = [pattern_counter.get(k, 0) for k, _, _ in pie_order]
    labels = [label for _, label, _ in pie_order]
    colors = [c for _, _, c in pie_order]
    explode = (0.02, 0.05, 0.02)
    wedges, texts, autotexts = ax3.pie(
        sizes, labels=labels, autopct="%1.0f%%", startangle=90,
        colors=colors, explode=explode, textprops={"fontsize": FS_G},
    )
    for at in autotexts:
        at.set_fontweight("bold")
        at.set_fontsize(FS_L)
    ax3.set_title("Model 1 Pattern Distribution", fontsize=FS_L, fontweight="bold")
    fig3.tight_layout()
    out_pie_png = results_dir / "model1_random_pattern_pie.png"
    out_pie_jpg = results_dir / "model1_random_pattern_pie.jpg"
    out_pie_tiff = results_dir / "model1_random_pattern_pie.tiff"
    fig3.savefig(out_pie_png, bbox_inches="tight", facecolor="white")
    fig3.savefig(out_pie_jpg, bbox_inches="tight", facecolor="white")
    fig3.savefig(out_pie_tiff, bbox_inches="tight", facecolor="white")
    plt.close(fig3)

    out_summary_csv = results_dir / "model1_random_plot_summary.csv"
    with out_summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["section", "mode", "noise_level", "mean", "sem", "n_samples"])
        for row in accuracy_summary_rows:
            writer.writerow(["accuracy", row[0], row[1], row[2], row[3], row[4]])
        for row in effect_summary_rows:
            writer.writerow(["conceptual_effect", "emotion-control", row[0], row[1], row[2], row[3]])

    out_report_json = results_dir / "model1_random_plot_report.json"
    report = {
        "timestamp_utc": _utc_now_iso(),
        "inputs": {
            "samples_csv": samples_csv.as_posix(),
            "summary_json": summary_json.as_posix(),
            "filter_accuracy_range_pass": bool(args.filter_accuracy_range_pass),
            "n_total_samples": int(len(rows)),
            "n_used_samples": int(len(used_rows)),
            "noise_labels": noise_levels,
            "cutoff_cycles": cutoff_cycles,
        },
        "outputs": {
            "accuracy_png": out_acc_png.as_posix(),
            "conceptual_effect_png": out_eff_png.as_posix(),
            "pattern_pie_png": out_pie_png.as_posix(),
            "summary_csv": out_summary_csv.as_posix(),
            "report_json": out_report_json.as_posix(),
        },
        "results": {
            "accuracy": {
                f"{mode}|{noise}": accuracy_stats[(mode, noise)]
                for mode in ["intrinsic", "emotion_cue"]
                for noise in noise_levels
            },
            "conceptual_effect": effect_stats,
            "pattern_distribution": dict(pattern_counter),
        },
    }
    out_report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote: {out_acc_png}")
    print(f"Wrote: {out_eff_png}")
    print(f"Wrote: {out_pie_png}")
    print(f"Wrote: {out_summary_csv}")
    print(f"Wrote: {out_report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
