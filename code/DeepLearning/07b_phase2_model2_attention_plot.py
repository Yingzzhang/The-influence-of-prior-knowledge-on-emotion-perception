# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


def _read_summary_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def _read_report_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _value_from_summary(rows: list[dict[str, Any]], section: str, mode: str, noise_label: str) -> float:
    for row in rows:
        if (
            str(row.get("section")) == str(section)
            and str(row.get("mode")) == str(mode)
            and str(row.get("noise_label")) == str(noise_label)
        ):
            return float(row["value"])
    raise KeyError(f"Missing row for section={section}, mode={mode}, noise_label={noise_label}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--results_dir", type=str, default="")
    parser.add_argument("--summary_csv", type=str, default="")
    parser.add_argument("--report_json", type=str, default="")
    parser.add_argument("--control_label", type=str, default="Intrinsic")
    parser.add_argument("--emotion_label", type=str, default="Emotion Cue")
    parser.add_argument("--show_cutoff_in_xtick", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    results_dir = (
        Path(args.results_dir).resolve()
        if str(args.results_dir).strip()
        else project_root / "results" / "phase2_model2_attention"
    )
    summary_csv = (
        Path(args.summary_csv).resolve()
        if str(args.summary_csv).strip()
        else results_dir / "phase2_model2_attention_summary.csv"
    )
    report_json = (
        Path(args.report_json).resolve()
        if str(args.report_json).strip()
        else results_dir / "phase2_model2_attention_report.json"
    )
    if not summary_csv.exists():
        raise FileNotFoundError(f"Missing model2 summary csv: {summary_csv}")
    if not report_json.exists():
        raise FileNotFoundError(f"Missing model2 report json: {report_json}")

    rows = _read_summary_csv(summary_csv)
    report = _read_report_json(report_json)
    noise_labels = list(report.get("noise_labels") or ["None", "Medium", "High"])
    cutoff_cycles = [float(v) for v in (report.get("cutoff_cycles") or [0.0, 16.0, 6.0])]
    xt_clean = noise_labels
    if bool(args.show_cutoff_in_xtick):
        xt_clean = [f"{label}\n({cutoff:g})" for label, cutoff in zip(noise_labels, cutoff_cycles)]

    intrinsic_values = [_value_from_summary(rows, "accuracy", "intrinsic", n) for n in noise_labels]
    emotion_values = [_value_from_summary(rows, "accuracy", "emotion_cue", n) for n in noise_labels]
    effect_values = [
        _value_from_summary(rows, "conceptual_effect", "emotion-minus-intrinsic", n)
        for n in noise_labels
    ]

    plt = _try_import_matplotlib()
    plt.style.use("seaborn-v0_8-whitegrid")
    x = list(range(len(noise_labels)))

    C_INTR = "#2166AC"
    C_CUE = "#B2182B"
    C_EFF = "#1B7837"
    MS = 11
    LW = 3.0
    FS_L = 27
    FS_T = 24
    FS_G = 23
    FS_A = 21

    fig1, ax1 = plt.subplots(figsize=(7.4, 5.6), dpi=220)
    ax1.plot(x, intrinsic_values, marker="o", markersize=MS, linewidth=LW,
             color=C_INTR, label=str(args.control_label))
    ax1.plot(x, emotion_values, marker="o", markersize=MS, linewidth=LW,
             color=C_CUE, label=str(args.emotion_label))
    ax1.set_xticks(x)
    ax1.set_xticklabels(xt_clean, fontsize=FS_T)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Noise Level", fontsize=FS_L)
    ax1.set_ylabel("Accuracy", fontsize=FS_L)
    ax1.tick_params(labelsize=FS_T)
    ax1.legend(frameon=True, fontsize=FS_G, loc="upper right",
               fancybox=False, edgecolor="#cccccc")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    fig1.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(7.4, 5.6), dpi=220)
    ax2.axhline(0.0, color="#555555", linewidth=1.4, alpha=0.8, zorder=1)
    ax2.plot(x, effect_values, marker="D", markersize=MS, linewidth=LW,
             color=C_EFF, zorder=3)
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

    out_acc_png = results_dir / "phase2_model2_attention_accuracy_plot.png"
    out_eff_png = results_dir / "phase2_model2_attention_conceptual_effect_plot.png"
    out_acc_jpg = results_dir / "phase2_model2_attention_accuracy_plot.jpg"
    out_acc_tiff = results_dir / "phase2_model2_attention_accuracy_plot.tiff"
    fig1.savefig(out_acc_png, bbox_inches="tight", facecolor="white")
    fig1.savefig(out_acc_jpg, bbox_inches="tight", facecolor="white")
    fig1.savefig(out_acc_tiff, bbox_inches="tight", facecolor="white")
    out_eff_jpg = results_dir / "phase2_model2_attention_conceptual_effect_plot.jpg"
    out_eff_tiff = results_dir / "phase2_model2_attention_conceptual_effect_plot.tiff"
    fig2.savefig(out_eff_png, bbox_inches="tight", facecolor="white")
    fig2.savefig(out_eff_jpg, bbox_inches="tight", facecolor="white")
    fig2.savefig(out_eff_tiff, bbox_inches="tight", facecolor="white")
    plt.close(fig1)
    plt.close(fig2)

    out_summary_csv_path = results_dir / "phase2_model2_attention_plot_summary.csv"
    with out_summary_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["section", "mode", "noise_label", "cutoff_cycles", "value"])
        for n, c, v in zip(noise_labels, cutoff_cycles, intrinsic_values):
            writer.writerow(["accuracy", "intrinsic", n, c, v])
        for n, c, v in zip(noise_labels, cutoff_cycles, emotion_values):
            writer.writerow(["accuracy", "emotion_cue", n, c, v])
        for n, c, v in zip(noise_labels, cutoff_cycles, effect_values):
            writer.writerow(["conceptual_effect", "emotion-minus-intrinsic", n, c, v])

    out_plot_report = results_dir / "phase2_model2_attention_plot_report.json"
    plot_report = {
        "timestamp_utc": _utc_now_iso(),
        "inputs": {
            "summary_csv": summary_csv.as_posix(),
            "report_json": report_json.as_posix(),
            "noise_labels": noise_labels,
            "cutoff_cycles": cutoff_cycles,
        },
        "outputs": {
            "accuracy_png": out_acc_png.as_posix(),
            "conceptual_effect_png": out_eff_png.as_posix(),
            "summary_csv": out_summary_csv_path.as_posix(),
            "report_json": out_plot_report.as_posix(),
        },
        "results": {
            "accuracy": {
                f"intrinsic|{n}": v for n, v in zip(noise_labels, intrinsic_values)
            } | {
                f"emotion_cue|{n}": v for n, v in zip(noise_labels, emotion_values)
            },
            "conceptual_effect": dict(zip(noise_labels, effect_values)),
            "checks": dict(report.get("checks") or {}),
        },
    }
    out_plot_report.write_text(json.dumps(plot_report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote: {out_acc_png}")
    print(f"Wrote: {out_eff_png}")
    print(f"Wrote: {out_summary_csv_path}")
    print(f"Wrote: {out_plot_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
