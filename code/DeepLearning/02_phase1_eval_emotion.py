from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms


ALLOWED_TEST_LABELS = {"anger", "disgust", "fear", "happy", "sad", "surprise"}
AXIS_LABEL_SIZE = 21
TICK_LABEL_SIZE = 18
LEGEND_SIZE = 17
VALUE_LABEL_SIZE = 15
CHANCE_LABEL_SIZE = 15
CM_CELL_SIZE = 14
COLORBAR_TICK_SIZE = 14
DENDRO_LABEL_SIZE = 18
DENDRO_AXIS_LABEL_SIZE = 20


def _apply_matplotlib_style(matplotlib) -> None:
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def _display_mode_name(mode: str) -> str:
    mapping = {
        "no_feedback": "No Feedback",
        "intrinsic": "Intrinsic Feedback",
    }
    return mapping.get(mode, mode.replace("_", " ").title())


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_phase1_module(phase1_script_path: Path):
    spec = importlib.util.spec_from_file_location(
        "phase1_train_emotion",
        str(phase1_script_path),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for: {phase1_script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def _infer_logits(
    model,
    x: torch.Tensor,
    mode: str,
    feedback_lambda: float,
) -> torch.Tensor:
    if mode == "no_feedback":
        out = model.forward_once(x, fc9_source=None, lam=0.0)
        return out.logits
    if mode == "intrinsic":
        out1 = model.forward_once(x, fc9_source=None, lam=0.0)
        fc9_1 = out1.fc9.detach()
        out2 = model.forward_once(x, fc9_source=fc9_1, lam=float(feedback_lambda))
        return out2.logits
    raise ValueError(f"Unknown mode: {mode}")


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    out_path: Path,
    normalize: bool,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        _apply_matplotlib_style(matplotlib)
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError(
            "matplotlib is required for confusion matrix plots. "
            "Please install it in the torch environment (pip/conda install matplotlib)."
        ) from e

    cm_plot = cm.astype(np.float64)
    if normalize:
        row_sum = cm_plot.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm_plot, row_sum, out=np.zeros_like(cm_plot), where=row_sum > 0)

    fig, ax = plt.subplots(figsize=(8.2, 7.0), dpi=200)
    im = ax.imshow(cm_plot, interpolation="nearest", cmap="YlOrRd", vmin=0, vmax=1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=COLORBAR_TICK_SIZE)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=TICK_LABEL_SIZE)
    ax.set_yticklabels(class_names, fontsize=TICK_LABEL_SIZE)
    ax.set_ylabel("True", fontsize=AXIS_LABEL_SIZE)
    ax.set_xlabel("Predicted", fontsize=AXIS_LABEL_SIZE)
    ax.tick_params(labelsize=TICK_LABEL_SIZE)
    ax.grid(False)

    fmt = ".2f" if normalize else "d"
    thresh = float(cm_plot.max()) * 0.6 if cm_plot.size else 0.0
    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            val = cm_plot[i, j]
            ax.text(j, i, format(val, fmt), ha="center", va="center",
                    color="white" if val > thresh else "black", fontsize=CM_CELL_SIZE)

    fig.tight_layout()
    out_jpg = out_path.with_suffix(".jpg")
    fig.savefig(out_jpg, bbox_inches="tight", facecolor="white")
    plt.close(fig)


@torch.no_grad()
def _evaluate_split(
    model,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    mode: str,
    feedback_lambda: float,
    max_batches: Optional[int],
) -> dict[str, Any]:
    model.eval()
    ce = nn.CrossEntropyLoss()

    total = 0
    correct = 0
    loss_sum = 0.0
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    for b_idx, (x, y) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = _infer_logits(model=model, x=x, mode=mode, feedback_lambda=feedback_lambda)
        loss = ce(logits, y)
        pred = logits.argmax(dim=1)

        total += int(y.shape[0])
        correct += int((pred == y).sum().item())
        loss_sum += float(loss.item()) * int(y.shape[0])

        for t, p in zip(y.view(-1), pred.view(-1)):
            cm[int(t.item()), int(p.item())] += 1

    if total == 0:
        return {
            "loss": math.nan,
            "top1_acc": math.nan,
            "macro_f1": math.nan,
            "weighted_f1": math.nan,
            "total": 0,
            "confusion_matrix": cm.numpy().tolist(),
        }

    cm_np = cm.cpu().numpy().astype(np.int64)
    tp = np.diag(cm_np).astype(np.float64)
    pred_pos = cm_np.sum(axis=0).astype(np.float64)
    true_pos = cm_np.sum(axis=1).astype(np.float64)
    precision = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    recall = np.divide(tp, true_pos, out=np.zeros_like(tp), where=true_pos > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )
    macro_f1 = float(np.mean(f1)) if f1.size else math.nan
    weighted_f1 = float(np.average(f1, weights=true_pos)) if f1.size and true_pos.sum() > 0 else math.nan

    return {
        "loss": loss_sum / total,
        "top1_acc": correct / total,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "total": int(total),
        "confusion_matrix": cm_np.tolist(),
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": true_pos.astype(np.int64).tolist(),
        },
    }

def _plot_per_class_bar(split_results, class_names, out_path, metric="f1"):
    """Bar chart of per-class metrics for a given split."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        _apply_matplotlib_style(matplotlib)
        import matplotlib.pyplot as plt
    except Exception:
        return
    keys = sorted(split_results.keys())
    modes = []
    for k in keys:
        m = k.split("_", 1)[1] if "_" in k else k
        if m not in modes:
            modes.append(m)
    n_modes = len(modes)
    n_classes = len(class_names)
    x = np.arange(n_classes)
    width = 0.35 / max(n_modes, 1)
    colors = ["#2166AC", "#B2182B"]
    fig, ax = plt.subplots(figsize=(max(8.2, n_classes * 1.28), 5.8), dpi=200)
    for mi, mode in enumerate(modes):
        key = [k for k in keys if k.endswith(f"_{mode}")][0]
        pc = split_results[key].get("per_class", {})
        values = pc.get(metric, [0] * n_classes)
        values = [float(v) for v in values[:n_classes]]
        offset = (mi - (n_modes - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, color=colors[mi % len(colors)],
                      edgecolor="#333333", linewidth=0.8, label=_display_mode_name(mode))
        for bar, val in zip(bars, values):
            if val > 0.0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=VALUE_LABEL_SIZE, rotation=90, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=TICK_LABEL_SIZE)
    ax.set_ylabel(metric.upper(), fontsize=AXIS_LABEL_SIZE)
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=True, fontsize=LEGEND_SIZE, loc="upper right", fancybox=False, edgecolor="#cccccc")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=TICK_LABEL_SIZE)
    ax.grid(False)
    fig.tight_layout()
    out_jpg = out_path.with_suffix(".jpg")
    fig.savefig(out_jpg, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_test_maintext_summary(report, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    _apply_matplotlib_style(matplotlib)
    import matplotlib.pyplot as plt

    metrics = [("Accuracy", "top1_acc"), ("Macro F1", "macro_f1")]
    modes = ["no_feedback", "intrinsic"]
    colors = {"no_feedback": "#2166AC", "intrinsic": "#B2182B"}
    x = np.arange(len(metrics))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.6, 5.8), dpi=240)
    for mi, mode in enumerate(modes):
        vals = []
        for _, field in metrics:
            key = f"test_{mode}"
            vals.append(float(report["splits"][key].get(field, float("nan"))))
        offset = (mi - 0.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            color=colors[mode],
            edgecolor="#333333",
            linewidth=0.9,
            label=_display_mode_name(mode),
        )
        for bar, val in zip(bars, vals):
            if val > 0.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.014,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=VALUE_LABEL_SIZE,
                    color="#333333",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in metrics], fontsize=TICK_LABEL_SIZE)
    ax.set_ylabel("Test-set Performance", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylim(0.0, 0.56)
    ax.legend(
        frameon=True,
        fontsize=LEGEND_SIZE,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fancybox=False,
        edgecolor="#cccccc",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=TICK_LABEL_SIZE)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out_dir / "test_accuracy_macro_f1_maintext.jpg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project_root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
    )
    parser.add_argument("--phase1_ckpt", type=str, default=None)
    parser.add_argument("--phase1_script", type=str, default=None)
    parser.add_argument("--stimuli_dir", type=str, default=None)
    parser.add_argument("--train_dir", type=str, default=None)
    parser.add_argument("--labels_csv", type=str, default=None)
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--test_dir", type=str, default=None)
    parser.add_argument("--test_csv", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--output_tag", type=str, default="")
    parser.add_argument("--splits", type=str, default="train,val,test")
    parser.add_argument("--modes", type=str, default="no_feedback,intrinsic")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    results_dir = project_root / "results"
    out_dir = results_dir / "phase1_train"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if str(args.output_tag).strip() == "" else f"_{str(args.output_tag).strip()}"
    out_json = out_dir / f"phase1_eval{suffix}.json"
    out_csv = out_dir / f"phase1_eval{suffix}.csv"
    out_per_class_csv = out_dir / f"phase1_eval_per_class{suffix}.csv"

    stimuli_dir = Path(args.stimuli_dir).resolve() if args.stimuli_dir else project_root / "stimuli"
    train_dir = Path(args.train_dir).resolve() if args.train_dir else (stimuli_dir / "Train" if (stimuli_dir / "Train").exists() else stimuli_dir / "train")
    test_dir = Path(args.test_dir).resolve() if args.test_dir else (stimuli_dir / "test_exp")
    if test_dir.name.lower() != "test_exp":
        raise ValueError(f"Only test_exp is supported. Got test_dir={test_dir}")
    labels_csv = Path(args.labels_csv).resolve() if args.labels_csv else stimuli_dir / "labels.csv"
    train_csv = Path(args.train_csv).resolve() if args.train_csv else labels_csv
    test_csv = None

    phase1_ckpt = (
        Path(args.phase1_ckpt).resolve()
        if args.phase1_ckpt
        else results_dir / "phase1_train" / "phase1_best.pth"
    )
    phase1_script = (
        Path(args.phase1_script).resolve()
        if args.phase1_script
        else project_root / "scripts" / "01_phase1_train_emotion.py"
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if os.name == "nt":
        if args.num_workers != 0:
            print(
                json.dumps(
                    {
                        "warning": "For Windows/Spyder compatibility, forcing DataLoader num_workers=0 to avoid pickling errors.",
                        "requested_num_workers": int(args.num_workers),
                    },
                    ensure_ascii=False,
                )
            )
        num_workers = 0
    else:
        num_workers = int(args.num_workers)

    if not phase1_ckpt.exists():
        raise FileNotFoundError(f"Missing phase1 checkpoint: {phase1_ckpt}")
    if not phase1_script.exists():
        raise FileNotFoundError(f"Missing phase1 script: {phase1_script}")

    phase1 = _load_phase1_module(phase1_script)
    ckpt = torch.load(phase1_ckpt, map_location="cpu")
    meta: dict[str, Any] = ckpt.get("meta", {})
    label_map: dict[str, int] = meta.get("label_map")
    if not isinstance(label_map, dict):
        tmp_ds = phase1.CsvImageDataset(train_dir, train_csv, transform=None, label_map=None, strict_missing=False)  # type: ignore[attr-defined]
        label_map = tmp_ds.label_map  # type: ignore[attr-defined]

    num_classes = int(meta.get("num_classes", len(set(label_map.values()))))
    seed = int(meta.get("seed", 123))
    val_ratio = float(meta.get("val_ratio", 0.2))
    feedback_lambda = float(meta.get("hyperparams", {}).get("feedback_lambda", 1.0))
    inv_label_map = {int(v): str(k) for k, v in label_map.items()}
    class_names = [inv_label_map.get(i, str(i)) for i in range(num_classes)]

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    ds_all = phase1.CsvImageDataset(train_dir, train_csv, transform=None, label_map=label_map, strict_missing=False)  # type: ignore[attr-defined]
    targets = [y for _, y in ds_all.samples]
    train_idx, val_idx = phase1._stratified_split(targets, val_ratio=val_ratio, seed=seed)  # type: ignore[attr-defined]
    ds_train = Subset(
        phase1.CsvImageDataset(train_dir, train_csv, transform=eval_tf, label_map=label_map, strict_missing=False),  # type: ignore[attr-defined]
        train_idx,
    )
    ds_val = Subset(
        phase1.CsvImageDataset(train_dir, train_csv, transform=eval_tf, label_map=label_map, strict_missing=False),  # type: ignore[attr-defined]
        val_idx,
    )
    if test_csv is None:
        ds_test = phase1.CsvImageDataset(  # type: ignore[attr-defined]
            test_dir,
            None,
            transform=eval_tf,
            label_map=label_map,
            strict_missing=False,
            allowed_labels=set(ALLOWED_TEST_LABELS),
        )
    else:
        ds_test = phase1.CsvImageDataset(  # type: ignore[attr-defined]
            test_dir,
            test_csv,
            transform=eval_tf,
            label_map=label_map,
            strict_missing=False,
        )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    test_loader = DataLoader(
        ds_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    loaders = {"train": train_loader, "val": val_loader, "test": test_loader}

    requested_splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    for s in requested_splits:
        if s not in loaders:
            raise ValueError(f"Unknown split: {s}. Valid: {sorted(loaders.keys())}")

    requested_modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    for m in requested_modes:
        if m not in {"no_feedback", "intrinsic"}:
            raise ValueError(f"Unknown mode: {m}. Valid: no_feedback,intrinsic")

    model = phase1.EmoFBVGG16(num_classes=num_classes, freeze_backbone=True, freeze_bypass=False)  # type: ignore[attr-defined]
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device)
    model.eval()

    report: dict[str, Any] = {
        "timestamp_utc": _utc_now_iso(),
        "phase1_ckpt": phase1_ckpt.as_posix(),
        "train_dir": train_dir.as_posix(),
        "train_csv": train_csv.as_posix(),
        "labels_csv": labels_csv.as_posix(),
        "test_dir": test_dir.as_posix(),
        "test_csv": (test_csv.as_posix() if test_csv is not None else None),
        "device": str(device),
        "num_classes": num_classes,
        "label_map": label_map,
        "class_names": class_names,
        "seed": seed,
        "val_ratio": val_ratio,
        "feedback_lambda": feedback_lambda,
        "batch_size": int(args.batch_size),
        "max_batches": (int(args.max_batches) if args.max_batches is not None else None),
        "splits": {},
    }

    rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    def _write_outputs() -> None:
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        import csv

        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["split", "mode", "loss", "top1_acc", "macro_f1", "weighted_f1", "total"],
            )
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

        with out_per_class_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["split", "mode", "class_index", "class_name", "precision", "recall", "f1", "support"],
            )
            writer.writeheader()
            for r in per_class_rows:
                writer.writerow(r)
    for mode in requested_modes:
        for split_name in requested_splits:
            loader = loaders[split_name]
            res = _evaluate_split(
                model=model,
                loader=loader,
                device=device,
                num_classes=num_classes,
                mode=mode,
                feedback_lambda=feedback_lambda,
                max_batches=args.max_batches,
            )
            key = f"{split_name}_{mode}"
            report["splits"][key] = res

            rows.append(
                {
                    "split": split_name,
                    "mode": mode,
                    "loss": res.get("loss"),
                    "top1_acc": res.get("top1_acc"),
                    "macro_f1": res.get("macro_f1"),
                    "weighted_f1": res.get("weighted_f1"),
                    "total": res.get("total"),
                }
            )

            pc = res.get("per_class")
            if isinstance(pc, dict):
                precisions = pc.get("precision", [])
                recalls = pc.get("recall", [])
                f1s = pc.get("f1", [])
                supports = pc.get("support", [])
                for cls_idx in range(num_classes):
                    per_class_rows.append(
                        {
                            "split": split_name,
                            "mode": mode,
                            "class_index": cls_idx,
                            "class_name": class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx),
                            "precision": float(precisions[cls_idx]) if cls_idx < len(precisions) else math.nan,
                            "recall": float(recalls[cls_idx]) if cls_idx < len(recalls) else math.nan,
                            "f1": float(f1s[cls_idx]) if cls_idx < len(f1s) else math.nan,
                            "support": int(supports[cls_idx]) if cls_idx < len(supports) else 0,
                        }
                    )

            _write_outputs()

            try:
                cm = np.array(res["confusion_matrix"], dtype=np.int64)
                fig_path = out_dir / f"confusion_matrix_{split_name}_{mode}{suffix}.jpg"
                _plot_confusion_matrix(
                    cm=cm,
                    class_names=class_names,
                    out_path=fig_path,
                    normalize=True,
                )
            except Exception as e:
                report.setdefault("plot_errors", []).append(
                    {"split": split_name, "mode": mode, "error": str(e)}
                )

    # per-class bar charts for test split
    test_keys = [k for k in report["splits"].keys() if k.startswith("test_")]
    if test_keys:
        test_splits = {k: report["splits"][k] for k in test_keys}
        for metric in ("f1", "precision", "recall"):
            bar_path = out_dir / f"per_class_{metric}_test{suffix}.jpg"
            _plot_per_class_bar(test_splits, class_names, bar_path, metric=metric)
            print(f"Wrote: {bar_path}")

    _write_outputs()

    # ================================================================
    # Average metrics across classes for train/val/test (4 figures)
    # ================================================================
    import matplotlib
    matplotlib.use("Agg")
    _apply_matplotlib_style(matplotlib)
    import matplotlib.pyplot as plt
    splits_in_order = ["train", "val", "test"]
    modes_in_order = ["no_feedback", "intrinsic"]
    avg_top1 = {}
    avg_f1 = {}
    avg_prec = {}
    avg_rec = {}
    for split_name in splits_in_order:
        for mode in modes_in_order:
            key = f"{split_name}_{mode}"
            if key in report["splits"]:
                res = report["splits"][key]
                pc = res.get("per_class", {})
                top1 = float(res.get("top1_acc", float("nan")))
                macro_f1 = float(res.get("macro_f1", float("nan")))
                precs = pc.get("precision", [])
                recs = pc.get("recall", [])
                avg_top1[(split_name, mode)] = top1
                avg_f1[(split_name, mode)] = macro_f1
                avg_prec[(split_name, mode)] = float(np.mean(precs)) if len(precs) > 0 else float("nan")
                avg_rec[(split_name, mode)] = float(np.mean(recs)) if len(recs) > 0 else float("nan")

    bar_colors = {"no_feedback": "#2166AC", "intrinsic": "#B2182B"}
    bar_width = 0.35
    x_pos = np.arange(len(splits_in_order))

    for metric_name, metric_dict in [
        ("Accuracy", avg_top1), ("Macro F1", avg_f1),
        ("Precision", avg_prec), ("Recall", avg_rec)]:
        fig, ax = plt.subplots(figsize=(8.6, 5.9), dpi=200)
        for mi, mode in enumerate(modes_in_order):
            vals = [float(metric_dict.get((s, mode), float("nan"))) for s in splits_in_order]
            offset = (mi - 0.5) * bar_width
            bars = ax.bar(x_pos + offset, vals, bar_width,
                          color=bar_colors[mode], edgecolor="#333333", linewidth=0.8,
                          label=_display_mode_name(mode))
            for bar, val in zip(bars, vals):
                if val > 0.01:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                            f"{val:.3f}", ha="center", va="bottom", fontsize=VALUE_LABEL_SIZE, color="#333333")
        if metric_name == "Accuracy":
            chance_level = 1.0 / 6.0
            ax.axhline(
                chance_level,
                color="#7F7F7F",
                linestyle="--",
                linewidth=1.4,
                dashes=(4, 3),
                zorder=0,
            )
            ax.text(
                x_pos[-1] + 0.55,
                chance_level + 0.012,
                "Chance level = 1/6",
                ha="right",
                va="bottom",
                fontsize=CHANCE_LABEL_SIZE,
                color="#666666",
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([s.title() for s in splits_in_order], fontsize=TICK_LABEL_SIZE)
        ax.set_ylabel(metric_name, fontsize=AXIS_LABEL_SIZE)
        ax.set_ylim(0.0, 1.05)
        ax.legend(frameon=True, fontsize=LEGEND_SIZE, loc="upper right", fancybox=False, edgecolor="#cccccc")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=TICK_LABEL_SIZE)
        ax.grid(False)
        fig.tight_layout()
        fname = metric_name.lower().replace(" ", "_")
        avg_path = out_dir / f"average_{fname}.jpg"
        fig.savefig(avg_path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Wrote: {avg_path}")

    try:
        _plot_test_maintext_summary(report, out_dir)
        print(f"Wrote: {out_dir / 'test_accuracy_macro_f1_maintext.jpg'}")
    except Exception as e:
        report.setdefault("plot_errors", []).append({"plot": "test_maintext_summary", "error": str(e)})


    # ================================================================
    # Hierarchical clustering of test confusion matrices
    # ================================================================
    import matplotlib
    matplotlib.use("Agg")
    _apply_matplotlib_style(matplotlib)
    import matplotlib.pyplot as plt
    test_cms = {}
    for key, res in report["splits"].items():
        if key.startswith("test_"):
            cm = np.array(res.get("confusion_matrix", []), dtype=np.float64)
            if cm.size > 0:
                # Row-normalise
                row_sum = cm.sum(axis=1, keepdims=True)
                cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum > 0)
                mode = key.split("_", 1)[1]
                test_cms[mode] = cm_norm

    for mode, cm_norm in test_cms.items():
        # Symmetrise and compute distance
        S = (cm_norm + cm_norm.T) / 2.0
        D = 1.0 - S
        try:
            from scipy.cluster.hierarchy import dendrogram, linkage
            d_triu = D[np.triu_indices_from(D, k=1)]
            z = linkage(d_triu, method="ward")
            fig, ax = plt.subplots(figsize=(9.6, 5.0), dpi=200)
            dendrogram(z, labels=class_names, ax=ax, leaf_rotation=45,
                       leaf_font_size=DENDRO_LABEL_SIZE, color_threshold=0.7 * max(z[:, 2]),
                       above_threshold_color="#888888")
            ax.set_ylabel("Distance (Ward)", fontsize=DENDRO_AXIS_LABEL_SIZE)
            ax.tick_params(labelsize=TICK_LABEL_SIZE)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(False)
            fig.tight_layout()
            hc_path = out_dir / f"hclust_confusion_test_{mode}.jpg"
            fig.savefig(hc_path, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(f"Wrote: {hc_path}")
        except Exception as e:
            print(f"Skipping hclust for {mode} (scipy unavailable): {e}")

    print(f"Wrote: {out_json}")
    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_per_class_csv}")
    print(json.dumps({"phase1_eval": rows}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

