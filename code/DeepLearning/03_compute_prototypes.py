from __future__ import annotations

import argparse
import importlib.util
import json
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np


AXIS_LABEL_SIZE = 22
TICK_LABEL_SIZE = 18
LEGEND_SIZE = 17
VALUE_LABEL_SIZE = 15
CMAP_LABEL_SIZE = 18
COSINE_CELL_SIZE = 13
SCATTER_LABEL_SIZE = 15
SCATTER_AXIS_SIZE = 19
SCATTER_TICK_SIZE = 15
HCLUST_LABEL_SIZE = 19
HCLUST_AXIS_SIZE = 21


def _apply_matplotlib_style(matplotlib) -> None:
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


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


def _parse_int_list(s: Optional[str]) -> Optional[list[int]]:
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    parts = [p.strip() for p in s.split(",")]
    out: list[int] = []
    for p in parts:
        if p == "":
            continue
        out.append(int(p))
    return out if out else None


def _compute_fc9_means(
    model,
    ds_val,
    device,
    batch_size: int,
    num_workers: int,
    max_images_per_label: Optional[int],
):
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = defaultdict(int)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model.forward_once(x, fc9_source=None, lam=0.0)
        fc9 = out.fc9
        for cls in y.unique().tolist():
            cls = int(cls)
            if max_images_per_label is not None and counts[cls] >= max_images_per_label:
                continue
            mask = y == cls
            vecs = fc9[mask]
            if max_images_per_label is not None:
                remain = max_images_per_label - counts[cls]
                if remain <= 0:
                    continue
                vecs = vecs[:remain]
            if cls not in sums:
                sums[cls] = vecs.sum(dim=0).detach()
            else:
                sums[cls] = sums[cls] + vecs.sum(dim=0).detach()
            counts[cls] += int(vecs.shape[0])

    means: dict[int, torch.Tensor] = {}
    for cls, s in sums.items():
        means[cls] = s / max(1, counts[cls])
    return means, dict(counts)


def _cosine_sim_matrix(vectors: np.ndarray) -> np.ndarray:
    x = vectors.astype(np.float64, copy=False)
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.divide(x, denom, out=np.zeros_like(x), where=denom > 0)
    return (x @ x.T).astype(np.float64)


def _classical_mds_2d(dist: np.ndarray) -> np.ndarray:
    d = dist.astype(np.float64, copy=False)
    n = int(d.shape[0])
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    d2 = d * d
    j = np.eye(n, dtype=np.float64) - (1.0 / n) * np.ones((n, n), dtype=np.float64)
    b = -0.5 * (j @ d2 @ j)
    w, v = np.linalg.eigh(b)
    idx = np.argsort(w)[::-1]
    w = w[idx]
    v = v[:, idx]
    w = np.maximum(w, 0.0)
    k = 2
    coords = v[:, :k] * np.sqrt(w[:k])
    if coords.shape[1] < 2:
        coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])), mode="constant")
    return coords.astype(np.float64)


def _average_linkage(dist: np.ndarray) -> np.ndarray:
    d = dist.astype(np.float64, copy=False)
    n = int(d.shape[0])
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    next_id = n
    z: list[list[float]] = []

    def _cluster_distance(a: list[int], b: list[int]) -> float:
        vals = [float(d[i, j]) for i in a for j in b]
        return float(np.mean(vals)) if vals else 0.0

    while len(clusters) > 1:
        ids = sorted(clusters.keys())
        best = None
        best_dist = float("inf")
        for i, a_id in enumerate(ids):
            for b_id in ids[i + 1 :]:
                cd = _cluster_distance(clusters[a_id], clusters[b_id])
                if cd < best_dist:
                    best_dist = cd
                    best = (a_id, b_id)

        if best is None:
            break
        a_id, b_id = best
        a = clusters.pop(a_id)
        b = clusters.pop(b_id)
        merged = a + b
        clusters[next_id] = merged
        z.append([float(a_id), float(b_id), float(best_dist), float(len(merged))])
        next_id += 1

    return np.array(z, dtype=np.float64)


def _ward_linkage(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64, copy=False)
    n = int(x.shape[0])
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    sizes: dict[int, int] = {i: 1 for i in range(n)}
    centroids: dict[int, np.ndarray] = {i: x[i].copy() for i in range(n)}
    next_id = n
    z: list[list[float]] = []

    def _ward_delta(a_id: int, b_id: int) -> float:
        na = float(sizes[a_id])
        nb = float(sizes[b_id])
        ma = centroids[a_id]
        mb = centroids[b_id]
        diff = ma - mb
        return (na * nb / (na + nb)) * float(diff @ diff)

    while len(clusters) > 1:
        ids = sorted(clusters.keys())
        best = None
        best_delta = float("inf")
        for i, a_id in enumerate(ids):
            for b_id in ids[i + 1 :]:
                dlt = _ward_delta(a_id, b_id)
                if dlt < best_delta:
                    best_delta = dlt
                    best = (a_id, b_id)

        if best is None:
            break
        a_id, b_id = best
        a = clusters.pop(a_id)
        b = clusters.pop(b_id)
        na = sizes.pop(a_id)
        nb = sizes.pop(b_id)
        ma = centroids.pop(a_id)
        mb = centroids.pop(b_id)
        merged = a + b
        n_new = na + nb
        m_new = (na * ma + nb * mb) / float(n_new)
        clusters[next_id] = merged
        sizes[next_id] = n_new
        centroids[next_id] = m_new
        z.append([float(a_id), float(b_id), float(np.sqrt(max(best_delta, 0.0))), float(n_new)])
        next_id += 1

    return np.array(z, dtype=np.float64)


def _linkage_leaf_order(z: np.ndarray, n_leaves: int) -> list[int]:
    if n_leaves <= 0:
        return []
    if z.size == 0:
        return list(range(n_leaves))

    children: dict[int, tuple[int, int]] = {}
    next_id = n_leaves
    for row in z:
        children[next_id] = (int(row[0]), int(row[1]))
        next_id += 1

    root = next_id - 1

    def _traverse(node_id: int) -> list[int]:
        if node_id < n_leaves:
            return [node_id]
        left_id, right_id = children[node_id]
        return _traverse(left_id) + _traverse(right_id)

    return _traverse(root)


def _plot_dendrogram_from_linkage(z: np.ndarray, class_names: list[str], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    _apply_matplotlib_style(matplotlib)
    import matplotlib.pyplot as plt

    n = len(class_names)
    if n == 0:
        return
    if n == 1:
        fig, ax = plt.subplots(figsize=(6.8, 2.8), dpi=220)
        ax.text(0.5, 0.5, class_names[0], ha="center", va="center", fontsize=HCLUST_LABEL_SIZE)
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return

    leaf_order = _linkage_leaf_order(z, n)
    pos_x: dict[int, float] = {leaf_id: float(i) for i, leaf_id in enumerate(leaf_order)}
    pos_y: dict[int, float] = {i: 0.0 for i in range(n)}
    sizes: dict[int, int] = {i: 1 for i in range(n)}
    next_id = n

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=220)
    for row in z:
        a_id = int(row[0])
        b_id = int(row[1])
        h = float(row[2])

        xa, ya = pos_x[a_id], pos_y[a_id]
        xb, yb = pos_x[b_id], pos_y[b_id]

        ax.plot([xa, xa], [ya, h], color="#2F2F2F", linewidth=1.8)
        ax.plot([xb, xb], [yb, h], color="#2F2F2F", linewidth=1.8)
        ax.plot([xa, xb], [h, h], color="#2F2F2F", linewidth=1.8)

        sa = sizes[a_id]
        sb = sizes[b_id]
        sizes[next_id] = sa + sb
        pos_x[next_id] = (sa * xa + sb * xb) / float(sa + sb)
        pos_y[next_id] = h
        next_id += 1

    ordered_names = [class_names[i] for i in leaf_order]
    ax.set_xticks(list(range(n)))
    ax.set_xticklabels(ordered_names, rotation=45, ha="right", fontsize=HCLUST_LABEL_SIZE)
    ax.set_ylabel("Distance (Ward2)", fontsize=HCLUST_AXIS_SIZE)
    ax.tick_params(labelsize=TICK_LABEL_SIZE)
    ax.set_ylim(bottom=0.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.14, linestyle="--")
    fig.tight_layout()
    for fmt, ext in [("png", "png"), ("jpg", "jpg"), ("tiff", "tiff")]:
        fig.savefig(out_path.parent / f"prototypes_fc9_hclust.{ext}", dpi=220,
                    bbox_inches="tight", facecolor="white", format=fmt)
    plt.close(fig)


def _try_make_viz(
    out_dir: Path,
    labels_sorted: list[int],
    class_names: list[str],
    vectors: np.ndarray,
) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        _apply_matplotlib_style(matplotlib)
        import matplotlib.pyplot as plt
    except Exception as e:
        return [{"step": "import_matplotlib", "error": str(e)}]

    try:
        sim = _cosine_sim_matrix(vectors)
        n_cls = len(labels_sorted)
        vmin = float(np.min(sim))
        vmax = 1.0
        if not np.isfinite(vmin) or vmin >= vmax:
            vmin = 0.7
        fig, ax = plt.subplots(figsize=(9.6, 8.4), dpi=220)
        im = ax.imshow(
            sim,
            vmin=vmin,
            vmax=vmax,
            cmap="Blues",
            interpolation="nearest",
            aspect="equal",
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, shrink=0.9)
        cbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)
        cbar.set_label("Cosine Similarity", fontsize=CMAP_LABEL_SIZE)
        ticks = np.arange(n_cls)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_names, rotation=35, ha="left", fontsize=AXIS_LABEL_SIZE)
        ax.set_yticklabels(class_names, fontsize=AXIS_LABEL_SIZE)
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", pad=8)
        ax.set_xticks(np.arange(-0.5, n_cls, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_cls, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.4, alpha=0.95)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(n_cls):
            for j in range(n_cls):
                value = sim[i, j]
                text_color = "white" if value > (vmin + vmax) / 2.0 else "#24476B"
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=COSINE_CELL_SIZE,
                    color=text_color,
                    fontweight="bold",
                )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#D2D7DE")
        ax.spines["bottom"].set_color("#D2D7DE")
        fig.tight_layout()
        for fmt, ext in [("png", "png"), ("jpg", "jpg"), ("tiff", "tiff")]:
            fig.savefig(out_dir / f"prototypes_fc9_cosine.{ext}", dpi=220,
                        bbox_inches="tight", facecolor="white", format=fmt)
        plt.close(fig)
    except Exception as e:
        errors.append({"step": "cosine_heatmap", "error": str(e)})

    try:
        sim = _cosine_sim_matrix(vectors)
        # Use 1 - cos as distance (cos closer to 1 -> distance closer to 0)
        dist = 1.0 - sim
        # Ensure diagonal is exactly 0
        np.fill_diagonal(dist, 0.0)
        coords = _classical_mds_2d(dist)
        fig, ax = plt.subplots(figsize=(8.4, 7.3), dpi=220)
        colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#9D755D", "#72B7B2"]
        for i, name in enumerate(class_names):
            ax.scatter(
                coords[i, 0],
                coords[i, 1],
                s=220,
                color=colors[i % len(colors)],
                edgecolors="#333333",
                linewidths=0.9,
                zorder=5,
            )

        def _overlap_area(b1, b2) -> float:
            x0 = max(float(b1.x0), float(b2.x0))
            y0 = max(float(b1.y0), float(b2.y0))
            x1 = min(float(b1.x1), float(b2.x1))
            y1 = min(float(b1.y1), float(b2.y1))
            w = max(0.0, x1 - x0)
            h = max(0.0, y1 - y0)
            return w * h

        radii = [10, 16, 24, 34, 46, 60, 76, 94]
        candidates: list[tuple[float, float]] = []
        for r in radii:
            candidates.extend(
                [
                    (r, 0),
                    (0, r),
                    (-r, 0),
                    (0, -r),
                    (r, r),
                    (r, -r),
                    (-r, r),
                    (-r, -r),
                    (2 * r, r),
                    (2 * r, -r),
                    (-2 * r, r),
                    (-2 * r, -r),
                ]
            )

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        placed_bbs = []
        for i, name in enumerate(class_names):
            base = (float(coords[i, 0]), float(coords[i, 1]))
            best = None
            best_overlap = float("inf")
            for dx, dy in candidates:
                a = ax.annotate(
                    name,
                    xy=base,
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="left" if dx >= 0 else "right",
                    va="center",
                    bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#D9D9D9", "alpha": 0.96, "linewidth": 0.6},
                    fontsize=SCATTER_LABEL_SIZE,
                )
                fig.canvas.draw()
                bb = a.get_window_extent(renderer=renderer).expanded(1.2, 1.4)
                ov = sum(_overlap_area(bb, other) for other in placed_bbs)
                if ov == 0.0:
                    placed_bbs.append(bb)
                    best = None
                    break
                if ov < best_overlap:
                    best_overlap = ov
                    best = (float(dx), float(dy))
                a.remove()
            if best is not None:
                dx, dy = best
                a = ax.annotate(
                    name,
                    xy=base,
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="left" if dx >= 0 else "right",
                    va="center",
                    bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#D9D9D9", "alpha": 0.96, "linewidth": 0.6},
                    fontsize=SCATTER_LABEL_SIZE,
                )
                fig.canvas.draw()
                placed_bbs.append(a.get_window_extent(renderer=renderer).expanded(1.2, 1.4))
        ax.set_xlabel("Dimension 1", fontsize=SCATTER_AXIS_SIZE)
        ax.set_ylabel("Dimension 2", fontsize=SCATTER_AXIS_SIZE)
        ax.tick_params(labelsize=SCATTER_TICK_SIZE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#D2D7DE")
        ax.spines["bottom"].set_color("#D2D7DE")
        ax.grid(True, alpha=0.12, linestyle="--", linewidth=0.9)
        fig.tight_layout()
        for fmt, ext in [("png", "png"), ("jpg", "jpg"), ("tiff", "tiff")]:
            fig.savefig(out_dir / f"prototypes_fc9_pca2d.{ext}", dpi=220,
                        bbox_inches="tight", facecolor="white", format=fmt)
        plt.close(fig)
    except Exception as e:
        errors.append({"step": "mds_scatter", "error": str(e)})

    try:
        out_path_png = out_dir / "prototypes_fc9_hclust.png"
        x = vectors.astype(np.float64, copy=False)
        denom = np.linalg.norm(x, axis=1, keepdims=True)
        x = np.divide(x, denom, out=np.zeros_like(x), where=denom > 0)
        try:
            from scipy.cluster.hierarchy import dendrogram, linkage

            z = linkage(x, method="ward", metric="euclidean")
            fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=220)
            dendrogram(
                z,
                labels=class_names,
                ax=ax,
                leaf_rotation=45,
                leaf_font_size=HCLUST_LABEL_SIZE,
                color_threshold=0.0,
                above_threshold_color="#4A4A4A",
                link_color_func=lambda _: "#4A4A4A",
            )
            for line in ax.get_lines():
                line.set_linewidth(1.5)
            ax.set_ylabel("Distance (Ward)", fontsize=HCLUST_AXIS_SIZE)
            ax.tick_params(labelsize=TICK_LABEL_SIZE)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#D2D7DE")
            ax.spines["bottom"].set_color("#D2D7DE")
            ax.grid(axis="y", alpha=0.12, linestyle="--", linewidth=0.9)
            fig.tight_layout()
            for fmt, ext in [("png", "png"), ("jpg", "jpg"), ("tiff", "tiff")]:
                fig.savefig(out_dir / f"prototypes_fc9_hclust.{ext}", dpi=220,
                            bbox_inches="tight", facecolor="white", format=fmt)
            plt.close(fig)
        except Exception:
            z = _ward_linkage(x)
            _plot_dendrogram_from_linkage(z, class_names=class_names, out_path=out_path_png)
    except Exception as e:
        errors.append({"step": "hclust", "error": str(e)})

    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project_root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
    )
    parser.add_argument("--stimuli_dir", type=str, default=None)
    parser.add_argument("--train_dir", type=str, default=None)
    parser.add_argument("--labels_csv", type=str, default=None)
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--phase1_ckpt", type=str, default=None)
    parser.add_argument("--phase1_script", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--target_labels", type=str, default=None)
    parser.add_argument("--max_images_per_label", type=int, default=None)
    parser.add_argument("--viz", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--viz_only", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    results_dir = project_root / "results"
    out_dir = results_dir / "phase2_prototypes"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / "prototypes_fc9.npz"
    out_meta = out_dir / "prototypes_fc9_meta.json"

    if args.viz_only:
        if not out_npz.exists():
            raise FileNotFoundError(f"Missing prototype file for viz-only mode: {out_npz}")
        data = np.load(out_npz)
        labels_sorted = [int(x) for x in data["labels"].tolist()]
        vectors = np.asarray(data["vectors"], dtype=np.float32)
        class_names = [str(x) for x in labels_sorted]
        if out_meta.exists():
            try:
                meta_prev = json.loads(out_meta.read_text(encoding="utf-8"))
                inv_label_map = meta_prev.get("inv_label_map", {})
                if isinstance(inv_label_map, dict):
                    class_names = [str(inv_label_map.get(str(i), inv_label_map.get(i, i))) for i in labels_sorted]
            except Exception:
                pass
        plot_errors = _try_make_viz(
            out_dir=out_dir,
            labels_sorted=labels_sorted,
            class_names=class_names,
            vectors=vectors,
        )
        if plot_errors:
            raise RuntimeError(json.dumps(plot_errors, ensure_ascii=False))
        print(f"Re-rendered visualizations in: {out_dir}")
        return 0

    import torch
    from torch.utils.data import Subset
    from torchvision import transforms

    stimuli_dir = Path(args.stimuli_dir).resolve() if args.stimuli_dir else project_root / "stimuli"
    train_dir = Path(args.train_dir).resolve() if args.train_dir else (stimuli_dir / "Train" if (stimuli_dir / "Train").exists() else stimuli_dir / "train")
    labels_csv = Path(args.labels_csv).resolve() if args.labels_csv else stimuli_dir / "labels.csv"
    train_csv = Path(args.train_csv).resolve() if args.train_csv else labels_csv

    phase1_ckpt = (
        Path(args.phase1_ckpt).resolve()
        if args.phase1_ckpt
        else project_root / "results" / "phase1_train" / "phase1_best.pth"
    )
    phase1_script = (
        Path(args.phase1_script).resolve()
        if args.phase1_script
        else project_root / "scripts" / "01_phase1_train_emotion.py"
    )

    target_labels = _parse_int_list(args.target_labels)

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

    inv_label_map = {int(v): str(k) for k, v in label_map.items()}
    num_classes = int(meta.get("num_classes", len(set(label_map.values()))))

    seed = int(meta.get("seed", 123))
    val_ratio = float(meta.get("val_ratio", 0.2))

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    ds_all = phase1.CsvImageDataset(train_dir, train_csv, transform=None, label_map=label_map, strict_missing=False)  # type: ignore[attr-defined]
    targets = [y for _, y in ds_all.samples]
    _, val_idx = phase1._stratified_split(targets, val_ratio=val_ratio, seed=seed)  # type: ignore[attr-defined]
    ds_val = Subset(
        phase1.CsvImageDataset(train_dir, train_csv, transform=val_tf, label_map=label_map, strict_missing=False),  # type: ignore[attr-defined]
        val_idx,
    )

    model = phase1.EmoFBVGG16(num_classes=num_classes, freeze_backbone=True, freeze_bypass=False)  # type: ignore[attr-defined]
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device)
    model.eval()

    means, counts = _compute_fc9_means(
        model=model,
        ds_val=ds_val,
        device=device,
        batch_size=args.batch_size,
        num_workers=num_workers,
        max_images_per_label=args.max_images_per_label,
    )

    if target_labels is not None:
        means = {cls: v for cls, v in means.items() if cls in target_labels}
        counts = {cls: c for cls, c in counts.items() if cls in target_labels}

    labels_sorted = sorted(means.keys())
    vectors = np.stack([means[i].detach().cpu().numpy().astype(np.float32) for i in labels_sorted], axis=0)
    class_names = [inv_label_map.get(int(i), str(i)) for i in labels_sorted]

    np.savez_compressed(
        out_npz,
        labels=np.array(labels_sorted, dtype=np.int32),
        vectors=vectors,
    )

    meta_out: dict[str, Any] = {
        "timestamp_utc": _utc_now_iso(),
        "phase1_ckpt": phase1_ckpt.as_posix(),
        "phase1_script": phase1_script.as_posix(),
        "train_dir": train_dir.as_posix(),
        "train_csv": train_csv.as_posix(),
        "labels_csv": labels_csv.as_posix(),
        "device": str(device),
        "seed": seed,
        "val_ratio": val_ratio,
        "num_classes": num_classes,
        "label_map": label_map,
        "inv_label_map": inv_label_map,
        "target_labels": labels_sorted,
        "counts_per_label": {str(k): int(counts.get(k, 0)) for k in labels_sorted},
        "output_npz": out_npz.as_posix(),
    }

    if args.viz:
        meta_out["viz_outputs"] = {
            "cosine_png": (out_dir / "prototypes_fc9_cosine.png").as_posix(),
            "mds2d_png": (out_dir / "prototypes_fc9_pca2d.png").as_posix(),
            "hclust_png": (out_dir / "prototypes_fc9_hclust.png").as_posix(),
        }
        plot_errors = _try_make_viz(
            out_dir=out_dir,
            labels_sorted=labels_sorted,
            class_names=class_names,
            vectors=vectors,
        )
        if plot_errors:
            meta_out["viz_errors"] = plot_errors

    out_meta.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote: {out_npz}")
    print(f"Wrote: {out_meta}")
    print(json.dumps({"labels": labels_sorted, "counts": meta_out["counts_per_label"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

