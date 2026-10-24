from __future__ import annotations

import argparse
import json
import math
import os
import random
import csv
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _list_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    import csv

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        fieldnames = [c.strip() for c in reader.fieldnames]
        image_key_candidates = ["image", "pth", "path", "filepath", "file", "filename"]
        label_key_candidates = ["label", "emotion", "class"]
        image_key = next((k for k in image_key_candidates if k in fieldnames), None)
        label_key = next((k for k in label_key_candidates if k in fieldnames), None)
        if image_key is None or label_key is None:
            raise ValueError(
                f"CSV header must include an image column {image_key_candidates} and a label column {label_key_candidates}: "
                f"{csv_path} (got {fieldnames})"
            )
        out: list[dict[str, str]] = []
        for r in reader:
            rr = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
            img = rr.get(image_key)
            lab = rr.get(label_key)
            if not isinstance(img, str) or not img:
                continue
            if not isinstance(lab, str) or not lab:
                continue
            out.append({"image": img.replace("\\", "/"), "label": lab})
        return out


def _infer_label_map(labels: list[str]) -> dict[str, int]:
    try:
        uniq = sorted({int(x) for x in labels})
        return {str(v): i for i, v in enumerate(uniq)}
    except Exception:
        uniq_s = sorted(set(labels))
        return {v: i for i, v in enumerate(uniq_s)}


def _canonicalize_label(label: str) -> str:
    s = str(label).strip().lower()
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"_\d+$", "", s)
    fixes = {
        "disugst": "disgust",
        "nuetral": "neutral",
        "suprise": "surprise",
    }
    return fixes.get(s, s)


def _infer_label_from_filename(path: Path) -> Optional[str]:
    stem = path.stem
    if "_" in stem:
        parts = stem.split("_")
        if len(parts) < 2:
            return None
        lab_raw = parts[1]
    elif "-" in stem:
        head, sep, tail = stem.rpartition("-")
        if sep == "" or tail == "":
            return None
        lab_raw = tail
    else:
        return None
    lab = _canonicalize_label(lab_raw)
    return lab if lab else None


def _parse_label_list(s: Optional[str]) -> Optional[list[str]]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    parts = [p.strip() for p in s.split(",") if p.strip()]
    out = [_canonicalize_label(p) for p in parts]
    return out if out else None


def _stratified_split(
    targets: list[int],
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if val_ratio <= 0:
        return list(range(len(targets))), []
    by_class: dict[int, list[int]] = {}
    for idx, y in enumerate(targets):
        by_class.setdefault(y, []).append(idx)

    rng = random.Random(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for y, idxs in by_class.items():
        idxs = idxs.copy()
        rng.shuffle(idxs)
        n_val = int(round(len(idxs) * val_ratio))
        if n_val <= 0 and len(idxs) >= 2:
            n_val = 1
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def _compute_class_weights(
    targets: list[int],
    num_classes: int,
    scheme: str,
) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(targets, dtype=torch.int64), minlength=num_classes).to(torch.float32)
    denom = counts.clamp(min=1.0)
    if scheme == "none":
        return torch.ones((num_classes,), dtype=torch.float32)
    if scheme == "inverse":
        w = 1.0 / denom
        return w / w.mean().clamp(min=1e-12)
    if scheme == "inverse_sqrt":
        w = 1.0 / torch.sqrt(denom)
        return w / w.mean().clamp(min=1e-12)
    raise ValueError(f"Unknown class_weighting scheme: {scheme}")


class CsvImageDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        image_root: Path,
        csv_path: Optional[Path],
        transform: Optional[Any] = None,
        label_map: Optional[dict[str, int]] = None,
        strict_missing: bool = True,
        allowed_labels: Optional[set[str]] = None,
    ) -> None:
        self.image_root = image_root
        self.csv_path = csv_path
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        if csv_path is None:
            files = _list_images(image_root)
            if not files:
                raise FileNotFoundError(f"No images found under image_root={image_root}")
            inferred_labels: list[str] = []
            inferred_paths: list[Path] = []
            for p in files:
                lab = _infer_label_from_filename(p)
                if lab is None:
                    continue
                if allowed_labels is not None and lab not in allowed_labels:
                    continue
                if label_map is not None and lab not in label_map:
                    continue
                inferred_labels.append(lab)
                inferred_paths.append(p)
            if not inferred_paths:
                raise FileNotFoundError(
                    f"No labeled images could be inferred from filenames under image_root={image_root}. "
                    f"Expected pattern like '<identity>_<label>.jpg'."
                )
            self.label_map = label_map or _infer_label_map(inferred_labels)
            for p, lab in zip(inferred_paths, inferred_labels, strict=False):
                self.samples.append((p, int(self.label_map[lab])))
            return

        rows = _read_csv_rows(csv_path)
        found_rows: list[dict[str, str]] = []
        missing: list[str] = []
        for r in rows:
            img_path = image_root / r["image"]
            if img_path.exists():
                found_rows.append(r)
            else:
                missing.append(r["image"])

        if not found_rows:
            raise FileNotFoundError(
                f"No images from {csv_path} were found under image_root={image_root}. "
                f"Example row image values: {[r['image'] for r in rows[:10]]}"
            )

        labels = [_canonicalize_label(r["label"]) for r in found_rows]
        if allowed_labels is not None:
            keep = [i for i, lab in enumerate(labels) if lab in allowed_labels]
            found_rows = [found_rows[i] for i in keep]
            labels = [labels[i] for i in keep]
            if not found_rows:
                raise FileNotFoundError(
                    f"No samples under image_root={image_root} match allowed_labels={sorted(allowed_labels)} "
                    f"from csv={csv_path}"
                )
        self.label_map = label_map or _infer_label_map(labels)
        for r, lab in zip(found_rows, labels, strict=False):
            img_path = image_root / r["image"]
            if lab not in self.label_map:
                continue
            y = int(self.label_map[lab])
            self.samples.append((img_path, y))

        if not self.samples:
            raise FileNotFoundError(
                f"No samples could be built from {csv_path} under image_root={image_root} after label normalization."
            )
        if strict_missing and missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} images referenced by {csv_path}. Examples: {missing[:10]}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y


class TopDownFeedback(nn.Module):
    def __init__(self, fc_dim: int, conv_channels: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(fc_dim)
        self.s = nn.Parameter(torch.ones(fc_dim))
        self.proj = nn.Conv2d(fc_dim, conv_channels, kernel_size=1, bias=True)

    def forward(self, conv_x: torch.Tensor, fc9: torch.Tensor, lam: float) -> torch.Tensor:
        b, c, h, w = conv_x.shape
        x_fc = self.ln(fc9)
        x_fc = torch.tanh(x_fc)
        x_fc = x_fc * self.s
        x_fc = x_fc * float(lam)
        x_fc = x_fc.view(b, -1, 1, 1)
        f_mod = self.proj(x_fc)
        f_mod = f_mod.expand(-1, -1, h, w)
        x_mod = conv_x * (1.0 + f_mod)
        return x_mod


@dataclass
class ForwardOutput:
    logits: torch.Tensor
    fc9: torch.Tensor


class EmoFBVGG16(nn.Module):
    def __init__(
        self,
        num_classes: int,
        fc_dim: int = 4096,
        freeze_backbone: bool = True,
        freeze_bypass: bool = False,
        feedback_targets: tuple[str, ...] = ("conv4_3", "conv5_3"),
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.fc_dim = fc_dim
        self.feedback_targets = set(feedback_targets)

        vgg = models.vgg16(weights=None)
        self.features = vgg.features
        self.fc6 = vgg.classifier[0]
        self.fc7 = vgg.classifier[3]

        self.bypass_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bypass_fc = nn.Linear(512, fc_dim)

        self.fc8 = nn.Linear(fc_dim * 2, fc_dim)
        self.fc9 = nn.Linear(fc_dim, fc_dim)
        self.fc10 = nn.Linear(fc_dim, num_classes)

        self.fb_conv4 = TopDownFeedback(fc_dim, conv_channels=512)
        self.fb_conv5 = TopDownFeedback(fc_dim, conv_channels=512)

        if freeze_backbone:
            for p in self.features.parameters():
                p.requires_grad = False
            for p in self.fc6.parameters():
                p.requires_grad = False
            for p in self.fc7.parameters():
                p.requires_grad = False

        if freeze_bypass:
            for p in self.bypass_fc.parameters():
                p.requires_grad = False

    def load_backbone_weights(self, weights_path: Path) -> dict[str, Any]:
        raw = torch.load(weights_path, map_location="cpu")
        if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
            state = raw["state_dict"]
        elif isinstance(raw, dict):
            state = raw
        else:
            raise ValueError(f"Unrecognized weights file format: {weights_path}")

        is_vggface_dag = isinstance(state, dict) and any(
            k.startswith("conv1_1.") for k in state.keys()
        )
        if not is_vggface_dag:
            missing, unexpected = self.load_state_dict(state, strict=False)
            return {
                "format": "generic_state_dict",
                "missing_keys": missing,
                "unexpected_keys": unexpected,
            }

        mapping = [
            ("conv1_1", "features.0"),
            ("conv1_2", "features.2"),
            ("conv2_1", "features.5"),
            ("conv2_2", "features.7"),
            ("conv3_1", "features.10"),
            ("conv3_2", "features.12"),
            ("conv3_3", "features.14"),
            ("conv4_1", "features.17"),
            ("conv4_2", "features.19"),
            ("conv4_3", "features.21"),
            ("conv5_1", "features.24"),
            ("conv5_2", "features.26"),
            ("conv5_3", "features.28"),
            ("fc6", "fc6"),
            ("fc7", "fc7"),
        ]

        target_state = self.state_dict()
        loaded: list[str] = []
        skipped: list[dict[str, Any]] = []
        missing_in_source: list[str] = []

        for src_prefix, tgt_prefix in mapping:
            for suffix in ("weight", "bias"):
                src_k = f"{src_prefix}.{suffix}"
                tgt_k = f"{tgt_prefix}.{suffix}"
                if src_k not in state:
                    missing_in_source.append(src_k)
                    continue
                if tgt_k not in target_state:
                    skipped.append({"src": src_k, "tgt": tgt_k, "reason": "missing_target_key"})
                    continue
                src_t = state[src_k]
                tgt_t = target_state[tgt_k]
                if tuple(src_t.shape) != tuple(tgt_t.shape):
                    skipped.append(
                        {
                            "src": src_k,
                            "tgt": tgt_k,
                            "reason": "shape_mismatch",
                            "src_shape": list(src_t.shape),
                            "tgt_shape": list(tgt_t.shape),
                        }
                    )
                    continue
                target_state[tgt_k] = src_t
                loaded.append(tgt_k)

        missing, unexpected = self.load_state_dict(target_state, strict=False)
        return {
            "format": "vgg_face_dag",
            "loaded_param_count": len(loaded),
            "loaded_param_examples": loaded[:20],
            "missing_in_source_count": len(missing_in_source),
            "missing_in_source_examples": missing_in_source[:20],
            "skipped_count": len(skipped),
            "skipped_examples": skipped[:10],
            "load_state_dict_missing_keys": missing,
            "load_state_dict_unexpected_keys": unexpected,
        }

    def _run_features_with_optional_feedback(
        self,
        x: torch.Tensor,
        fc9_source: Optional[torch.Tensor],
        lam: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        conv5_relu: Optional[torch.Tensor] = None

        for i, layer in enumerate(self.features):
            if i == 21:
                x = layer(x)
                if fc9_source is not None and "conv4_3" in self.feedback_targets and lam != 0.0:
                    x = self.fb_conv4(x, fc9_source, lam=lam)
                x = F.relu(x)
                continue
            if i == 22:
                continue
            if i == 28:
                x = layer(x)
                if fc9_source is not None and "conv5_3" in self.feedback_targets and lam != 0.0:
                    x = self.fb_conv5(x, fc9_source, lam=lam)
                x = F.relu(x)
                conv5_relu = x
                continue
            if i == 29:
                continue
            x = layer(x)

        if conv5_relu is None:
            raise RuntimeError("Failed to capture conv5_3 activation")
        return x, conv5_relu

    def forward_once(
        self,
        x: torch.Tensor,
        fc9_source: Optional[torch.Tensor],
        lam: float,
    ) -> ForwardOutput:
        x, conv5_relu = self._run_features_with_optional_feedback(x, fc9_source=fc9_source, lam=lam)

        x = torch.flatten(x, 1)
        x = F.relu(self.fc6(x))
        fc7 = F.relu(self.fc7(x))

        bypass = self.bypass_pool(conv5_relu)
        bypass = torch.flatten(bypass, 1)
        bypass = self.bypass_fc(bypass)

        h = torch.cat([fc7, bypass], dim=1)
        h = F.relu(self.fc8(h))
        fc9 = F.relu(self.fc9(h))
        logits = self.fc10(fc9)
        return ForwardOutput(logits=logits, fc9=fc9)


@torch.no_grad()
def _evaluate(
    model: EmoFBVGG16,
    loader: DataLoader,
    device: torch.device,
    lam: float,
    max_batches: Optional[int],
) -> tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss()

    for b_idx, (x, y) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model.forward_once(x, fc9_source=None, lam=float(lam))
        loss = ce(out.logits, y)
        loss_sum += float(loss.item()) * int(y.shape[0])
        pred = out.logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.shape[0])

    if total == 0:
        return math.nan, math.nan
    return loss_sum / total, correct / total


@torch.no_grad()
def _evaluate_intrinsic(
    model: EmoFBVGG16,
    loader: DataLoader,
    device: torch.device,
    feedback_lambda: float,
    max_batches: Optional[int],
) -> tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss()

    for b_idx, (x, y) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out1 = model.forward_once(x, fc9_source=None, lam=0.0)
        fc9_1 = out1.fc9.detach()
        out2 = model.forward_once(x, fc9_source=fc9_1, lam=float(feedback_lambda))
        loss = ce(out2.logits, y)
        loss_sum += float(loss.item()) * int(y.shape[0])
        pred = out2.logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.shape[0])

    if total == 0:
        return math.nan, math.nan
    return loss_sum / total, correct / total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project_root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
    )
    parser.add_argument("--stimuli_dir", type=str, default=None)
    parser.add_argument("--train_dir", type=str, default=None)
    parser.add_argument("--test_dir", type=str, default=None)
    parser.add_argument("--labels_csv", type=str, default=None)
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--feedback_lambda", type=float, default=1.0)
    parser.add_argument("--no_feedback_loss_weight", type=float, default=1.0)
    parser.add_argument(
        "--early_stop_metric",
        type=str,
        default="avg",
        choices=["avg", "intrinsic", "no_feedback"],
    )
    parser.add_argument(
        "--train_labels",
        type=str,
        default="anger,disgust,fear,happy,sad,surprise",
    )
    parser.add_argument("--freeze_bypass", action="store_true")
    parser.add_argument("--vggface_weights", type=str, default=None)
    parser.add_argument(
        "--class_weighting",
        type=str,
        default="inverse",
        choices=["none", "inverse", "inverse_sqrt"],
    )
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_val_batches", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    stimuli_dir = Path(args.stimuli_dir).resolve() if args.stimuli_dir else project_root / "stimuli"
    train_dir = Path(args.train_dir).resolve() if args.train_dir else (stimuli_dir / "Train" if (stimuli_dir / "Train").exists() else stimuli_dir / "train")
    test_dir = Path(args.test_dir).resolve() if args.test_dir else (stimuli_dir / "test_exp")
    if test_dir.name.lower() != "test_exp":
        raise ValueError(f"Only test_exp is supported. Got test_dir={test_dir}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Missing test_dir: {test_dir}")
    labels_csv = Path(args.labels_csv).resolve() if args.labels_csv else stimuli_dir / "labels.csv"
    train_csv = Path(args.train_csv).resolve() if args.train_csv else labels_csv
    allowed_labels_list = _parse_label_list(args.train_labels)
    allowed_labels = set(allowed_labels_list) if allowed_labels_list is not None else None

    results_dir = project_root / "results"
    train_log_dir = results_dir / "phase1_train"
    _safe_mkdir(train_log_dir)

    device = _resolve_device(args.device)
    _seed_all(args.seed)

    use_amp = args.amp or (device.type == "cuda" and not args.no_amp)

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    ds_all = CsvImageDataset(
        train_dir,
        train_csv,
        transform=None,
        label_map=None,
        strict_missing=False,
        allowed_labels=allowed_labels,
    )
    label_map = ds_all.label_map
    num_classes = len(label_map)
    targets = [y for _, y in ds_all.samples]
    train_idx, val_idx = _stratified_split(targets, val_ratio=args.val_ratio, seed=args.seed)
    train_targets = [targets[i] for i in train_idx]
    class_weights = _compute_class_weights(train_targets, num_classes=num_classes, scheme=str(args.class_weighting))

    ds_train = Subset(
        CsvImageDataset(
            train_dir,
            train_csv,
            transform=train_tf,
            label_map=label_map,
            strict_missing=False,
            allowed_labels=allowed_labels,
        ),
        train_idx,
    )
    ds_val = Subset(
        CsvImageDataset(
            train_dir,
            train_csv,
            transform=val_tf,
            label_map=label_map,
            strict_missing=False,
            allowed_labels=allowed_labels,
        ),
        val_idx,
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    model = EmoFBVGG16(
        num_classes=num_classes,
        freeze_backbone=True,
        freeze_bypass=args.freeze_bypass,
        feedback_targets=("conv4_3", "conv5_3"),
    ).to(device)

    backbone_load_info: Optional[dict[str, Any]] = None
    if args.vggface_weights:
        backbone_load_info = model.load_backbone_weights(Path(args.vggface_weights))
        print(json.dumps({"vggface_weights": args.vggface_weights, **backbone_load_info}, ensure_ascii=False, indent=2))
    else:
        print("Warning: --vggface_weights not provided. Backbone is randomly initialized.")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "adam":
        optim = torch.optim.Adam(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        optim = torch.optim.SGD(
            trainable_params,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    ce = nn.CrossEntropyLoss(weight=class_weights.to(device))

    history: list[dict[str, Any]] = []
    best_val_score = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    best_path = train_log_dir / "phase1_best.pth"

    history_json_path = train_log_dir / "history.json"
    history_csv_path = train_log_dir / "history.csv"
    loss_plot_path = train_log_dir / "loss_curve.png"

    meta = {
        "timestamp_utc": _utc_now_iso(),
        "label_map": label_map,
        "num_classes": num_classes,
        "train_dir": train_dir.as_posix(),
        "train_csv": train_csv.as_posix(),
        "test_dir": test_dir.as_posix(),
        "labels_csv": labels_csv.as_posix(),
        "allowed_train_labels": (sorted(allowed_labels) if allowed_labels is not None else None),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "hyperparams": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "optimizer": args.optimizer,
            "momentum": args.momentum,
            "weight_decay": args.weight_decay,
            "feedback_lambda": args.feedback_lambda,
            "no_feedback_loss_weight": float(args.no_feedback_loss_weight),
            "early_stop_metric": str(args.early_stop_metric),
            "freeze_bypass": bool(args.freeze_bypass),
            "amp": bool(use_amp),
            "class_weighting": str(args.class_weighting),
            "early_stop_patience": int(args.early_stop_patience),
            "early_stop_min_delta": float(args.early_stop_min_delta),
        },
        "train_class_counts": torch.bincount(
            torch.tensor(train_targets, dtype=torch.int64),
            minlength=num_classes,
        ).tolist(),
        "train_class_weights": class_weights.tolist(),
        "vggface_weights": args.vggface_weights,
        "backbone_load_info": backbone_load_info,
        "device": str(device),
        "train_image_count": len(_list_images(train_dir)),
        "train_rows_used": len(ds_all),
        "train_split_count": len(train_idx),
        "val_split_count": len(val_idx),
        "outputs": {
            "best_checkpoint": best_path.as_posix(),
            "history_json": history_json_path.as_posix(),
            "history_csv": history_csv_path.as_posix(),
            "loss_plot": loss_plot_path.as_posix(),
        },
    }

    print(json.dumps({"phase1_meta": meta}, ensure_ascii=False, indent=2))

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        correct_no = 0
        correct_in = 0
        loss_sum_no = 0.0
        loss_sum_in = 0.0

        for b_idx, (x, y) in enumerate(train_loader):
            if args.max_train_batches is not None and b_idx >= args.max_train_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out_no = model.forward_once(x, fc9_source=None, lam=0.0)
                fc9_1 = out_no.fc9.detach()
                out_in = model.forward_once(x, fc9_source=fc9_1, lam=float(args.feedback_lambda))

                loss_in = ce(out_in.logits, y)
                loss_no = ce(out_no.logits, y)
                loss = loss_in + float(args.no_feedback_loss_weight) * loss_no

            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()

            bs = int(y.shape[0])
            loss_sum_in += float(loss_in.item()) * bs
            loss_sum_no += float(loss_no.item()) * bs

            pred_in = out_in.logits.argmax(dim=1)
            pred_no = out_no.logits.argmax(dim=1)
            correct_in += int((pred_in == y).sum().item())
            correct_no += int((pred_no == y).sum().item())
            total += bs

        train_loss_intrinsic = loss_sum_in / total if total else math.nan
        train_loss_no_feedback = loss_sum_no / total if total else math.nan
        train_acc_intrinsic = correct_in / total if total else math.nan
        train_acc_no_feedback = correct_no / total if total else math.nan

        val_loss_no_feedback, val_acc_no_feedback = _evaluate(
            model=model,
            loader=val_loader,
            device=device,
            lam=0.0,
            max_batches=args.max_val_batches,
        )
        val_loss_intrinsic, val_acc_intrinsic = _evaluate_intrinsic(
            model=model,
            loader=val_loader,
            device=device,
            feedback_lambda=float(args.feedback_lambda),
            max_batches=args.max_val_batches,
        )

        if args.early_stop_metric == "no_feedback":
            val_score = val_acc_no_feedback
        elif args.early_stop_metric == "intrinsic":
            val_score = val_acc_intrinsic
        else:
            val_score = (val_acc_no_feedback + val_acc_intrinsic) / 2.0

        row = {
            "epoch": epoch,
            "train_loss": train_loss_intrinsic,
            "train_acc": train_acc_intrinsic,
            "val_loss": val_loss_intrinsic,
            "val_acc": val_acc_intrinsic,
            "train_loss_no_feedback": train_loss_no_feedback,
            "train_acc_no_feedback": train_acc_no_feedback,
            "train_loss_intrinsic": train_loss_intrinsic,
            "train_acc_intrinsic": train_acc_intrinsic,
            "val_loss_no_feedback": val_loss_no_feedback,
            "val_acc_no_feedback": val_acc_no_feedback,
            "val_loss_intrinsic": val_loss_intrinsic,
            "val_acc_intrinsic": val_acc_intrinsic,
            "val_score": val_score,
            "lr": float(optim.param_groups[0]["lr"]),
        }
        history.append(row)

        print(json.dumps({"phase1_epoch": row}, ensure_ascii=False))

        ckpt = {
            "meta": meta,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optim.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_val_score": best_val_score,
            "best_epoch": best_epoch,
            "history": history,
        }

        improved = (not math.isnan(val_score)) and (
            val_score > (best_val_score + float(args.early_stop_min_delta))
        )
        if improved:
            best_val_score = float(val_score)
            best_epoch = int(epoch)
            epochs_without_improve = 0
            ckpt["best_val_score"] = best_val_score
            ckpt["best_epoch"] = best_epoch
            torch.save(ckpt, best_path)
        else:
            epochs_without_improve += 1

        if args.early_stop_patience > 0 and epochs_without_improve >= args.early_stop_patience:
            break

    with open(history_json_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta, "history": history}, ensure_ascii=False, indent=2))

    with history_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "train_acc",
                "val_acc",
                "train_loss_no_feedback",
                "val_loss_no_feedback",
                "train_acc_no_feedback",
                "val_acc_no_feedback",
                "train_loss_intrinsic",
                "val_loss_intrinsic",
                "train_acc_intrinsic",
                "val_acc_intrinsic",
                "val_score",
                "lr",
            ],
        )
        writer.writeheader()
        for r in history:
            writer.writerow(r)

    if not best_path.exists():
        ckpt = {
            "meta": meta,
            "epoch": history[-1]["epoch"] if history else 0,
            "model_state": model.state_dict(),
            "optimizer_state": optim.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_val_score": best_val_score,
            "best_epoch": best_epoch,
            "history": history,
        }
        torch.save(ckpt, best_path)

    plot_code = (
        "import json; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; "
        f"d=json.load(open(r'{history_json_path}','r',encoding='utf-8')); h=d['history']; "
        "epochs=[r['epoch'] for r in h]; "
        "train_losses=[r['train_loss'] for r in h]; val_losses=[r['val_loss'] for r in h]; "
        "plt.figure(figsize=(8,5)); plt.plot(epochs,train_losses,label='train_loss'); plt.plot(epochs,val_losses,label='val_loss'); "
        "plt.xlabel('epoch'); plt.ylabel('loss'); plt.legend(); plt.tight_layout(); "
        f"plt.savefig(r'{loss_plot_path}', dpi=150); plt.close();"
    )
    subprocess.run([sys.executable, "-c", plot_code], check=True)

    print(f"Wrote: {best_path}")
    print(f"Wrote: {history_json_path}")
    print(f"Wrote: {history_csv_path}")
    print(f"Wrote: {loss_plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
