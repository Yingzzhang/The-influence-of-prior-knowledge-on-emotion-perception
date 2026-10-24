from __future__ import annotations

import argparse
import csv
import ctypes
import importlib.util
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class SearchConfig:
    cue_lambda_scale: float
    cue_competition_beta: float
    cue_trial_contrast_scale: float
    cue_source_noise_std: float
    embedding_noise_clear: float
    embedding_noise_medium: float
    embedding_noise_high: float

    def embedding_noise_by_cutoff(self, cutoff_cycles: list[float]) -> dict[str, float]:
        if len(cutoff_cycles) != 3:
            raise ValueError("model1 random sampling expects exactly 3 cutoff cycles")
        return {
            str(float(cutoff_cycles[0])): float(self.embedding_noise_clear),
            str(float(cutoff_cycles[1])): float(self.embedding_noise_medium),
            str(float(cutoff_cycles[2])): float(self.embedding_noise_high),
        }


_CORE_MOD: Any | None = None


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _cuda_total_memory_bytes() -> int | None:
    if not torch.cuda.is_available():
        return None
    try:
        return int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:
        return None


def _available_physical_memory_bytes() -> int | None:
    if os.name != "nt":
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    if not ok:
        return None
    return int(status.ullAvailPhys)


def _recommended_trial_batch_size(*, device: str, cuda_total_memory_bytes: int | None) -> int:
    if str(device).lower() == "cuda":
        total_gb = 0.0 if cuda_total_memory_bytes is None else float(cuda_total_memory_bytes) / float(1024**3)
        if total_gb >= 28.0:
            return 64
        if total_gb >= 20.0:
            return 48
        return 32
    return 16


def _recommended_img_cache_max_items(*, device: str, cuda_total_memory_bytes: int | None) -> int:
    if str(device).lower() == "cuda":
        total_gb = 0.0 if cuda_total_memory_bytes is None else float(cuda_total_memory_bytes) / float(1024**3)
        if total_gb >= 28.0:
            return 64
        if total_gb >= 20.0:
            return 48
        return 32
    return 16


def _load_core_module():
    global _CORE_MOD
    if _CORE_MOD is not None:
        return _CORE_MOD
    core_path = _project_root() / "scripts" / "phase2_odd_one_out_core.py"
    spec = importlib.util.spec_from_file_location("phase2_model1_odd_one_out_core", str(core_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load odd-one-out core: {core_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _CORE_MOD = mod
    return mod


def _parse_float_list(s: str) -> list[float]:
    return [float(part.strip()) for part in str(s).split(",") if part.strip()]


def _parse_noise_labels(s: str) -> list[str]:
    return [str(part).strip() for part in str(s).split(",") if str(part).strip()]


def _round4(value: float) -> float:
    return round(float(value), 4)


def _random_config(rng: random.Random) -> SearchConfig:
    clear = rng.uniform(0.08, 0.16)
    medium = rng.uniform(max(clear, 0.11), 0.20)
    high = rng.uniform(0.06, min(0.16, medium))
    return SearchConfig(
        cue_lambda_scale=_round4(rng.uniform(0.08, 0.24)),
        cue_competition_beta=_round4(rng.uniform(2.0, 12.0)),
        cue_trial_contrast_scale=_round4(rng.uniform(0.2, 1.4)),
        cue_source_noise_std=_round4(rng.uniform(0.0, 0.008)),
        embedding_noise_clear=_round4(clear),
        embedding_noise_medium=_round4(medium),
        embedding_noise_high=_round4(high),
    )


def _metrics_from_accs(accs: dict[tuple[str, float], float], cutoff_cycles: list[float]) -> dict[str, Any]:
    if len(cutoff_cycles) != 3:
        raise ValueError("model1 random sampling expects exactly 3 cutoff cycles")
    clear_cutoff = float(cutoff_cycles[0])
    medium_cutoff = float(cutoff_cycles[1])
    high_cutoff = float(cutoff_cycles[2])
    intrinsic_none = float(accs[("intrinsic", clear_cutoff)])
    intrinsic_medium = float(accs[("intrinsic", medium_cutoff)])
    intrinsic_high = float(accs[("intrinsic", high_cutoff)])
    emotion_none = float(accs[("emotion_cue", clear_cutoff)])
    emotion_medium = float(accs[("emotion_cue", medium_cutoff)])
    emotion_high = float(accs[("emotion_cue", high_cutoff)])

    effect_none = emotion_none - intrinsic_none
    effect_medium = emotion_medium - intrinsic_medium
    effect_high = emotion_high - intrinsic_high
    u_contrast = 0.5 * (effect_none + effect_high) - effect_medium

    cue_main_effect_pass = bool(
        emotion_none >= intrinsic_none and emotion_medium >= intrinsic_medium and emotion_high >= intrinsic_high
    )
    noise_main_effect_pass = bool(
        intrinsic_none >= intrinsic_medium >= intrinsic_high and emotion_none >= emotion_medium >= emotion_high
    )
    accuracy_range_pass = bool(
        all(
            0.25 <= value <= 1.0
            for value in [
                intrinsic_none,
                intrinsic_medium,
                intrinsic_high,
                emotion_none,
                emotion_medium,
                emotion_high,
            ]
        )
    )
    linear_increase_pass = bool(effect_none <= effect_medium <= effect_high and effect_high > effect_none)
    v_shape_pass = bool(effect_none > effect_medium and effect_high > effect_medium)

    if v_shape_pass:
        pattern_label = "v_shape"
    elif linear_increase_pass:
        pattern_label = "linear_increase"
    else:
        pattern_label = "other"

    return {
        "acc_intrinsic_none": intrinsic_none,
        "acc_intrinsic_medium": intrinsic_medium,
        "acc_intrinsic_high": intrinsic_high,
        "acc_emotion_none": emotion_none,
        "acc_emotion_medium": emotion_medium,
        "acc_emotion_high": emotion_high,
        "effect_none": effect_none,
        "effect_medium": effect_medium,
        "effect_high": effect_high,
        "u_contrast": u_contrast,
        "cue_main_effect_pass": cue_main_effect_pass,
        "noise_main_effect_pass": noise_main_effect_pass,
        "accuracy_range_pass": accuracy_range_pass,
        "linear_increase_pass": linear_increase_pass,
        "v_shape_pass": v_shape_pass,
        "pattern_label": pattern_label,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--n_trials", type=int, default=240)
    parser.add_argument("--search_device", type=str, default="auto")
    parser.add_argument("--auto_cuda_min_memory_gb", type=float, default=20.0)
    parser.add_argument("--cutoff_cycles", type=str, default="0,16,6")
    parser.add_argument("--noise_labels", type=str, default="None,Medium,High")
    parser.add_argument("--use_mixed_precision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trial_batch_size", type=int, default=128)
    parser.add_argument("--img_cache_max_items", type=int, default=256)
    parser.add_argument("--out_dir", type=str, default="")
    args = parser.parse_args()
    cutoff_cycles = _parse_float_list(args.cutoff_cycles)
    noise_labels = _parse_noise_labels(args.noise_labels)
    if len(cutoff_cycles) != 3:
        raise ValueError("--cutoff_cycles must contain exactly 3 values for model1")
    if len(noise_labels) != 3:
        raise ValueError("--noise_labels must contain exactly 3 labels for model1")

    requested_device = str(args.search_device).strip().lower()
    if requested_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("--search_device must be one of: auto,cpu,cuda")

    cuda_total_memory_bytes = _cuda_total_memory_bytes()
    resolved_device = requested_device
    if resolved_device == "auto":
        min_cuda_bytes = int(float(args.auto_cuda_min_memory_gb) * (1024**3))
        if cuda_total_memory_bytes is not None and cuda_total_memory_bytes >= min_cuda_bytes:
            resolved_device = "cuda"
        else:
            resolved_device = "cpu"
    if resolved_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --search_device=cuda but CUDA is not available")

    resolved_trial_batch_size = (
        int(args.trial_batch_size)
        if args.trial_batch_size is not None
        else _recommended_trial_batch_size(device=resolved_device, cuda_total_memory_bytes=cuda_total_memory_bytes)
    )
    resolved_img_cache_max_items = (
        int(args.img_cache_max_items)
        if args.img_cache_max_items is not None
        else _recommended_img_cache_max_items(device=resolved_device, cuda_total_memory_bytes=cuda_total_memory_bytes)
    )

    rng = random.Random(int(args.seed))
    out_dir = (
        Path(args.out_dir).resolve()
        if str(args.out_dir).strip()
        else _project_root() / "results" / "phase2_model1_random_sampling"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "model1_random_samples.csv"
    out_json = out_dir / "model1_random_summary.json"

    print(
        f"[model1_random] device={resolved_device} "
        f"cuda_total_memory_gb="
        f"{(float(cuda_total_memory_bytes) / float(1024**3)) if cuda_total_memory_bytes is not None else 0.0:.1f} "
        f"trial_batch_size={resolved_trial_batch_size} "
        f"img_cache_max_items={resolved_img_cache_max_items} "
        f"use_mixed_precision={bool(args.use_mixed_precision) and resolved_device == 'cuda'} "
        f"cutoff_cycles={[float(c) for c in cutoff_cycles]} "
        f"noise_labels={noise_labels} "
        f"samples={int(args.n_samples)} trials={int(args.n_trials)}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    pattern_counts = {"linear_increase": 0, "v_shape": 0, "other": 0}
    mod = _load_core_module()
    evaluator = mod.OddOneOutEvaluator(
        project_root=_project_root(),
        test_dir=_project_root() / "stimuli" / "test_exp",
        phase1_ckpt=_project_root() / "results" / "phase1_train" / "phase1_best.pth",
        phase1_script=_project_root() / "scripts" / "01_phase1_train_emotion.py",
        prototypes_npz=_project_root() / "results" / "phase2_prototypes" / "prototypes_fc9.npz",
        device=torch.device(resolved_device),
        seed=int(args.seed),
        feedback_lambda=None,
        cue_lambda_scale=0.12,
        cue_competition_beta=8.0,
        cue_trial_contrast_scale=0.6,
        cue_source_noise_std=0.002,
        cutoffs=cutoff_cycles,
        noise_labels=noise_labels,
        butterworth_order=2,
        low_intensity=0.60,
        high_intensity=0.80,
        pixel_noise_std=0.0,
        img_cache_max_items=int(resolved_img_cache_max_items),
        emotions=["anger", "disgust", "fear", "sad"],
        modes=["intrinsic", "emotion_cue"],
        use_mixed_precision=bool(args.use_mixed_precision),
    )

    for sample_idx in range(int(args.n_samples)):
        config = _random_config(rng)
        print(
            f"[model1_random] sample {sample_idx + 1}/{int(args.n_samples)} "
            f"({100.0 * float(sample_idx + 1) / float(max(1, int(args.n_samples))):.1f}%) "
            f"config={config}",
            flush=True,
        )
        evaluator.cue_lambda_scale = float(config.cue_lambda_scale)
        evaluator.cue_competition_beta = float(config.cue_competition_beta)
        evaluator.cue_trial_contrast_scale = float(config.cue_trial_contrast_scale)
        evaluator.cue_source_noise_std = float(config.cue_source_noise_std)
        accs = evaluator.evaluate(
            n_trials=int(args.n_trials),
            trial_batch_size=int(resolved_trial_batch_size),
            embedding_noise_by_cutoff=config.embedding_noise_by_cutoff(cutoff_cycles),
        )
        metrics = _metrics_from_accs(accs, cutoff_cycles)
        pattern_counts[str(metrics["pattern_label"])] += 1
        rows.append(
            {
                "sample_index": int(sample_idx + 1),
                "cue_lambda_scale": config.cue_lambda_scale,
                "cue_competition_beta": config.cue_competition_beta,
                "cue_trial_contrast_scale": config.cue_trial_contrast_scale,
                "cue_source_noise_std": config.cue_source_noise_std,
                "embedding_noise_clear": config.embedding_noise_clear,
                "embedding_noise_medium": config.embedding_noise_medium,
                "embedding_noise_high": config.embedding_noise_high,
                **metrics,
            }
        )

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    valid_rows = [row for row in rows if bool(row["accuracy_range_pass"])]
    summary = {
        "model_name": "model1_noise_compensation_only",
        "script": Path(__file__).name,
        "seed": int(args.seed),
        "n_samples": int(args.n_samples),
        "n_trials": int(args.n_trials),
        "device": resolved_device,
        "cutoff_cycles": [float(c) for c in cutoff_cycles],
        "noise_labels": [str(label) for label in noise_labels],
        "use_mixed_precision": bool(args.use_mixed_precision) and resolved_device == "cuda",
        "cuda_total_memory_bytes": int(cuda_total_memory_bytes) if cuda_total_memory_bytes is not None else None,
        "available_physical_memory_bytes": (
            int(_available_physical_memory_bytes()) if resolved_device == "cpu" else None
        ),
        "trial_batch_size": int(resolved_trial_batch_size),
        "img_cache_max_items": int(resolved_img_cache_max_items),
        "filters": {
            "accuracy_min": 0.25,
            "accuracy_max": 1.0,
        },
        "counts": {
            "accuracy_range_pass": sum(1 for row in rows if bool(row["accuracy_range_pass"])),
            "cue_main_effect_pass": sum(1 for row in rows if bool(row["cue_main_effect_pass"])),
            "noise_main_effect_pass": sum(1 for row in rows if bool(row["noise_main_effect_pass"])),
            "linear_increase": int(pattern_counts["linear_increase"]),
            "v_shape": int(pattern_counts["v_shape"]),
            "other": int(pattern_counts["other"]),
        },
        "mean_effects_all_samples": {
            "None": sum(float(row["effect_none"]) for row in rows) / max(1, len(rows)),
            "Medium": sum(float(row["effect_medium"]) for row in rows) / max(1, len(rows)),
            "High": sum(float(row["effect_high"]) for row in rows) / max(1, len(rows)),
        },
        "mean_effects_accuracy_range_pass": {
            "None": sum(float(row["effect_none"]) for row in valid_rows) / max(1, len(valid_rows)),
            "Medium": sum(float(row["effect_medium"]) for row in valid_rows) / max(1, len(valid_rows)),
            "High": sum(float(row["effect_high"]) for row in valid_rows) / max(1, len(valid_rows)),
        },
        "outputs": {
            "csv": out_csv.as_posix(),
            "json": out_json.as_posix(),
        },
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
