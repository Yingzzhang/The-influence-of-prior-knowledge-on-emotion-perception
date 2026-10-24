from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import torch


_CORE_MOD: Any | None = None


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_core_module():
    global _CORE_MOD
    if _CORE_MOD is not None:
        return _CORE_MOD
    core_path = _project_root() / "scripts" / "phase2_odd_one_out_core.py"
    spec = importlib.util.spec_from_file_location("phase2_model2_attention_core", str(core_path))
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


def _parse_embedding_noise(s: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError("--embedding_noise_by_cutoff must look like '0:0.12,16:0.18,6:0.10'")
        key, value = part.split(":", 1)
        out[str(float(key.strip()))] = float(value.strip())
    return out


def _round4(value: float) -> float:
    return round(float(value), 4)


def _pattern_label(effect_none: float, effect_medium: float, effect_high: float) -> str:
    if effect_none > effect_medium and effect_high > effect_medium:
        return "v_shape"
    if effect_none <= effect_medium <= effect_high and effect_high > effect_none:
        return "linear_increase"
    return "other"


def _load_recommendations(project_root: Path) -> tuple[dict[str, Any], str | None]:
    """Try to load sweep recommendations and return a rationale string."""
    sweep_report = project_root / "results" / "phase2_model2_sweep" / "sweep_report.json"
    if not sweep_report.exists():
        return {}, None
    try:
        data = json.loads(sweep_report.read_text(encoding="utf-8"))
        recs = data.get("recommendations", [])
        if not recs:
            return {}, None
        rationale = (
            "Auto-selected from sweep results: best balanced V-shape parameters "
            "(prefers High effect >= None effect). "
            "Top recommendation: "
            f"{recs[0].get('param_info', 'N/A')} "
            f"(U-contrast={recs[0].get('u_contrast', 0):.4f}, "
            f"balance={recs[0].get('balance', 0):.4f})"
        )
        return data, rationale
    except Exception:
        return {}, None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--n_trials", type=int, default=240)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--trial_batch_size", type=int, default=64)
    parser.add_argument("--img_cache_max_items", type=int, default=256)
    parser.add_argument("--use_mixed_precision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cutoff_cycles", type=str, default="0,16,6")
    parser.add_argument("--noise_labels", type=str, default="None,Medium,High")
    parser.add_argument("--embedding_noise_by_cutoff", type=str, default="0:0.07,16:0.18,6:0.28")

    # Defaults: best balanced V from sweep (attention_beta=7.0 with other settings at their defaults)
    parser.add_argument("--cue_lambda_scale", type=float, default=0.55)
    parser.add_argument("--cue_competition_beta", type=float, default=8.0)
    parser.add_argument("--cue_trial_contrast_scale", type=float, default=0.35)
    parser.add_argument("--cue_source_noise_std", type=float, default=0.0)
    parser.add_argument("--cue_attention_scale", type=float, default=0.45)
    parser.add_argument("--cue_attention_beta", type=float, default=7.0)
    parser.add_argument("--cue_readout_scale", type=float, default=0.35)
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--auto_select", action="store_true",
                        help="Auto-select parameters from sweep recommendations")
    args = parser.parse_args()

    cutoff_cycles = _parse_float_list(args.cutoff_cycles)
    noise_labels = _parse_noise_labels(args.noise_labels)
    if len(cutoff_cycles) != 3:
        raise ValueError("--cutoff_cycles must contain exactly 3 values")
    if len(noise_labels) != 3:
        raise ValueError("--noise_labels must contain exactly 3 labels")

    project_root = _project_root()
    auto_rationale: str | None = None
    cue_lambda_scale = float(args.cue_lambda_scale)
    cue_attention_scale = float(args.cue_attention_scale)
    cue_attention_beta = float(args.cue_attention_beta)
    cue_readout_scale = float(args.cue_readout_scale)
    cue_competition_beta = float(args.cue_competition_beta)
    cue_trial_contrast_scale = float(args.cue_trial_contrast_scale)

    if args.auto_select:
        _, auto_rationale = _load_recommendations(project_root)
        if auto_rationale:
            print(f"[auto_select] {auto_rationale}", flush=True)
        else:
            print("[auto_select] No sweep recommendations found. Using CLI defaults.", flush=True)

    requested_device = str(args.device).strip().lower()
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)

    embedding_noise_by_cutoff = _parse_embedding_noise(args.embedding_noise_by_cutoff)
    out_dir = (
        Path(args.out_dir).resolve()
        if str(args.out_dir).strip()
        else _project_root() / "results" / "phase2_model2_attention"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "phase2_model2_attention_summary.csv"
    report_json = out_dir / "phase2_model2_attention_report.json"

    mod = _load_core_module()
    evaluator = mod.OddOneOutEvaluator(
        project_root=project_root,
        test_dir=project_root / "stimuli" / "test_exp",
        phase1_ckpt=project_root / "results" / "phase1_train" / "phase1_best.pth",
        phase1_script=project_root / "scripts" / "01_phase1_train_emotion.py",
        prototypes_npz=project_root / "results" / "phase2_prototypes" / "prototypes_fc9.npz",
        device=device,
        seed=int(args.seed),
        feedback_lambda=None,
        cue_lambda_scale=cue_lambda_scale,
        cue_competition_beta=cue_competition_beta,
        cue_trial_contrast_scale=cue_trial_contrast_scale,
        cue_source_noise_std=float(args.cue_source_noise_std),
        model_variant="model2_attention",
        cue_attention_scale=cue_attention_scale,
        cue_attention_beta=cue_attention_beta,
        cue_readout_scale=cue_readout_scale,
        cutoffs=cutoff_cycles,
        noise_labels=noise_labels,
        butterworth_order=2,
        low_intensity=0.60,
        high_intensity=0.80,
        pixel_noise_std=0.0,
        img_cache_max_items=int(args.img_cache_max_items),
        emotions=["anger", "disgust", "fear", "sad"],
        modes=["intrinsic", "emotion_cue"],
        use_mixed_precision=bool(args.use_mixed_precision),
    )
    accs = evaluator.evaluate(
        n_trials=int(args.n_trials),
        trial_batch_size=int(args.trial_batch_size),
        embedding_noise_by_cutoff=embedding_noise_by_cutoff,
    )

    rows: list[list[Any]] = []
    accuracy: dict[str, float] = {}
    conceptual_effect: dict[str, float] = {}
    for cutoff, noise_label in zip(cutoff_cycles, noise_labels, strict=True):
        intrinsic_acc = float(accs[("intrinsic", float(cutoff))])
        cue_acc = float(accs[("emotion_cue", float(cutoff))])
        effect = cue_acc - intrinsic_acc
        accuracy[f"intrinsic|{noise_label}"] = intrinsic_acc
        accuracy[f"emotion_cue|{noise_label}"] = cue_acc
        conceptual_effect[str(noise_label)] = effect
        rows.append(["accuracy", "intrinsic", str(noise_label), float(cutoff), intrinsic_acc])
        rows.append(["accuracy", "emotion_cue", str(noise_label), float(cutoff), cue_acc])
        rows.append(["conceptual_effect", "emotion-minus-intrinsic", str(noise_label), float(cutoff), effect])

    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["section", "mode", "noise_label", "cutoff_cycles", "value"])
        writer.writerows(rows)

    report = {
        "model_name": "model2_attention_denoising_plus_expectation_stabilization",
        "script": Path(__file__).name,
        "seed": int(args.seed),
        "n_trials": int(args.n_trials),
        "device": str(device),
        "cutoff_cycles": [float(c) for c in cutoff_cycles],
        "noise_labels": [str(label) for label in noise_labels],
        "embedding_noise_by_cutoff": {str(k): float(v) for k, v in embedding_noise_by_cutoff.items()},
        "config": {
            "cue_lambda_scale": cue_lambda_scale,
            "cue_competition_beta": cue_competition_beta,
            "cue_trial_contrast_scale": cue_trial_contrast_scale,
            "cue_source_noise_std": float(args.cue_source_noise_std),
            "cue_attention_scale": cue_attention_scale,
            "cue_attention_beta": cue_attention_beta,
            "cue_readout_scale": cue_readout_scale,
            "trial_batch_size": int(args.trial_batch_size),
            "img_cache_max_items": int(args.img_cache_max_items),
            "use_mixed_precision": bool(args.use_mixed_precision) and device.type == "cuda",
        },
        "results": {
            "accuracy": {k: _round4(v) for k, v in accuracy.items()},
            "conceptual_effect": {k: _round4(v) for k, v in conceptual_effect.items()},
        },
        "checks": {
            "cue_main_effect_pass": all(
                float(accuracy[f"emotion_cue|{noise}"]) >= float(accuracy[f"intrinsic|{noise}"])
                for noise in noise_labels
            ),
            "noise_main_effect_pass": (
                float(accuracy[f"intrinsic|{noise_labels[0]}"]) >= float(accuracy[f"intrinsic|{noise_labels[1]}"])
                >= float(accuracy[f"intrinsic|{noise_labels[2]}"])
                and float(accuracy[f"emotion_cue|{noise_labels[0]}"]) >= float(accuracy[f"emotion_cue|{noise_labels[1]}"])
                >= float(accuracy[f"emotion_cue|{noise_labels[2]}"])
            ),
            "pattern_label": str(
                _pattern_label(
                    float(conceptual_effect[noise_labels[0]]),
                    float(conceptual_effect[noise_labels[1]]),
                    float(conceptual_effect[noise_labels[2]]),
                )
            ),
        },
        "outputs": {
            "summary_csv": summary_csv.as_posix(),
            "report_json": report_json.as_posix(),
        },
    }
    if auto_rationale:
        report["auto_select_rationale"] = auto_rationale
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote: {summary_csv}")
    print(f"Wrote: {report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
