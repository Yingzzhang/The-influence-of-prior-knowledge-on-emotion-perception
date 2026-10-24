# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import torch

CORE_MOD: Any | None = None


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_core_module():
    global CORE_MOD
    if CORE_MOD is not None:
        return CORE_MOD
    core_path = _project_root() / "scripts" / "phase2_odd_one_out_core.py"
    spec = importlib.util.spec_from_file_location("phase2_model2_sweep_core", str(core_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load odd-one-out core: {core_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    CORE_MOD = mod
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


def _run_single_config(
    mod,
    project_root: Path,
    device: torch.device,
    seed: int,
    n_trials: int,
    trial_batch_size: int,
    img_cache_max_items: int,
    use_mixed_precision: bool,
    cutoff_cycles: list[float],
    noise_labels: list[str],
    embedding_noise_by_cutoff: dict[str, float],
    cue_lambda_scale: float,
    cue_competition_beta: float,
    cue_trial_contrast_scale: float,
    cue_source_noise_std: float,
    cue_attention_scale: float,
    cue_attention_beta: float,
    cue_readout_scale: float,
) -> dict[str, Any]:
    evaluator = mod.OddOneOutEvaluator(
        project_root=project_root,
        test_dir=project_root / "stimuli" / "test_exp",
        phase1_ckpt=project_root / "results" / "phase1_train" / "phase1_best.pth",
        phase1_script=project_root / "scripts" / "01_phase1_train_emotion.py",
        prototypes_npz=project_root / "results" / "phase2_prototypes" / "prototypes_fc9.npz",
        device=device,
        seed=int(seed),
        feedback_lambda=None,
        cue_lambda_scale=float(cue_lambda_scale),
        cue_competition_beta=float(cue_competition_beta),
        cue_trial_contrast_scale=float(cue_trial_contrast_scale),
        cue_source_noise_std=float(cue_source_noise_std),
        model_variant="model2_attention",
        cue_attention_scale=float(cue_attention_scale),
        cue_attention_beta=float(cue_attention_beta),
        cue_readout_scale=float(cue_readout_scale),
        cutoffs=[float(c) for c in cutoff_cycles],
        noise_labels=[str(label) for label in noise_labels],
        butterworth_order=2,
        low_intensity=0.60,
        high_intensity=0.80,
        pixel_noise_std=0.0,
        img_cache_max_items=int(img_cache_max_items),
        emotions=["anger", "disgust", "fear", "sad"],
        modes=["intrinsic", "emotion_cue"],
        use_mixed_precision=bool(use_mixed_precision),
    )
    accs = evaluator.evaluate(
        n_trials=int(n_trials),
        trial_batch_size=int(trial_batch_size),
        embedding_noise_by_cutoff=embedding_noise_by_cutoff,
    )

    accuracy: dict[str, float] = {}
    conceptual_effect: dict[str, float] = {}
    for cutoff, noise_label in zip(cutoff_cycles, noise_labels, strict=True):
        intrinsic_acc = float(accs[("intrinsic", float(cutoff))])
        cue_acc = float(accs[("emotion_cue", float(cutoff))])
        effect = cue_acc - intrinsic_acc
        accuracy[f"intrinsic|{noise_label}"] = intrinsic_acc
        accuracy[f"emotion_cue|{noise_label}"] = cue_acc
        conceptual_effect[str(noise_label)] = effect

    effect_none = float(conceptual_effect[noise_labels[0]])
    effect_medium = float(conceptual_effect[noise_labels[1]])
    effect_high = float(conceptual_effect[noise_labels[2]])
    u_contrast = 0.5 * (effect_none + effect_high) - effect_medium
    balance = effect_high - effect_none

    return {
        "accuracy": accuracy,
        "conceptual_effect": conceptual_effect,
        "u_contrast": _round4(u_contrast),
        "balance": _round4(balance),
        "pattern_label": _pattern_label(effect_none, effect_medium, effect_high),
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
    }


SWEEP_SPECS: dict[str, dict[str, Any]] = {
    "cue_attention_scale": {
        "default": 0.45,
        "values": [0.0, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75],
        "label": "Attention Scale",
    },
    "cue_attention_beta": {
        "default": 5.0,
        "values": [1.0, 3.0, 5.0, 7.0, 9.0],
        "label": "Attention Beta",
    },
    "cue_lambda_scale": {
        "default": 0.55,
        "values": [0.25, 0.40, 0.55, 0.70, 0.85],
        "label": "Lambda Scale (conceptual pull)",
    },
    "cue_readout_scale": {
        "default": 0.35,
        "values": [0.0, 0.10, 0.20, 0.30, 0.35, 0.45, 0.60],
        "label": "Readout Scale",
    },
}

GRID_SWEEP_SPECS: dict[str, dict[str, Any]] = {
    "attention_scale_x_lambda_scale": {
        "param1": "cue_attention_scale",
        "param1_values": [0.10, 0.20, 0.30, 0.45, 0.60],
        "param2": "cue_lambda_scale",
        "param2_values": [0.25, 0.40, 0.55, 0.70, 0.85],
        "label": "attention_scale x lambda_scale",
    },
}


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
    parser.add_argument("--cue_lambda_scale", type=float, default=0.55)
    parser.add_argument("--cue_competition_beta", type=float, default=8.0)
    parser.add_argument("--cue_trial_contrast_scale", type=float, default=0.35)
    parser.add_argument("--cue_source_noise_std", type=float, default=0.0)
    parser.add_argument("--cue_attention_scale", type=float, default=0.45)
    parser.add_argument("--cue_attention_beta", type=float, default=5.0)
    parser.add_argument("--cue_readout_scale", type=float, default=0.35)
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--sweep", type=str, default="all",
                        help="Which params to sweep: all, attention_scale, attention_beta, lambda_scale, readout_scale, grid")
    args = parser.parse_args()

    cutoff_cycles = _parse_float_list(args.cutoff_cycles)
    noise_labels = _parse_noise_labels(args.noise_labels)
    if len(cutoff_cycles) != 3:
        raise ValueError("--cutoff_cycles must contain exactly 3 values")
    if len(noise_labels) != 3:
        raise ValueError("--noise_labels must contain exactly 3 labels")

    requested_device = str(args.device).strip().lower()
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)

    embedding_noise_by_cutoff = _parse_embedding_noise(args.embedding_noise_by_cutoff)
    out_dir = (
        Path(args.out_dir).resolve()
        if str(args.out_dir).strip()
        else _project_root() / "results" / "phase2_model2_sweep"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    project_root = _project_root()
    mod = _load_core_module()

    default_config = {
        "cue_lambda_scale": float(args.cue_lambda_scale),
        "cue_competition_beta": float(args.cue_competition_beta),
        "cue_trial_contrast_scale": float(args.cue_trial_contrast_scale),
        "cue_source_noise_std": float(args.cue_source_noise_std),
        "cue_attention_scale": float(args.cue_attention_scale),
        "cue_attention_beta": float(args.cue_attention_beta),
        "cue_readout_scale": float(args.cue_readout_scale),
    }

    all_rows: list[dict[str, Any]] = []
    is_grid = False
    is_1d = False

    if args.sweep == "grid":
        is_grid = True
        for grid_name, grid_spec in GRID_SWEEP_SPECS.items():
            p1 = grid_spec["param1"]
            p2 = grid_spec["param2"]
            vals1 = grid_spec["param1_values"]
            vals2 = grid_spec["param2_values"]
            for v1 in vals1:
                for v2 in vals2:
                    config = dict(default_config)
                    config[p1] = float(v1)
                    config[p2] = float(v2)
                    desc = f"{grid_name}: {p1}={v1}, {p2}={v2}"
                    print(f"[sweep grid] running {desc} ...", flush=True)
                    result = _run_single_config(
                        mod=mod, project_root=project_root, device=device,
                        seed=int(args.seed), n_trials=int(args.n_trials),
                        trial_batch_size=int(args.trial_batch_size),
                        img_cache_max_items=int(args.img_cache_max_items),
                        use_mixed_precision=bool(args.use_mixed_precision),
                        cutoff_cycles=cutoff_cycles, noise_labels=noise_labels,
                        embedding_noise_by_cutoff=embedding_noise_by_cutoff,
                        **config,
                    )
                    row = {
                        "sweep_param": grid_name,
                        "param1": p1, "param1_value": float(v1),
                        "param2": p2, "param2_value": float(v2),
                        **config, **result,
                    }
                    all_rows.append(row)
                    print(
                        f"[sweep grid] {desc} -> pattern={result['pattern_label']} "
                        f"u_contrast={result['u_contrast']} balance={result['balance']} "
                        f"effects=({_round4(result['conceptual_effect'][noise_labels[0]])}, "
                        f"{_round4(result['conceptual_effect'][noise_labels[1]])}, "
                        f"{_round4(result['conceptual_effect'][noise_labels[2]])})",
                        flush=True,
                    )
    else:
        is_1d = True
        sweep_params_to_run = [k for k in SWEEP_SPECS if args.sweep == "all" or k == args.sweep]
        if not sweep_params_to_run:
            raise ValueError(f"No sweep parameters matched --sweep={args.sweep}")

        for param_name in sweep_params_to_run:
            spec = SWEEP_SPECS[param_name]
            values = list(spec["values"])
            for val in values:
                config = dict(default_config)
                config[param_name] = float(val)
                desc = f"{param_name}={val}"
                print(f"[sweep] running {desc} ...", flush=True)

                result = _run_single_config(
                    mod=mod, project_root=project_root, device=device,
                    seed=int(args.seed), n_trials=int(args.n_trials),
                    trial_batch_size=int(args.trial_batch_size),
                    img_cache_max_items=int(args.img_cache_max_items),
                    use_mixed_precision=bool(args.use_mixed_precision),
                    cutoff_cycles=cutoff_cycles, noise_labels=noise_labels,
                    embedding_noise_by_cutoff=embedding_noise_by_cutoff,
                    **config,
                )

                row = {
                    "sweep_param": param_name,
                    "param_value": float(val),
                    **config,
                    **result,
                }
                all_rows.append(row)

                print(
                    f"[sweep] {desc} -> pattern={result['pattern_label']} "
                    f"u_contrast={result['u_contrast']} balance={result['balance']} "
                    f"effects=({_round4(result['conceptual_effect'][noise_labels[0]])}, "
                    f"{_round4(result['conceptual_effect'][noise_labels[1]])}, "
                    f"{_round4(result['conceptual_effect'][noise_labels[2]])})",
                    flush=True,
                )

    # --- save per-run details ---
    per_run_json = out_dir / "sweep_per_run.json"
    per_run_json.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- save flattened CSV ---
    csv_path = out_dir / "sweep_summary.csv"
    fieldnames = [
        "sweep_param",
    ]
    if is_1d:
        fieldnames.append("param_value")
    if is_grid:
        fieldnames.extend(["param1", "param1_value", "param2", "param2_value"])
    fieldnames.extend([
        "cue_lambda_scale", "cue_competition_beta",
        "cue_trial_contrast_scale", "cue_source_noise_std",
        "cue_attention_scale", "cue_attention_beta", "cue_readout_scale",
        "effect_None", "effect_Medium", "effect_High",
        "u_contrast", "balance", "pattern_label",
        "cue_main_effect_pass", "noise_main_effect_pass",
    ])
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in all_rows:
            flat = dict(row)
            effects = flat.get("conceptual_effect", {})
            if isinstance(effects, dict):
                flat["effect_None"] = effects.get(noise_labels[0])
                flat["effect_Medium"] = effects.get(noise_labels[1])
                flat["effect_High"] = effects.get(noise_labels[2])
            writer.writerow(flat)

    # --- build summary report ---
    report = {
        "description": "Model 2 parameter sensitivity sweep",
        "default_config": default_config,
        "cutoff_cycles": [float(c) for c in cutoff_cycles],
        "noise_labels": noise_labels,
        "embedding_noise_by_cutoff": embedding_noise_by_cutoff,
        "n_trials": int(args.n_trials),
        "seed": int(args.seed),
        "device": str(device),
        "sweep_type": "grid" if is_grid else "1d",
        "sweep_summary": {},
        "recommendations": {},
    }

    if is_1d:
        for param_name in set(r["sweep_param"] for r in all_rows):
            param_rows = [r for r in all_rows if r["sweep_param"] == param_name]
            report["sweep_summary"][param_name] = {
                "values": [r["param_value"] for r in param_rows],
                "effects_None": [r["conceptual_effect"][noise_labels[0]] for r in param_rows],
                "effects_Medium": [r["conceptual_effect"][noise_labels[1]] for r in param_rows],
                "effects_High": [r["conceptual_effect"][noise_labels[2]] for r in param_rows],
                "u_contrast": [r["u_contrast"] for r in param_rows],
                "balance": [r["balance"] for r in param_rows],
                "pattern_label": [r["pattern_label"] for r in param_rows],
            }

    if is_grid:
        for grid_name in GRID_SWEEP_SPECS:
            grid_rows = [r for r in all_rows if r["sweep_param"] == grid_name]
            if not grid_rows:
                continue
            vals1 = sorted(set(r["param1_value"] for r in grid_rows))
            vals2 = sorted(set(r["param2_value"] for r in grid_rows))
            lookup: dict[tuple[float, float], dict[str, Any]] = {}
            for r in grid_rows:
                k = (float(r["param1_value"]), float(r["param2_value"]))
                lookup[k] = r
            grid_data: list[list[dict[str, Any] | None]] = []
            for v2 in vals2:
                row_data: list[dict[str, Any] | None] = []
                for v1 in vals1:
                    row_data.append(lookup.get((v1, v2)))
                grid_data.append(row_data)
            report["sweep_summary"][grid_name] = {
                "param1": grid_spec["param1"],
                "param2": grid_spec["param2"],
                "param1_values": vals1,
                "param2_values": vals2,
                "label": grid_spec["label"],
                "grid_data": [
                    [
                        {
                            "pattern_label": cell["pattern_label"],
                            "u_contrast": cell["u_contrast"],
                            "balance": cell["balance"],
                            "cu_main_effect_pass": cell.get("cue_main_effect_pass", False),
                            "effects_None": cell["conceptual_effect"][noise_labels[0]],
                            "effects_Medium": cell["conceptual_effect"][noise_labels[1]],
                            "effects_High": cell["conceptual_effect"][noise_labels[2]],
                        } if cell else None
                        for cell in row_data
                    ]
                    for row_data in grid_data
                ],
            }

    # --- find recommendations for balanced V-shape params ---
    recommendations: list[dict[str, Any]] = []
    for row in all_rows:
        if not row.get("cue_main_effect_pass", False):
            continue
        if row["pattern_label"] != "v_shape":
            continue
        eff_n = row["conceptual_effect"][noise_labels[0]]
        eff_h = row["conceptual_effect"][noise_labels[2]]
        rec = {
            "param_info": (
                f"{row['sweep_param']}={row.get('param_value', 'N/A')}"
                if is_1d else
                f"{row.get('param1','')}={row['param1_value']}, "
                f"{row.get('param2','')}={row['param2_value']}"
            ),
            "u_contrast": row["u_contrast"],
            "balance": row["balance"],
            "none_effect": eff_n,
            "high_effect": eff_h,
            "score": row["u_contrast"] + 0.5 * row["balance"],
        }
        recommendations.append(rec)
    recommendations.sort(key=lambda x: x["score"], reverse=True)
    report["recommendations"] = recommendations[:5]

    report_json = out_dir / "sweep_report.json"
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[sweep] wrote {per_run_json}")
    print(f"[sweep] wrote {csv_path}")
    print(f"[sweep] wrote {report_json}")

    # Print top recommendations
    if recommendations:
        print("\n=== TOP RECOMMENDATIONS FOR BALANCED V-SHAPE ===")
        for i, rec in enumerate(recommendations[:3]):
            print(f"  #{i+1} {rec['param_info']}: "
                  f"U-contrast={rec['u_contrast']:.4f} "
                  f"balance={rec['balance']:.4f} "
                  f"effects=({rec['none_effect']:.4f}, {rec['high_effect']:.4f}) "
                  f"score={rec['score']:.4f}")
        print("  (balance > 0 means High effect > None effect)")

    print("[sweep] done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
