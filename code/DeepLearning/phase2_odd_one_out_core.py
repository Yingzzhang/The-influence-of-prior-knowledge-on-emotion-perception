from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import random
import re
import sys
import urllib.request
from collections import OrderedDict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)


def _remove_file_if_exists(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return


def _load_search_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _search_target(summary: dict[str, Any], mode: str, cutoff_cycles: float) -> Optional[float]:
    targets = summary.get("targets")
    if not isinstance(targets, list):
        return None
    for item in targets:
        if not isinstance(item, dict):
            continue
        if str(item.get("mode")) != str(mode):
            continue
        try:
            cutoff = float(item.get("cutoff_cycles"))
            target = float(item.get("target_accuracy"))
        except (TypeError, ValueError):
            continue
        if abs(cutoff - float(cutoff_cycles)) <= 1e-9:
            return target
    return None


def _search_embedding_noise_by_cutoff(summary: dict[str, Any]) -> dict[str, float]:
    raw = summary.get("best_embedding_noise_by_cutoff")
    if not isinstance(raw, dict):
        raw = summary.get("embedding_noise_by_cutoff")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for key, value in raw.items():
        try:
            out[str(float(key))] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def _search_recommended_n_trials(summary: dict[str, Any]) -> Optional[int]:
    recommended = summary.get("recommended_run_args")
    if isinstance(recommended, dict):
        try:
            value = int(recommended.get("n_trials"))
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass
    try:
        value = int(summary.get("best_eval_n_trials"))
        if value > 0:
            return value
    except (TypeError, ValueError):
        return None
    return None


_DEBUG_CFG: Optional[tuple[str, str]] = None
_DEBUG_RUN_ID = "post-fix"
LAST_RUN_REPORT: Optional[dict[str, Any]] = None


def _debug_report(hypothesis_id: str, location: str, msg: str, data: dict[str, Any]) -> None:
    global _DEBUG_CFG
    if _DEBUG_CFG is None:
        env_path = Path(__file__).resolve().parents[1] / ".dbg" / "emotion-cue-chance.env"
        url = ""
        session_id = ""
        try:
            text = env_path.read_text(encoding="utf-8")
            for line in text.splitlines():
                if line.startswith("DEBUG_SERVER_URL="):
                    url = line.split("=", 1)[1].strip()
                elif line.startswith("DEBUG_SESSION_ID="):
                    session_id = line.split("=", 1)[1].strip()
        except Exception:
            _DEBUG_CFG = ("", "")
        else:
            _DEBUG_CFG = (url, session_id)
    url, session_id = _DEBUG_CFG
    if not url or not session_id:
        return
    try:
        payload = {
            "sessionId": session_id,
            "runId": _DEBUG_RUN_ID,
            "hypothesisId": str(hypothesis_id),
            "location": str(location),
            "msg": f"[DEBUG] {msg}",
            "data": data,
            "ts": int(datetime.now(timezone.utc).timestamp() * 1000.0),
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=1.5).read()
    except Exception:
        return


def _require_torch_conda_env() -> None:
    env_name = str(os.environ.get("CONDA_DEFAULT_ENV", "")).strip().lower()
    exe = str(Path(sys.executable).resolve()).lower()
    looks_like_torch_env = env_name == "torch" or "\\envs\\torch\\" in exe or "/envs/torch/" in exe
    if looks_like_torch_env:
        return
    raise RuntimeError(
        "This script must be run inside the conda environment 'torch'. "
        "Please activate it first, e.g. 'conda activate torch', then run "
        "'python D:\\DeepLearning_NoiseEmotion\\scripts\\05_phase2_run_odd_one_out.py'. "
        f"Current CONDA_DEFAULT_ENV={env_name or '<empty>'}, sys.executable={sys.executable}"
    )


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def _parse_float_list(s: Optional[str]) -> list[float]:
    if s is None:
        return []
    s = s.strip()
    if not s:
        return []
    out: list[float] = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        out.append(float(p))
    return out


def _parse_embedding_noise_by_cutoff(s: Optional[str]) -> dict[str, float]:
    if s is None:
        return {}
    s = str(s).strip()
    if not s:
        return {}
    out: dict[str, float] = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError("--embedding_noise_by_cutoff must be like 'clear:0.05,medium:0.07,high:0.09'")
        k, v = part.split(":", 1)
        key = str(k).strip().lower()
        val = float(str(v).strip())
        if val < 0.0:
            raise ValueError("--embedding_noise_by_cutoff values must be >= 0")
        if key in {"clear", "0", "0.0"}:
            out["0.0"] = val
        elif key in {"medium", "12", "12.0"}:
            out["12.0"] = val
        elif key in {"high", "6", "6.0"}:
            out["6.0"] = val
        else:
            out[str(float(key))] = val
    return out


def _parse_noise_labels(s: Optional[str]) -> list[str]:
    if s is None:
        return []
    labels = [part.strip() for part in str(s).split(",") if part.strip()]
    if not labels:
        return []
    return labels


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


def _parse_test_exp_filename(path: Path) -> tuple[str, str] | None:
    stem = path.stem
    if "_" in stem:
        parts = stem.split("_")
        if len(parts) < 2:
            return None
        identity = parts[0]
        emo_raw = parts[1]
    elif "-" in stem:
        identity, sep, emo_raw = stem.rpartition("-")
        if sep == "" or emo_raw == "" or identity == "":
            return None
    else:
        return None
    emotion = _canonicalize_label(emo_raw)
    if not identity or not emotion:
        return None
    return identity, emotion


def _iter_image_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]


def _butterworth_lowpass_batch(x: torch.Tensor, cutoff_cycles: float, order: int) -> torch.Tensor:
    if float(cutoff_cycles) <= 0.0:
        return x
    n, c, h, w = x.shape
    if x.device.type == "cpu":
        x_np = x.detach().cpu().numpy().astype(np.float32, copy=False)
        fy = np.fft.fftfreq(h).astype(np.float32) * float(h)
        fx = np.fft.fftfreq(w).astype(np.float32) * float(w)
        yy, xx = np.meshgrid(fy, fx, indexing="ij")
        r = np.sqrt(xx * xx + yy * yy).astype(np.float32)
        fc = float(cutoff_cycles)
        mask = 1.0 / (1.0 + np.power(r / fc, float(2 * order)))
        X = np.fft.fft2(x_np, axes=(-2, -1))
        Y = np.fft.ifft2(X * mask[None, None, :, :], axes=(-2, -1))
        y = np.clip(Y.real, 0.0, 1.0).astype(np.float32, copy=False)
        return torch.from_numpy(y)
    fy = torch.fft.fftfreq(h, device=x.device, dtype=torch.float32) * float(h)
    fx = torch.fft.fftfreq(w, device=x.device, dtype=torch.float32) * float(w)
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    r = torch.sqrt(xx * xx + yy * yy)
    fc = float(cutoff_cycles)
    mask = 1.0 / (1.0 + (r / fc).pow(float(2 * order)))
    mask = mask.to(dtype=torch.complex64)
    X = torch.fft.fft2(x.to(dtype=torch.float32))
    Y = torch.fft.ifft2(X * mask.view(1, 1, h, w))
    y = Y.real
    return torch.clamp(y, 0.0, 1.0)


def _normalize_batch(x: torch.Tensor, mean: list[float], std: list[float]) -> torch.Tensor:
    m = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    s = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    return (x - m) / s


def _safe_normalize(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x / (x.norm(dim=dim, keepdim=True) + 1e-12)


def _remove_parallel_component(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    ref_unit = _safe_normalize(ref, dim=-1)
    return x - (x * ref_unit).sum(dim=-1, keepdim=True) * ref_unit


def _cosine_odd_one_out_4afc(emb: torch.Tensor) -> torch.Tensor:
    x = emb / (emb.norm(dim=-1, keepdim=True) + 1e-12)
    sim = torch.einsum("bik,bjk->bij", x, x)
    dist = 1.0 - sim
    dist_sum = dist.sum(dim=2) - torch.diagonal(dist, dim1=1, dim2=2)
    return dist_sum.argmax(dim=1)


def _cosine_oddity_scores_4afc(emb: torch.Tensor) -> torch.Tensor:
    x = emb / (emb.norm(dim=-1, keepdim=True) + 1e-12)
    sim = torch.einsum("bik,bjk->bij", x, x)
    dist = 1.0 - sim
    dist_sum = dist.sum(dim=2) - torch.diagonal(dist, dim1=1, dim2=2)
    return dist_sum


def _weighted_cosine_odd_one_out_4afc(emb: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    w = weight.to(dtype=emb.dtype, device=emb.device).clamp_min(1e-6)
    x = emb * w[:, None, :]
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-12)
    sim = torch.einsum("bik,bjk->bij", x, x)
    dist = 1.0 - sim
    dist_sum = dist.sum(dim=2) - torch.diagonal(dist, dim1=1, dim2=2)
    return dist_sum.argmax(dim=1)


def _weighted_cosine_oddity_scores_4afc(emb: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    w = weight.to(dtype=emb.dtype, device=emb.device).clamp_min(1e-6)
    x = emb * w[:, None, :]
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-12)
    sim = torch.einsum("bik,bjk->bij", x, x)
    dist = 1.0 - sim
    dist_sum = dist.sum(dim=2) - torch.diagonal(dist, dim1=1, dim2=2)
    return dist_sum


def _comparative_odd_one_out_4afc(
    emb: torch.Tensor,
    weight: torch.Tensor,
    intensity_axis: torch.Tensor,
    comparative_gain: torch.Tensor,
) -> torch.Tensor:
    base_scores = _weighted_cosine_oddity_scores_4afc(emb, weight)
    axis = intensity_axis.to(dtype=emb.dtype, device=emb.device)
    axis = axis / (axis.norm(dim=1, keepdim=True) + 1e-12)
    scalar = (emb * axis[:, None, :]).sum(dim=-1)
    scalar_mean = scalar.mean(dim=1, keepdim=True)
    scalar_std = scalar.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    scalar_z = (scalar - scalar_mean) / scalar_std
    gain = comparative_gain.to(dtype=emb.dtype, device=emb.device).view(-1, 1).clamp(0.0, 6.0)
    pairwise_margin = scalar[:, :, None] - scalar[:, None, :]
    margin_temp = (2.5 + 0.45 * gain).clamp(2.5, 5.5)
    pairwise_win = torch.sigmoid(margin_temp[:, None, :] * pairwise_margin)
    eye = torch.eye(4, device=emb.device, dtype=emb.dtype).unsqueeze(0)
    pairwise_win = pairwise_win * (1.0 - eye)
    positive_margin = torch.relu(pairwise_margin) * (1.0 - eye)
    relational_support = pairwise_win.sum(dim=2)
    margin_support = positive_margin.sum(dim=2)
    relational_z = (relational_support - relational_support.mean(dim=1, keepdim=True)) / (
        relational_support.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    )
    margin_z = (margin_support - margin_support.mean(dim=1, keepdim=True)) / (
        margin_support.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    )
    top2 = torch.topk(relational_support, k=2, dim=1).values
    winner_margin = (top2[:, 0] - top2[:, 1]).clamp(0.0, 3.0).view(-1, 1)
    winner_prob = torch.softmax((1.8 + 0.30 * gain) * relational_z, dim=1)
    winner_bonus = (winner_prob - 0.25) * (0.55 * gain * (1.0 + 0.50 * winner_margin))
    comparative_scores = 0.25 * scalar_z + 0.55 * relational_z + 0.45 * margin_z
    final_scores = base_scores + gain * comparative_scores + winner_bonus
    return final_scores.argmax(dim=1)


def _cosine_proto_intensity_argmax_4afc(
    emb: torch.Tensor,
    proto: torch.Tensor,
    proto_noise_std: float,
) -> torch.Tensor:
    if float(proto_noise_std) > 0.0:
        proto = proto + float(proto_noise_std) * torch.randn_like(proto)
    x = emb / (emb.norm(dim=-1, keepdim=True) + 1e-12)
    p = proto / (proto.norm(dim=-1, keepdim=True) + 1e-12)
    scores = (x * p[:, None, :]).sum(dim=-1)
    return scores.argmax(dim=1)


def _bisection_fit_noise(
    evaluate_fn,
    target_acc: float,
    lo: float,
    hi: float,
    max_iter: int,
    tol: float,
) -> float:
    target = float(target_acc)
    lo = float(lo)
    hi = float(hi)
    if target <= 0.0:
        return hi
    if target >= 1.0:
        return lo

    acc_lo = float(evaluate_fn(lo))
    acc_hi = float(evaluate_fn(hi))
    if acc_lo <= target:
        return lo
    if acc_hi >= target:
        return hi

    for _ in range(int(max_iter)):
        mid = 0.5 * (lo + hi)
        acc_mid = float(evaluate_fn(mid))
        if abs(acc_mid - target) <= float(tol):
            return mid
        if acc_mid > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _write_results_snapshot(
    out_csv: Path,
    out_json: Path,
    header: list[str],
    rows: list[list[Any]],
    report: dict[str, Any],
    run_complete: bool,
) -> None:
    _atomic_write_text(
        out_csv,
        "\n".join([",".join(header)] + [",".join([str(v) for v in r]) for r in rows]) + "\n",
        encoding="utf-8",
    )
    report["run_complete"] = bool(run_complete)
    report["results"] = [
        {"cutoff_cycles": float(r[0]), "mode": str(r[1]), "n_trials": int(r[2]), "accuracy": float(r[3])}
        for r in rows
    ]
    _atomic_write_text(out_json, json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


@torch.no_grad()
def _infer_fc9_control(model, x: torch.Tensor) -> torch.Tensor:
    return model.forward_once(x, fc9_source=None, lam=0.0).fc9


@torch.no_grad()
def _forward_intrinsic(model, x: torch.Tensor, feedback_lambda: float):
    out1 = model.forward_once(x, fc9_source=None, lam=0.0)
    fc9_1 = out1.fc9.detach()
    return model.forward_once(x, fc9_source=fc9_1, lam=float(feedback_lambda))


@torch.no_grad()
def _infer_fc9_intrinsic(model, x: torch.Tensor, feedback_lambda: float) -> torch.Tensor:
    return _forward_intrinsic(model, x, feedback_lambda=feedback_lambda).fc9


@torch.no_grad()
def _forward_with_intermediates(
    model,
    x: torch.Tensor,
    fc9_source: Optional[torch.Tensor],
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    feat_x, conv5_relu = model._run_features_with_optional_feedback(x, fc9_source=fc9_source, lam=float(lam))
    feat_flat = torch.flatten(feat_x, 1)
    feat_flat = torch.nn.functional.relu(model.fc6(feat_flat))
    fc7 = torch.nn.functional.relu(model.fc7(feat_flat))
    bypass_pool = model.bypass_pool(conv5_relu)
    bypass_flat = torch.flatten(bypass_pool, 1)
    bypass = model.bypass_fc(bypass_flat)
    h = torch.cat([fc7, bypass], dim=1)
    h = torch.nn.functional.relu(model.fc8(h))
    fc9 = torch.nn.functional.relu(model.fc9(h))
    logits = model.fc10(fc9)
    return fc7, conv5_relu, fc9, logits


@torch.no_grad()
def _forward_from_fc7_and_conv5(
    model,
    fc7: torch.Tensor,
    conv5_relu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bypass_pool = model.bypass_pool(conv5_relu)
    bypass_flat = torch.flatten(bypass_pool, 1)
    bypass = model.bypass_fc(bypass_flat)
    h = torch.cat([fc7, bypass], dim=1)
    h = torch.nn.functional.relu(model.fc8(h))
    fc9 = torch.nn.functional.relu(model.fc9(h))
    logits = model.fc10(fc9)
    return fc9, logits


@torch.no_grad()
def _infer_fc9_emotion_cue(
    model,
    x: torch.Tensor,
    feedback_lambda: float,
    cue_lambda_scale: float,
    cue_competition_beta: float,
    cue_trial_contrast_scale: float,
    cue_source_noise_std: float,
    proto_by_label: dict[int, torch.Tensor],
    emotion_cls_per_image: torch.Tensor,
) -> torch.Tensor:
    out1 = model.forward_once(x, fc9_source=None, lam=0.0)
    fc9_intr = out1.fc9.detach()
    logits1 = out1.logits.detach()
    proto = torch.stack([proto_by_label[int(c)] for c in emotion_cls_per_image.tolist()], dim=0)
    if float(cue_source_noise_std) > 0.0:
        proto = proto + float(cue_source_noise_std) * torch.randn_like(proto)
    probs1 = torch.softmax(logits1, dim=1)
    cue_prob = probs1.gather(1, emotion_cls_per_image.view(-1, 1)).squeeze(1)
    entropy = -(probs1 * probs1.clamp_min(1e-12).log()).sum(dim=1) / math.log(float(probs1.shape[1]))
    align = 0.5 * (torch.nn.functional.cosine_similarity(fc9_intr, proto, dim=1) + 1.0)
    support = 0.5 * (cue_prob + align)
    need = entropy.clamp(0.0, 1.0)
    confirmation = support * (1.0 - need)
    rescue = (1.0 - support) * need
    adaptive_gate = (2.0 * (confirmation.pow(2) + rescue.pow(2))).clamp(0.0, 1.0)
    support4 = support.view(-1, 4)
    support4_mean = support4.mean(dim=1, keepdim=True)
    support4_std = support4.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    support4_z = (support4 - support4_mean) / support4_std
    signed_competition = torch.tanh(float(cue_competition_beta) * support4_z).view(-1)
    trial_contrast = support4_std.squeeze(1).clamp(0.0, 1.0)
    contrast_gain = (1.0 + float(cue_trial_contrast_scale) * trial_contrast).repeat_interleave(4)
    delta = proto - fc9_intr
    mix = (float(cue_lambda_scale) * adaptive_gate * contrast_gain * signed_competition).clamp(-0.75, 0.75)
    fc9_source = fc9_intr + mix.unsqueeze(1) * delta
    # #region debug-point A:emotion-source-geometry
    try:
        _debug_report(
            "A",
            "05_phase2_run_odd_one_out.py:_infer_fc9_emotion_cue",
            "emotion cue source geometry",
            {
                "batch": int(fc9_intr.shape[0]),
                "mix_mean": float(mix.mean().item()),
                "mix_std": float(mix.std(unbiased=False).item()),
                "fc9_intr_norm_mean": float(fc9_intr.norm(dim=1).mean().item()),
                "proto_norm_mean": float(proto.norm(dim=1).mean().item()),
                "source_norm_mean": float(fc9_source.norm(dim=1).mean().item()),
                "cue_prob_mean": float(cue_prob.mean().item()),
                "entropy_mean": float(need.mean().item()),
                "support_mean": float(support.mean().item()),
                "confirmation_mean": float(confirmation.mean().item()),
                "rescue_mean": float(rescue.mean().item()),
                "adaptive_gate_mean": float(adaptive_gate.mean().item()),
                "signed_competition_mean": float(signed_competition.mean().item()),
                "signed_competition_std": float(signed_competition.std(unbiased=False).item()),
                "contrast_gain_mean": float(contrast_gain.mean().item()),
                "trial_contrast_mean": float(trial_contrast.mean().item()),
                "support_z_std_mean": float(support4_z.std(dim=1, unbiased=False).mean().item()),
                "intr_proto_cos_mean": float(
                    torch.nn.functional.cosine_similarity(fc9_intr, proto, dim=1).mean().item()
                ),
                "intr_source_cos_mean": float(
                    torch.nn.functional.cosine_similarity(fc9_intr, fc9_source, dim=1).mean().item()
                ),
            },
        )
    except Exception:
        pass
    # #endregion
    return model.forward_once(x, fc9_source=fc9_source, lam=float(feedback_lambda)).fc9


def _prepare_model2_trial_references(
    *,
    intrinsic: torch.Tensor,
    proto_by_label: dict[int, torch.Tensor],
    intensity_axis_by_label: dict[int, torch.Tensor],
    emo_cls_trial: torch.Tensor,
    cue_source_noise_std: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    proto_trial = torch.stack([proto_by_label[int(c)] for c in emo_cls_trial.tolist()], dim=0).to(
        device=intrinsic.device,
        dtype=intrinsic.dtype,
    )
    axis_trial = torch.stack([intensity_axis_by_label[int(c)] for c in emo_cls_trial.tolist()], dim=0).to(
        device=intrinsic.device,
        dtype=intrinsic.dtype,
    )
    if float(cue_source_noise_std) > 0.0:
        proto_trial = proto_trial + float(cue_source_noise_std) * torch.randn_like(proto_trial)
        axis_trial = axis_trial + float(cue_source_noise_std) * torch.randn_like(axis_trial)
    proto_trial = _safe_normalize(proto_trial, dim=-1)
    axis_trial = _safe_normalize(axis_trial, dim=-1)
    return proto_trial, axis_trial


def _compute_model2_trial_statistics(
    *,
    intrinsic: torch.Tensor,
    axis4: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    intrinsic_scores = _cosine_oddity_scores_4afc(intrinsic)
    intrinsic_score_mean = intrinsic_scores.mean(dim=1, keepdim=True)
    intrinsic_score_std = intrinsic_scores.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    intrinsic_oddity_z = (intrinsic_scores - intrinsic_score_mean) / intrinsic_score_std

    top2 = torch.topk(intrinsic_scores, k=2, dim=1).values
    intrinsic_margin = (top2[:, 0] - top2[:, 1]).clamp(0.0, 3.0).view(-1, 1)
    intrinsic_confidence = torch.sigmoid(1.35 * intrinsic_margin)

    axis_scalar = (intrinsic * axis4).sum(dim=-1)
    axis_scalar_mean = axis_scalar.mean(dim=1, keepdim=True)
    axis_scalar_std = axis_scalar.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    axis_scalar_z = (axis_scalar - axis_scalar_mean) / axis_scalar_std
    return intrinsic_scores, intrinsic_oddity_z, intrinsic_confidence, axis_scalar_z


def _compute_model2_noise_gates(
    *,
    intrinsic: torch.Tensor,
    intrinsic_confidence: torch.Tensor,
    noise_scalar: float,
    cue_attention_scale: float,
    cue_lambda_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = int(intrinsic.shape[0])
    noise = intrinsic.new_full((batch, 1), float(noise_scalar)).clamp(0.0, 1.0)
    clear_pref = torch.sigmoid(-7.0 * (noise - 0.25))
    noisy_pref = torch.sigmoid(7.0 * (noise - 0.75))
    trial_need = (1.0 - intrinsic_confidence).clamp(0.0, 1.0)

    clear_gate = 1.00 * float(cue_attention_scale) * clear_pref
    noisy_gate = 1.00 * float(cue_lambda_scale) * noisy_pref * trial_need
    return clear_gate, noisy_gate


def _apply_model2_representation_transform(
    *,
    intrinsic: torch.Tensor,
    axis4: torch.Tensor,
    intrinsic_scores: torch.Tensor,
    clear_gate: torch.Tensor,
    noisy_gate: torch.Tensor,
    cue_competition_beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    low_cluster = torch.softmax(-float(cue_competition_beta) * intrinsic_scores, dim=1)
    axis_component = (intrinsic * axis4).sum(dim=-1, keepdim=True) * axis4
    orth_component = intrinsic - axis_component
    orth_center = (low_cluster.unsqueeze(-1) * orth_component).sum(dim=1, keepdim=True)
    orth_tightened = orth_component + clear_gate.unsqueeze(-1) * low_cluster.unsqueeze(-1) * (orth_center - orth_component)
    pull_coeff = (0.25 * noisy_gate).unsqueeze(-1)
    compensated_axis = axis_component + pull_coeff * axis4
    sharpened = orth_tightened + compensated_axis
    return sharpened, orth_tightened


def _build_model2_readout_weight(
    *,
    axis_trial: torch.Tensor,
    proto_trial: torch.Tensor,
    clear_gate: torch.Tensor,
    noisy_gate: torch.Tensor,
    cue_readout_scale: float,
) -> torch.Tensor:
    axis_focus = axis_trial.abs()
    axis_focus = axis_focus / axis_focus.mean(dim=1, keepdim=True).clamp_min(1e-6)
    proto_focus = proto_trial.abs()
    proto_focus = proto_focus / proto_focus.mean(dim=1, keepdim=True).clamp_min(1e-6)
    focus = (0.80 * axis_focus + 0.20 * proto_focus)
    focus = focus / focus.mean(dim=1, keepdim=True).clamp_min(1e-6)
    readout_weight = (
        torch.ones_like(focus)
        + (0.40 * float(cue_readout_scale) * clear_gate) * focus
        + (0.08 * float(cue_readout_scale) * noisy_gate) * proto_focus
    ).clamp(1.0, 1.5)
    return readout_weight


def _build_model2_cue_bonus(
    *,
    orth_tightened: torch.Tensor,
    intrinsic_oddity_z: torch.Tensor,
    axis_scalar_z: torch.Tensor,
    clear_gate: torch.Tensor,
    noisy_gate: torch.Tensor,
    cue_trial_contrast_scale: float,
) -> torch.Tensor:
    orth_pairwise = orth_tightened[:, :, None, :] - orth_tightened[:, None, :, :]
    orth_pairwise_dist = orth_pairwise.norm(dim=-1)
    total_pair_sum = orth_pairwise_dist.sum(dim=(1, 2))
    row_sum = orth_pairwise_dist.sum(dim=2)
    others_pair_mean = ((total_pair_sum[:, None] - 2.0 * row_sum) / 6.0).clamp_min(0.0)
    foil_quality = -others_pair_mean
    foil_quality_centered = foil_quality - foil_quality.mean(dim=1, keepdim=True)
    raw_clear_bonus = (
        0.10
        * float(cue_trial_contrast_scale)
        * clear_gate
        * torch.relu(foil_quality_centered)
    )
    clear_bonus = 0.8 * torch.tanh(raw_clear_bonus / 0.8)
    oddity_weight = torch.softmax(1.15 * intrinsic_oddity_z, dim=1)
    cue_bonus = (
        0.06
        * float(cue_trial_contrast_scale)
        * noisy_gate
        * oddity_weight
        * torch.relu(axis_scalar_z)
    )
    cue_bonus = clear_bonus + cue_bonus
    cue_bonus = cue_bonus - cue_bonus.mean(dim=1, keepdim=True)
    return cue_bonus


@torch.no_grad()
def _infer_fc9_emotion_cue_model2_explicit(
    model,
    x: torch.Tensor,
    feedback_lambda: float,
    cue_lambda_scale: float,
    cue_competition_beta: float,
    cue_trial_contrast_scale: float,
    cue_source_noise_std: float,
    cue_attention_scale: float,
    cue_attention_beta: float,
    cue_readout_scale: float,
    proto_by_label: dict[int, torch.Tensor],
    intensity_axis_by_label: dict[int, torch.Tensor],
    emotion_cls_per_image: torch.Tensor,
    noise_scalar: float,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    fc9_intr = _infer_fc9_intrinsic(model, x, feedback_lambda=feedback_lambda).float()
    batch = int(emotion_cls_per_image.shape[0] // 4)
    feat_dim = int(fc9_intr.shape[-1])
    intrinsic = fc9_intr.view(batch, 4, feat_dim)
    emo_cls_trial = emotion_cls_per_image.view(batch, 4)[:, 0]
    proto_trial, axis_trial = _prepare_model2_trial_references(
        intrinsic=intrinsic,
        proto_by_label=proto_by_label,
        intensity_axis_by_label=intensity_axis_by_label,
        emo_cls_trial=emo_cls_trial,
        cue_source_noise_std=float(cue_source_noise_std),
    )
    axis4 = axis_trial[:, None, :]

    intrinsic_scores, intrinsic_oddity_z, intrinsic_confidence, axis_scalar_z = _compute_model2_trial_statistics(
        intrinsic=intrinsic,
        axis4=axis4,
    )
    clear_gate, noisy_gate = _compute_model2_noise_gates(
        intrinsic=intrinsic,
        intrinsic_confidence=intrinsic_confidence,
        noise_scalar=float(noise_scalar),
        cue_attention_scale=float(cue_attention_scale),
        cue_lambda_scale=float(cue_lambda_scale),
    )
    transformed, orth_tightened = _apply_model2_representation_transform(
        intrinsic=intrinsic,
        axis4=axis4,
        intrinsic_scores=intrinsic_scores,
        clear_gate=clear_gate,
        noisy_gate=noisy_gate,
        cue_competition_beta=float(cue_competition_beta),
    )
    readout_weight = _build_model2_readout_weight(
        axis_trial=axis_trial,
        proto_trial=proto_trial,
        clear_gate=clear_gate,
        noisy_gate=noisy_gate,
        cue_readout_scale=float(cue_readout_scale),
    )
    cue_bonus = _build_model2_cue_bonus(
        orth_tightened=orth_tightened,
        intrinsic_oddity_z=intrinsic_oddity_z,
        axis_scalar_z=axis_scalar_z,
        clear_gate=clear_gate,
        noisy_gate=noisy_gate,
        cue_trial_contrast_scale=float(cue_trial_contrast_scale),
    )
    return transformed.view(-1, feat_dim), readout_weight, cue_bonus, None

class OddOneOutEvaluator:
    def __init__(
        self,
        *,
        project_root: Path,
        test_dir: Path,
        phase1_ckpt: Path,
        phase1_script: Path,
        prototypes_npz: Path,
        device: torch.device,
        seed: int,
        feedback_lambda: Optional[float],
        cue_lambda_scale: float,
        cue_competition_beta: float,
        cue_trial_contrast_scale: float,
        cue_source_noise_std: float,
        model_variant: str = "model1",
        cue_attention_scale: float = 0.0,
        cue_attention_beta: float = 4.0,
        cue_readout_scale: float = 0.0,
        cutoffs: list[float],
        noise_labels: list[str],
        butterworth_order: int,
        low_intensity: float,
        high_intensity: float,
        pixel_noise_std: float,
        img_cache_max_items: int,
        emotions: list[str],
        modes: list[str],
        use_mixed_precision: bool = False,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.test_dir = Path(test_dir).resolve()
        self.phase1_ckpt = Path(phase1_ckpt).resolve()
        self.phase1_script = Path(phase1_script).resolve()
        self.prototypes_npz = Path(prototypes_npz).resolve()
        self.device = device
        self.seed = int(seed)
        self.cue_lambda_scale = float(cue_lambda_scale)
        self.cue_competition_beta = float(cue_competition_beta)
        self.cue_trial_contrast_scale = float(cue_trial_contrast_scale)
        self.cue_source_noise_std = float(cue_source_noise_std)
        model_variant_norm = str(model_variant).strip().lower()
        if model_variant_norm == "model2_explicit":
            model_variant_norm = "model2_attention"
        self.model_variant = model_variant_norm
        self.cue_attention_scale = float(cue_attention_scale)
        self.cue_attention_beta = float(cue_attention_beta)
        self.cue_readout_scale = float(cue_readout_scale)
        self.cutoffs = [float(c) for c in cutoffs]
        self.noise_labels = [str(label) for label in noise_labels]
        self.cutoff_to_noise_label = {
            str(float(cutoff)): str(label) for cutoff, label in zip(self.cutoffs, self.noise_labels)
        }
        cutoff_severity = []
        for cutoff in self.cutoffs:
            c = float(cutoff)
            severity = 0.0 if c <= 0.0 else (1.0 / c)
            cutoff_severity.append((c, float(severity)))
        cutoff_severity_sorted = sorted(cutoff_severity, key=lambda pair: pair[1])
        if len(cutoff_severity_sorted) <= 1:
            self.noise_scalar_by_cutoff = {str(float(self.cutoffs[0])): 0.0}
        else:
            idx_by_cutoff = {c: idx for idx, (c, _) in enumerate(cutoff_severity_sorted)}
            denom = float(len(cutoff_severity_sorted) - 1)
            self.noise_scalar_by_cutoff = {
                str(float(cutoff)): float(idx_by_cutoff[float(cutoff)]) / denom for cutoff in self.cutoffs
            }
        self.butterworth_order = int(butterworth_order)
        self.low_intensity = float(low_intensity)
        self.high_intensity = float(high_intensity)
        self.pixel_noise_std = float(pixel_noise_std)
        self.img_cache_max_items = int(img_cache_max_items)
        self.allowed_emotions = {_canonicalize_label(p) for p in emotions if str(p).strip()}
        self.requested_modes = [str(m) for m in modes if str(m).strip()]
        self.use_mixed_precision = bool(use_mixed_precision) and self.device.type == "cuda"
        self.amp_dtype = torch.float16

        if not self.test_dir.exists():
            raise FileNotFoundError(f"Missing test_dir: {self.test_dir}")
        if not self.phase1_ckpt.exists():
            raise FileNotFoundError(f"Missing phase1 checkpoint: {self.phase1_ckpt}")
        if not self.phase1_script.exists():
            raise FileNotFoundError(f"Missing phase1 script: {self.phase1_script}")
        if not self.prototypes_npz.exists():
            raise FileNotFoundError(f"Missing prototypes file: {self.prototypes_npz}")
        if len(self.noise_labels) != len(self.cutoffs):
            raise ValueError(
                "noise_labels must have the same number of entries as cutoffs "
                f"(got {len(self.noise_labels)} labels for {len(self.cutoffs)} cutoffs)"
            )
        if not self.allowed_emotions:
            raise ValueError("emotions must contain at least one emotion label")
        for m in self.requested_modes:
            if m not in {"control_cue", "emotion_cue", "intrinsic"}:
                raise ValueError(f"Unknown mode: {m}. Valid: control_cue,emotion_cue,intrinsic")
        if self.model_variant not in {"model1", "model2_attention"}:
            raise ValueError("model_variant must be one of: model1, model2_attention")
        if not (0.0 < self.low_intensity < self.high_intensity < 1.0):
            raise ValueError("low_intensity and high_intensity must satisfy 0 < low < high < 1")
        if self.pixel_noise_std < 0.0:
            raise ValueError("pixel_noise_std must be >= 0")
        if self.img_cache_max_items < 0:
            raise ValueError("img_cache_max_items must be >= 0")

        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self.base_tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]
        )
        self.img_cache: OrderedDict[str, torch.Tensor] = OrderedDict()

        phase1 = _load_phase1_module(self.phase1_script)
        ckpt = torch.load(self.phase1_ckpt, map_location="cpu")
        meta: dict[str, Any] = ckpt.get("meta", {})
        label_map: dict[str, int] = meta.get("label_map")
        if not isinstance(label_map, dict):
            raise ValueError("phase1 checkpoint meta is missing label_map")
        self.label_map = {str(k): int(v) for k, v in label_map.items()}
        self.inv_label_map = {int(v): str(k) for k, v in self.label_map.items()}
        num_classes = int(meta.get("num_classes", len(set(self.label_map.values()))))
        default_lam = None
        hp = meta.get("hyperparams", {})
        if isinstance(hp, dict) and "feedback_lambda" in hp:
            default_lam = float(hp["feedback_lambda"])
        self.feedback_lambda = float(feedback_lambda) if feedback_lambda is not None else (
            default_lam if default_lam is not None else 1.0
        )

        proto_npz = np.load(self.prototypes_npz)
        proto_labels = proto_npz["labels"].astype(np.int64)
        proto_vecs = proto_npz["vectors"].astype(np.float32)
        if proto_vecs.ndim != 2:
            raise ValueError(f"Unexpected prototypes vectors shape: {proto_vecs.shape}")
        proto_by_label: dict[int, torch.Tensor] = {}
        for lab, vec in zip(proto_labels.tolist(), proto_vecs, strict=False):
            proto_by_label[int(lab)] = torch.from_numpy(vec.astype(np.float32))
        self.proto_by_label_dev = {k: v.to(self.device, non_blocking=True) for k, v in proto_by_label.items()}

        self.model = phase1.EmoFBVGG16(num_classes=num_classes, freeze_backbone=True, freeze_bypass=False)  # type: ignore[attr-defined]
        self.model.load_state_dict(ckpt["model_state"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        self.by_identity: dict[str, dict[str, Path]] = {}
        for p in _iter_image_files(self.test_dir):
            parsed = _parse_test_exp_filename(p)
            if parsed is None:
                continue
            identity, emo = parsed
            self.by_identity.setdefault(identity, {})[emo] = p

        self.neutral_key = "neutral"
        self.available_pairs: list[tuple[str, str]] = []
        for identity, emo_map in self.by_identity.items():
            if self.neutral_key not in emo_map:
                continue
            for emo in emo_map.keys():
                if emo == self.neutral_key:
                    continue
                if emo not in self.allowed_emotions:
                    continue
                if emo not in self.label_map:
                    continue
                self.available_pairs.append((identity, emo))

        if not self.available_pairs:
            raise ValueError(
                f"No usable (identity, emotion) pairs found under {self.test_dir}. "
                f"Need both '<id>_neutral.*' and '<id>_<emotion>.*' with emotion in label_map."
            )

        self.intensity_axis_by_label_dev = self._build_intensity_axes()

    def _get_cached_image(self, path: Path) -> torch.Tensor:
        key = path.as_posix()
        cached = self.img_cache.get(key)
        if cached is not None:
            self.img_cache.move_to_end(key)
            return cached
        img = self.base_tf(Image.open(path).convert("RGB"))
        if self.img_cache_max_items > 0:
            self.img_cache[key] = img
            self.img_cache.move_to_end(key)
            while len(self.img_cache) > self.img_cache_max_items:
                self.img_cache.popitem(last=False)
        return img

    def _build_intensity_axes(self) -> dict[int, torch.Tensor]:
        accum: dict[int, list[torch.Tensor]] = {}
        proto_dim = next(iter(self.proto_by_label_dev.values())).shape[0]
        with torch.no_grad():
            for identity, emo in self.available_pairs:
                emo_path = self.by_identity[identity][emo]
                neu_path = self.by_identity[identity][self.neutral_key]
                emo_img = self._get_cached_image(emo_path)
                neu_img = self._get_cached_image(neu_path)
                low = torch.clamp(self.low_intensity * emo_img + (1.0 - self.low_intensity) * neu_img, 0.0, 1.0)
                high = torch.clamp(self.high_intensity * emo_img + (1.0 - self.high_intensity) * neu_img, 0.0, 1.0)
                x = torch.stack([low, high], dim=0)
                x = _normalize_batch(x, mean=self.mean, std=self.std).to(self.device, non_blocking=True)
                emb = _infer_fc9_intrinsic(self.model, x, feedback_lambda=self.feedback_lambda).float()
                axis = (emb[1] - emb[0]).detach()
                if axis.norm().item() > 1e-12:
                    accum.setdefault(int(self.label_map[emo]), []).append(axis)
                del x, emb

        out: dict[int, torch.Tensor] = {}
        for lab, proto in self.proto_by_label_dev.items():
            vectors = accum.get(int(lab), [])
            if vectors:
                axis = torch.stack(vectors, dim=0).mean(dim=0)
            else:
                axis = proto.clone()
            if axis.norm().item() <= 1e-12:
                axis = proto.clone()
            out[int(lab)] = axis / (axis.norm() + 1e-12)
        return out

    def _build_trials(self, n_trials: int) -> tuple[list[str], list[str]]:
        rng = random.Random(self.seed)
        trials_identity: list[str] = []
        trials_emotion: list[str] = []
        for _ in range(int(n_trials)):
            identity, emo = self.available_pairs[rng.randrange(len(self.available_pairs))]
            trials_identity.append(identity)
            trials_emotion.append(emo)
        return trials_identity, trials_emotion

    def _amp_context(self):
        if self.use_mixed_precision:
            return torch.autocast(device_type="cuda", dtype=self.amp_dtype)
        return nullcontext()

    def _run_cutoff(
        self,
        *,
        cutoff: float,
        total_trials: int,
        trial_batch_size: int,
        embedding_noise: float,
        modes_to_run: list[str],
        trials_identity: list[str],
        trials_emotion: list[str],
    ) -> dict[str, float]:
        noise_level = self.cutoff_to_noise_label.get(str(float(cutoff)), str(float(cutoff)))
        perm_rng = random.Random(self.seed * 1000003 + int(round(float(cutoff) * 1000.0)))
        correct_counts = {m: 0 for m in modes_to_run}
        total = int(total_trials)

        tbs = max(1, int(trial_batch_size))
        for start in range(0, total, tbs):
            end = min(total, start + tbs)
            bsz = end - start

            imgs: list[torch.Tensor] = []
            gt_pos: list[int] = []
            emo_cls_for_trials: list[int] = []

            for i in range(start, end):
                identity = trials_identity[i]
                emo = trials_emotion[i]
                emo_path = self.by_identity[identity][emo]
                neu_path = self.by_identity[identity][self.neutral_key]

                emo_img = self._get_cached_image(emo_path)
                neu_img = self._get_cached_image(neu_path)

                low = self.low_intensity * emo_img + (1.0 - self.low_intensity) * neu_img
                high = self.high_intensity * emo_img + (1.0 - self.high_intensity) * neu_img
                low = torch.clamp(low, 0.0, 1.0)
                high = torch.clamp(high, 0.0, 1.0)

                faces = [high, low, low, low]
                perm = list(range(4))
                perm_rng.shuffle(perm)
                faces_perm = [faces[p] for p in perm]
                target_pos = perm.index(0)

                imgs.extend(faces_perm)
                gt_pos.append(int(target_pos))
                emo_cls_for_trials.append(int(self.label_map[emo]))

            x = torch.stack(imgs, dim=0)
            if float(cutoff) > 0.0:
                x = _butterworth_lowpass_batch(x, cutoff_cycles=float(cutoff), order=self.butterworth_order)
            if self.pixel_noise_std > 0.0:
                x = torch.clamp(x + self.pixel_noise_std * torch.randn_like(x), 0.0, 1.0)
            x = _normalize_batch(x, mean=self.mean, std=self.std).to(self.device, non_blocking=True)

            gt = torch.tensor(gt_pos, dtype=torch.int64)

            def _score_mode(
                mode_name: str,
                emb: torch.Tensor,
                readout_weight: Optional[torch.Tensor] = None,
                intensity_axis_trial: Optional[torch.Tensor] = None,
                comparative_gain: Optional[torch.Tensor] = None,
                additive_scores: Optional[torch.Tensor] = None,
            ) -> None:
                emb4 = emb.float().view(bsz, 4, emb.shape[-1])
                if float(embedding_noise) > 0.0:
                    emb4 = emb4 + float(embedding_noise) * torch.randn_like(emb4)
                if additive_scores is not None:
                    if readout_weight is not None:
                        base_scores = _weighted_cosine_oddity_scores_4afc(emb4, readout_weight.float())
                    else:
                        base_scores = _cosine_oddity_scores_4afc(emb4)
                    pred = (base_scores + additive_scores.to(dtype=base_scores.dtype, device=base_scores.device)).argmax(dim=1).to("cpu")
                elif (
                    readout_weight is not None
                    and intensity_axis_trial is not None
                    and comparative_gain is not None
                ):
                    pred = _comparative_odd_one_out_4afc(
                        emb4,
                        readout_weight.float(),
                        intensity_axis_trial.float(),
                        comparative_gain.float(),
                    ).to("cpu")
                elif readout_weight is not None:
                    pred = _weighted_cosine_odd_one_out_4afc(emb4, readout_weight.float()).to("cpu")
                else:
                    pred = _cosine_odd_one_out_4afc(emb4).to("cpu")
                correct_counts[mode_name] += int((pred == gt).sum().item())
                del emb4, pred

            with self._amp_context():
                if "control_cue" in modes_to_run:
                    emb = _infer_fc9_control(self.model, x)
                    _score_mode("control_cue", emb)
                    del emb

                if "intrinsic" in modes_to_run:
                    emb = _infer_fc9_intrinsic(self.model, x, feedback_lambda=self.feedback_lambda)
                    _score_mode("intrinsic", emb)
                    del emb

                if "emotion_cue" in modes_to_run:
                    emo_cls = torch.tensor(emo_cls_for_trials, dtype=torch.int64, device=self.device)
                    emo_cls_for_images = emo_cls.repeat_interleave(4).to(self.device, non_blocking=True)
                    if self.model_variant == "model2_attention":
                        emb, readout_weight, additive_scores, comparative_gain = _infer_fc9_emotion_cue_model2_explicit(
                            self.model,
                            x,
                            feedback_lambda=self.feedback_lambda,
                            cue_lambda_scale=self.cue_lambda_scale,
                            cue_competition_beta=self.cue_competition_beta,
                            cue_trial_contrast_scale=self.cue_trial_contrast_scale,
                            cue_source_noise_std=self.cue_source_noise_std,
                            cue_attention_scale=self.cue_attention_scale,
                            cue_attention_beta=self.cue_attention_beta,
                            cue_readout_scale=self.cue_readout_scale,
                            proto_by_label=self.proto_by_label_dev,
                            intensity_axis_by_label=self.intensity_axis_by_label_dev,
                            emotion_cls_per_image=emo_cls_for_images,
                            noise_scalar=float(self.noise_scalar_by_cutoff.get(str(float(cutoff)), 0.0)),
                        )
                        intensity_axis_trial = None
                    else:
                        emb = _infer_fc9_emotion_cue(
                            self.model,
                            x,
                            feedback_lambda=self.feedback_lambda,
                            cue_lambda_scale=self.cue_lambda_scale,
                            cue_competition_beta=self.cue_competition_beta,
                            cue_trial_contrast_scale=self.cue_trial_contrast_scale,
                            cue_source_noise_std=self.cue_source_noise_std,
                            proto_by_label=self.proto_by_label_dev,
                            emotion_cls_per_image=emo_cls_for_images,
                        )
                        readout_weight = None
                        additive_scores = None
                        intensity_axis_trial = None
                        comparative_gain = None
                    _score_mode(
                        "emotion_cue",
                        emb,
                        readout_weight=readout_weight,
                        intensity_axis_trial=intensity_axis_trial,
                        comparative_gain=comparative_gain,
                        additive_scores=additive_scores,
                    )
                    del emb, readout_weight, additive_scores, intensity_axis_trial, comparative_gain, emo_cls, emo_cls_for_images

            del imgs, x, gt

        return {m: (correct_counts[m] / max(1, total)) for m in modes_to_run}

    def evaluate(
        self,
        *,
        n_trials: int,
        trial_batch_size: int,
        embedding_noise_by_cutoff: dict[str, float],
        modes_to_run: Optional[list[str]] = None,
    ) -> dict[tuple[str, float], float]:
        chosen_modes = list(self.requested_modes if modes_to_run is None else modes_to_run)
        trials_identity, trials_emotion = self._build_trials(int(n_trials))
        out: dict[tuple[str, float], float] = {}
        for cutoff in self.cutoffs:
            noise = float(embedding_noise_by_cutoff.get(str(float(cutoff)), 0.0))
            accs = self._run_cutoff(
                cutoff=float(cutoff),
                total_trials=int(n_trials),
                trial_batch_size=int(trial_batch_size),
                embedding_noise=noise,
                modes_to_run=chosen_modes,
                trials_identity=trials_identity,
                trials_emotion=trials_emotion,
            )
            for mode, acc in accs.items():
                out[(str(mode), float(cutoff))] = float(acc)
        return out


def main() -> int:
    _require_torch_conda_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--stimuli_dir", type=str, default=None)
    parser.add_argument("--test_dir", type=str, default=None)
    parser.add_argument("--phase1_ckpt", type=str, default=None)
    parser.add_argument("--phase1_script", type=str, default=None)
    parser.add_argument("--prototypes_npz", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--feedback_lambda", type=float, default=None)
    parser.add_argument("--search_results_json", type=str, default=None)
    parser.add_argument("--use_search_best", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cue_lambda_scale", type=float, default=None)
    parser.add_argument("--cue_competition_beta", type=float, default=None)
    parser.add_argument("--cue_trial_contrast_scale", type=float, default=None)
    parser.add_argument("--cue_source_noise_std", type=float, default=None)
    parser.add_argument("--cutoff_cycles", type=str, default="0,16,6")
    parser.add_argument("--noise_labels", type=str, default="None,Medium,High")
    parser.add_argument("--butterworth_order", type=int, default=2)
    parser.add_argument("--low_intensity", type=float, default=0.60)
    parser.add_argument("--high_intensity", type=float, default=0.80)
    parser.add_argument("--pixel_noise_std", type=float, default=0.0)
    parser.add_argument("--embedding_noise_std", type=float, default=0.0)
    parser.add_argument("--embedding_noise_by_cutoff", type=str, default="")
    parser.add_argument("--auto_calibrate_noise", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--target_acc_clear", type=float, default=None)
    parser.add_argument("--target_acc_medium", type=float, default=None)
    parser.add_argument("--target_acc_high", type=float, default=None)
    parser.add_argument("--calib_trials", type=int, default=120)
    parser.add_argument("--calib_max_iter", type=int, default=6)
    parser.add_argument("--calib_noise_max", type=float, default=0.60)
    parser.add_argument("--calib_tol", type=float, default=0.02)
    parser.add_argument("--n_trials", type=int, default=None)
    parser.add_argument("--trial_batch_size", type=int, default=64)
    parser.add_argument("--img_cache_max_items", type=int, default=128)
    parser.add_argument("--emotions", type=str, default="anger,disgust,fear,sad")
    parser.add_argument("--modes", type=str, default="intrinsic,emotion_cue")
    parser.add_argument("--save_trials", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--in_memory_only", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    search_results_json = (
        Path(args.search_results_json).resolve()
        if args.search_results_json
        else project_root / "results" / "phase2_behavior_fit_search" / "search_results.json"
    )
    search_summary = _load_search_summary(search_results_json) if bool(args.use_search_best) else {}
    best_config = search_summary.get("best_config") if isinstance(search_summary.get("best_config"), dict) else {}
    best_embedding_noise_by_cutoff = _search_embedding_noise_by_cutoff(search_summary)
    recommended_n_trials = _search_recommended_n_trials(search_summary)

    cue_lambda_scale = (
        float(args.cue_lambda_scale)
        if args.cue_lambda_scale is not None
        else float(best_config.get("cue_lambda_scale", 0.26))
    )
    cue_competition_beta = (
        float(args.cue_competition_beta)
        if args.cue_competition_beta is not None
        else float(best_config.get("cue_competition_beta", 8.0))
    )
    cue_trial_contrast_scale = (
        float(args.cue_trial_contrast_scale)
        if args.cue_trial_contrast_scale is not None
        else float(best_config.get("cue_trial_contrast_scale", 1.1))
    )
    cue_source_noise_std = (
        float(args.cue_source_noise_std)
        if args.cue_source_noise_std is not None
        else float(best_config.get("cue_source_noise_std", 0.002))
    )
    target_acc_clear = (
        float(args.target_acc_clear)
        if args.target_acc_clear is not None
        else float(_search_target(search_summary, "intrinsic", 0.0) or 0.70)
    )
    target_acc_medium = (
        float(args.target_acc_medium)
        if args.target_acc_medium is not None
        else float(_search_target(search_summary, "intrinsic", 12.0) or 0.60)
    )
    target_acc_high = (
        float(args.target_acc_high)
        if args.target_acc_high is not None
        else float(_search_target(search_summary, "intrinsic", 6.0) or 0.50)
    )
    if str(args.embedding_noise_by_cutoff).strip():
        resolved_embedding_noise_by_cutoff = str(args.embedding_noise_by_cutoff).strip()
    elif best_embedding_noise_by_cutoff:
        resolved_embedding_noise_by_cutoff = ",".join(
            f"{k}:{float(v):.6f}" for k, v in sorted(best_embedding_noise_by_cutoff.items(), key=lambda kv: float(kv[0]))
        )
    else:
        resolved_embedding_noise_by_cutoff = ""
    if args.n_trials is not None:
        resolved_n_trials = int(args.n_trials)
    elif recommended_n_trials is not None:
        resolved_n_trials = int(recommended_n_trials)
    elif search_summary:
        resolved_n_trials = 600
    else:
        resolved_n_trials = 2000
    if search_summary:
        print(
            "[odd_one_out] loaded best config from search_results.json "
            f"(cue_lambda_scale={cue_lambda_scale:.4f}, "
            f"cue_competition_beta={cue_competition_beta:.4f}, "
            f"cue_trial_contrast_scale={cue_trial_contrast_scale:.4f}, "
            f"cue_source_noise_std={cue_source_noise_std:.4f}; "
            f"embedding_noise_by_cutoff={resolved_embedding_noise_by_cutoff or '<none>'}; "
            f"targets={target_acc_clear:.4f}/{target_acc_medium:.4f}/{target_acc_high:.4f}; "
            f"n_trials={resolved_n_trials})",
            flush=True,
        )
    else:
        print(
            "[odd_one_out] using direct/default parameters "
            f"(cue_lambda_scale={cue_lambda_scale:.4f}, "
            f"cue_competition_beta={cue_competition_beta:.4f}, "
            f"cue_trial_contrast_scale={cue_trial_contrast_scale:.4f}, "
            f"cue_source_noise_std={cue_source_noise_std:.4f}; "
            f"targets={target_acc_clear:.4f}/{target_acc_medium:.4f}/{target_acc_high:.4f}; "
            f"n_trials={resolved_n_trials})",
            flush=True,
        )
    stimuli_dir = Path(args.stimuli_dir).resolve() if args.stimuli_dir else project_root / "stimuli"
    test_dir = (
        Path(args.test_dir).resolve()
        if args.test_dir
        else (stimuli_dir / "test_exp")
    )
    if test_dir.name.lower() != "test_exp":
        raise ValueError(f"Only test_exp is supported. Got test_dir={test_dir}")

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
    prototypes_npz = (
        Path(args.prototypes_npz).resolve()
        if args.prototypes_npz
        else project_root / "results" / "phase2_prototypes" / "prototypes_fc9.npz"
    )

    if not test_dir.exists():
        raise FileNotFoundError(f"Missing test_dir: {test_dir}")
    if not phase1_ckpt.exists():
        raise FileNotFoundError(f"Missing phase1 checkpoint: {phase1_ckpt}")
    if not phase1_script.exists():
        raise FileNotFoundError(f"Missing phase1 script: {phase1_script}")
    if not prototypes_npz.exists():
        raise FileNotFoundError(f"Missing prototypes file: {prototypes_npz}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    _seed_all(int(args.seed))

    cutoffs = _parse_float_list(args.cutoff_cycles)
    if not cutoffs:
        cutoffs = [0.0]
    noise_labels = _parse_noise_labels(args.noise_labels)
    if not noise_labels:
        noise_labels = [str(float(cutoff)) for cutoff in cutoffs]
    if len(noise_labels) != len(cutoffs):
        raise ValueError(
            "--noise_labels must have the same number of entries as --cutoff_cycles "
            f"(got {len(noise_labels)} labels for {len(cutoffs)} cutoffs)"
        )
    cutoff_to_noise_label = {
        str(float(cutoff)): str(label) for cutoff, label in zip(cutoffs, noise_labels)
    }

    emo_parts = [p.strip() for p in str(args.emotions).split(",") if p.strip()]
    allowed_emotions = {_canonicalize_label(p) for p in emo_parts}
    if not allowed_emotions:
        raise ValueError("--emotions must contain at least one emotion label")

    requested_modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    for m in requested_modes:
        if m not in {"control_cue", "emotion_cue", "intrinsic"}:
            raise ValueError(f"Unknown mode: {m}. Valid: control_cue,emotion_cue,intrinsic")

    low_int = float(args.low_intensity)
    high_int = float(args.high_intensity)
    if not (0.0 < low_int < high_int < 1.0):
        raise ValueError("--low_intensity and --high_intensity must satisfy 0 < low < high < 1")
    pixel_noise_std = float(args.pixel_noise_std)
    emb_noise_std = float(args.embedding_noise_std)
    if pixel_noise_std < 0.0:
        raise ValueError("--pixel_noise_std must be >= 0")
    if emb_noise_std < 0.0:
        raise ValueError("--embedding_noise_std must be >= 0")
    if float(args.calib_noise_max) <= 0.0:
        raise ValueError("--calib_noise_max must be > 0")
    if float(args.calib_tol) <= 0.0:
        raise ValueError("--calib_tol must be > 0")
    if int(args.calib_trials) <= 0:
        raise ValueError("--calib_trials must be > 0")
    if int(args.calib_max_iter) <= 0:
        raise ValueError("--calib_max_iter must be > 0")
    if int(args.img_cache_max_items) < 0:
        raise ValueError("--img_cache_max_items must be >= 0")

    phase1 = _load_phase1_module(phase1_script)
    ckpt = torch.load(phase1_ckpt, map_location="cpu")
    meta: dict[str, Any] = ckpt.get("meta", {})
    label_map: dict[str, int] = meta.get("label_map")
    if not isinstance(label_map, dict):
        raise ValueError("phase1 checkpoint meta is missing label_map")
    label_map = {str(k): int(v) for k, v in label_map.items()}
    inv_label_map = {int(v): str(k) for k, v in label_map.items()}
    num_classes = int(meta.get("num_classes", len(set(label_map.values()))))

    default_lam = None
    hp = meta.get("hyperparams", {})
    if isinstance(hp, dict) and "feedback_lambda" in hp:
        default_lam = float(hp["feedback_lambda"])
    feedback_lambda = (
        float(args.feedback_lambda)
        if args.feedback_lambda is not None
        else (default_lam if default_lam is not None else 1.0)
    )
    if not (0.0 <= cue_lambda_scale <= 1.0):
        raise ValueError("--cue_lambda_scale must be within [0, 1]")
    if cue_competition_beta < 0.0:
        raise ValueError("--cue_competition_beta must be >= 0")
    if cue_trial_contrast_scale < 0.0:
        raise ValueError("--cue_trial_contrast_scale must be >= 0")
    if cue_source_noise_std < 0.0:
        raise ValueError("--cue_source_noise_std must be >= 0")

    proto_npz = np.load(prototypes_npz)
    proto_labels = proto_npz["labels"].astype(np.int64)
    proto_vecs = proto_npz["vectors"].astype(np.float32)
    if proto_vecs.ndim != 2:
        raise ValueError(f"Unexpected prototypes vectors shape: {proto_vecs.shape}")
    proto_by_label: dict[int, torch.Tensor] = {}
    for lab, vec in zip(proto_labels.tolist(), proto_vecs, strict=False):
        proto_by_label[int(lab)] = torch.from_numpy(vec.astype(np.float32))
    proto_by_label_dev = {k: v.to(device, non_blocking=True) for k, v in proto_by_label.items()}

    model = phase1.EmoFBVGG16(num_classes=num_classes, freeze_backbone=True, freeze_bypass=False)  # type: ignore[attr-defined]
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device)
    model.eval()

    by_identity: dict[str, dict[str, Path]] = {}
    for p in _iter_image_files(test_dir):
        parsed = _parse_test_exp_filename(p)
        if parsed is None:
            continue
        identity, emo = parsed
        by_identity.setdefault(identity, {})[emo] = p

    neutral_key = "neutral"
    available_pairs: list[tuple[str, str]] = []
    for identity, emo_map in by_identity.items():
        if neutral_key not in emo_map:
            continue
        for emo in emo_map.keys():
            if emo == neutral_key:
                continue
            if emo not in allowed_emotions:
                continue
            if emo not in label_map:
                continue
            available_pairs.append((identity, emo))

    if not available_pairs:
        raise ValueError(
            f"No usable (identity, emotion) pairs found under {test_dir}. "
            f"Need both '<id>_neutral.*' and '<id>_<emotion>.*' with emotion in label_map."
        )

    in_memory_only = bool(args.in_memory_only)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (project_root / "results" / "phase2_odd_one_out")
    if not in_memory_only:
        out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "odd_one_out_results.csv"
    out_json = out_dir / "odd_one_out_results.json"
    out_trials_csv = out_dir / "odd_one_out_trials.csv"

    header = ["cutoff_cycles", "mode", "n_trials", "accuracy"]
    rows: list[list[Any]] = []
    trial_header = [
        "cutoff_cycles",
        "noise_level",
        "mode",
        "trial_index",
        "identity",
        "emotion",
        "gt_pos",
        "pred_pos",
        "correct",
    ]
    trial_file = None
    trial_writer = None
    out_trials_tmp = out_trials_csv.with_suffix(out_trials_csv.suffix + ".tmp")

    report: dict[str, Any] = {
        "timestamp_utc": _utc_now_iso(),
        "paradigm": "4AFC_intensity_within_identity",
        "phase1_ckpt": phase1_ckpt.as_posix(),
        "phase1_script": phase1_script.as_posix(),
        "prototypes_npz": prototypes_npz.as_posix(),
        "test_dir": test_dir.as_posix(),
        "device": str(device),
        "seed": int(args.seed),
        "feedback_lambda": float(feedback_lambda),
        "search_results_json": search_results_json.as_posix(),
        "search_best_loaded": bool(search_summary),
        "cue_lambda_scale": float(cue_lambda_scale),
        "cue_competition_beta": float(cue_competition_beta),
        "cue_trial_contrast_scale": float(cue_trial_contrast_scale),
        "cue_source_noise_std": float(cue_source_noise_std),
        "emotion_cue_embedding": "first_pass_fc9_plus_adaptive_prototype_prior",
        "decision_rule": "same_fc9_cosine_odd_one_out_for_all_modes",
        "cutoff_cycles": [float(c) for c in cutoffs],
        "noise_labels": [str(label) for label in noise_labels],
        "cutoff_to_noise_label": {str(k): str(v) for k, v in cutoff_to_noise_label.items()},
        "butterworth_order": int(args.butterworth_order),
        "low_intensity": float(low_int),
        "high_intensity": float(high_int),
        "pixel_noise_std": float(pixel_noise_std),
        "embedding_noise_std": float(emb_noise_std),
        "target_acc_clear": float(target_acc_clear),
        "target_acc_medium": float(target_acc_medium),
        "target_acc_high": float(target_acc_high),
        "n_trials": int(resolved_n_trials),
        "trial_batch_size": int(args.trial_batch_size),
        "img_cache_max_items": int(args.img_cache_max_items),
        "modes": requested_modes,
        "allowed_emotions": sorted(allowed_emotions),
        "label_map": label_map,
        "inv_label_map": inv_label_map,
        "test_exp_identities": len(by_identity),
        "test_exp_pairs": len(available_pairs),
        "outputs": {
            "csv": out_csv.as_posix(),
            "json": out_json.as_posix(),
            "trials_csv": out_trials_csv.as_posix() if bool(args.save_trials) else "",
        },
    }

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    base_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )

    rng = random.Random(int(args.seed))
    n_trials = int(resolved_n_trials)
    trials_identity: list[str] = []
    trials_emotion: list[str] = []
    for _ in range(n_trials):
        identity, emo = available_pairs[rng.randrange(len(available_pairs))]
        trials_identity.append(identity)
        trials_emotion.append(emo)

    img_cache: OrderedDict[str, torch.Tensor] = OrderedDict()

    def _get_cached_image(path: Path) -> torch.Tensor:
        key = path.as_posix()
        cached = img_cache.get(key)
        if cached is not None:
            img_cache.move_to_end(key)
            return cached
        img = base_tf(Image.open(path).convert("RGB"))
        max_items = int(args.img_cache_max_items)
        if max_items > 0:
            img_cache[key] = img
            img_cache.move_to_end(key)
            while len(img_cache) > max_items:
                img_cache.popitem(last=False)
        return img

    def _run_cutoff(
        cutoff: float,
        total_trials: int,
        trial_batch_size: int,
        embedding_noise: float,
        modes_to_run: list[str],
        record_trials: bool,
    ) -> dict[str, float]:
        noise_level = cutoff_to_noise_label.get(str(float(cutoff)), str(float(cutoff)))

        perm_rng = random.Random(int(args.seed) * 1000003 + int(round(float(cutoff) * 1000.0)))
        correct_counts = {m: 0 for m in modes_to_run}
        total = int(total_trials)

        tbs = max(1, int(trial_batch_size))
        for start in range(0, total, tbs):
            end = min(total, start + tbs)
            bsz = end - start

            imgs: list[torch.Tensor] = []
            gt_pos: list[int] = []
            emo_cls_for_trials: list[int] = []
            id_for_trials: list[str] = []
            emo_for_trials: list[str] = []

            for i in range(start, end):
                identity = trials_identity[i]
                emo = trials_emotion[i]
                emo_path = by_identity[identity][emo]
                neu_path = by_identity[identity][neutral_key]

                emo_img = _get_cached_image(emo_path)
                neu_img = _get_cached_image(neu_path)

                low = low_int * emo_img + (1.0 - low_int) * neu_img
                high = high_int * emo_img + (1.0 - high_int) * neu_img
                low = torch.clamp(low, 0.0, 1.0)
                high = torch.clamp(high, 0.0, 1.0)

                faces = [high, low, low, low]
                perm = list(range(4))
                perm_rng.shuffle(perm)
                faces_perm = [faces[p] for p in perm]
                target_pos = perm.index(0)

                imgs.extend(faces_perm)
                gt_pos.append(int(target_pos))
                emo_cls_for_trials.append(int(label_map[emo]))
                id_for_trials.append(str(identity))
                emo_for_trials.append(str(emo))

            x = torch.stack(imgs, dim=0)
            if float(cutoff) > 0.0:
                x = _butterworth_lowpass_batch(x, cutoff_cycles=float(cutoff), order=int(args.butterworth_order))
            if pixel_noise_std > 0.0:
                x = torch.clamp(x + pixel_noise_std * torch.randn_like(x), 0.0, 1.0)
            x = _normalize_batch(x, mean=mean, std=std).to(device, non_blocking=True)

            gt = torch.tensor(gt_pos, dtype=torch.int64)

            def _score_mode(mode_name: str, emb: torch.Tensor) -> None:
                emb4 = emb.view(bsz, 4, emb.shape[-1])
                if float(embedding_noise) > 0.0:
                    emb4 = emb4 + float(embedding_noise) * torch.randn_like(emb4)
                # #region debug-point B:first-batch-geometry
                if start == 0 and mode_name in {"intrinsic", "emotion_cue"}:
                    try:
                        x_norm = emb4 / (emb4.norm(dim=-1, keepdim=True) + 1e-12)
                        sim = torch.einsum("bik,bjk->bij", x_norm, x_norm)
                        dist = 1.0 - sim
                        dist_sum = dist.sum(dim=2) - torch.diagonal(dist, dim1=1, dim2=2)
                        gt_dev = gt.to(emb4.device)
                        gt_margin = dist_sum.gather(1, gt_dev.view(-1, 1)).squeeze(1)
                        top_other = torch.where(
                            torch.nn.functional.one_hot(gt_dev, num_classes=4).bool(),
                            torch.full_like(dist_sum, float("-inf")),
                            dist_sum,
                        ).max(dim=1).values
                        _debug_report(
                            "B" if mode_name == "intrinsic" else "C",
                            "05_phase2_run_odd_one_out.py:_run_cutoff",
                            f"{mode_name} first-batch odd-one-out geometry",
                            {
                                "mode": str(mode_name),
                                "noise_level": str(noise_level),
                                "cutoff": float(cutoff),
                                "embedding_noise": float(embedding_noise),
                                "batch": int(bsz),
                                "dist_sum_gt_mean": float(gt_margin.mean().item()),
                                "dist_sum_other_best_mean": float(top_other.mean().item()),
                                "margin_mean": float((gt_margin - top_other).mean().item()),
                                "margin_std": float((gt_margin - top_other).std(unbiased=False).item()),
                                "fc9_norm_mean": float(emb4.norm(dim=2).mean().item()),
                            },
                        )
                    except Exception:
                        pass
                # #endregion
                pred = _cosine_odd_one_out_4afc(emb4).to("cpu")
                correct_counts[mode_name] += int((pred == gt).sum().item())
                if record_trials and trial_writer is not None:
                    pred_list = pred.tolist()
                    for t in range(bsz):
                        gi = int(start + t)
                        correct = 1 if int(pred_list[t]) == int(gt_pos[t]) else 0
                        trial_writer.writerow(
                            [
                                float(cutoff),
                                str(noise_level),
                                str(mode_name),
                                gi,
                                str(id_for_trials[t]),
                                str(emo_for_trials[t]),
                                int(gt_pos[t]),
                                int(pred_list[t]),
                                int(correct),
                            ]
                        )
                    trial_file.flush()
                del emb4, pred

            if "control_cue" in modes_to_run:
                emb = _infer_fc9_control(model, x)
                _score_mode("control_cue", emb)
                del emb

            if "intrinsic" in modes_to_run:
                emb = _infer_fc9_intrinsic(model, x, feedback_lambda=feedback_lambda)
                _score_mode("intrinsic", emb)
                del emb

            if "emotion_cue" in modes_to_run:
                emo_cls = torch.tensor(emo_cls_for_trials, dtype=torch.int64, device=device)
                emo_cls_for_images = emo_cls.repeat_interleave(4).to(device, non_blocking=True)
                emb = _infer_fc9_emotion_cue(
                    model,
                    x,
                    feedback_lambda=feedback_lambda,
                    cue_lambda_scale=cue_lambda_scale,
                    cue_competition_beta=cue_competition_beta,
                    cue_trial_contrast_scale=cue_trial_contrast_scale,
                    cue_source_noise_std=cue_source_noise_std,
                    proto_by_label=proto_by_label_dev,
                    emotion_cls_per_image=emo_cls_for_images,
                )
                _score_mode("emotion_cue", emb)
                del emb, emo_cls, emo_cls_for_images

            del imgs, x, gt
            if device.type == "cuda":
                torch.cuda.empty_cache()

        return {m: (correct_counts[m] / max(1, total)) for m in modes_to_run}

    override_noise_by_cutoff = _parse_embedding_noise_by_cutoff(resolved_embedding_noise_by_cutoff)
    auto_calibrate_default = not bool(override_noise_by_cutoff)
    auto_calibrate = (
        bool(args.auto_calibrate_noise) if args.auto_calibrate_noise is not None else auto_calibrate_default
    ) and not bool(override_noise_by_cutoff)
    embedding_noise_by_cutoff: dict[str, float] = {}
    if override_noise_by_cutoff:
        embedding_noise_by_cutoff = {str(k): float(v) for k, v in override_noise_by_cutoff.items()}
    elif auto_calibrate:
        print("[odd_one_out] auto-calibration started", flush=True)
        if len(cutoffs) != 3:
            raise ValueError(
                f"auto_calibrate_noise requires exactly 3 cutoff_cycles (got {len(cutoffs)})"
            )
        if "intrinsic" not in requested_modes:
            raise ValueError("auto_calibrate_noise requires modes to include intrinsic")

        n_cal = min(int(args.calib_trials), n_trials)
        bs_cal = min(int(args.trial_batch_size), n_cal)

        def _fit_for(cutoff: float, target: float) -> float:
            eval_count = 0

            def _eval(noise: float) -> float:
                nonlocal eval_count
                eval_count += 1
                return _run_cutoff(
                    cutoff=cutoff,
                    total_trials=n_cal,
                    trial_batch_size=bs_cal,
                    embedding_noise=noise,
                    modes_to_run=["intrinsic"],
                    record_trials=False,
                )["intrinsic"]

            print(
                f"[odd_one_out] calibrating cutoff={float(cutoff)} target={float(target):.3f} "
                f"trials={n_cal} batch={bs_cal}",
                flush=True,
            )

            def _eval_with_log(noise: float) -> float:
                acc = float(_eval(noise))
                print(
                    f"[odd_one_out] calibration eval cutoff={float(cutoff)} "
                    f"step={eval_count} noise={float(noise):.4f} acc={acc:.4f}",
                    flush=True,
                )
                return acc

            fitted = _bisection_fit_noise(
                evaluate_fn=_eval_with_log,
                target_acc=float(target),
                lo=0.0,
                hi=float(args.calib_noise_max),
                max_iter=int(args.calib_max_iter),
                tol=float(args.calib_tol),
            )
            print(
                f"[odd_one_out] calibrated cutoff={float(cutoff)} noise={float(fitted):.4f}",
                flush=True,
            )
            return fitted

        clear_cutoff = float(cutoffs[0])
        medium_cutoff = float(cutoffs[1])
        high_cutoff = float(cutoffs[2])

        noise_clear = _fit_for(clear_cutoff, float(target_acc_clear))
        noise_med = _fit_for(medium_cutoff, float(target_acc_medium))
        noise_high = _fit_for(high_cutoff, float(target_acc_high))

        embedding_noise_by_cutoff = {
            str(float(clear_cutoff)): float(noise_clear),
            str(float(medium_cutoff)): float(noise_med),
            str(float(high_cutoff)): float(noise_high),
        }
        print(f"[odd_one_out] auto-calibration done: {embedding_noise_by_cutoff}", flush=True)
    else:
        embedding_noise_by_cutoff = {str(float(c)): float(emb_noise_std) for c in cutoffs}

    report["auto_calibrate_noise"] = bool(auto_calibrate)
    report["embedding_noise_by_cutoff_override"] = embedding_noise_by_cutoff if override_noise_by_cutoff else {}
    report["embedding_noise_by_cutoff_from_search"] = best_embedding_noise_by_cutoff
    # #region debug-point D:calibrated-noise
    try:
        _debug_report(
            "D",
            "05_phase2_run_odd_one_out.py:noise-calibration",
            "embedding noise by cutoff",
            {
                "auto_calibrate": bool(auto_calibrate),
                "embedding_noise_by_cutoff": {str(k): float(v) for k, v in embedding_noise_by_cutoff.items()},
            },
        )
    except Exception:
        pass
    # #endregion
    report["targets"] = {
        "clear": float(target_acc_clear),
        "medium": float(target_acc_medium),
        "high": float(target_acc_high),
        "mapping": (
            {
                str(float(cutoffs[0])): "clear",
                str(float(cutoffs[1])): "medium",
                str(float(cutoffs[2])): "high",
            }
            if len(cutoffs) >= 3
            else {}
        ),
        "calib_trials": int(args.calib_trials),
        "calib_max_iter": int(args.calib_max_iter),
        "calib_noise_max": float(args.calib_noise_max),
        "calib_tol": float(args.calib_tol),
    }
    report["embedding_noise_by_cutoff"] = embedding_noise_by_cutoff

    trial_complete = False
    if bool(args.save_trials) and not in_memory_only:
        _remove_file_if_exists(out_trials_tmp)
        trial_file = out_trials_tmp.open("w", encoding="utf-8", newline="")
        trial_writer = csv.writer(trial_file)
        trial_writer.writerow(trial_header)
        trial_file.flush()

    try:
        for cutoff in cutoffs:
            noise = float(embedding_noise_by_cutoff.get(str(float(cutoff)), emb_noise_std))
            print(
                f"[odd_one_out] running cutoff={float(cutoff)} embedding_noise={noise:.4f} "
                f"trials={n_trials}",
                flush=True,
            )
            accs = _run_cutoff(
                cutoff=float(cutoff),
                total_trials=n_trials,
                trial_batch_size=int(args.trial_batch_size),
                embedding_noise=noise,
                modes_to_run=requested_modes,
                record_trials=bool(args.save_trials),
            )
            for m in requested_modes:
                rows.append([float(cutoff), m, int(n_trials), float(accs[m])])
            report["completed_cutoffs"] = sorted({float(r[0]) for r in rows})
            if not in_memory_only:
                _write_results_snapshot(out_csv=out_csv, out_json=out_json, header=header, rows=rows, report=report, run_complete=False)
            print(f"[odd_one_out] finished cutoff={float(cutoff)} accs={accs}", flush=True)

        report["run_complete"] = True
        report["results"] = [
            {"cutoff_cycles": float(r[0]), "mode": str(r[1]), "n_trials": int(r[2]), "accuracy": float(r[3])}
            for r in rows
        ]
        if not in_memory_only:
            _write_results_snapshot(out_csv=out_csv, out_json=out_json, header=header, rows=rows, report=report, run_complete=True)
        if trial_file is not None:
            trial_file.flush()
            trial_file.close()
            if not in_memory_only:
                os.replace(out_trials_tmp, out_trials_csv)
            trial_complete = True
    finally:
        if trial_file is not None and not trial_file.closed:
            trial_file.close()
        if bool(args.save_trials) and not in_memory_only and not trial_complete:
            _remove_file_if_exists(out_trials_tmp)

    global LAST_RUN_REPORT
    LAST_RUN_REPORT = report
    if not in_memory_only:
        print(f"[odd_one_out] wrote {out_csv}")
        print(f"[odd_one_out] wrote {out_json}")
        if bool(args.save_trials):
            print(f"[odd_one_out] wrote {out_trials_csv}")
        print(json.dumps({"rows": report["results"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
