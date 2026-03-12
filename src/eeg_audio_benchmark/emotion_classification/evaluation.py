"""Model training/evaluation for emotion classification baselines."""

from __future__ import annotations

import json
import inspect
import logging
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.linalg import block_diag, eigh
from scipy.optimize import minimize_scalar
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from .data import EpochRecord, build_epoch_dataset
from .deep_models import build_deep_model
from .features import (
    DEFAULT_BANDS,
    DEFAULT_ROI_MAP,
    compute_faa_features,
    compute_log_bandpower,
    compute_prosody_features,
    compute_roi_log_bandpower,
    resolve_channel_index,
)
from .fusion_models import build_fusion_model
from .labels import (
    QUADRANT_LABELS,
    StimulusLabel,
    map_emotion_label,
    parse_stimulus_label,
    run_quadrant_mapping_checks,
)

logger = logging.getLogger(__name__)

_VALENCE_TARGET_MAP: Dict[str, str] = {
    "HVHA": "1",
    "HVLA": "1",
    "LVHA": "0",
    "LVLA": "0",
}

_AROUSAL_TARGET_MAP: Dict[str, str] = {
    "HVHA": "1",
    "LVHA": "1",
    "HVLA": "0",
    "LVLA": "0",
}


@dataclass(frozen=True)
class EvaluationResult:
    classifier: str
    fold: int
    accuracy: float
    macro_f1: float
    balanced_accuracy: float = float("nan")


@dataclass(frozen=True)
class _StimulusBag:
    stim_id: str
    features: np.ndarray
    label: str


@dataclass(frozen=True)
class _AttentionStimulusModel:
    classes: Tuple[str, ...]
    scaler: StandardScaler
    torch_model: object


@dataclass(frozen=True)
class _StimulusMLPModel:
    classes: Tuple[str, ...]
    scaler: StandardScaler
    torch_model: object


@dataclass(frozen=True)
class _StimulusEnhancedLinearModel:
    classes: Tuple[str, ...]
    scaler: StandardScaler
    torch_model: object
    enhancer: str


@dataclass(frozen=True)
class _DeepSetsStimulusModel:
    classes: Tuple[str, ...]
    scaler: StandardScaler
    torch_model: object
    set_pooling: str


@dataclass(frozen=True)
class _RiemannStimulusArtifacts:
    train_X_stim: np.ndarray
    test_X_stim: np.ndarray
    y_train_stim: np.ndarray
    y_test_stim: np.ndarray
    train_stim_ids: np.ndarray
    test_stim_ids: np.ndarray
    train_bags: List[_StimulusBag]
    test_bags: List[_StimulusBag]


def _cv_group_value(record: EpochRecord, cv_group_by: str) -> str:
    if cv_group_by == "stim_id":
        stim = str(record.stim_id).strip()
        if stim and stim.lower() not in {"nan", "none"}:
            return stim
        return record.audio_path.as_posix()
    if cv_group_by == "audio_file":
        return record.audio_path.as_posix()
    if cv_group_by == "subject_id":
        return str(record.subject_id)
    raise ValueError("cv_group_by must be one of: stim_id, audio_file, subject_id")


def run_label_parsing_checks() -> None:
    examples = {
        "WomenGrief2": StimulusLabel(gender="Women", emotion="Grief"),
        "MenConfidence4": StimulusLabel(gender="Men", emotion="Confidence"),
    }
    for stim_id, expected in examples.items():
        parsed = parse_stimulus_label(stim_id)
        if parsed != expected:
            raise AssertionError(f"Label parsing failed for {stim_id}: {parsed} != {expected}")
    run_quadrant_mapping_checks()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # pragma: no cover - torch optional in some contexts
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def _parse_eeg_feature_set(eeg_feature_set: str) -> Tuple[bool, bool, bool]:
    tokens = [token.strip().lower() for token in str(eeg_feature_set).split("+") if token.strip()]
    if not tokens:
        raise ValueError("--eeg-feature-set cannot be empty")
    valid_tokens = {"bandpower", "roi", "faa"}
    unknown = sorted(set(tokens) - valid_tokens)
    if unknown:
        raise ValueError(
            f"--eeg-feature-set contains unknown token(s): {unknown}. "
            "Supported tokens: bandpower, roi, faa"
        )
    include_bandpower = "bandpower" in tokens
    include_roi = "roi" in tokens
    include_faa = "faa" in tokens
    if not include_bandpower:
        raise ValueError("--eeg-feature-set must include 'bandpower'")
    return include_bandpower, include_roi, include_faa


def _resolve_class_weight(class_weight: str) -> Optional[str]:
    normalized = str(class_weight).strip().lower()
    if normalized == "none":
        return None
    if normalized == "balanced":
        return "balanced"
    raise ValueError("class_weight must be one of: none, balanced")


def _parse_target(target: str) -> str:
    normalized = str(target).strip().lower()
    if normalized not in {"quadrant", "valence", "arousal"}:
        raise ValueError("target must be one of: quadrant, valence, arousal")
    return normalized


def _parse_task_type(task_type: str) -> str:
    normalized = str(task_type).strip().lower()
    if normalized not in {"auto", "multiclass", "binary"}:
        raise ValueError("--task-type must be one of: auto, multiclass, binary")
    return normalized


def _parse_train_level(train_level: str) -> str:
    normalized = str(train_level).strip().lower()
    if normalized not in {"row", "stimulus"}:
        raise ValueError("--train-level must be one of: row, stimulus")
    return normalized


def _parse_threshold_metric(metric: str) -> str:
    normalized = str(metric).strip().lower()
    if normalized not in {"balanced_accuracy", "macro_f1"}:
        raise ValueError("--threshold-metric must be one of: balanced_accuracy, macro_f1")
    return normalized


def _parse_stim_pooling(stim_pooling: str) -> str:
    normalized = str(stim_pooling).strip().lower()
    if normalized not in {"mean", "median", "trimmed_mean", "attention"}:
        raise ValueError("--stim-pooling must be one of: mean, median, trimmed_mean, attention")
    return normalized


def _parse_stim_classifier(stim_classifier: str) -> str:
    normalized = str(stim_classifier).strip().lower()
    if normalized not in {"linear", "mlp"}:
        raise ValueError("--stim-classifier must be one of: linear, mlp")
    return normalized


def _parse_fbcsp_head(fbcsp_head: str) -> str:
    normalized = str(fbcsp_head).strip().lower()
    if normalized not in {"linear", "mlp", "bottleneck_mlp", "gated_mlp"}:
        raise ValueError("--fbcsp-head must be one of: linear, mlp, bottleneck_mlp, gated_mlp")
    return normalized


def _parse_stim_enhancer(stim_enhancer: str) -> str:
    normalized = str(stim_enhancer).strip().lower()
    if normalized not in {"none", "channel_gate", "residual_mlp"}:
        raise ValueError("--stim-enhancer must be one of: none, channel_gate, residual_mlp")
    return normalized


def _parse_eeg_dl_model(eeg_dl_model: str) -> str:
    normalized = str(eeg_dl_model).strip().lower()
    if normalized not in {"none", "eegnet", "deepsets", "cnn_gru", "cnn_tcn"}:
        raise ValueError(
            "--eeg-dl-model must be one of: none, eegnet, deepsets, cnn_gru, cnn_tcn"
        )
    return normalized


def _parse_fusion_model(fusion_model: str) -> str:
    normalized = str(fusion_model).strip().lower()
    if normalized not in {
        "none",
        "residual_gate",
        "residual_gate_crnn",
        "token_transformer_crnn",
        "token_transformer",
        "crnn_residual",
        "two_stage_gate",
    }:
        raise ValueError(
            "--fusion-model must be one of: none, residual_gate, residual_gate_crnn, "
            "token_transformer_crnn, token_transformer, crnn_residual, two_stage_gate"
        )
    return normalized


def _parse_two_stage_mode(two_stage_mode: str) -> str:
    normalized = str(two_stage_mode).strip().lower()
    if normalized not in {"replace", "residual"}:
        raise ValueError("--two-stage-mode must be one of: replace, residual")
    return normalized


def _parse_eegnet_input(eegnet_input: str) -> str:
    normalized = str(eegnet_input).strip().lower()
    if normalized not in {"raw", "psd"}:
        raise ValueError("--eegnet-input must be one of: raw, psd")
    return normalized


def _parse_set_pooling(set_pooling: str) -> str:
    normalized = str(set_pooling).strip().lower()
    if normalized not in {"mean", "sum"}:
        raise ValueError("--set-pooling must be one of: mean, sum")
    return normalized


def _parse_loss_type(loss_type: str) -> str:
    normalized = str(loss_type).strip().lower()
    if normalized not in {"ce", "weighted_ce", "focal"}:
        raise ValueError("--loss-type must be one of: ce, weighted_ce, focal")
    return normalized


def _parse_class_balance(class_balance: str) -> str:
    normalized = str(class_balance).strip().lower()
    if normalized not in {"none", "inverse_freq", "effective_num"}:
        raise ValueError("--class-balance must be one of: none, inverse_freq, effective_num")
    return normalized


def _parse_trim_ratio(trim_ratio: float) -> float:
    value = float(trim_ratio)
    if value < 0.0 or value >= 0.5:
        raise ValueError("--trim-ratio must satisfy 0.0 <= trim_ratio < 0.5")
    return value


def _parse_threshold_grid(threshold_grid: Optional[str]) -> np.ndarray:
    if threshold_grid is None or not str(threshold_grid).strip():
        return np.round(np.linspace(0.10, 0.90, 17), 4).astype(np.float64)
    values: List[float] = []
    for token in str(threshold_grid).split(","):
        item = token.strip()
        if not item:
            continue
        value = float(item)
        if value <= 0.0 or value >= 1.0:
            raise ValueError("--threshold-grid values must satisfy 0 < threshold < 1")
        values.append(value)
    if not values:
        raise ValueError("--threshold-grid produced no valid thresholds")
    return np.asarray(sorted(set(values)), dtype=np.float64)


def _parse_eeg_model(eeg_model: str) -> str:
    normalized = str(eeg_model).strip().lower()
    valid = {"riemannfbts", "fbcsp_lda", "fbcsp_logreg"}
    if normalized not in valid:
        raise ValueError("--eeg-model must be one of: riemannfbts, fbcsp_lda, fbcsp_logreg")
    return normalized


def _parse_stacking_eeg_models(
    *,
    default_eeg_model: str,
    stacking_eeg_expert: Optional[str],
    stacking_eeg_experts: Optional[str],
) -> List[str]:
    raw_items: List[str]
    if stacking_eeg_experts is not None and str(stacking_eeg_experts).strip():
        raw_items = [
            item.strip()
            for item in str(stacking_eeg_experts).split(",")
            if item.strip()
        ]
    elif stacking_eeg_expert is not None and str(stacking_eeg_expert).strip():
        raw_items = [str(stacking_eeg_expert).strip()]
    else:
        raw_items = [str(default_eeg_model).strip()]

    if not raw_items:
        raise ValueError("No valid stacking EEG experts were provided.")

    parsed: List[str] = []
    seen: set[str] = set()
    for item in raw_items:
        normalized = _parse_eeg_model(item)
        if normalized in seen:
            continue
        parsed.append(normalized)
        seen.add(normalized)
    return parsed


def _parse_fbcsp_oversample(fbcsp_oversample: Optional[str]) -> Optional[str]:
    if fbcsp_oversample is None:
        return None
    normalized = str(fbcsp_oversample).strip().lower()
    if not normalized:
        return None
    if normalized not in {"none", "random"}:
        raise ValueError("--fbcsp-oversample must be one of: none, random")
    return normalized


def _resolve_fbcsp_oversample_for_backend(
    *,
    backend: str,
    requested: Optional[str],
) -> str:
    if backend not in {"fbcsp_lda", "fbcsp_logreg"}:
        return "none"
    if requested is None:
        return "random" if backend == "fbcsp_lda" else "none"
    return requested


def _parse_calibration_method(calibration: str) -> str:
    normalized = str(calibration).strip().lower()
    if normalized not in {"none", "temperature", "isotonic"}:
        raise ValueError("--calibration must be one of: none, temperature, isotonic")
    return normalized


def _parse_uncertainty_metric(metric: str) -> str:
    normalized = str(metric).strip().lower()
    if normalized not in {"maxprob", "margin", "entropy"}:
        raise ValueError("--uncertainty-metric must be one of: maxprob, margin, entropy")
    return normalized


def _parse_filterbank_bands(
    eeg_bands: Optional[str],
) -> List[Tuple[str, float, float]]:
    if eeg_bands is None or not str(eeg_bands).strip():
        return [(band.name, float(band.low_hz), float(band.high_hz)) for band in DEFAULT_BANDS]

    parsed: List[Tuple[str, float, float]] = []
    for token in str(eeg_bands).split(","):
        item = token.strip()
        if not item:
            continue
        if ":" not in item or "-" not in item:
            raise ValueError(
                "--eeg-bands must follow format: delta:1-4,theta:4-8,alpha:8-13,beta:13-30,gamma:30-45"
            )
        name_part, range_part = item.split(":", 1)
        low_part, high_part = range_part.split("-", 1)
        name = name_part.strip().lower()
        low_hz = float(low_part.strip())
        high_hz = float(high_part.strip())
        if low_hz <= 0 or high_hz <= low_hz:
            raise ValueError(f"Invalid EEG band '{item}': expected 0 < low < high.")
        parsed.append((name, low_hz, high_hz))
    if not parsed:
        raise ValueError("--eeg-bands resolved to an empty list.")
    return parsed


def _resolve_time_window(
    *,
    time_window: str,
    tmin: float,
    tmax: float,
) -> Tuple[float, float]:
    preset = str(time_window).strip().lower()
    if preset == "early":
        return 0.2, 2.2
    if preset == "late":
        return 1.0, 4.0
    if preset != "full":
        raise ValueError("--time-window must be one of: full, early, late")
    if float(tmax) <= float(tmin):
        raise ValueError("--tmax must be greater than --tmin")
    return float(tmin), float(tmax)


def _truthy(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer, float, np.floating)):
        if np.isnan(value):
            return False
        return float(value) != 0.0
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "t"}


def _resolve_record_label(
    record: EpochRecord,
    label_scheme: str,
    va_mapping: Optional[Dict[str, str]],
    label_column: Optional[str],
) -> str:
    if label_column is None:
        return map_emotion_label(record.label, scheme=label_scheme, va_mapping=va_mapping)
    if label_column == "quadrant":
        return map_emotion_label(record.label, scheme="quadrant", va_mapping=va_mapping)
    if record.custom_label is None:
        raise ValueError(
            f"Missing label for label_column='{label_column}' at stim_id={record.stim_id}"
        )
    return str(record.custom_label)


def _is_direct_label_mode(label_column: Optional[str]) -> bool:
    if label_column is None:
        return False
    return str(label_column).strip().lower() != "quadrant"


def _resolve_target_labels(
    labels: np.ndarray,
    *,
    target: str,
    direct_label_mode: bool,
) -> np.ndarray:
    if direct_label_mode:
        return labels.astype(object)
    return _derive_binary_target_from_quadrant(labels, target=target)


def _resolve_task_type_from_labels(
    labels: np.ndarray,
    *,
    task_type: str,
) -> Tuple[str, List[str]]:
    classes = sorted({str(label) for label in labels.tolist()})
    n_classes = len(classes)
    if n_classes < 2:
        raise ValueError(
            "Target contains fewer than 2 classes after filtering; cannot train a classifier."
        )

    if task_type == "auto":
        inferred = "binary" if n_classes == 2 else "multiclass"
        return inferred, classes
    if task_type == "binary" and n_classes != 2:
        raise ValueError(
            f"--task-type binary requires exactly 2 classes, but found {n_classes}: {classes}"
        )
    if task_type == "multiclass" and n_classes < 2:
        raise ValueError(
            f"--task-type multiclass requires at least 2 classes, but found {n_classes}."
        )
    return task_type, classes


def _prepare_events_frame(
    events_path: Path,
    label_column: Optional[str],
    drop_empty_labels: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    events_df = pd.read_csv(events_path)
    n_before = int(events_df.shape[0])
    filtered_df = events_df.copy()
    filter_info: Dict[str, object] = {
        "label_column": label_column,
        "drop_empty_labels": bool(drop_empty_labels),
        "rows_before_filter": n_before,
        "rows_after_filter": n_before,
        "auto_filter_column": None,
        "rows_dropped_by_auto_filter": 0,
        "rows_dropped_by_empty_label_filter": 0,
    }

    if label_column is None:
        return events_df, filtered_df, filter_info

    if label_column != "quadrant" and label_column not in filtered_df.columns:
        raise ValueError(
            f"--label-column '{label_column}' not found in events CSV columns."
        )

    auto_filter_column: Optional[str] = None
    if label_column == "quadrant_clean4" and "is_clean4" in filtered_df.columns:
        auto_filter_column = "is_clean4"
    elif label_column == "quadrant_proxy" and "keep_mask" in filtered_df.columns:
        auto_filter_column = "keep_mask"

    if auto_filter_column is not None:
        keep_mask = filtered_df[auto_filter_column].map(_truthy).astype(bool)
        dropped = int((~keep_mask).sum())
        filtered_df = filtered_df.loc[keep_mask].copy()
        filter_info["auto_filter_column"] = auto_filter_column
        filter_info["rows_dropped_by_auto_filter"] = dropped
        logger.info(
            "Applied automatic filtering for label column '%s' via %s: kept=%d dropped=%d",
            label_column,
            auto_filter_column,
            filtered_df.shape[0],
            dropped,
        )

    if label_column != "quadrant" and bool(drop_empty_labels):
        series = filtered_df[label_column]
        valid = (
            series.notna()
            & series.astype(str).str.strip().ne("")
            & series.astype(str).str.lower().ne("nan")
            & series.astype(str).str.lower().ne("none")
        )
        dropped = int((~valid).sum())
        if dropped > 0:
            filtered_df = filtered_df.loc[valid].copy()
            logger.info(
                "Dropped %d rows with missing/empty values in label column '%s'.",
                dropped,
                label_column,
            )
        filter_info["rows_dropped_by_empty_label_filter"] = dropped

    filter_info["rows_after_filter"] = int(filtered_df.shape[0])
    if filtered_df.empty:
        raise ValueError("No rows left after label filtering.")
    return events_df, filtered_df, filter_info


def _slice_records_by_time_window(
    records: Sequence[EpochRecord],
    *,
    tmin: float,
    tmax: float,
) -> List[EpochRecord]:
    sliced: List[EpochRecord] = []
    if not records:
        return sliced

    first_meta: Optional[Tuple[int, int, int, int]] = None
    for record in records:
        eeg = np.asarray(record.eeg, dtype=np.float32)
        n_times = int(eeg.shape[0])
        fs_hz = float(record.fs_hz)
        start_idx = int(np.floor(float(tmin) * fs_hz))
        end_idx = int(np.ceil(float(tmax) * fs_hz))
        start_idx = max(0, min(start_idx, max(n_times - 1, 0)))
        end_idx = max(start_idx + 1, min(end_idx, n_times))
        eeg_window = eeg[start_idx:end_idx].astype(np.float32)
        sliced.append(replace(record, eeg=eeg_window))
        if first_meta is None:
            first_meta = (start_idx, end_idx, eeg_window.shape[0], eeg_window.shape[1])

    if first_meta is not None:
        start_idx, end_idx, n_time_new, n_ch = first_meta
        logger.info(
            "Applied EEG time-window t=[%.3f, %.3f]s -> sample_idx=[%d, %d), first_epoch_shape=(%d, %d)",
            float(tmin),
            float(tmax),
            start_idx,
            end_idx,
            n_time_new,
            n_ch,
        )
    return sliced


def _compute_uncertainty_values(proba: np.ndarray, metric: str) -> np.ndarray:
    if proba.ndim != 2:
        raise ValueError("proba must be 2D")
    if metric == "maxprob":
        return np.max(proba, axis=1)
    if metric == "entropy":
        clipped = np.clip(proba.astype(np.float64), 1e-12, 1.0)
        return -np.sum(clipped * np.log(clipped), axis=1).astype(np.float32)
    if proba.shape[1] == 1:
        return np.ones(proba.shape[0], dtype=np.float32)
    sorted_probs = np.sort(proba, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def _confidence_mask_from_values(
    values: np.ndarray,
    metric: str,
    threshold: float,
) -> np.ndarray:
    if metric == "entropy":
        return values <= float(threshold)
    return values >= float(threshold)


def _collect_subset_metrics(
    *,
    classifier: str,
    fold: int,
    subset: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[str],
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "classifier": classifier,
        "fold": int(fold),
        "subset": subset,
        "n_samples": int(y_true.shape[0]),
        "accuracy": float("nan"),
        "macro_f1": float("nan"),
        "per_class_f1": "{}",
        "gate_coverage": float("nan"),
        "gate_correct_rate": float("nan"),
    }
    if y_true.shape[0] == 0:
        return row

    row["accuracy"] = float(accuracy_score(y_true, y_pred))
    row["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(classes),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        str(label): float(report.get(str(label), {}).get("f1-score", 0.0))
        for label in classes
        if str(label) in report
    }
    row["per_class_f1"] = json.dumps(per_class, sort_keys=True)
    return row


def _build_diagnostics_rows(
    *,
    classifier: str,
    fold: int,
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_prosody: np.ndarray,
    prosody_proba: np.ndarray,
    classes: Sequence[str],
    uncertainty_metric: str,
    uncertainty_threshold: float,
    gate_coverage: Optional[float] = None,
    gate_correct_rate: Optional[float] = None,
) -> List[Dict[str, object]]:
    scores = _compute_uncertainty_values(prosody_proba, uncertainty_metric)
    confident_mask = _confidence_mask_from_values(
        scores,
        metric=uncertainty_metric,
        threshold=float(uncertainty_threshold),
    )
    uncertain_mask = ~confident_mask
    wrong_mask = y_pred_prosody != y_true
    subsets = {
        "all": np.ones(y_true.shape[0], dtype=bool),
        "confident": confident_mask,
        "uncertain": uncertain_mask,
        "prosody-wrong": wrong_mask,
    }
    rows: List[Dict[str, object]] = []
    for subset_name, mask in subsets.items():
        rows.append(
            _collect_subset_metrics(
                classifier=classifier,
                fold=fold,
                subset=subset_name,
                y_true=y_true[mask],
                y_pred=y_pred_model[mask],
                classes=classes,
            )
        )
        if gate_coverage is not None:
            rows[-1]["gate_coverage"] = float(gate_coverage)
        if gate_correct_rate is not None:
            rows[-1]["gate_correct_rate"] = float(gate_correct_rate)
    return rows


def _pred_from_proba(
    proba: np.ndarray,
    classes: Sequence[str],
) -> np.ndarray:
    return np.asarray([str(classes[int(i)]) for i in np.argmax(proba, axis=1)], dtype=object)


def _resolve_binary_positive_label(classes: Sequence[str]) -> str:
    class_names = [str(value) for value in classes]
    if len(class_names) != 2:
        raise ValueError(f"Binary thresholding requires exactly 2 classes, got {class_names}")
    for candidate in class_names:
        if candidate.upper() in {"HIGH_A", "HIGH"}:
            return candidate
    return class_names[1]


def _binary_predictions_from_threshold(
    *,
    proba: np.ndarray,
    classes: Sequence[str],
    threshold: float,
) -> np.ndarray:
    positive_label = _resolve_binary_positive_label(classes)
    class_names = [str(value) for value in classes]
    negative_label = class_names[0] if class_names[1] == positive_label else class_names[1]
    positive_idx = class_names.index(positive_label)
    positive_scores = proba[:, positive_idx]
    return np.where(positive_scores >= float(threshold), positive_label, negative_label).astype(object)


def _threshold_score(
    *,
    metric: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, y_pred))
    if metric == "macro_f1":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    raise ValueError(f"Unsupported threshold metric: {metric}")


def _select_binary_threshold(
    *,
    proba: np.ndarray,
    y_true: np.ndarray,
    classes: Sequence[str],
    threshold_grid: np.ndarray,
    threshold_metric: str,
    fixed_threshold: float,
) -> Tuple[float, float]:
    if y_true.shape[0] == 0:
        return float(fixed_threshold), float("nan")
    if np.unique(y_true.astype(object)).shape[0] < 2:
        return float(fixed_threshold), float("nan")

    best_threshold = float(fixed_threshold)
    best_score = -float("inf")
    for threshold in threshold_grid.tolist():
        preds = _binary_predictions_from_threshold(
            proba=proba,
            classes=classes,
            threshold=float(threshold),
        )
        score = _threshold_score(
            metric=threshold_metric,
            y_true=y_true,
            y_pred=preds,
        )
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return float(best_threshold), float(best_score)


def _prosody_gate_features(
    prosody_proba: np.ndarray,
    speaker_gender: Optional[np.ndarray] = None,
) -> np.ndarray:
    maxprob = np.max(prosody_proba, axis=1, keepdims=True)
    if prosody_proba.shape[1] >= 2:
        sorted_probs = np.sort(prosody_proba, axis=1)
        margin = (sorted_probs[:, -1] - sorted_probs[:, -2]).reshape(-1, 1)
    else:
        margin = np.ones((prosody_proba.shape[0], 1), dtype=np.float32)
    clipped = np.clip(prosody_proba.astype(np.float64), 1e-12, 1.0)
    entropy = (-np.sum(clipped * np.log(clipped), axis=1)).reshape(-1, 1).astype(np.float32)

    features = [margin.astype(np.float32), maxprob.astype(np.float32), entropy]
    if speaker_gender is not None:
        gender = np.asarray(speaker_gender, dtype=np.float32).reshape(-1, 1)
        if np.any(np.isfinite(gender)):
            finite = np.isfinite(gender[:, 0])
            if not bool(np.all(finite)):
                fill = float(np.nanmean(gender[finite, 0])) if bool(np.any(finite)) else 0.5
                gender[~finite, 0] = fill
            features.append(gender)
    return np.concatenate(features, axis=1).astype(np.float32)


def _derive_binary_target_from_quadrant(
    labels: np.ndarray,
    target: str,
) -> np.ndarray:
    if target == "quadrant":
        return labels.astype(object)
    mapping = _VALENCE_TARGET_MAP if target == "valence" else _AROUSAL_TARGET_MAP
    converted: List[str] = []
    invalid: List[str] = []
    for label in labels.tolist():
        label_str = str(label)
        if label_str not in mapping:
            invalid.append(label_str)
            continue
        converted.append(mapping[label_str])
    if invalid:
        raise ValueError(
            f"--target={target} requires quadrant labels {sorted(QUADRANT_LABELS)}. "
            f"Found non-quadrant labels: {sorted(set(invalid))}"
        )
    return np.asarray(converted, dtype=object)


def _parse_faa_pairs(faa_pairs: Optional[str]) -> List[Tuple[str, str]]:
    if faa_pairs is None or not str(faa_pairs).strip():
        return [("F3", "F4")]
    parsed: List[Tuple[str, str]] = []
    for item in str(faa_pairs).split(","):
        pair = item.strip()
        if not pair:
            continue
        parts = [part.strip() for part in pair.split(":")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                "--faa-pairs must use format 'F3:F4,F7:F8' (left:right pairs, comma separated)"
            )
        parsed.append((parts[0], parts[1]))
    if not parsed:
        raise ValueError("--faa-pairs resolved to an empty pair list")
    return parsed


def _parse_riemann_classifier(riemann_classifier: str) -> str:
    normalized = str(riemann_classifier).strip().lower()
    aliases = {
        "ts": "tslogreg",
        "tslr": "tslogreg",
        "ts_logreg": "tslogreg",
        "logreg": "tslogreg",
        "mdm": "mdm",
        "fgmdm": "fgmdm",
        "fg_mdm": "fgmdm",
    }
    normalized = aliases.get(normalized, normalized)
    valid = {"tslogreg", "mdm", "fgmdm"}
    if normalized not in valid:
        raise ValueError(
            f"Unknown riemann classifier: {riemann_classifier}. "
            "Supported values: tslogreg, mdm, fgmdm"
        )
    return normalized


def _parse_riemann_cov_estimator(riemann_cov_estimator: str) -> str:
    normalized = str(riemann_cov_estimator).strip().lower()
    valid = {"oas", "ledoit_wolf", "scm"}
    if normalized not in valid:
        raise ValueError(
            f"Unknown riemann covariance estimator: {riemann_cov_estimator}. "
            "Supported values: oas, ledoit_wolf, scm"
        )
    return normalized


def _load_channel_names_file(channel_names_path: Path) -> List[str]:
    if not channel_names_path.exists():
        raise FileNotFoundError(f"Channel names file not found: {channel_names_path}")

    suffix = channel_names_path.suffix.lower()
    names: List[str] = []
    if suffix == ".csv":
        channel_df = pd.read_csv(channel_names_path)
        if "ch_name" in channel_df.columns:
            values = channel_df["ch_name"]
        elif channel_df.shape[1] >= 1:
            values = channel_df.iloc[:, 0]
        else:
            values = pd.Series([], dtype=str)
        names = [str(value).strip() for value in values.tolist() if str(value).strip()]
    else:
        for line in channel_names_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if "," in stripped:
                parts = [part.strip() for part in stripped.split(",") if part.strip()]
                names.extend(parts)
            else:
                names.append(stripped)

    if not names:
        raise ValueError(
            f"No channel names parsed from {channel_names_path}. "
            "Use txt/csv with one channel per line or csv column ch_name."
        )
    logger.info("Loaded %d channel names from %s", len(names), channel_names_path)
    return names


def _normalize_roi_map(raw_roi_map: object) -> Dict[str, List[str]]:
    if not isinstance(raw_roi_map, Mapping):
        raise ValueError("ROI map must be a mapping of ROI name -> channel list")
    roi_map: Dict[str, List[str]] = {}
    for roi_name, channels in raw_roi_map.items():
        roi_key = str(roi_name).strip()
        if not roi_key:
            continue
        if isinstance(channels, str):
            parsed_channels = [ch.strip() for ch in channels.split(",") if ch.strip()]
        elif isinstance(channels, Sequence):
            parsed_channels = [str(ch).strip() for ch in channels if str(ch).strip()]
        else:
            raise ValueError(
                f"ROI '{roi_key}' channels must be a list/tuple/string, got {type(channels)}"
            )
        if not parsed_channels:
            logger.warning("ROI '%s' has no channels after parsing; it will output zeros.", roi_key)
        roi_map[roi_key] = parsed_channels
    if not roi_map:
        raise ValueError("ROI map is empty after parsing.")
    return roi_map


def _load_roi_map_file(roi_map_path: Path) -> Dict[str, List[str]]:
    if not roi_map_path.exists():
        raise FileNotFoundError(f"ROI map file not found: {roi_map_path}")

    suffix = roi_map_path.suffix.lower()
    text = roi_map_path.read_text(encoding="utf-8")
    if suffix == ".json":
        raw = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except Exception as exc:
            raise ImportError(
                "YAML ROI map requires PyYAML. Install with: pip install PyYAML"
            ) from exc
        raw = yaml.safe_load(text)
    else:
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            try:
                import yaml
            except Exception as exc:
                raise ImportError(
                    "ROI map is not valid JSON and YAML parsing requires PyYAML. "
                    "Install with: pip install PyYAML"
                ) from exc
            raw = yaml.safe_load(text)

    roi_map = _normalize_roi_map(raw)
    logger.info("Loaded ROI map from %s with ROIs=%s", roi_map_path, sorted(roi_map))
    return roi_map


def _override_record_channel_names(
    records: Sequence[EpochRecord],
    channel_names: Sequence[str],
) -> List[EpochRecord]:
    overridden: List[EpochRecord] = []
    shared_names = list(channel_names)
    n_names = len(shared_names)
    for idx, record in enumerate(records):
        n_channels = int(record.eeg.shape[1])
        if n_channels != n_names:
            raise ValueError(
                "Channel names count mismatch with EEG channels: "
                f"record[{idx}] has {n_channels} channels, but provided {n_names} names."
            )
        overridden.append(replace(record, ch_names=shared_names))
    logger.info("Applied channel-name override to %d records.", len(overridden))
    return overridden


def _validate_required_channel_names(
    records: Sequence[EpochRecord],
    need_channel_names: bool,
) -> None:
    if not need_channel_names:
        return
    missing = [idx for idx, record in enumerate(records) if not record.ch_names]
    if missing:
        raise ValueError(
            "FAA/ROI features require channel names, but channel names are missing for "
            f"{len(missing)} record(s). Provide --channel-names PATH or add ch_names/channels "
            "to EEG npz files."
        )
    mismatch = [
        idx
        for idx, record in enumerate(records)
        if record.ch_names is not None and len(record.ch_names) != int(record.eeg.shape[1])
    ]
    if mismatch:
        raise ValueError(
            "FAA/ROI features require channel-name length to match EEG channel count. "
            f"Mismatched records: {len(mismatch)}"
        )


def _bandpower_feature_names(ch_names: Sequence[str], bands: Sequence = DEFAULT_BANDS) -> List[str]:
    names: List[str] = []
    for band in bands:
        for channel in ch_names:
            names.append(f"bandpower_{band.name}_{channel}")
    return names


def _record_channel_names_or_default(record: EpochRecord) -> List[str]:
    n_channels = int(record.eeg.shape[1])
    if record.ch_names is not None and len(record.ch_names) == n_channels:
        return [str(name) for name in record.ch_names]
    if record.ch_names is not None and len(record.ch_names) != n_channels:
        logger.warning(
            "Ignoring mismatched ch_names for record stim=%s (n_names=%d, n_channels=%d)",
            record.stim_id,
            len(record.ch_names),
            n_channels,
        )
    return [f"Ch{idx + 1}" for idx in range(n_channels)]


def _build_eeg_feature_vector(
    record: EpochRecord,
    include_bandpower: bool,
    include_roi: bool,
    include_faa: bool,
    faa_pairs: Sequence[Tuple[str, str]],
    roi_map: Mapping[str, Sequence[str]],
    roi_pooling_mode: str = "log_then_average",
) -> Tuple[np.ndarray, List[str]]:
    features: List[np.ndarray] = []
    names: List[str] = []
    ch_names = _record_channel_names_or_default(record)

    if include_bandpower:
        bandpower = compute_log_bandpower(record.eeg, record.fs_hz, bands=DEFAULT_BANDS)
        features.append(bandpower.astype(np.float32))
        names.extend(_bandpower_feature_names(ch_names, bands=DEFAULT_BANDS))

    if include_roi:
        roi_feat, roi_names = compute_roi_log_bandpower(
            record.eeg,
            record.fs_hz,
            ch_names=ch_names,
            roi_map=roi_map,
            bands=DEFAULT_BANDS,
            pooling_mode=roi_pooling_mode,
        )
        features.append(roi_feat.astype(np.float32))
        names.extend(roi_names)

    if include_faa:
        faa_feat, faa_names = compute_faa_features(
            record.eeg,
            record.fs_hz,
            ch_names=ch_names,
            pairs=faa_pairs,
        )
        features.append(faa_feat.astype(np.float32))
        names.extend(faa_names)

    if not features:
        raise ValueError("No EEG features selected; check --eeg-feature-set")
    return np.concatenate(features, axis=0), names


def _log_channel_matching_preview(
    records: Sequence[EpochRecord],
    include_roi: bool,
    include_faa: bool,
    faa_pairs: Sequence[Tuple[str, str]],
    roi_map: Mapping[str, Sequence[str]],
) -> None:
    if not records:
        return
    first = records[0]
    if not first.ch_names:
        logger.info("Channel-name preview unavailable: first record has no ch_names.")
        return
    ch_names = list(first.ch_names)
    if include_faa:
        matched_pairs = 0
        for left, right in faa_pairs:
            left_idx = resolve_channel_index(ch_names, left)
            right_idx = resolve_channel_index(ch_names, right)
            if left_idx is not None and right_idx is not None:
                matched_pairs += 1
        logger.info(
            "FAA preview on first record: matched_pairs=%d/%d",
            matched_pairs,
            len(faa_pairs),
        )
    if include_roi:
        for roi_name, channels in roi_map.items():
            matched = 0
            for channel in channels:
                if resolve_channel_index(ch_names, channel) is not None:
                    matched += 1
            logger.info(
                "ROI preview on first record: roi=%s matched_channels=%d/%d",
                roi_name,
                matched,
                len(channels),
            )


def _demean_epochs_per_channel(epochs: np.ndarray) -> np.ndarray:
    return (epochs - epochs.mean(axis=-1, keepdims=True)).astype(np.float32)


def _apply_sos_bandpass(
    epochs: np.ndarray,
    fs_hz: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    nyquist = 0.5 * fs_hz
    if low_hz <= 0 or high_hz <= low_hz or high_hz >= nyquist:
        raise ValueError(
            f"Invalid bandpass range [{low_hz}, {high_hz}] for fs={fs_hz}. "
            f"Expected 0 < low < high < {nyquist}."
        )
    sos = butter(order, [low_hz / nyquist, high_hz / nyquist], btype="bandpass", output="sos")
    try:
        filtered = sosfiltfilt(sos, epochs, axis=-1)
    except ValueError as exc:
        raise ValueError(
            f"Bandpass filtering failed for range [{low_hz}, {high_hz}] with shape={epochs.shape}: {exc}"
        ) from exc
    return filtered.astype(np.float32)


def _apply_notch_filter(
    epochs: np.ndarray,
    fs_hz: float,
    notch_hz: float,
    notch_q: float = 30.0,
) -> np.ndarray:
    if notch_hz <= 0:
        return epochs
    nyquist = 0.5 * fs_hz
    if notch_hz >= nyquist:
        raise ValueError(
            f"Invalid notch frequency {notch_hz}Hz for fs={fs_hz}Hz (Nyquist={nyquist}Hz)."
        )
    b, a = iirnotch(w0=notch_hz / nyquist, Q=notch_q)
    try:
        filtered = filtfilt(b, a, epochs, axis=-1)
    except ValueError as exc:
        raise ValueError(
            f"Notch filtering failed for notch_hz={notch_hz}Hz with shape={epochs.shape}: {exc}"
        ) from exc
    return filtered.astype(np.float32)


def _train_channel_standardize(
    train_epochs: np.ndarray,
    test_epochs: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    mean = train_epochs.mean(axis=(0, 2), keepdims=True)
    std = train_epochs.std(axis=(0, 2), keepdims=True) + eps
    train_std = (train_epochs - mean) / std
    test_std = (test_epochs - mean) / std
    return train_std.astype(np.float32), test_std.astype(np.float32)


def _filterbank_covariances(
    train_epochs: np.ndarray,
    test_epochs: np.ndarray,
    fs_hz: float,
    cov_estimator: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    try:
        from pyriemann.estimation import Covariances
    except Exception as exc:
        raise ImportError(
            "Riemann models require pyriemann. Install with `pip install pyriemann` "
            "or `pip install -e .[emotion_riemann]`."
        ) from exc

    train_cov_bands: List[np.ndarray] = []
    test_cov_bands: List[np.ndarray] = []
    for band_name, low_hz, high_hz in filterbank_bands:
        train_band = _apply_sos_bandpass(train_epochs, fs_hz=fs_hz, low_hz=low_hz, high_hz=high_hz)
        test_band = _apply_sos_bandpass(test_epochs, fs_hz=fs_hz, low_hz=low_hz, high_hz=high_hz)
        cov_transformer = Covariances(estimator=cov_estimator)
        train_cov = cov_transformer.fit_transform(train_band)
        test_cov = cov_transformer.transform(test_band)
        train_cov_bands.append(train_cov.astype(np.float32))
        test_cov_bands.append(test_cov.astype(np.float32))
        logger.debug(
            "Computed filterbank covariance: band=%s [%s, %s] shape_train=%s shape_test=%s",
            band_name,
            low_hz,
            high_hz,
            train_cov.shape,
            test_cov.shape,
        )
    return train_cov_bands, test_cov_bands


def _predict_proba_aligned(
    estimator,
    X: np.ndarray,
    classes: Sequence[str],
) -> np.ndarray:
    if not hasattr(estimator, "predict_proba"):
        raise ValueError(f"Estimator does not expose predict_proba: {type(estimator)}")
    raw = estimator.predict_proba(X)
    aligned = np.zeros((raw.shape[0], len(classes)), dtype=np.float32)
    model_classes = [str(value) for value in estimator.classes_]
    class_to_idx = {str(label): idx for idx, label in enumerate(classes)}
    for src_idx, label in enumerate(model_classes):
        dst_idx = class_to_idx.get(label)
        if dst_idx is None:
            continue
        aligned[:, dst_idx] = raw[:, src_idx]
    return aligned


@dataclass(frozen=True)
class _CalibrationBundle:
    method_requested: str
    method_used: str
    fallback_used: bool
    calibration_sample_count: int
    pre_log_loss: float
    post_log_loss: float
    transform_fn: Callable[[np.ndarray], np.ndarray]

    def transform(self, proba: np.ndarray) -> np.ndarray:
        return self.transform_fn(proba)


def _normalize_probabilities(
    proba: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    clipped = np.clip(np.asarray(proba, dtype=np.float64), eps, 1.0)
    row_sum = clipped.sum(axis=1, keepdims=True)
    zero_mask = row_sum[:, 0] <= eps
    if bool(np.any(zero_mask)):
        clipped[zero_mask] = 1.0 / float(clipped.shape[1])
        row_sum = clipped.sum(axis=1, keepdims=True)
    return (clipped / row_sum).astype(np.float32)


def _multiclass_log_loss(
    proba: np.ndarray,
    y_true: np.ndarray,
    classes: Sequence[str],
    eps: float = 1e-12,
) -> float:
    if proba.shape[0] == 0:
        return float("nan")
    class_to_idx = {str(label): idx for idx, label in enumerate(classes)}
    y_idx = np.asarray([class_to_idx[str(value)] for value in y_true.tolist()], dtype=np.int64)
    clipped = np.clip(proba.astype(np.float64), eps, 1.0)
    return float(-np.mean(np.log(clipped[np.arange(y_idx.shape[0]), y_idx])))


def _temperature_scale_probabilities(
    proba: np.ndarray,
    temperature: float,
    eps: float = 1e-12,
) -> np.ndarray:
    logits = np.log(np.clip(np.asarray(proba, dtype=np.float64), eps, 1.0))
    scaled = logits / max(float(temperature), eps)
    scaled -= np.max(scaled, axis=1, keepdims=True)
    exp_values = np.exp(scaled)
    return _normalize_probabilities(exp_values, eps=eps)


def _fit_temperature_scaler(
    proba: np.ndarray,
    y_true: np.ndarray,
    classes: Sequence[str],
) -> float:
    def _objective(log_temp: float) -> float:
        temperature = float(np.exp(log_temp))
        scaled = _temperature_scale_probabilities(proba, temperature=temperature)
        return _multiclass_log_loss(scaled, y_true=y_true, classes=classes)

    try:
        result = minimize_scalar(
            _objective,
            bounds=(-4.0, 4.0),
            method="bounded",
            options={"xatol": 1e-3},
        )
        if not bool(result.success):
            logger.warning(
                "Temperature optimization did not converge cleanly; using T=1.0 (%s).",
                result.message,
            )
            return 1.0
        temperature = float(np.exp(float(result.x)))
    except Exception as exc:
        logger.warning("Temperature optimization failed (%s); using T=1.0.", exc)
        return 1.0

    if not np.isfinite(temperature) or temperature <= 0.0:
        return 1.0
    return temperature


def _fit_probability_calibrator(
    *,
    raw_proba: np.ndarray,
    y_true: np.ndarray,
    classes: Sequence[str],
    method: str,
    min_samples: int,
    model_name: str,
    fold_idx: int,
) -> _CalibrationBundle:
    normalized_raw = _normalize_probabilities(raw_proba)
    sample_count = int(normalized_raw.shape[0])
    method_requested = str(method)

    if method_requested == "none":
        pre_ll = _multiclass_log_loss(normalized_raw, y_true=y_true, classes=classes)
        return _CalibrationBundle(
            method_requested=method_requested,
            method_used="none",
            fallback_used=False,
            calibration_sample_count=sample_count,
            pre_log_loss=pre_ll,
            post_log_loss=pre_ll,
            transform_fn=lambda p: _normalize_probabilities(p),
        )

    def _fit_temperature_bundle(fallback_used: bool = False) -> _CalibrationBundle:
        temperature = _fit_temperature_scaler(normalized_raw, y_true=y_true, classes=classes)
        transformed = _temperature_scale_probabilities(normalized_raw, temperature=temperature)
        pre_ll = _multiclass_log_loss(normalized_raw, y_true=y_true, classes=classes)
        post_ll = _multiclass_log_loss(transformed, y_true=y_true, classes=classes)
        logger.info(
            "Fold=%d calibrator model=%s method=temperature fallback=%s T=%.4f pre_logloss=%.5f post_logloss=%.5f n=%d",
            int(fold_idx),
            model_name,
            bool(fallback_used),
            float(temperature),
            float(pre_ll),
            float(post_ll),
            int(sample_count),
        )
        return _CalibrationBundle(
            method_requested=method_requested,
            method_used="temperature",
            fallback_used=bool(fallback_used),
            calibration_sample_count=sample_count,
            pre_log_loss=pre_ll,
            post_log_loss=post_ll,
            transform_fn=lambda p, t=temperature: _temperature_scale_probabilities(p, temperature=t),
        )

    if method_requested == "temperature":
        return _fit_temperature_bundle(fallback_used=False)

    # isotonic calibration (one-vs-rest). Falls back to temperature when invalid.
    fallback_reason: Optional[str] = None
    if sample_count < int(min_samples):
        fallback_reason = (
            f"insufficient calibration samples ({sample_count} < {int(min_samples)})"
        )
    else:
        labels = np.asarray(y_true, dtype=object)
        for class_name in classes:
            positives = int(np.sum(labels == class_name))
            negatives = int(labels.shape[0] - positives)
            if positives == 0 or negatives == 0:
                fallback_reason = (
                    f"class '{class_name}' missing positive or negative samples for isotonic"
                )
                break

    if fallback_reason is not None:
        logger.warning(
            "Fold=%d calibrator model=%s isotonic fallback to temperature: %s",
            int(fold_idx),
            model_name,
            fallback_reason,
        )
        return _fit_temperature_bundle(fallback_used=True)

    models: List[IsotonicRegression] = []
    labels = np.asarray(y_true, dtype=object)
    for class_idx, class_name in enumerate(classes):
        y_binary = (labels == class_name).astype(np.int64)
        isotonic = IsotonicRegression(out_of_bounds="clip")
        isotonic.fit(normalized_raw[:, class_idx], y_binary)
        models.append(isotonic)

    def _transform_isotonic(proba: np.ndarray) -> np.ndarray:
        p = _normalize_probabilities(proba)
        calibrated_parts = [
            np.asarray(model.predict(p[:, idx]), dtype=np.float64)
            for idx, model in enumerate(models)
        ]
        calibrated = np.column_stack(calibrated_parts)
        return _normalize_probabilities(calibrated)

    transformed = _transform_isotonic(normalized_raw)
    pre_ll = _multiclass_log_loss(normalized_raw, y_true=y_true, classes=classes)
    post_ll = _multiclass_log_loss(transformed, y_true=y_true, classes=classes)
    logger.info(
        "Fold=%d calibrator model=%s method=isotonic fallback=false pre_logloss=%.5f post_logloss=%.5f n=%d",
        int(fold_idx),
        model_name,
        float(pre_ll),
        float(post_ll),
        int(sample_count),
    )
    return _CalibrationBundle(
        method_requested=method_requested,
        method_used="isotonic",
        fallback_used=False,
        calibration_sample_count=sample_count,
        pre_log_loss=pre_ll,
        post_log_loss=post_ll,
        transform_fn=_transform_isotonic,
    )


def _append_calibration_row(
    calibration_rows: Optional[List[Dict[str, object]]],
    *,
    fold_id: int,
    model_name: str,
    bundle: _CalibrationBundle,
) -> None:
    if calibration_rows is None:
        return
    calibration_rows.append(
        {
            "fold_id": int(fold_id),
            "model_name": str(model_name),
            "calibration_method_requested": str(bundle.method_requested),
            "calibration_method_used": str(bundle.method_used),
            "fallback_used": bool(bundle.fallback_used),
            "calibration_sample_count": int(bundle.calibration_sample_count),
            "pre_log_loss": float(bundle.pre_log_loss),
            "post_log_loss": float(bundle.post_log_loss),
        }
    )


def _label_count_summary(labels: np.ndarray) -> Dict[str, int]:
    series = pd.Series(np.asarray(labels, dtype=object), dtype=object)
    return {str(k): int(v) for k, v in series.value_counts().sort_index().to_dict().items()}


def _oversample_epoch_trials(
    *,
    train_epochs: np.ndarray,
    train_labels: np.ndarray,
    seed: int,
    context: str,
) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(train_labels, dtype=object)
    before_counts = _label_count_summary(labels)
    if labels.shape[0] == 0 or np.unique(labels).shape[0] < 2:
        logger.info(
            "Oversampling skipped (%s): insufficient samples/classes before=%s",
            context,
            before_counts,
        )
        return np.asarray(train_epochs, dtype=np.float32), labels

    try:
        from imblearn.over_sampling import RandomOverSampler

        idx = np.arange(labels.shape[0], dtype=np.int64).reshape(-1, 1)
        ros = RandomOverSampler(random_state=seed)
        idx_resampled, labels_resampled = ros.fit_resample(idx, labels)
        sampled_idx = idx_resampled[:, 0].astype(np.int64)
        logger.info(
            "FBCSP oversampling (%s) via imblearn: before=%s after=%s",
            context,
            before_counts,
            _label_count_summary(labels_resampled),
        )
        return (
            np.asarray(train_epochs, dtype=np.float32)[sampled_idx],
            np.asarray(labels_resampled, dtype=object),
        )
    except Exception:
        rng = np.random.default_rng(seed)
        unique_labels = sorted({str(value) for value in labels.tolist()})
        by_class = {label: np.where(labels == label)[0] for label in unique_labels}
        max_count = max(int(indices.shape[0]) for indices in by_class.values())
        sampled_indices: List[int] = []
        for label in unique_labels:
            indices = by_class[label]
            sampled_indices.extend(indices.tolist())
            deficit = max_count - int(indices.shape[0])
            if deficit > 0:
                extra = rng.choice(indices, size=deficit, replace=True)
                sampled_indices.extend(extra.tolist())
        sampled_idx = np.asarray(sampled_indices, dtype=np.int64)
        rng.shuffle(sampled_idx)
        labels_resampled = labels[sampled_idx]
        logger.info(
            "FBCSP oversampling (%s) via numpy fallback: before=%s after=%s",
            context,
            before_counts,
            _label_count_summary(labels_resampled),
        )
        return (
            np.asarray(train_epochs, dtype=np.float32)[sampled_idx],
            np.asarray(labels_resampled, dtype=object),
        )


def _fit_lda_with_optional_class_weight(
    estimator: LinearDiscriminantAnalysis,
    X: np.ndarray,
    y: np.ndarray,
    class_weight: Optional[str],
) -> None:
    if class_weight != "balanced":
        estimator.fit(X, y)
        return
    sample_weight = compute_sample_weight(class_weight="balanced", y=y)
    fit_signature = inspect.signature(estimator.fit)
    if "sample_weight" in fit_signature.parameters:
        estimator.fit(X, y, sample_weight=sample_weight)
    else:
        logger.warning(
            "LDA in this sklearn version does not accept sample_weight; class_weight=balanced is ignored."
        )
        estimator.fit(X, y)


def _mean_normalized_covariances(
    epochs: np.ndarray,
    eps: float = 1e-10,
) -> np.ndarray:
    covs: List[np.ndarray] = []
    for trial in epochs:
        cov = np.matmul(trial, trial.T)
        trace = float(np.trace(cov))
        if trace <= 0:
            trace = eps
        covs.append((cov / trace).astype(np.float64))
    return np.stack(covs, axis=0)


class _FBCSPTransformer:
    def __init__(
        self,
        *,
        fs_hz: float,
        filterbank_bands: Sequence[Tuple[str, float, float]],
        n_components: int = 4,
        reg: float = 1e-6,
        eps: float = 1e-10,
    ) -> None:
        if n_components <= 0:
            raise ValueError("FBCSP n_components must be > 0")
        self.fs_hz = float(fs_hz)
        self.filterbank_bands = list(filterbank_bands)
        self.n_components = int(n_components)
        self.reg = float(reg)
        self.eps = float(eps)
        self.classes_: List[str] = []
        self.filters_: List[np.ndarray] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FBCSPTransformer":
        epochs = np.asarray(X, dtype=np.float32)
        labels = np.asarray(y, dtype=object)
        self.classes_ = sorted({str(value) for value in labels.tolist()})
        self.filters_ = []

        for _, low_hz, high_hz in self.filterbank_bands:
            band_epochs = _apply_sos_bandpass(
                epochs,
                fs_hz=self.fs_hz,
                low_hz=float(low_hz),
                high_hz=float(high_hz),
            )
            covs = _mean_normalized_covariances(band_epochs, eps=self.eps)
            n_channels = int(band_epochs.shape[1])
            identity = np.eye(n_channels, dtype=np.float64)

            class_filters: List[np.ndarray] = []
            for class_name in self.classes_:
                class_mask = labels == class_name
                rest_mask = ~class_mask
                if int(class_mask.sum()) == 0 or int(rest_mask.sum()) == 0:
                    raise ValueError(
                        f"FBCSP requires both positive and rest samples for class='{class_name}'."
                    )
                cov_pos = covs[class_mask].mean(axis=0)
                cov_rest = covs[rest_mask].mean(axis=0)
                cov_sum = cov_pos + cov_rest + self.reg * identity
                eigvals, eigvecs = eigh(cov_pos, cov_sum)
                order = np.argsort(eigvals)[::-1]
                eigvecs = eigvecs[:, order]

                top_k = self.n_components // 2
                bottom_k = self.n_components - top_k
                selected_parts: List[np.ndarray] = []
                if top_k > 0:
                    selected_parts.append(eigvecs[:, :top_k])
                if bottom_k > 0:
                    selected_parts.append(eigvecs[:, -bottom_k:])
                selected = np.concatenate(selected_parts, axis=1)
                class_filters.append(selected.T.astype(np.float32))

            self.filters_.append(np.concatenate(class_filters, axis=0).astype(np.float32))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.filters_:
            raise RuntimeError("FBCSP transformer is not fitted.")
        epochs = np.asarray(X, dtype=np.float32)
        feature_parts: List[np.ndarray] = []
        for band_idx, (_, low_hz, high_hz) in enumerate(self.filterbank_bands):
            band_epochs = _apply_sos_bandpass(
                epochs,
                fs_hz=self.fs_hz,
                low_hz=float(low_hz),
                high_hz=float(high_hz),
            )
            filters = self.filters_[band_idx]
            projected = np.einsum("fc,nct->nft", filters, band_epochs)
            var = np.var(projected, axis=2)
            norm_var = var / (np.sum(var, axis=1, keepdims=True) + self.eps)
            feature_parts.append(np.log(norm_var + self.eps).astype(np.float32))
        return np.concatenate(feature_parts, axis=1).astype(np.float32)

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)


def _fit_predict_fbcsp_proba(
    *,
    train_epochs: np.ndarray,
    train_labels: np.ndarray,
    test_epochs: np.ndarray,
    fs_hz: float,
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
    filterbank_bands: Sequence[Tuple[str, float, float]],
    n_components: int,
    backend: str,
    fbcsp_oversample: str = "none",
    oversample_seed: int = 7,
    oversample_context: str = "fbcsp_train",
) -> Tuple[np.ndarray, np.ndarray]:
    train_epochs_local = np.asarray(train_epochs, dtype=np.float32)
    train_labels_local = np.asarray(train_labels, dtype=object)
    if fbcsp_oversample == "random":
        train_epochs_local, train_labels_local = _oversample_epoch_trials(
            train_epochs=train_epochs_local,
            train_labels=train_labels_local,
            seed=int(oversample_seed),
            context=oversample_context,
        )

    transformer = _FBCSPTransformer(
        fs_hz=fs_hz,
        filterbank_bands=filterbank_bands,
        n_components=n_components,
    )
    train_X = transformer.fit_transform(train_epochs_local, train_labels_local)
    test_X = transformer.transform(test_epochs)

    if backend == "fbcsp_lda":
        estimator = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        _fit_lda_with_optional_class_weight(
            estimator,
            train_X,
            np.asarray(train_labels_local, dtype=object),
            class_weight=class_weight,
        )
        proba = _predict_proba_aligned(estimator, test_X, classes=classes)
    elif backend == "fbcsp_logreg":
        estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                multi_class="auto",
                random_state=seed,
                class_weight=class_weight,
            ),
        )
        estimator.fit(train_X, train_labels_local)
        proba = _predict_proba_aligned(estimator, test_X, classes=classes)
    else:
        raise ValueError(f"Unknown FBCSP backend: {backend}")

    preds = np.asarray([str(classes[int(idx)]) for idx in np.argmax(proba, axis=1)], dtype=object)
    return proba, preds


def _fit_predict_eeg_expert_proba(
    *,
    eeg_model: str,
    train_epochs: np.ndarray,
    train_labels: np.ndarray,
    test_epochs: np.ndarray,
    fs_hz: float,
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
    fbcsp_n_components: int,
    fbcsp_oversample: Optional[str] = None,
    oversample_seed: int = 7,
    oversample_context: str = "fbcsp_train",
) -> Tuple[np.ndarray, np.ndarray]:
    if eeg_model == "riemannfbts":
        return _fit_predict_riemann_fbts_proba(
            train_epochs=train_epochs,
            train_labels=train_labels,
            test_epochs=test_epochs,
            fs_hz=fs_hz,
            classes=classes,
            seed=seed,
            class_weight=class_weight,
            cov_estimator=cov_estimator,
            metric=metric,
            filterbank_bands=filterbank_bands,
            pre_bandpass_low_hz=pre_bandpass_low_hz,
            pre_bandpass_high_hz=pre_bandpass_high_hz,
            notch_hz=notch_hz,
            notch_q=notch_q,
            train_channel_zscore=train_channel_zscore,
        )
    if eeg_model in {"fbcsp_lda", "fbcsp_logreg"}:
        oversample_mode = _resolve_fbcsp_oversample_for_backend(
            backend=eeg_model,
            requested=fbcsp_oversample,
        )
        return _fit_predict_fbcsp_proba(
            train_epochs=train_epochs,
            train_labels=train_labels,
            test_epochs=test_epochs,
            fs_hz=fs_hz,
            classes=classes,
            seed=seed,
            class_weight=class_weight,
            filterbank_bands=filterbank_bands,
            n_components=fbcsp_n_components,
            backend=eeg_model,
            fbcsp_oversample=oversample_mode,
            oversample_seed=oversample_seed,
            oversample_context=oversample_context,
        )
    raise ValueError(f"Unsupported eeg_model for expert probabilities: {eeg_model}")


def _fit_predict_riemann_fbts_proba(
    train_epochs: np.ndarray,
    train_labels: np.ndarray,
    test_epochs: np.ndarray,
    fs_hz: float,
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        from pyriemann.tangentspace import TangentSpace
    except Exception as exc:
        raise ImportError(
            "Riemann models require pyriemann. Install with `pip install pyriemann` "
            "or `pip install -e .[emotion_riemann]`."
        ) from exc

    train_epochs_local = np.asarray(train_epochs, dtype=np.float32)
    test_epochs_local = np.asarray(test_epochs, dtype=np.float32)

    train_epochs_local = _demean_epochs_per_channel(train_epochs_local)
    test_epochs_local = _demean_epochs_per_channel(test_epochs_local)

    if pre_bandpass_low_hz > 0 and pre_bandpass_high_hz > pre_bandpass_low_hz:
        train_epochs_local = _apply_sos_bandpass(
            train_epochs_local,
            fs_hz=fs_hz,
            low_hz=pre_bandpass_low_hz,
            high_hz=pre_bandpass_high_hz,
        )
        test_epochs_local = _apply_sos_bandpass(
            test_epochs_local,
            fs_hz=fs_hz,
            low_hz=pre_bandpass_low_hz,
            high_hz=pre_bandpass_high_hz,
        )

    if notch_hz > 0:
        train_epochs_local = _apply_notch_filter(
            train_epochs_local,
            fs_hz=fs_hz,
            notch_hz=notch_hz,
            notch_q=notch_q,
        )
        test_epochs_local = _apply_notch_filter(
            test_epochs_local,
            fs_hz=fs_hz,
            notch_hz=notch_hz,
            notch_q=notch_q,
        )

    if train_channel_zscore:
        train_epochs_local, test_epochs_local = _train_channel_standardize(train_epochs_local, test_epochs_local)

    train_cov_bands, test_cov_bands = _filterbank_covariances(
        train_epochs=train_epochs_local,
        test_epochs=test_epochs_local,
        fs_hz=fs_hz,
        cov_estimator=cov_estimator,
        filterbank_bands=filterbank_bands,
    )

    train_ts_parts: List[np.ndarray] = []
    test_ts_parts: List[np.ndarray] = []
    for train_cov, test_cov in zip(train_cov_bands, test_cov_bands):
        tangent = TangentSpace(metric=metric)
        train_ts_parts.append(tangent.fit_transform(train_cov))
        test_ts_parts.append(tangent.transform(test_cov))

    train_X = np.concatenate(train_ts_parts, axis=1).astype(np.float32)
    test_X = np.concatenate(test_ts_parts, axis=1).astype(np.float32)
    estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            multi_class="auto",
            random_state=seed,
            class_weight=class_weight,
        ),
    )
    estimator.fit(train_X, train_labels)
    proba = _predict_proba_aligned(estimator, test_X, classes=classes)
    preds = np.asarray([str(classes[int(idx)]) for idx in np.argmax(proba, axis=1)], dtype=object)
    return proba, preds


def _extract_riemann_fbts_features_train_test(
    *,
    train_epochs: np.ndarray,
    test_epochs: np.ndarray,
    fs_hz: float,
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        from pyriemann.tangentspace import TangentSpace
    except Exception as exc:
        raise ImportError(
            "Riemann models require pyriemann. Install with `pip install pyriemann` "
            "or `pip install -e .[emotion_riemann]`."
        ) from exc

    train_epochs_local = np.asarray(train_epochs, dtype=np.float32)
    test_epochs_local = np.asarray(test_epochs, dtype=np.float32)

    train_epochs_local = _demean_epochs_per_channel(train_epochs_local)
    test_epochs_local = _demean_epochs_per_channel(test_epochs_local)

    if pre_bandpass_low_hz > 0 and pre_bandpass_high_hz > pre_bandpass_low_hz:
        train_epochs_local = _apply_sos_bandpass(
            train_epochs_local,
            fs_hz=fs_hz,
            low_hz=pre_bandpass_low_hz,
            high_hz=pre_bandpass_high_hz,
        )
        test_epochs_local = _apply_sos_bandpass(
            test_epochs_local,
            fs_hz=fs_hz,
            low_hz=pre_bandpass_low_hz,
            high_hz=pre_bandpass_high_hz,
        )

    if notch_hz > 0:
        train_epochs_local = _apply_notch_filter(
            train_epochs_local,
            fs_hz=fs_hz,
            notch_hz=notch_hz,
            notch_q=notch_q,
        )
        test_epochs_local = _apply_notch_filter(
            test_epochs_local,
            fs_hz=fs_hz,
            notch_hz=notch_hz,
            notch_q=notch_q,
        )

    if train_channel_zscore:
        train_epochs_local, test_epochs_local = _train_channel_standardize(train_epochs_local, test_epochs_local)

    train_cov_bands, test_cov_bands = _filterbank_covariances(
        train_epochs=train_epochs_local,
        test_epochs=test_epochs_local,
        fs_hz=fs_hz,
        cov_estimator=cov_estimator,
        filterbank_bands=filterbank_bands,
    )

    train_parts: List[np.ndarray] = []
    test_parts: List[np.ndarray] = []
    for train_cov, test_cov in zip(train_cov_bands, test_cov_bands):
        tangent = TangentSpace(metric=metric)
        train_parts.append(tangent.fit_transform(train_cov))
        test_parts.append(tangent.transform(test_cov))
    return (
        np.concatenate(train_parts, axis=1).astype(np.float32),
        np.concatenate(test_parts, axis=1).astype(np.float32),
    )


def _extract_fbcsp_features_train_test(
    *,
    train_epochs: np.ndarray,
    train_labels: np.ndarray,
    test_epochs: np.ndarray,
    fs_hz: float,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    n_components: int,
    fbcsp_oversample: str,
    oversample_seed: int,
    oversample_context: str,
) -> Tuple[np.ndarray, np.ndarray]:
    train_epochs_local = np.asarray(train_epochs, dtype=np.float32)
    train_labels_local = np.asarray(train_labels, dtype=object)
    if fbcsp_oversample == "random":
        train_epochs_local, train_labels_local = _oversample_epoch_trials(
            train_epochs=train_epochs_local,
            train_labels=train_labels_local,
            seed=int(oversample_seed),
            context=oversample_context,
        )

    transformer = _FBCSPTransformer(
        fs_hz=fs_hz,
        filterbank_bands=filterbank_bands,
        n_components=n_components,
    )
    transformer.fit(train_epochs_local, train_labels_local)
    # Transform original train rows (not the duplicated oversampled set), then aggregate by stimulus.
    return (
        transformer.transform(np.asarray(train_epochs, dtype=np.float32)),
        transformer.transform(np.asarray(test_epochs, dtype=np.float32)),
    )


def _fit_predict_riemann_fbts_proba_kshot(
    train_epochs: np.ndarray,
    train_labels: np.ndarray,
    adapt_epochs: np.ndarray,
    adapt_labels: np.ndarray,
    test_epochs: np.ndarray,
    fs_hz: float,
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        from pyriemann.tangentspace import TangentSpace
    except Exception as exc:
        raise ImportError(
            "Riemann models require pyriemann. Install with `pip install pyriemann` "
            "or `pip install -e .[emotion_riemann]`."
        ) from exc

    train_epochs_local = np.asarray(train_epochs, dtype=np.float32)
    adapt_epochs_local = np.asarray(adapt_epochs, dtype=np.float32)
    test_epochs_local = np.asarray(test_epochs, dtype=np.float32)

    train_epochs_local = _demean_epochs_per_channel(train_epochs_local)
    adapt_epochs_local = _demean_epochs_per_channel(adapt_epochs_local)
    test_epochs_local = _demean_epochs_per_channel(test_epochs_local)

    if pre_bandpass_low_hz > 0 and pre_bandpass_high_hz > pre_bandpass_low_hz:
        train_epochs_local = _apply_sos_bandpass(
            train_epochs_local,
            fs_hz=fs_hz,
            low_hz=pre_bandpass_low_hz,
            high_hz=pre_bandpass_high_hz,
        )
        adapt_epochs_local = _apply_sos_bandpass(
            adapt_epochs_local,
            fs_hz=fs_hz,
            low_hz=pre_bandpass_low_hz,
            high_hz=pre_bandpass_high_hz,
        )
        test_epochs_local = _apply_sos_bandpass(
            test_epochs_local,
            fs_hz=fs_hz,
            low_hz=pre_bandpass_low_hz,
            high_hz=pre_bandpass_high_hz,
        )

    if notch_hz > 0:
        train_epochs_local = _apply_notch_filter(
            train_epochs_local,
            fs_hz=fs_hz,
            notch_hz=notch_hz,
            notch_q=notch_q,
        )
        adapt_epochs_local = _apply_notch_filter(
            adapt_epochs_local,
            fs_hz=fs_hz,
            notch_hz=notch_hz,
            notch_q=notch_q,
        )
        test_epochs_local = _apply_notch_filter(
            test_epochs_local,
            fs_hz=fs_hz,
            notch_hz=notch_hz,
            notch_q=notch_q,
        )

    if train_channel_zscore:
        mean = train_epochs_local.mean(axis=(0, 2), keepdims=True)
        std = train_epochs_local.std(axis=(0, 2), keepdims=True) + 1e-6
        train_epochs_local = ((train_epochs_local - mean) / std).astype(np.float32)
        adapt_epochs_local = ((adapt_epochs_local - mean) / std).astype(np.float32)
        test_epochs_local = ((test_epochs_local - mean) / std).astype(np.float32)

    train_ts_parts: List[np.ndarray] = []
    adapt_ts_parts: List[np.ndarray] = []
    test_ts_parts: List[np.ndarray] = []
    for _, low_hz, high_hz in filterbank_bands:
        train_band = _apply_sos_bandpass(train_epochs_local, fs_hz=fs_hz, low_hz=low_hz, high_hz=high_hz)
        adapt_band = _apply_sos_bandpass(adapt_epochs_local, fs_hz=fs_hz, low_hz=low_hz, high_hz=high_hz)
        test_band = _apply_sos_bandpass(test_epochs_local, fs_hz=fs_hz, low_hz=low_hz, high_hz=high_hz)

        from pyriemann.estimation import Covariances

        cov_transformer = Covariances(estimator=cov_estimator)
        train_cov = cov_transformer.fit_transform(train_band)
        adapt_cov = cov_transformer.transform(adapt_band)
        test_cov = cov_transformer.transform(test_band)

        tangent = TangentSpace(metric=metric)
        train_ts_parts.append(tangent.fit_transform(train_cov))
        adapt_ts_parts.append(tangent.transform(adapt_cov))
        test_ts_parts.append(tangent.transform(test_cov))

    train_X = np.concatenate(train_ts_parts, axis=1).astype(np.float32)
    adapt_X = np.concatenate(adapt_ts_parts, axis=1).astype(np.float32)
    test_X = np.concatenate(test_ts_parts, axis=1).astype(np.float32)

    scaler = StandardScaler()
    train_X_std = scaler.fit_transform(train_X)
    adapt_X_std = scaler.transform(adapt_X)
    test_X_std = scaler.transform(test_X)

    base_clf = LogisticRegression(
        max_iter=1000,
        multi_class="auto",
        random_state=seed,
        class_weight=class_weight,
    )
    base_clf.fit(train_X_std, train_labels)
    clf = base_clf

    if adapt_X_std.shape[0] > 0 and np.unique(adapt_labels).shape[0] > 1:
        adapt_clf = LogisticRegression(
            max_iter=1000,
            multi_class="auto",
            random_state=seed,
            class_weight=class_weight,
        )
        adapt_clf.fit(adapt_X_std, adapt_labels)
        clf = adapt_clf

    proba = np.zeros((test_X_std.shape[0], len(classes)), dtype=np.float32)
    raw = clf.predict_proba(test_X_std)
    model_classes = [str(value) for value in clf.classes_]
    class_to_idx = {str(label): idx for idx, label in enumerate(classes)}
    for src_idx, label in enumerate(model_classes):
        dst_idx = class_to_idx.get(label)
        if dst_idx is None:
            continue
        proba[:, dst_idx] = raw[:, src_idx]
    preds = np.asarray([str(classes[int(idx)]) for idx in np.argmax(proba, axis=1)], dtype=object)
    return proba, preds


def _block_diag_covariances(cov_bands: Sequence[np.ndarray]) -> np.ndarray:
    if not cov_bands:
        raise ValueError("cov_bands is empty")
    n_trials = int(cov_bands[0].shape[0])
    for cov in cov_bands:
        if int(cov.shape[0]) != n_trials:
            raise ValueError("All covariance tensors must have matching n_trials")
    block_covs: List[np.ndarray] = []
    for trial_idx in range(n_trials):
        blocks = [cov[trial_idx] for cov in cov_bands]
        block_covs.append(block_diag(*blocks).astype(np.float32))
    return np.stack(block_covs, axis=0)


def _majority_vote_predictions(
    band_predictions: Sequence[np.ndarray],
    classes: Sequence[str],
) -> np.ndarray:
    if not band_predictions:
        raise ValueError("band_predictions is empty")
    n_samples = int(band_predictions[0].shape[0])
    for preds in band_predictions:
        if int(preds.shape[0]) != n_samples:
            raise ValueError("All band predictions must have matching n_samples")

    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    voted: List[str] = []
    for sample_idx in range(n_samples):
        counts = np.zeros(len(classes), dtype=np.int64)
        for preds in band_predictions:
            label = str(preds[sample_idx])
            idx = class_to_idx.get(label)
            if idx is not None:
                counts[idx] += 1
        voted.append(str(classes[int(np.argmax(counts))]))
    return np.asarray(voted, dtype=object)


def _pad_or_crop(epoch: np.ndarray, target_len: int) -> np.ndarray:
    if epoch.shape[1] == target_len:
        return epoch
    if epoch.shape[1] > target_len:
        start = max((epoch.shape[1] - target_len) // 2, 0)
        return epoch[:, start : start + target_len]
    pad_len = target_len - epoch.shape[1]
    return np.pad(epoch, ((0, 0), (0, pad_len)), mode="constant")


def _build_raw_arrays(
    records: Iterable[EpochRecord],
    label_scheme: str,
    cv_group_by: str,
    va_mapping: Optional[Dict[str, str]] = None,
    label_column: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    epochs: List[np.ndarray] = []
    labels: List[str] = []
    groups: List[str] = []
    lengths: List[int] = []

    for record in records:
        epoch = np.asarray(record.eeg, dtype=np.float32).T
        lengths.append(epoch.shape[1])
        epochs.append(epoch)
        labels.append(
            _resolve_record_label(
                record=record,
                label_scheme=label_scheme,
                va_mapping=va_mapping,
                label_column=label_column,
            )
        )
        groups.append(_cv_group_value(record, cv_group_by))

    if not epochs:
        raise ValueError("No valid epochs were found for deep learning input")

    target_len = int(np.median(lengths))
    epochs = [_pad_or_crop(epoch, target_len) for epoch in epochs]
    X = np.stack(epochs, axis=0)
    return X, np.array(labels), np.array(groups), target_len


def _build_riemann_arrays(
    records: Iterable[EpochRecord],
    label_scheme: str,
    cv_group_by: str,
    va_mapping: Optional[Dict[str, str]] = None,
    label_column: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    epochs: List[np.ndarray] = []
    labels: List[str] = []
    groups: List[str] = []
    lengths: List[int] = []
    n_channels: Optional[int] = None
    fs_hz: Optional[float] = None

    for record in records:
        epoch = np.asarray(record.eeg, dtype=np.float32).T  # (n_channels, n_times)
        if n_channels is None:
            n_channels = int(epoch.shape[0])
        elif int(epoch.shape[0]) != n_channels:
            raise ValueError(
                "Riemann baseline requires consistent n_channels across records; "
                f"found {n_channels} and {int(epoch.shape[0])}."
            )
        if fs_hz is None:
            fs_hz = float(record.fs_hz)
        elif not np.isclose(float(record.fs_hz), fs_hz):
            raise ValueError(
                "Riemann baseline requires consistent sampling rate across records; "
                f"found {fs_hz} and {float(record.fs_hz)}."
            )
        lengths.append(int(epoch.shape[1]))
        epochs.append(epoch)
        labels.append(
            _resolve_record_label(
                record=record,
                label_scheme=label_scheme,
                va_mapping=va_mapping,
                label_column=label_column,
            )
        )
        groups.append(_cv_group_value(record, cv_group_by))

    if not epochs:
        raise ValueError("No valid epochs were found for Riemannian feature extraction")
    if fs_hz is None:
        raise ValueError("Unable to infer fs_hz for Riemannian feature extraction")

    target_len = int(np.median(lengths))
    epochs = [_pad_or_crop(epoch, target_len) for epoch in epochs]
    X = np.stack(epochs, axis=0).astype(np.float32)
    return X, np.array(labels), np.array(groups), float(fs_hz)


def _encode_labels(labels: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    unique = sorted(set(labels.tolist()))
    mapping = {label: idx for idx, label in enumerate(unique)}
    encoded = np.array([mapping[label] for label in labels], dtype=np.int64)
    return encoded, mapping


def _splitter(
    split_strategy: str,
    n_splits: int,
    labels: np.ndarray,
    groups: np.ndarray,
) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
    if split_strategy == "loso":
        splitter = LeaveOneGroupOut()
        return splitter.split(np.arange(labels.shape[0]), labels, groups)
    splitter = GroupKFold(n_splits=n_splits)
    return splitter.split(np.arange(labels.shape[0]), labels, groups)


def _train_val_split(
    train_idx: np.ndarray,
    groups: np.ndarray,
    seed: int,
    val_fraction: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if val_fraction <= 0:
        return train_idx, np.array([], dtype=int)
    train_groups = groups[train_idx]
    if len(np.unique(train_groups)) < 2:
        return train_idx, np.array([], dtype=int)
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_split, val_split = next(splitter.split(train_idx, groups=train_groups))
    return train_idx[train_split], train_idx[val_split]


def _summarize_stim_overlap(
    cv_groups: np.ndarray,
    stim_ids: np.ndarray,
    split_strategy: str,
    n_splits: int,
) -> pd.DataFrame:
    if cv_groups.shape[0] != stim_ids.shape[0]:
        raise ValueError("cv_groups and stim_ids must have the same length")

    pseudo_labels = np.zeros(cv_groups.shape[0], dtype=np.int8)
    rows: List[Dict[str, object]] = []
    for fold_idx, (train_idx, test_idx) in enumerate(
        _splitter(split_strategy, n_splits, pseudo_labels, cv_groups)
    ):
        train_stim = set(stim_ids[train_idx].tolist())
        test_stim = set(stim_ids[test_idx].tolist())
        overlap = train_stim.intersection(test_stim)
        overlap_ratio = float(len(overlap)) / float(len(test_stim)) if test_stim else 0.0
        rows.append(
            {
                "fold": fold_idx,
                "train_stimuli": len(train_stim),
                "test_stimuli": len(test_stim),
                "overlap_stimuli": len(overlap),
                "stim_overlap_ratio": overlap_ratio,
            }
        )

    return pd.DataFrame(rows)


def _compute_subject_stats(
    X: np.ndarray,
    groups: np.ndarray,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Tuple[np.ndarray, np.ndarray]]:
    stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    unique_groups = np.unique(groups)
    for group in unique_groups:
        mask = groups == group
        segment = X[mask]
        mean = segment.mean(axis=(0, 2))
        std = segment.std(axis=(0, 2)) + 1e-6
        stats[str(group)] = (mean, std)
    global_mean = X.mean(axis=(0, 2))
    global_std = X.std(axis=(0, 2)) + 1e-6
    return stats, (global_mean, global_std)


def _apply_subject_normalization(
    X: np.ndarray,
    groups: np.ndarray,
    stats: Dict[str, Tuple[np.ndarray, np.ndarray]],
    global_stats: Tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    X_norm = np.empty_like(X, dtype=np.float32)
    for idx in range(X.shape[0]):
        key = str(groups[idx])
        mean, std = stats.get(key, global_stats)
        X_norm[idx] = (X[idx] - mean[:, None]) / std[:, None]
    return X_norm


def _load_audio_segment(
    path: Path,
    onset_sec: float,
    offset_sec: float,
    min_duration_sec: float = 0.05,
) -> Optional[Tuple[np.ndarray, int]]:
    if not path.exists():
        logger.warning("Audio file missing: %s", path)
        return None
    try:
        sr, audio = wavfile.read(path)
    except Exception as exc:
        logger.warning("Failed to read audio file %s: %s", path, exc)
        return None

    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        max_val = np.iinfo(audio.dtype).max
        audio = audio.astype(np.float32) / max_val
    else:
        audio = audio.astype(np.float32)

    requested_duration_sec = max(float(offset_sec) - float(onset_sec), 0.0)

    def _fallback_segment() -> Optional[np.ndarray]:
        if audio.size == 0:
            return None
        if requested_duration_sec <= 0:
            return audio
        target_samples = max(int(round(requested_duration_sec * sr)), 1)
        return audio[: min(target_samples, audio.shape[0])]

    start = max(int(round(onset_sec * sr)), 0)
    end = min(int(round(offset_sec * sr)), audio.shape[0])
    seg = audio[start:end] if end > start else np.array([], dtype=np.float32)

    seg_duration_sec = float(seg.shape[0]) / float(sr) if seg.size else 0.0
    if seg_duration_sec < min_duration_sec:
        fallback = _fallback_segment()
        if fallback is None or fallback.size == 0:
            return None
        fallback_duration_sec = float(fallback.shape[0]) / float(sr)
        if fallback_duration_sec < min_duration_sec:
            return None
        logger.debug(
            "Audio segment too short/empty for %s (onset=%.3f, offset=%.3f); "
            "using stimulus-start fallback window %.3fs",
            path,
            onset_sec,
            offset_sec,
            fallback_duration_sec,
        )
        return fallback, int(sr)

    return seg, int(sr)


def _build_modal_arrays(
    records: Iterable[EpochRecord],
    label_scheme: str,
    cv_group_by: str,
    eeg_feature_set: str = "bandpower",
    faa_pairs: Sequence[Tuple[str, str]] = (("F3", "F4"),),
    roi_map: Mapping[str, Sequence[str]] = DEFAULT_ROI_MAP,
    roi_pooling_mode: str = "log_then_average",
    va_mapping: Optional[Dict[str, str]] = None,
    label_column: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    include_bandpower, include_roi, include_faa = _parse_eeg_feature_set(eeg_feature_set)
    eeg_features: List[np.ndarray] = []
    prosody_features: List[np.ndarray] = []
    labels: List[str] = []
    groups: List[str] = []
    names_eeg: Optional[List[str]] = None
    names_pro: Optional[List[str]] = None
    eeg_dims: set[int] = set()

    for record in records:
        eeg_feat, eeg_names = _build_eeg_feature_vector(
            record=record,
            include_bandpower=include_bandpower,
            include_roi=include_roi,
            include_faa=include_faa,
            faa_pairs=faa_pairs,
            roi_map=roi_map,
            roi_pooling_mode=roi_pooling_mode,
        )
        audio_segment = _load_audio_segment(
            record.audio_path,
            record.audio_onset_sec,
            record.audio_offset_sec,
        )
        if audio_segment is None:
            prosody_feat, prosody_names = compute_prosody_features(np.array([]), sr=1)
        else:
            audio_samples, sr = audio_segment
            prosody_feat, prosody_names = compute_prosody_features(audio_samples, sr=sr)

        eeg_features.append(eeg_feat)
        eeg_dims.add(int(eeg_feat.shape[0]))
        prosody_features.append(prosody_feat)
        labels.append(
            _resolve_record_label(
                record=record,
                label_scheme=label_scheme,
                va_mapping=va_mapping,
                label_column=label_column,
            )
        )
        groups.append(_cv_group_value(record, cv_group_by))

        if names_eeg is None:
            names_eeg = eeg_names
        if names_pro is None:
            names_pro = [f"prosody_{name}" for name in prosody_names]

    if not eeg_features:
        raise ValueError("No valid epochs were found for feature extraction")
    if len(eeg_dims) > 1:
        raise ValueError(
            "EEG feature dimensions are inconsistent across records. "
            "Check channel naming and FAA/ROI channel matching."
        )

    prosody_dims = {feat.shape[0] for feat in prosody_features}
    if len(prosody_dims) > 1:
        max_dim = max(prosody_dims)
        logger.warning(
            "Prosody feature dimension mismatch detected (%s); zero-padding to %d",
            sorted(prosody_dims),
            max_dim,
        )
        padded_prosody: List[np.ndarray] = []
        for feat in prosody_features:
            if feat.shape[0] == max_dim:
                padded_prosody.append(feat)
                continue
            pad = np.zeros(max_dim - feat.shape[0], dtype=feat.dtype)
            padded_prosody.append(np.concatenate([feat, pad], axis=0))
        prosody_features = padded_prosody
        if names_pro is not None and len(names_pro) < max_dim:
            names_pro = names_pro + [
                f"prosody_extra_{idx}" for idx in range(len(names_pro), max_dim)
            ]

    return (
        np.vstack(eeg_features),
        np.vstack(prosody_features),
        np.array(labels),
        np.array(groups),
        names_eeg or [],
        names_pro or [],
    )


def _build_prosody_arrays(
    records: Iterable[EpochRecord],
    label_scheme: str,
    cv_group_by: str,
    va_mapping: Optional[Dict[str, str]] = None,
    label_column: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    prosody_features: List[np.ndarray] = []
    labels: List[str] = []
    groups: List[str] = []
    names_pro: Optional[List[str]] = None

    for record in records:
        audio_segment = _load_audio_segment(
            record.audio_path,
            record.audio_onset_sec,
            record.audio_offset_sec,
        )
        if audio_segment is None:
            prosody_feat, prosody_names = compute_prosody_features(np.array([]), sr=1)
        else:
            audio_samples, sr = audio_segment
            prosody_feat, prosody_names = compute_prosody_features(audio_samples, sr=sr)
        prosody_features.append(prosody_feat)
        labels.append(
            _resolve_record_label(
                record=record,
                label_scheme=label_scheme,
                va_mapping=va_mapping,
                label_column=label_column,
            )
        )
        groups.append(_cv_group_value(record, cv_group_by))
        if names_pro is None:
            names_pro = [f"prosody_{name}" for name in prosody_names]

    if not prosody_features:
        raise ValueError("No valid epochs were found for prosody feature extraction")

    prosody_dims = {feat.shape[0] for feat in prosody_features}
    if len(prosody_dims) > 1:
        max_dim = max(prosody_dims)
        logger.warning(
            "Prosody feature dimension mismatch detected (%s); zero-padding to %d",
            sorted(prosody_dims),
            max_dim,
        )
        padded_prosody: List[np.ndarray] = []
        for feat in prosody_features:
            if feat.shape[0] == max_dim:
                padded_prosody.append(feat)
                continue
            pad = np.zeros(max_dim - feat.shape[0], dtype=feat.dtype)
            padded_prosody.append(np.concatenate([feat, pad], axis=0))
        prosody_features = padded_prosody
        if names_pro is not None and len(names_pro) < max_dim:
            names_pro = names_pro + [
                f"prosody_extra_{idx}" for idx in range(len(names_pro), max_dim)
            ]

    return np.vstack(prosody_features), np.array(labels), np.array(groups), names_pro or []


def _build_arrays(
    records: Iterable[EpochRecord],
    label_scheme: str,
    use_prosody: bool,
    cv_group_by: str,
    eeg_feature_set: str = "bandpower",
    faa_pairs: Sequence[Tuple[str, str]] = (("F3", "F4"),),
    roi_map: Mapping[str, Sequence[str]] = DEFAULT_ROI_MAP,
    roi_pooling_mode: str = "log_then_average",
    va_mapping: Optional[Dict[str, str]] = None,
    label_column: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    include_bandpower, include_roi, include_faa = _parse_eeg_feature_set(eeg_feature_set)
    if use_prosody:
        X_eeg, X_pro, labels, groups, names_eeg, names_pro = _build_modal_arrays(
            records=records,
            label_scheme=label_scheme,
            cv_group_by=cv_group_by,
            eeg_feature_set=eeg_feature_set,
            faa_pairs=faa_pairs,
            roi_map=roi_map,
            roi_pooling_mode=roi_pooling_mode,
            va_mapping=va_mapping,
            label_column=label_column,
        )
        return np.concatenate([X_eeg, X_pro], axis=1), labels, groups, names_eeg + names_pro

    features: List[np.ndarray] = []
    labels: List[str] = []
    groups: List[str] = []
    feature_names: Optional[List[str]] = None
    eeg_dims: set[int] = set()
    for record in records:
        eeg_feat, eeg_names = _build_eeg_feature_vector(
            record=record,
            include_bandpower=include_bandpower,
            include_roi=include_roi,
            include_faa=include_faa,
            faa_pairs=faa_pairs,
            roi_map=roi_map,
            roi_pooling_mode=roi_pooling_mode,
        )
        features.append(eeg_feat)
        eeg_dims.add(int(eeg_feat.shape[0]))
        labels.append(
            _resolve_record_label(
                record=record,
                label_scheme=label_scheme,
                va_mapping=va_mapping,
                label_column=label_column,
            )
        )
        groups.append(_cv_group_value(record, cv_group_by))
        if feature_names is None:
            feature_names = eeg_names

    if not features:
        raise ValueError("No valid epochs were found for feature extraction")
    if len(eeg_dims) > 1:
        raise ValueError(
            "EEG feature dimensions are inconsistent across records. "
            "Check channel naming and FAA/ROI channel matching."
        )
    return np.vstack(features), np.array(labels), np.array(groups), feature_names or []


def _save_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    output_path: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _one_hot_proba_from_preds(
    preds: np.ndarray,
    classes: Sequence[str],
) -> np.ndarray:
    class_to_idx = {str(label): idx for idx, label in enumerate(classes)}
    proba = np.zeros((preds.shape[0], len(classes)), dtype=np.float32)
    for row_idx, label in enumerate(preds.astype(object)):
        col_idx = class_to_idx.get(str(label))
        if col_idx is not None:
            proba[row_idx, col_idx] = 1.0
    return proba


def _assert_fold_has_all_classes(
    *,
    y_true: np.ndarray,
    classes: Sequence[str],
    fold_idx: int,
    model_name: str,
) -> None:
    expected = {str(label) for label in classes}
    present = {str(label) for label in np.unique(y_true.astype(object))}
    missing = sorted(expected - present)
    if missing:
        raise ValueError(
            f"{model_name} fold={fold_idx} test split is missing class(es): {missing}. "
            "This run requires every fold to contain all classes."
        )


def _aggregate_features_by_stimulus(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    stim_ids: np.ndarray,
    context: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if features.shape[0] != labels.shape[0] or labels.shape[0] != stim_ids.shape[0]:
        raise ValueError(
            f"{context}: features/labels/stim_ids length mismatch "
            f"({features.shape[0]}, {labels.shape[0]}, {stim_ids.shape[0]})"
        )
    frame = pd.DataFrame(
        {
            "stim_id": stim_ids.astype(object),
            "label": labels.astype(object),
        }
    )
    row_indices = np.arange(features.shape[0], dtype=np.int64)
    frame["row_idx"] = row_indices

    agg_features: List[np.ndarray] = []
    agg_labels: List[str] = []
    agg_stims: List[str] = []
    agg_counts: List[int] = []

    for stim_id, group in frame.groupby("stim_id", sort=True):
        label_values = sorted({str(value) for value in group["label"].astype(object).tolist()})
        if len(label_values) != 1:
            raise ValueError(
                f"{context}: stim_id='{stim_id}' has conflicting labels: {label_values}"
            )
        idx = group["row_idx"].to_numpy(dtype=np.int64)
        agg_features.append(np.asarray(features[idx], dtype=np.float32).mean(axis=0))
        agg_labels.append(label_values[0])
        agg_stims.append(str(stim_id))
        agg_counts.append(int(idx.shape[0]))
    return (
        np.vstack(agg_features).astype(np.float32),
        np.asarray(agg_labels, dtype=object),
        np.asarray(agg_stims, dtype=object),
        np.asarray(agg_counts, dtype=np.int64),
    )


def _aggregate_probabilities_by_stimulus(
    *,
    proba: np.ndarray,
    labels: np.ndarray,
    stim_ids: np.ndarray,
    classes: Sequence[str],
    context: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if proba.shape[0] != labels.shape[0] or labels.shape[0] != stim_ids.shape[0]:
        raise ValueError(
            f"{context}: proba/labels/stim_ids length mismatch "
            f"({proba.shape[0]}, {labels.shape[0]}, {stim_ids.shape[0]})"
        )
    class_cols = [f"p_{str(label)}" for label in classes]
    frame = pd.DataFrame(
        {
            "stim_id": stim_ids.astype(object),
            "label": labels.astype(object),
        }
    )
    for idx, class_name in enumerate(classes):
        frame[class_cols[idx]] = proba[:, idx].astype(np.float32)

    agg_proba: List[np.ndarray] = []
    agg_labels: List[str] = []
    agg_stims: List[str] = []
    agg_counts: List[int] = []
    for stim_id, group in frame.groupby("stim_id", sort=True):
        label_values = sorted({str(value) for value in group["label"].astype(object).tolist()})
        if len(label_values) != 1:
            raise ValueError(
                f"{context}: stim_id='{stim_id}' has conflicting labels: {label_values}"
            )
        agg_proba.append(group[class_cols].to_numpy(dtype=np.float64).mean(axis=0))
        agg_labels.append(label_values[0])
        agg_stims.append(str(stim_id))
        agg_counts.append(int(group.shape[0]))
    return (
        np.vstack(agg_proba).astype(np.float32),
        np.asarray(agg_labels, dtype=object),
        np.asarray(agg_stims, dtype=object),
        np.asarray(agg_counts, dtype=np.int64),
    )


def _build_stimulus_bags(
    *,
    row_features: np.ndarray,
    row_labels: np.ndarray,
    stim_ids: np.ndarray,
    context: str,
) -> List[_StimulusBag]:
    if row_features.shape[0] != row_labels.shape[0] or row_labels.shape[0] != stim_ids.shape[0]:
        raise ValueError(
            f"{context}: row_features/row_labels/stim_ids length mismatch "
            f"({row_features.shape[0]}, {row_labels.shape[0]}, {stim_ids.shape[0]})"
        )
    frame = pd.DataFrame(
        {
            "stim_id": stim_ids.astype(object),
            "label": row_labels.astype(object),
            "row_idx": np.arange(row_features.shape[0], dtype=np.int64),
        }
    )
    bags: List[_StimulusBag] = []
    for stim_id, group in frame.groupby("stim_id", sort=True):
        label_values = sorted({str(value) for value in group["label"].astype(object).tolist()})
        if len(label_values) != 1:
            raise ValueError(
                f"{context}: stim_id='{stim_id}' has conflicting labels: {label_values}"
            )
        idx = group["row_idx"].to_numpy(dtype=np.int64)
        features = np.asarray(row_features[idx], dtype=np.float32)
        if features.ndim != 2 or features.shape[0] <= 0:
            raise ValueError(
                f"{context}: invalid bag shape for stim_id='{stim_id}': {features.shape}"
            )
        bags.append(
            _StimulusBag(
                stim_id=str(stim_id),
                features=features,
                label=label_values[0],
            )
        )
    return bags


def _log_bag_statistics(
    *,
    model_name: str,
    fold_idx: int,
    split_name: str,
    bags: Sequence[_StimulusBag],
) -> None:
    lengths = np.asarray([int(bag.features.shape[0]) for bag in bags], dtype=np.int64)
    if lengths.size == 0:
        logger.info("%s fold=%d %s_bags=0", model_name, int(fold_idx), split_name)
        return
    logger.info(
        "%s fold=%d %s_bags=%d rows_per_bag[min/mean/max]=%d/%.2f/%d",
        model_name,
        int(fold_idx),
        split_name,
        int(lengths.shape[0]),
        int(lengths.min()),
        float(lengths.mean()),
        int(lengths.max()),
    )


def _fit_mean_stimulus_classifier(
    *,
    train_X_stim: np.ndarray,
    train_y_stim: np.ndarray,
    test_X_stim: np.ndarray,
    classes: Sequence[str],
    eeg_model: str,
    seed: int,
    class_weight: Optional[str],
) -> np.ndarray:
    if eeg_model == "fbcsp_lda":
        estimator = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        _fit_lda_with_optional_class_weight(
            estimator,
            train_X_stim,
            train_y_stim,
            class_weight=class_weight,
        )
    else:
        estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                multi_class="auto",
                random_state=seed,
                class_weight=class_weight,
            ),
        )
        estimator.fit(train_X_stim, train_y_stim)
    return _predict_proba_aligned(estimator, test_X_stim, classes=classes)


def _compute_balancing_weights(
    *,
    y_idx: np.ndarray,
    n_classes: int,
    class_balance: str,
) -> np.ndarray:
    counts = np.bincount(y_idx.astype(np.int64), minlength=int(n_classes)).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    if class_balance == "inverse_freq":
        weights = 1.0 / counts
    elif class_balance == "effective_num":
        beta = 0.999
        weights = (1.0 - beta) / (1.0 - np.power(beta, counts))
    else:
        raise ValueError(f"Unsupported class_balance={class_balance}")
    weights = weights / weights.sum() * float(n_classes)
    return weights.astype(np.float32)


def _train_stimulus_mlp_classifier(
    *,
    train_X_stim: np.ndarray,
    train_y_stim: np.ndarray,
    train_groups: Optional[np.ndarray],
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
    head_type: str,
    hidden_dim: int,
    bottleneck_dim: int,
    dropout: float,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    loss_type: str,
    class_balance: str,
    focal_gamma: float,
    model_name: str,
    fold_idx: int,
    val_fraction: float = 0.2,
) -> _StimulusMLPModel:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except Exception as exc:
        raise ImportError(
            "stim-classifier=mlp requires torch. Install PyTorch to enable MLP heads."
        ) from exc

    class_names = [str(value) for value in classes]
    class_to_idx = {label: idx for idx, label in enumerate(class_names)}
    y_idx = np.asarray([class_to_idx[str(value)] for value in train_y_stim.tolist()], dtype=np.int64)

    scaler = StandardScaler()
    scaler.fit(train_X_stim.astype(np.float32))
    X_scaled = scaler.transform(train_X_stim.astype(np.float32)).astype(np.float32)

    all_idx = np.arange(X_scaled.shape[0], dtype=np.int64)
    fit_idx = all_idx
    val_idx = np.array([], dtype=np.int64)
    if (
        float(val_fraction) > 0.0
        and X_scaled.shape[0] >= 8
        and train_groups is not None
        and np.unique(train_groups).shape[0] >= 3
    ):
        splitter = GroupShuffleSplit(n_splits=1, test_size=float(val_fraction), random_state=seed)
        fit_idx, val_idx = next(splitter.split(all_idx, y_idx, train_groups))
        if np.unique(y_idx[fit_idx]).shape[0] < len(class_names) or np.unique(y_idx[val_idx]).shape[0] < len(class_names):
            fit_idx = all_idx
            val_idx = np.array([], dtype=np.int64)

    head_type_name = str(head_type).strip().lower()
    if head_type_name not in {"mlp", "bottleneck_mlp", "gated_mlp"}:
        raise ValueError("--fbcsp-head for trainable torch heads must be one of: mlp, bottleneck_mlp, gated_mlp")
    loss_type_name = str(loss_type).strip().lower()
    if loss_type_name not in {"ce", "weighted_ce", "focal"}:
        raise ValueError("--loss-type must be one of: ce, weighted_ce, focal")
    class_balance_name = str(class_balance).strip().lower()
    if class_balance_name not in {"none", "inverse_freq", "effective_num"}:
        raise ValueError("--class-balance must be one of: none, inverse_freq, effective_num")
    if float(focal_gamma) < 0.0:
        raise ValueError("--focal-gamma must be >= 0")

    hidden_value = int(hidden_dim)
    if head_type_name == "bottleneck_mlp":
        hidden_value = int(bottleneck_dim)

    class _StimMLP(nn.Module):
        def __init__(self, in_dim: int, hidden: int, n_classes: int, drop: float, head_variant: str) -> None:
            super().__init__()
            self.head_variant = head_variant
            if head_variant == "gated_mlp":
                self.main = nn.Linear(in_dim, hidden)
                self.gate = nn.Linear(in_dim, hidden)
                self.relu = nn.ReLU()
                self.dropout = nn.Dropout(drop)
                self.out = nn.Linear(hidden, n_classes)
            else:
                self.net = nn.Sequential(
                    nn.Linear(in_dim, hidden),
                    nn.ReLU(),
                    nn.Dropout(drop),
                    nn.Linear(hidden, n_classes),
                )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            if self.head_variant == "gated_mlp":
                h_main = self.main(x)
                gate = torch.sigmoid(self.gate(x))
                h = h_main * gate
                h = self.relu(h)
                h = self.dropout(h)
                return self.out(h)
            return self.net(x)

    class _FocalLoss(nn.Module):
        def __init__(self, gamma: float, alpha: Optional["torch.Tensor"]) -> None:
            super().__init__()
            self.gamma = float(gamma)
            self.alpha = alpha

        def forward(self, logits: "torch.Tensor", target: "torch.Tensor") -> "torch.Tensor":
            ce = F.cross_entropy(logits, target, reduction="none")
            pt = torch.exp(-ce)
            focal = torch.pow(1.0 - pt, self.gamma) * ce
            if self.alpha is not None:
                alpha_t = self.alpha[target]
                focal = focal * alpha_t
            return focal.mean()

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = _StimMLP(
        in_dim=int(X_scaled.shape[1]),
        hidden=int(hidden_value),
        n_classes=len(class_names),
        drop=float(dropout),
        head_variant=head_type_name,
    ).to(device)

    class_weights_np: Optional[np.ndarray] = None
    if class_balance_name != "none":
        class_weights_np = _compute_balancing_weights(
            y_idx=y_idx[fit_idx],
            n_classes=len(class_names),
            class_balance=class_balance_name,
        )
    elif class_weight == "balanced":
        class_weights_np = _compute_balancing_weights(
            y_idx=y_idx[fit_idx],
            n_classes=len(class_names),
            class_balance="inverse_freq",
        )
    elif loss_type_name == "weighted_ce":
        class_weights_np = _compute_balancing_weights(
            y_idx=y_idx[fit_idx],
            n_classes=len(class_names),
            class_balance="inverse_freq",
        )

    class_weights_tensor = (
        torch.tensor(class_weights_np, dtype=torch.float32, device=device)
        if class_weights_np is not None
        else None
    )
    if loss_type_name == "focal":
        criterion = _FocalLoss(gamma=float(focal_gamma), alpha=class_weights_tensor)
    else:
        use_weight = class_weights_tensor if loss_type_name == "weighted_ce" or class_weight == "balanced" else None
        criterion = nn.CrossEntropyLoss(weight=use_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    batch_size = min(32, max(4, int(fit_idx.shape[0])))
    best_state = None
    best_val_loss = float("inf")
    epochs_no_improve = 0
    rng = np.random.default_rng(seed)
    final_epoch = 0
    stopped_early = False

    for epoch in range(1, int(epochs) + 1):
        final_epoch = int(epoch)
        model.train()
        order = np.asarray(fit_idx, dtype=np.int64).copy()
        rng.shuffle(order)
        train_loss_sum = 0.0
        train_steps = 0
        for start in range(0, int(order.shape[0]), batch_size):
            batch_idx = order[start : start + batch_size]
            xb = torch.from_numpy(X_scaled[batch_idx]).to(device)
            yb = torch.from_numpy(y_idx[batch_idx]).to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item())
            train_steps += 1
        train_loss = train_loss_sum / float(max(train_steps, 1))

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(X_scaled[val_idx]).to(device)
                yb = torch.from_numpy(y_idx[val_idx]).to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss = float(loss.item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(epochs):
            logger.info(
                "%s fold=%d stim_head=%s loss=%s epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                head_type_name,
                loss_type_name,
                int(epoch),
                int(epochs),
                float(train_loss),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )

        if val_idx.size > 0 and epochs_no_improve >= int(patience):
            logger.info(
                "%s fold=%d stim_head=%s loss=%s early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                head_type_name,
                loss_type_name,
                int(epoch),
                float(best_val_loss),
            )
            stopped_early = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    best_val_loss_text = f"{best_val_loss:.6f}" if np.isfinite(best_val_loss) else "nan"
    logger.info(
        "%s fold=%d stim_head=%s loss=%s training complete final_epoch=%d early_stopped=%s best_val_loss=%s",
        model_name,
        int(fold_idx),
        head_type_name,
        loss_type_name,
        int(final_epoch),
        bool(stopped_early),
        best_val_loss_text,
    )
    model.eval()
    return _StimulusMLPModel(
        classes=tuple(class_names),
        scaler=scaler,
        torch_model=model,
    )


def _predict_stimulus_mlp_classifier(
    *,
    model_bundle: _StimulusMLPModel,
    X_stim: np.ndarray,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import torch
    except Exception as exc:
        raise ImportError(
            "stim-classifier=mlp prediction requires torch. Install PyTorch."
        ) from exc

    class_names = list(model_bundle.classes)
    if X_stim.shape[0] == 0:
        return np.zeros((0, len(class_names)), dtype=np.float32), np.array([], dtype=object)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_bundle.torch_model
    model.to(device)
    model.eval()

    X_scaled = model_bundle.scaler.transform(X_stim.astype(np.float32)).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(X_scaled).to(device))
        proba = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)
    if len(class_names) == 2:
        preds = _binary_predictions_from_threshold(
            proba=proba,
            classes=class_names,
            threshold=float(threshold),
        )
    else:
        preds = _pred_from_proba(proba, classes=class_names)
    return proba, preds


def _train_stimulus_enhanced_linear_classifier(
    *,
    train_X_stim: np.ndarray,
    train_y_stim: np.ndarray,
    train_groups: Optional[np.ndarray],
    classes: Sequence[str],
    enhancer: str,
    seed: int,
    class_weight: Optional[str],
    hidden_dim: int,
    dropout: float,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    model_name: str,
    fold_idx: int,
    val_fraction: float = 0.2,
) -> _StimulusEnhancedLinearModel:
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:
        raise ImportError(
            "stim-enhancer requires torch. Install PyTorch to enable enhanced stimulus heads."
        ) from exc

    enhancer_name = _parse_stim_enhancer(enhancer)
    if enhancer_name == "none":
        raise ValueError("_train_stimulus_enhanced_linear_classifier requires non-'none' enhancer.")

    class_names = [str(value) for value in classes]
    class_to_idx = {label: idx for idx, label in enumerate(class_names)}
    y_idx = np.asarray([class_to_idx[str(value)] for value in train_y_stim.tolist()], dtype=np.int64)

    scaler = StandardScaler()
    scaler.fit(train_X_stim.astype(np.float32))
    X_scaled = scaler.transform(train_X_stim.astype(np.float32)).astype(np.float32)

    all_idx = np.arange(X_scaled.shape[0], dtype=np.int64)
    fit_idx = all_idx
    val_idx = np.array([], dtype=np.int64)
    if (
        float(val_fraction) > 0.0
        and X_scaled.shape[0] >= 8
        and train_groups is not None
        and np.unique(train_groups).shape[0] >= 3
    ):
        splitter = GroupShuffleSplit(n_splits=1, test_size=float(val_fraction), random_state=seed)
        fit_idx, val_idx = next(splitter.split(all_idx, y_idx, train_groups))
        if (
            np.unique(y_idx[fit_idx]).shape[0] < len(class_names)
            or np.unique(y_idx[val_idx]).shape[0] < len(class_names)
        ):
            fit_idx = all_idx
            val_idx = np.array([], dtype=np.int64)

    class _StimulusEnhancedLinearNet(nn.Module):
        def __init__(
            self,
            in_dim: int,
            hidden: int,
            n_classes: int,
            drop: float,
            enhancer_mode: str,
        ) -> None:
            super().__init__()
            self.enhancer_mode = enhancer_mode
            self.enhancer = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Dropout(drop),
                nn.Linear(hidden, in_dim),
            )
            self.classifier = nn.Linear(in_dim, n_classes)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            delta = self.enhancer(x)
            if self.enhancer_mode == "channel_gate":
                gate = torch.sigmoid(delta)
                enhanced = x + (gate * x)
            else:
                enhanced = x + delta
            return self.classifier(enhanced)

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = _StimulusEnhancedLinearNet(
        in_dim=int(X_scaled.shape[1]),
        hidden=int(hidden_dim),
        n_classes=len(class_names),
        drop=float(dropout),
        enhancer_mode=enhancer_name,
    ).to(device)

    class_weights_tensor = None
    if class_weight == "balanced":
        counts = np.bincount(y_idx[fit_idx], minlength=len(class_names)).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        inv = 1.0 / counts
        inv = inv / inv.sum() * float(len(class_names))
        class_weights_tensor = torch.tensor(inv, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    batch_size = min(32, max(4, int(fit_idx.shape[0])))
    best_state = None
    best_val_loss = float("inf")
    epochs_no_improve = 0
    rng = np.random.default_rng(seed)
    final_epoch = 0
    stopped_early = False

    for epoch in range(1, int(epochs) + 1):
        final_epoch = int(epoch)
        model.train()
        order = np.asarray(fit_idx, dtype=np.int64).copy()
        rng.shuffle(order)
        train_loss_sum = 0.0
        train_steps = 0
        for start in range(0, int(order.shape[0]), batch_size):
            batch_idx = order[start : start + batch_size]
            xb = torch.from_numpy(X_scaled[batch_idx]).to(device)
            yb = torch.from_numpy(y_idx[batch_idx]).to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item())
            train_steps += 1
        train_loss = train_loss_sum / float(max(train_steps, 1))

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(X_scaled[val_idx]).to(device)
                yb = torch.from_numpy(y_idx[val_idx]).to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss = float(loss.item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(epochs):
            logger.info(
                "%s fold=%d stim_enhancer=%s epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                enhancer_name,
                int(epoch),
                int(epochs),
                float(train_loss),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )

        if val_idx.size > 0 and epochs_no_improve >= int(patience):
            logger.info(
                "%s fold=%d stim_enhancer=%s early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                enhancer_name,
                int(epoch),
                float(best_val_loss),
            )
            stopped_early = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    best_val_loss_text = f"{best_val_loss:.6f}" if np.isfinite(best_val_loss) else "nan"
    logger.info(
        "%s fold=%d stim_enhancer=%s training complete final_epoch=%d early_stopped=%s best_val_loss=%s",
        model_name,
        int(fold_idx),
        enhancer_name,
        int(final_epoch),
        bool(stopped_early),
        best_val_loss_text,
    )
    model.eval()
    return _StimulusEnhancedLinearModel(
        classes=tuple(class_names),
        scaler=scaler,
        torch_model=model,
        enhancer=enhancer_name,
    )


def _predict_stimulus_enhanced_linear_classifier(
    *,
    model_bundle: _StimulusEnhancedLinearModel,
    X_stim: np.ndarray,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import torch
    except Exception as exc:
        raise ImportError(
            "stim-enhancer prediction requires torch. Install PyTorch."
        ) from exc

    class_names = list(model_bundle.classes)
    if X_stim.shape[0] == 0:
        return np.zeros((0, len(class_names)), dtype=np.float32), np.array([], dtype=object)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_bundle.torch_model
    model.to(device)
    model.eval()

    X_scaled = model_bundle.scaler.transform(X_stim.astype(np.float32)).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(X_scaled).to(device))
        proba = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)
    if len(class_names) == 2:
        preds = _binary_predictions_from_threshold(
            proba=proba,
            classes=class_names,
            threshold=float(threshold),
        )
    else:
        preds = _pred_from_proba(proba, classes=class_names)
    return proba, preds


def _fit_predict_stimulus_classifier_proba(
    *,
    stim_classifier: str,
    stim_enhancer: str,
    stim_head_type: str,
    eeg_model: str,
    train_X_stim: np.ndarray,
    train_y_stim: np.ndarray,
    train_groups: Optional[np.ndarray],
    test_X_stim: np.ndarray,
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
    fixed_threshold: float,
    mlp_hidden_dim: int,
    fbcsp_bottleneck_dim: int,
    mlp_dropout: float,
    mlp_epochs: int,
    mlp_lr: float,
    mlp_weight_decay: float,
    mlp_patience: int,
    loss_type: str,
    class_balance: str,
    focal_gamma: float,
    enhancer_hidden_dim: int,
    enhancer_dropout: float,
    model_name: str,
    fold_idx: int,
    val_fraction: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    if stim_classifier == "linear":
        enhancer_name = _parse_stim_enhancer(stim_enhancer)
        if enhancer_name == "none":
            proba = _fit_mean_stimulus_classifier(
                train_X_stim=train_X_stim,
                train_y_stim=train_y_stim,
                test_X_stim=test_X_stim,
                classes=classes,
                eeg_model=eeg_model,
                seed=seed,
                class_weight=class_weight,
            )
            if len(classes) == 2:
                preds = _binary_predictions_from_threshold(
                    proba=proba,
                    classes=classes,
                    threshold=float(fixed_threshold),
                )
            else:
                preds = _pred_from_proba(proba, classes=classes)
            return proba, preds

        enhanced_bundle = _train_stimulus_enhanced_linear_classifier(
            train_X_stim=train_X_stim,
            train_y_stim=train_y_stim.astype(object),
            train_groups=train_groups.astype(object) if train_groups is not None else None,
            classes=classes,
            enhancer=enhancer_name,
            seed=seed,
            class_weight=class_weight,
            hidden_dim=int(enhancer_hidden_dim),
            dropout=float(enhancer_dropout),
            epochs=int(mlp_epochs),
            lr=float(mlp_lr),
            weight_decay=float(mlp_weight_decay),
            patience=int(mlp_patience),
            model_name=model_name,
            fold_idx=fold_idx,
            val_fraction=float(val_fraction),
        )
        return _predict_stimulus_enhanced_linear_classifier(
            model_bundle=enhanced_bundle,
            X_stim=test_X_stim,
            threshold=float(fixed_threshold),
        )

    if _parse_stim_enhancer(stim_enhancer) != "none":
        logger.warning(
            "%s fold=%d stim_enhancer=%s is ignored because stim_classifier=%s",
            model_name,
            int(fold_idx),
            str(stim_enhancer),
            str(stim_classifier),
        )

    mlp_bundle = _train_stimulus_mlp_classifier(
        train_X_stim=train_X_stim,
        train_y_stim=train_y_stim.astype(object),
        train_groups=train_groups.astype(object) if train_groups is not None else None,
        classes=classes,
        seed=seed,
        class_weight=class_weight,
        head_type=str(stim_head_type),
        hidden_dim=int(mlp_hidden_dim),
        bottleneck_dim=int(fbcsp_bottleneck_dim),
        dropout=float(mlp_dropout),
        epochs=int(mlp_epochs),
        lr=float(mlp_lr),
        weight_decay=float(mlp_weight_decay),
        patience=int(mlp_patience),
        loss_type=str(loss_type),
        class_balance=str(class_balance),
        focal_gamma=float(focal_gamma),
        model_name=model_name,
        fold_idx=fold_idx,
        val_fraction=float(val_fraction),
    )
    return _predict_stimulus_mlp_classifier(
        model_bundle=mlp_bundle,
        X_stim=test_X_stim,
        threshold=float(fixed_threshold),
    )


def _pool_single_stimulus_bag(
    *,
    features: np.ndarray,
    pooling: str,
    trim_ratio: float,
    trimmed_fallback: str = "mean",
) -> Tuple[np.ndarray, bool]:
    if features.ndim != 2 or features.shape[0] <= 0:
        raise ValueError(f"Invalid stimulus bag feature shape: {features.shape}")

    if pooling == "mean":
        return features.mean(axis=0).astype(np.float32), False
    if pooling == "median":
        return np.median(features, axis=0).astype(np.float32), False
    if pooling != "trimmed_mean":
        raise ValueError(f"Unsupported non-parametric pooling mode: {pooling}")

    n_rows = int(features.shape[0])
    n_trim = int(np.floor(float(trim_ratio) * float(n_rows)))
    n_remaining = int(n_rows - (2 * n_trim))
    # If trimming would keep too few rows, fall back deterministically to a robust default.
    if n_trim <= 0 or n_remaining < 2:
        if trimmed_fallback == "median":
            pooled = np.median(features, axis=0).astype(np.float32)
        else:
            pooled = features.mean(axis=0).astype(np.float32)
        return pooled, True

    sorted_features = np.sort(features, axis=0)
    trimmed = sorted_features[n_trim : n_rows - n_trim, :]
    if trimmed.shape[0] < 2:
        if trimmed_fallback == "median":
            pooled = np.median(features, axis=0).astype(np.float32)
        else:
            pooled = features.mean(axis=0).astype(np.float32)
        return pooled, True
    return trimmed.mean(axis=0).astype(np.float32), False


def _pool_stimulus_bags(
    *,
    bags: Sequence[_StimulusBag],
    pooling: str,
    trim_ratio: float,
    model_name: str,
    fold_idx: int,
    split_name: str,
    trimmed_fallback: str = "mean",
) -> Tuple[np.ndarray, int]:
    pooled_rows: List[np.ndarray] = []
    fallback_count = 0
    for bag in bags:
        pooled, used_fallback = _pool_single_stimulus_bag(
            features=bag.features,
            pooling=pooling,
            trim_ratio=trim_ratio,
            trimmed_fallback=trimmed_fallback,
        )
        pooled_rows.append(pooled.astype(np.float32))
        fallback_count += int(used_fallback)
    if not pooled_rows:
        raise ValueError(f"{model_name} fold={fold_idx} split={split_name}: no stimulus bags to pool.")
    pooled_matrix = np.vstack(pooled_rows).astype(np.float32)
    if pooling == "trimmed_mean":
        logger.info(
            "%s fold=%d split=%s trimmed_mean trim_ratio=%.3f fallback_bags=%d/%d fallback_type=%s",
            model_name,
            int(fold_idx),
            split_name,
            float(trim_ratio),
            int(fallback_count),
            int(len(bags)),
            trimmed_fallback,
        )
    return pooled_matrix, int(fallback_count)


def _train_attention_stimulus_model(
    *,
    train_bags: Sequence[_StimulusBag],
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
    hidden_dim: int,
    dropout: float,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    model_name: str,
    fold_idx: int,
) -> _AttentionStimulusModel:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except Exception as exc:
        raise ImportError(
            "Attention stimulus pooling requires torch. Install PyTorch to use --stim-pooling attention."
        ) from exc

    if not train_bags:
        raise ValueError("Attention pooling requires non-empty training bags.")
    if int(hidden_dim) <= 0:
        raise ValueError("--attn-hidden-dim must be > 0")
    if float(dropout) < 0.0 or float(dropout) >= 1.0:
        raise ValueError("--attn-dropout must satisfy 0 <= dropout < 1")
    if int(epochs) <= 0:
        raise ValueError("--attn-epochs must be > 0")
    if float(lr) <= 0.0:
        raise ValueError("--attn-lr must be > 0")
    if float(weight_decay) < 0.0:
        raise ValueError("--attn-weight-decay must be >= 0")
    if int(patience) <= 0:
        raise ValueError("--attn-patience must be > 0")

    class_names = [str(value) for value in classes]
    class_to_idx = {label: idx for idx, label in enumerate(class_names)}
    feature_dim = int(train_bags[0].features.shape[1])

    scaler = StandardScaler()
    scaler.fit(np.vstack([bag.features for bag in train_bags]).astype(np.float32))

    bags_scaled: List[_StimulusBag] = [
        _StimulusBag(
            stim_id=bag.stim_id,
            features=scaler.transform(bag.features).astype(np.float32),
            label=bag.label,
        )
        for bag in train_bags
    ]

    bag_labels = np.asarray([bag.label for bag in bags_scaled], dtype=object)
    bag_stims = np.asarray([bag.stim_id for bag in bags_scaled], dtype=object)
    all_indices = np.arange(len(bags_scaled), dtype=np.int64)

    val_idx: np.ndarray
    train_idx: np.ndarray
    if len(bags_scaled) >= 6 and np.unique(bag_labels).shape[0] > 1:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train_idx, val_idx = next(splitter.split(all_indices, bag_labels, bag_stims))
        train_label_set = set(bag_labels[train_idx].tolist())
        val_label_set = set(bag_labels[val_idx].tolist())
        if train_label_set != set(class_names) or val_label_set != set(class_names):
            train_idx = all_indices
            val_idx = np.array([], dtype=np.int64)
    else:
        train_idx = all_indices
        val_idx = np.array([], dtype=np.int64)

    class _AttentionPoolingNet(nn.Module):
        def __init__(self, input_dim: int, hidden: int, n_classes: int, drop: float) -> None:
            super().__init__()
            self.attn_1 = nn.Linear(input_dim, hidden)
            self.attn_2 = nn.Linear(hidden, 1)
            self.dropout = nn.Dropout(p=drop)
            self.classifier = nn.Linear(input_dim, n_classes)

        def forward(self, x: "torch.Tensor", mask: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            # x: (B, L, D), mask: (B, L)
            scores = self.attn_2(self.dropout(torch.tanh(self.attn_1(x)))).squeeze(-1)
            scores = scores.masked_fill(~mask, -1e9)
            weights = torch.softmax(scores, dim=1)
            weights = weights * mask.float()
            weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
            pooled = torch.sum(weights.unsqueeze(-1) * x, dim=1)
            logits = self.classifier(pooled)
            return logits, weights

    def _make_batch(
        batch_indices: np.ndarray,
    ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        selected = [bags_scaled[int(i)] for i in batch_indices.tolist()]
        max_len = max(int(bag.features.shape[0]) for bag in selected)
        x = np.zeros((len(selected), max_len, feature_dim), dtype=np.float32)
        m = np.zeros((len(selected), max_len), dtype=bool)
        y = np.zeros((len(selected),), dtype=np.int64)
        for row_idx, bag in enumerate(selected):
            bag_len = int(bag.features.shape[0])
            x[row_idx, :bag_len, :] = bag.features
            m[row_idx, :bag_len] = True
            y[row_idx] = class_to_idx[bag.label]
        return (
            torch.from_numpy(x),
            torch.from_numpy(m),
            torch.from_numpy(y),
        )

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = _AttentionPoolingNet(
        input_dim=feature_dim,
        hidden=int(hidden_dim),
        n_classes=len(class_names),
        drop=float(dropout),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    class_weights_tensor = None
    if class_weight == "balanced":
        counts = np.asarray([np.sum(bag_labels[train_idx] == name) for name in class_names], dtype=np.float64)
        counts = np.maximum(counts, 1.0)
        inv = 1.0 / counts
        scaled = inv / inv.sum() * float(len(class_names))
        class_weights_tensor = torch.tensor(scaled, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    train_order = np.asarray(train_idx, dtype=np.int64)
    rng = np.random.default_rng(seed)
    batch_size = min(32, max(4, int(train_order.shape[0])))
    best_state = None
    best_val_loss = float("inf")
    no_improve = 0

    for epoch in range(1, int(epochs) + 1):
        model.train()
        rng.shuffle(train_order)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, int(train_order.shape[0]), batch_size):
            batch_indices = train_order[start : start + batch_size]
            xb, mb, yb = _make_batch(batch_indices)
            xb = xb.to(device)
            mb = mb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb, mb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        train_loss = epoch_loss / float(max(steps, 1))

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                xb, mb, yb = _make_batch(np.asarray(val_idx, dtype=np.int64))
                xb = xb.to(device)
                mb = mb.to(device)
                yb = yb.to(device)
                logits, _ = model(xb, mb)
                loss = criterion(logits, yb)
                val_loss = float(loss.item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(epochs):
            logger.info(
                "%s fold=%d attn_epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                int(epoch),
                int(epochs),
                float(train_loss),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )

        if val_idx.size > 0 and no_improve >= int(patience):
            logger.info(
                "%s fold=%d attention early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                int(epoch),
                float(best_val_loss),
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return _AttentionStimulusModel(
        classes=tuple(class_names),
        scaler=scaler,
        torch_model=model,
    )


def _predict_attention_stimulus(
    *,
    model_bundle: _AttentionStimulusModel,
    bags: Sequence[_StimulusBag],
    threshold: float,
    output_weights_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import torch
    except Exception as exc:
        raise ImportError(
            "Attention stimulus prediction requires torch. Install PyTorch to use --stim-pooling attention."
        ) from exc

    class_names = list(model_bundle.classes)
    if not bags:
        return np.zeros((0, len(class_names)), dtype=np.float32), np.array([], dtype=object)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_bundle.torch_model
    model.to(device)
    model.eval()

    proba_rows: List[np.ndarray] = []
    pred_rows: List[str] = []
    weight_rows: List[Dict[str, object]] = []

    with torch.no_grad():
        for bag in bags:
            scaled = model_bundle.scaler.transform(bag.features).astype(np.float32)
            xb = torch.from_numpy(scaled[None, :, :]).to(device)
            mb = torch.ones((1, scaled.shape[0]), dtype=torch.bool, device=device)
            logits, weights = model(xb, mb)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0].astype(np.float32)
            proba_rows.append(probs)
            pred_idx = int(np.argmax(probs))
            pred_rows.append(class_names[pred_idx])

            attn = weights.detach().cpu().numpy()[0, : scaled.shape[0]].astype(np.float64)
            for row_idx, w in enumerate(attn.tolist()):
                weight_rows.append(
                    {
                        "stim_id": bag.stim_id,
                        "row_index_within_stim": int(row_idx),
                        "attention_weight": float(w),
                        "true_label": bag.label,
                        "pred_label": class_names[pred_idx],
                        "n_rows_in_stim": int(scaled.shape[0]),
                    }
                )

    proba = np.vstack(proba_rows).astype(np.float32)
    if len(class_names) == 2:
        preds = _binary_predictions_from_threshold(
            proba=proba,
            classes=class_names,
            threshold=float(threshold),
        )
    else:
        preds = _pred_from_proba(proba, classes=class_names)

    if output_weights_path is not None:
        pd.DataFrame(weight_rows).to_csv(output_weights_path, index=False)
    return proba, preds


def _build_eegnet_input_tensor(
    *,
    epochs: np.ndarray,
    fs_hz: float,
    eegnet_input: str,
) -> np.ndarray:
    eegnet_input_name = _parse_eegnet_input(eegnet_input)
    if eegnet_input_name == "raw":
        return np.asarray(epochs, dtype=np.float32)

    n_samples = int(epochs.shape[0])
    n_channels = int(epochs.shape[1])
    n_bands = len(DEFAULT_BANDS)
    psd_tensor = np.zeros((n_samples, n_channels, n_bands), dtype=np.float32)
    for idx in range(n_samples):
        # compute_log_bandpower expects (n_times, n_channels)
        bandpower_vec = compute_log_bandpower(
            np.asarray(epochs[idx], dtype=np.float32).T,
            fs_hz=float(fs_hz),
            bands=DEFAULT_BANDS,
        )
        # band-major output -> channel-major pseudo-time for EEGNet
        band_major = bandpower_vec.reshape(n_bands, n_channels).astype(np.float32)
        psd_tensor[idx] = band_major.T
    return psd_tensor.astype(np.float32)


def _train_eegnet_fold_model(
    *,
    train_X: np.ndarray,
    train_y: np.ndarray,
    train_groups: np.ndarray,
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
    model_name: str,
    fold_idx: int,
    max_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    patience: int,
    val_fraction: float = 0.2,
) -> Tuple[object, np.ndarray, np.ndarray]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as exc:
        raise ImportError("EEGNet baseline requires torch.") from exc

    from .deep_models import EEGNet

    class_names = [str(value) for value in classes]
    class_to_idx = {label: idx for idx, label in enumerate(class_names)}
    y_idx = np.asarray([class_to_idx[str(value)] for value in train_y.tolist()], dtype=np.int64)
    n_channels = int(train_X.shape[1])
    n_samples = int(train_X.shape[2])

    scaler_mean = train_X.mean(axis=(0, 2), keepdims=True)
    scaler_std = train_X.std(axis=(0, 2), keepdims=True) + 1e-6
    train_X_std = ((train_X - scaler_mean) / scaler_std).astype(np.float32)

    all_idx = np.arange(train_X_std.shape[0], dtype=np.int64)
    fit_idx = all_idx
    val_idx = np.array([], dtype=np.int64)
    if (
        float(val_fraction) > 0.0
        and all_idx.shape[0] >= 16
        and np.unique(train_groups).shape[0] >= 3
    ):
        splitter = GroupShuffleSplit(n_splits=1, test_size=float(val_fraction), random_state=seed)
        fit_idx, val_idx = next(splitter.split(all_idx, y_idx, train_groups))
        if np.unique(y_idx[fit_idx]).shape[0] < len(class_names) or np.unique(y_idx[val_idx]).shape[0] < len(class_names):
            fit_idx = all_idx
            val_idx = np.array([], dtype=np.int64)

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = EEGNet(
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=len(class_names),
        dropout=float(dropout),
    ).to(device)

    class_weights_tensor = None
    if class_weight == "balanced":
        counts = np.bincount(y_idx[fit_idx], minlength=len(class_names)).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        inv = 1.0 / counts
        inv = inv / inv.sum() * float(len(class_names))
        class_weights_tensor = torch.tensor(inv, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_X_std[fit_idx]),
            torch.from_numpy(y_idx[fit_idx]),
        ),
        batch_size=int(max(4, min(batch_size, max(8, fit_idx.shape[0])))),
        shuffle=True,
        drop_last=False,
    )

    best_state = None
    best_val_loss = float("inf")
    epochs_no_improve = 0
    final_epoch = 0
    stopped_early = False
    for epoch in range(1, int(max_epochs) + 1):
        final_epoch = int(epoch)
        model.train()
        train_loss_sum = 0.0
        train_steps = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item())
            train_steps += 1
        train_loss = train_loss_sum / float(max(train_steps, 1))

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(train_X_std[val_idx]).to(device)
                yb = torch.from_numpy(y_idx[val_idx]).to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss = float(loss.item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(max_epochs):
            logger.info(
                "%s fold=%d eegnet_epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                int(epoch),
                int(max_epochs),
                float(train_loss),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )
        if val_idx.size > 0 and epochs_no_improve >= int(patience):
            logger.info(
                "%s fold=%d eegnet early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                int(epoch),
                float(best_val_loss),
            )
            stopped_early = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    best_val_loss_text = f"{best_val_loss:.6f}" if np.isfinite(best_val_loss) else "nan"
    logger.info(
        "%s fold=%d eegnet training complete final_epoch=%d early_stopped=%s best_val_loss=%s",
        model_name,
        int(fold_idx),
        int(final_epoch),
        bool(stopped_early),
        best_val_loss_text,
    )
    model.eval()
    return model, scaler_mean.astype(np.float32), scaler_std.astype(np.float32)


def _predict_eegnet_fold_model(
    *,
    model: object,
    test_X: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    classes: Sequence[str],
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import torch
    except Exception as exc:
        raise ImportError("EEGNet prediction requires torch.") from exc

    class_names = [str(value) for value in classes]
    if test_X.shape[0] == 0:
        return np.zeros((0, len(class_names)), dtype=np.float32), np.array([], dtype=object)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    test_std = ((test_X - scaler_mean) / scaler_std).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(test_std).to(device))
        proba = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)
    if len(class_names) == 2:
        preds = _binary_predictions_from_threshold(
            proba=proba,
            classes=class_names,
            threshold=float(threshold),
        )
    else:
        preds = _pred_from_proba(proba, classes=class_names)
    return proba, preds


def _train_temporal_dl_fold_model(
    *,
    dl_model: str,
    train_X: np.ndarray,
    train_y: np.ndarray,
    train_groups: np.ndarray,
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
    model_name: str,
    fold_idx: int,
    hidden_dim: int,
    max_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    patience: int,
    val_fraction: float = 0.2,
) -> Tuple[object, np.ndarray, np.ndarray]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as exc:
        raise ImportError("Temporal DL baseline requires torch.") from exc

    from .deep_models import CnnGruNet, CnnTcnNet

    dl_model_name = str(dl_model).strip().lower()
    if dl_model_name not in {"cnn_gru", "cnn_tcn"}:
        raise ValueError(f"Unsupported temporal dl_model: {dl_model}")
    if int(hidden_dim) <= 0:
        raise ValueError("--dl-hidden-dim must be > 0")
    if float(dropout) < 0.0 or float(dropout) >= 1.0:
        raise ValueError("--dl-dropout must satisfy 0 <= dropout < 1")

    class_names = [str(value) for value in classes]
    class_to_idx = {label: idx for idx, label in enumerate(class_names)}
    y_idx = np.asarray([class_to_idx[str(value)] for value in train_y.tolist()], dtype=np.int64)
    n_channels = int(train_X.shape[1])
    n_samples = int(train_X.shape[2])

    scaler_mean = train_X.mean(axis=(0, 2), keepdims=True)
    scaler_std = train_X.std(axis=(0, 2), keepdims=True) + 1e-6
    train_X_std = ((train_X - scaler_mean) / scaler_std).astype(np.float32)

    all_idx = np.arange(train_X_std.shape[0], dtype=np.int64)
    fit_idx = all_idx
    val_idx = np.array([], dtype=np.int64)
    if (
        float(val_fraction) > 0.0
        and all_idx.shape[0] >= 16
        and np.unique(train_groups).shape[0] >= 3
    ):
        splitter = GroupShuffleSplit(n_splits=1, test_size=float(val_fraction), random_state=seed)
        fit_idx, val_idx = next(splitter.split(all_idx, y_idx, train_groups))
        if np.unique(y_idx[fit_idx]).shape[0] < len(class_names) or np.unique(y_idx[val_idx]).shape[0] < len(class_names):
            fit_idx = all_idx
            val_idx = np.array([], dtype=np.int64)

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if dl_model_name == "cnn_gru":
        model = CnnGruNet(
            n_channels=n_channels,
            n_samples=n_samples,
            n_classes=len(class_names),
            hidden_dim=int(hidden_dim),
            dropout=float(dropout),
        ).to(device)
    else:
        model = CnnTcnNet(
            n_channels=n_channels,
            n_samples=n_samples,
            n_classes=len(class_names),
            hidden_dim=int(hidden_dim),
            dropout=float(dropout),
        ).to(device)

    class_weights_tensor = None
    if class_weight == "balanced":
        counts = np.bincount(y_idx[fit_idx], minlength=len(class_names)).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        inv = 1.0 / counts
        inv = inv / inv.sum() * float(len(class_names))
        class_weights_tensor = torch.tensor(inv, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_X_std[fit_idx]),
            torch.from_numpy(y_idx[fit_idx]),
        ),
        batch_size=int(max(4, min(batch_size, max(8, fit_idx.shape[0])))),
        shuffle=True,
        drop_last=False,
    )

    best_state = None
    best_val_loss = float("inf")
    epochs_no_improve = 0
    final_epoch = 0
    stopped_early = False
    for epoch in range(1, int(max_epochs) + 1):
        final_epoch = int(epoch)
        model.train()
        train_loss_sum = 0.0
        train_steps = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item())
            train_steps += 1
        train_loss = train_loss_sum / float(max(train_steps, 1))

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(train_X_std[val_idx]).to(device)
                yb = torch.from_numpy(y_idx[val_idx]).to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss = float(loss.item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(max_epochs):
            logger.info(
                "%s fold=%d %s_epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                dl_model_name,
                int(epoch),
                int(max_epochs),
                float(train_loss),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )
        if val_idx.size > 0 and epochs_no_improve >= int(patience):
            logger.info(
                "%s fold=%d %s early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                dl_model_name,
                int(epoch),
                float(best_val_loss),
            )
            stopped_early = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    best_val_loss_text = f"{best_val_loss:.6f}" if np.isfinite(best_val_loss) else "nan"
    logger.info(
        "%s fold=%d %s training complete final_epoch=%d early_stopped=%s best_val_loss=%s",
        model_name,
        int(fold_idx),
        dl_model_name,
        int(final_epoch),
        bool(stopped_early),
        best_val_loss_text,
    )
    model.eval()
    return model, scaler_mean.astype(np.float32), scaler_std.astype(np.float32)


def _predict_temporal_dl_fold_model(
    *,
    model: object,
    test_X: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    classes: Sequence[str],
    threshold: float,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import torch
    except Exception as exc:
        raise ImportError("Temporal DL prediction requires torch.") from exc

    class_names = [str(value) for value in classes]
    if test_X.shape[0] == 0:
        return np.zeros((0, len(class_names)), dtype=np.float32), np.array([], dtype=object)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    test_std = ((test_X - scaler_mean) / scaler_std).astype(np.float32)
    batch_size_value = int(max(1, min(int(batch_size), int(test_std.shape[0]))))
    proba_parts: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, int(test_std.shape[0]), batch_size_value):
            batch = torch.from_numpy(test_std[start : start + batch_size_value]).to(device)
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)
            proba_parts.append(probs)
    proba = np.vstack(proba_parts).astype(np.float32) if proba_parts else np.zeros((0, len(class_names)), dtype=np.float32)
    if len(class_names) == 2:
        preds = _binary_predictions_from_threshold(
            proba=proba,
            classes=class_names,
            threshold=float(threshold),
        )
    else:
        preds = _pred_from_proba(proba, classes=class_names)
    return proba, preds


def _evaluate_temporal_dl_classifier(
    *,
    name: str,
    dl_model: str,
    epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    stim_ids: np.ndarray,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    class_weight: Optional[str],
    dl_hidden_dim: int,
    dl_dropout: float,
    dl_epochs: int,
    dl_lr: float,
    dl_weight_decay: float,
    dl_patience: int,
    batch_size: int,
    optimize_threshold: bool,
    threshold_metric: str,
    threshold_grid: Optional[np.ndarray],
    fixed_threshold: float,
    threshold_rows: Optional[List[Dict[str, object]]],
    collect_stimulus_metrics: bool,
    require_all_classes_in_test_fold: bool,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels.tolist()))
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []
    stimulus_metrics_rows: List[Dict[str, object]] = []
    stimulus_aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)

    X_all = np.asarray(epochs, dtype=np.float32)
    logger.info(
        "%s dl_model=%s input_mode=raw tensor_shape=%s",
        name,
        str(dl_model),
        tuple(int(v) for v in X_all.shape),
    )

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X_all, labels, groups)):
        logger.info(
            "%s fold=%d train=%d test=%d",
            name,
            int(fold_idx),
            int(train_idx.shape[0]),
            int(test_idx.shape[0]),
        )
        y_train = labels[train_idx].astype(object)
        y_test = labels[test_idx].astype(object)
        if require_all_classes_in_test_fold:
            _assert_fold_has_all_classes(
                y_true=y_test,
                classes=classes,
                fold_idx=fold_idx,
                model_name=name,
            )

        threshold_grid_local = (
            np.asarray(threshold_grid, dtype=np.float64)
            if threshold_grid is not None
            else np.round(np.linspace(0.10, 0.90, 17), 4).astype(np.float64)
        )
        fold_threshold = float(fixed_threshold)
        selected_metric = float("nan")

        if len(classes) == 2 and bool(optimize_threshold):
            groups_train = groups[train_idx]
            unique_train_groups = np.unique(groups_train)
            inner_splits = min(5, int(unique_train_groups.shape[0]))
            if inner_splits >= 2:
                oof_proba = np.zeros((train_idx.shape[0], len(classes)), dtype=np.float32)
                oof_filled = np.zeros(train_idx.shape[0], dtype=bool)
                rel_idx = np.arange(train_idx.shape[0], dtype=np.int64)
                inner_splitter = GroupKFold(n_splits=inner_splits)
                for inner_fold_idx, (inner_train_rel, inner_val_rel) in enumerate(
                    inner_splitter.split(rel_idx, y_train, groups_train)
                ):
                    model, scaler_mean, scaler_std = _train_temporal_dl_fold_model(
                        dl_model=dl_model,
                        train_X=X_all[train_idx][inner_train_rel],
                        train_y=y_train[inner_train_rel],
                        train_groups=groups_train[inner_train_rel].astype(object),
                        classes=classes,
                        seed=seed + (fold_idx * 100) + inner_fold_idx,
                        class_weight=class_weight,
                        model_name=name,
                        fold_idx=fold_idx,
                        hidden_dim=int(dl_hidden_dim),
                        max_epochs=int(dl_epochs),
                        batch_size=int(batch_size),
                        lr=float(dl_lr),
                        weight_decay=float(dl_weight_decay),
                        dropout=float(dl_dropout),
                        patience=int(dl_patience),
                        val_fraction=0.2,
                    )
                    inner_proba, _ = _predict_temporal_dl_fold_model(
                        model=model,
                        test_X=X_all[train_idx][inner_val_rel],
                        scaler_mean=scaler_mean,
                        scaler_std=scaler_std,
                        classes=classes,
                        threshold=float(fixed_threshold),
                        batch_size=int(batch_size),
                    )
                    oof_proba[inner_val_rel] = inner_proba
                    oof_filled[inner_val_rel] = True
                if bool(np.all(oof_filled)):
                    fold_threshold, selected_metric = _select_binary_threshold(
                        proba=oof_proba,
                        y_true=y_train.astype(object),
                        classes=classes,
                        threshold_grid=threshold_grid_local,
                        threshold_metric=threshold_metric,
                        fixed_threshold=float(fixed_threshold),
                    )
                else:
                    logger.warning(
                        "%s fold=%d threshold optimization incomplete; using fixed threshold %.3f",
                        name,
                        int(fold_idx),
                        float(fixed_threshold),
                    )

        model, scaler_mean, scaler_std = _train_temporal_dl_fold_model(
            dl_model=dl_model,
            train_X=X_all[train_idx],
            train_y=y_train,
            train_groups=groups[train_idx].astype(object),
            classes=classes,
            seed=seed + fold_idx,
            class_weight=class_weight,
            model_name=name,
            fold_idx=fold_idx,
            hidden_dim=int(dl_hidden_dim),
            max_epochs=int(dl_epochs),
            batch_size=int(batch_size),
            lr=float(dl_lr),
            weight_decay=float(dl_weight_decay),
            dropout=float(dl_dropout),
            patience=int(dl_patience),
            val_fraction=0.2,
        )
        proba, preds = _predict_temporal_dl_fold_model(
            model=model,
            test_X=X_all[test_idx],
            scaler_mean=scaler_mean,
            scaler_std=scaler_std,
            classes=classes,
            threshold=float(fold_threshold),
            batch_size=int(batch_size),
        )
        if len(classes) == 2 and threshold_rows is not None:
            threshold_rows.append(
                {
                    "fold_id": int(fold_idx),
                    "model_name": str(name),
                    "selected_threshold": float(fold_threshold),
                    "inner_metric_best": float(selected_metric),
                    "threshold_metric": str(threshold_metric),
                }
            )
        logger.info(
            "%s fold=%d selected_threshold=%.4f (fixed=%.4f optimize=%s)",
            name,
            int(fold_idx),
            float(fold_threshold),
            float(fixed_threshold),
            bool(optimize_threshold),
        )

        acc = float(accuracy_score(y_test, preds))
        macro = float(f1_score(y_test, preds, average="macro", zero_division=0))
        balanced = float(balanced_accuracy_score(y_test, preds))
        results.append(
            EvaluationResult(
                classifier=name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        report = classification_report(
            y_test,
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        cm = confusion_matrix(y_test, preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {fold_idx}")

        if collect_stimulus_metrics:
            stim_row, stim_cm = _compute_stimulus_fold_outputs(
                model_name=name,
                fold_idx=fold_idx,
                output_dir=output_dir,
                classes=classes,
                stim_ids=stim_ids[test_idx].astype(object),
                y_true=y_test.astype(object),
                y_pred=preds.astype(object),
                y_proba=proba.astype(np.float32),
            )
            stimulus_metrics_rows.append(stim_row)
            stimulus_aggregate_cm += stim_cm

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    if collect_stimulus_metrics:
        _save_stimulus_metrics_artifacts(
            model_name=name,
            output_dir=output_dir,
            classes=classes,
            stimulus_metrics_rows=stimulus_metrics_rows,
            stimulus_aggregate_cm=stimulus_aggregate_cm,
        )
    return results


def _evaluate_eegnet_classifier(
    *,
    name: str,
    epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    stim_ids: np.ndarray,
    fs_hz: float,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    class_weight: Optional[str],
    eegnet_input: str,
    eegnet_epochs: int,
    eegnet_lr: float,
    eegnet_weight_decay: float,
    eegnet_dropout: float,
    eegnet_patience: int,
    batch_size: int,
    optimize_threshold: bool,
    threshold_metric: str,
    threshold_grid: Optional[np.ndarray],
    fixed_threshold: float,
    threshold_rows: Optional[List[Dict[str, object]]],
    collect_stimulus_metrics: bool,
    require_all_classes_in_test_fold: bool,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels.tolist()))
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []
    stimulus_metrics_rows: List[Dict[str, object]] = []
    stimulus_aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)

    X_all = _build_eegnet_input_tensor(
        epochs=epochs,
        fs_hz=float(fs_hz),
        eegnet_input=eegnet_input,
    )
    logger.info(
        "%s input mode=%s tensor_shape=%s",
        name,
        eegnet_input,
        tuple(int(v) for v in X_all.shape),
    )

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X_all, labels, groups)):
        logger.info(
            "%s fold=%d train=%d test=%d",
            name,
            int(fold_idx),
            int(train_idx.shape[0]),
            int(test_idx.shape[0]),
        )
        y_train = labels[train_idx].astype(object)
        y_test = labels[test_idx].astype(object)
        if require_all_classes_in_test_fold:
            _assert_fold_has_all_classes(
                y_true=y_test,
                classes=classes,
                fold_idx=fold_idx,
                model_name=name,
            )

        threshold_grid_local = (
            np.asarray(threshold_grid, dtype=np.float64)
            if threshold_grid is not None
            else np.round(np.linspace(0.10, 0.90, 17), 4).astype(np.float64)
        )
        fold_threshold = float(fixed_threshold)
        selected_metric = float("nan")

        if len(classes) == 2 and bool(optimize_threshold):
            groups_train = groups[train_idx]
            unique_train_groups = np.unique(groups_train)
            inner_splits = min(5, int(unique_train_groups.shape[0]))
            if inner_splits >= 2:
                oof_proba = np.zeros((train_idx.shape[0], len(classes)), dtype=np.float32)
                oof_filled = np.zeros(train_idx.shape[0], dtype=bool)
                rel_idx = np.arange(train_idx.shape[0], dtype=np.int64)
                inner_splitter = GroupKFold(n_splits=inner_splits)
                for inner_fold_idx, (inner_train_rel, inner_val_rel) in enumerate(
                    inner_splitter.split(rel_idx, y_train, groups_train)
                ):
                    model, scaler_mean, scaler_std = _train_eegnet_fold_model(
                        train_X=X_all[train_idx][inner_train_rel],
                        train_y=y_train[inner_train_rel],
                        train_groups=groups_train[inner_train_rel].astype(object),
                        classes=classes,
                        seed=seed + (fold_idx * 100) + inner_fold_idx,
                        class_weight=class_weight,
                        model_name=name,
                        fold_idx=fold_idx,
                        max_epochs=int(eegnet_epochs),
                        batch_size=int(batch_size),
                        lr=float(eegnet_lr),
                        weight_decay=float(eegnet_weight_decay),
                        dropout=float(eegnet_dropout),
                        patience=int(eegnet_patience),
                        val_fraction=0.2,
                    )
                    inner_proba, _ = _predict_eegnet_fold_model(
                        model=model,
                        test_X=X_all[train_idx][inner_val_rel],
                        scaler_mean=scaler_mean,
                        scaler_std=scaler_std,
                        classes=classes,
                        threshold=float(fixed_threshold),
                    )
                    oof_proba[inner_val_rel] = inner_proba
                    oof_filled[inner_val_rel] = True
                if bool(np.all(oof_filled)):
                    fold_threshold, selected_metric = _select_binary_threshold(
                        proba=oof_proba,
                        y_true=y_train.astype(object),
                        classes=classes,
                        threshold_grid=threshold_grid_local,
                        threshold_metric=threshold_metric,
                        fixed_threshold=float(fixed_threshold),
                    )
                else:
                    logger.warning(
                        "%s fold=%d threshold optimization incomplete; using fixed threshold %.3f",
                        name,
                        int(fold_idx),
                        float(fixed_threshold),
                    )

        model, scaler_mean, scaler_std = _train_eegnet_fold_model(
            train_X=X_all[train_idx],
            train_y=y_train,
            train_groups=groups[train_idx].astype(object),
            classes=classes,
            seed=seed + fold_idx,
            class_weight=class_weight,
            model_name=name,
            fold_idx=fold_idx,
            max_epochs=int(eegnet_epochs),
            batch_size=int(batch_size),
            lr=float(eegnet_lr),
            weight_decay=float(eegnet_weight_decay),
            dropout=float(eegnet_dropout),
            patience=int(eegnet_patience),
            val_fraction=0.2,
        )
        proba, preds = _predict_eegnet_fold_model(
            model=model,
            test_X=X_all[test_idx],
            scaler_mean=scaler_mean,
            scaler_std=scaler_std,
            classes=classes,
            threshold=float(fold_threshold),
        )
        if len(classes) == 2 and threshold_rows is not None:
            threshold_rows.append(
                {
                    "fold_id": int(fold_idx),
                    "model_name": str(name),
                    "selected_threshold": float(fold_threshold),
                    "inner_metric_best": float(selected_metric),
                    "threshold_metric": str(threshold_metric),
                }
            )
        logger.info(
            "%s fold=%d selected_threshold=%.4f (fixed=%.4f optimize=%s)",
            name,
            int(fold_idx),
            float(fold_threshold),
            float(fixed_threshold),
            bool(optimize_threshold),
        )

        acc = float(accuracy_score(y_test, preds))
        macro = float(f1_score(y_test, preds, average="macro", zero_division=0))
        balanced = float(balanced_accuracy_score(y_test, preds))
        results.append(
            EvaluationResult(
                classifier=name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        report = classification_report(
            y_test,
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        cm = confusion_matrix(y_test, preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {fold_idx}")

        if collect_stimulus_metrics:
            stim_row, stim_cm = _compute_stimulus_fold_outputs(
                model_name=name,
                fold_idx=fold_idx,
                output_dir=output_dir,
                classes=classes,
                stim_ids=stim_ids[test_idx].astype(object),
                y_true=y_test.astype(object),
                y_pred=preds.astype(object),
                y_proba=proba.astype(np.float32),
            )
            stimulus_metrics_rows.append(stim_row)
            stimulus_aggregate_cm += stim_cm

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    if collect_stimulus_metrics:
        _save_stimulus_metrics_artifacts(
            model_name=name,
            output_dir=output_dir,
            classes=classes,
            stimulus_metrics_rows=stimulus_metrics_rows,
            stimulus_aggregate_cm=stimulus_aggregate_cm,
        )
    return results


def _train_deepsets_stimulus_model(
    *,
    train_bags: Sequence[_StimulusBag],
    classes: Sequence[str],
    set_pooling: str,
    seed: int,
    class_weight: Optional[str],
    hidden_dim: int,
    dropout: float,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    model_name: str,
    fold_idx: int,
) -> _DeepSetsStimulusModel:
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:
        raise ImportError("DeepSets baseline requires torch.") from exc

    pooling_name = _parse_set_pooling(set_pooling)
    class_names = [str(value) for value in classes]
    class_to_idx = {label: idx for idx, label in enumerate(class_names)}
    feature_dim = int(train_bags[0].features.shape[1])

    scaler = StandardScaler()
    scaler.fit(np.vstack([bag.features for bag in train_bags]).astype(np.float32))
    bags_scaled = [
        _StimulusBag(
            stim_id=bag.stim_id,
            features=scaler.transform(bag.features).astype(np.float32),
            label=bag.label,
        )
        for bag in train_bags
    ]
    bag_labels = np.asarray([bag.label for bag in bags_scaled], dtype=object)
    bag_stims = np.asarray([bag.stim_id for bag in bags_scaled], dtype=object)
    all_idx = np.arange(len(bags_scaled), dtype=np.int64)

    fit_idx = all_idx
    val_idx = np.array([], dtype=np.int64)
    if len(bags_scaled) >= 8 and np.unique(bag_labels).shape[0] > 1:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        fit_idx, val_idx = next(splitter.split(all_idx, bag_labels, bag_stims))
        if np.unique(bag_labels[fit_idx]).shape[0] < len(class_names) or np.unique(bag_labels[val_idx]).shape[0] < len(class_names):
            fit_idx = all_idx
            val_idx = np.array([], dtype=np.int64)

    class _DeepSetsNet(nn.Module):
        def __init__(self, input_dim: int, hidden: int, n_classes: int, drop: float, pooling: str) -> None:
            super().__init__()
            self.pooling = pooling
            self.phi = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.ReLU(),
                nn.Dropout(drop),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Dropout(drop),
            )
            self.rho = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Dropout(drop),
                nn.Linear(hidden, n_classes),
            )

        def forward(self, x: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
            h = self.phi(x)
            mask_f = mask.unsqueeze(-1).float()
            h = h * mask_f
            if self.pooling == "sum":
                pooled = h.sum(dim=1)
            else:
                pooled = h.sum(dim=1) / (mask_f.sum(dim=1) + 1e-8)
            return self.rho(pooled)

    def _make_batch(indices: np.ndarray) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        selected = [bags_scaled[int(i)] for i in indices.tolist()]
        max_len = max(int(bag.features.shape[0]) for bag in selected)
        x = np.zeros((len(selected), max_len, feature_dim), dtype=np.float32)
        m = np.zeros((len(selected), max_len), dtype=bool)
        y = np.zeros((len(selected),), dtype=np.int64)
        for row_idx, bag in enumerate(selected):
            bag_len = int(bag.features.shape[0])
            x[row_idx, :bag_len, :] = bag.features
            m[row_idx, :bag_len] = True
            y[row_idx] = class_to_idx[bag.label]
        return torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(y)

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = _DeepSetsNet(
        input_dim=feature_dim,
        hidden=int(hidden_dim),
        n_classes=len(class_names),
        drop=float(dropout),
        pooling=pooling_name,
    ).to(device)

    class_weights_tensor = None
    if class_weight == "balanced":
        fit_labels = bag_labels[fit_idx]
        counts = np.asarray([np.sum(fit_labels == label) for label in class_names], dtype=np.float64)
        counts = np.maximum(counts, 1.0)
        inv = 1.0 / counts
        inv = inv / inv.sum() * float(len(class_names))
        class_weights_tensor = torch.tensor(inv, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    train_order = np.asarray(fit_idx, dtype=np.int64)
    batch_size = min(32, max(4, int(train_order.shape[0])))
    rng = np.random.default_rng(seed)
    best_state = None
    best_val_loss = float("inf")
    no_improve = 0
    final_epoch = 0
    stopped_early = False
    for epoch in range(1, int(epochs) + 1):
        final_epoch = int(epoch)
        model.train()
        rng.shuffle(train_order)
        train_loss_sum = 0.0
        train_steps = 0
        for start in range(0, int(train_order.shape[0]), batch_size):
            batch_idx = train_order[start : start + batch_size]
            xb, mb, yb = _make_batch(batch_idx)
            xb = xb.to(device)
            mb = mb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb, mb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item())
            train_steps += 1
        train_loss = train_loss_sum / float(max(train_steps, 1))

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                xb, mb, yb = _make_batch(np.asarray(val_idx, dtype=np.int64))
                xb = xb.to(device)
                mb = mb.to(device)
                yb = yb.to(device)
                logits = model(xb, mb)
                loss = criterion(logits, yb)
                val_loss = float(loss.item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(epochs):
            logger.info(
                "%s fold=%d deepsets_epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                int(epoch),
                int(epochs),
                float(train_loss),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )
        if val_idx.size > 0 and no_improve >= int(patience):
            logger.info(
                "%s fold=%d deepsets early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                int(epoch),
                float(best_val_loss),
            )
            stopped_early = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    best_val_loss_text = f"{best_val_loss:.6f}" if np.isfinite(best_val_loss) else "nan"
    logger.info(
        "%s fold=%d deepsets training complete final_epoch=%d early_stopped=%s best_val_loss=%s",
        model_name,
        int(fold_idx),
        int(final_epoch),
        bool(stopped_early),
        best_val_loss_text,
    )
    model.eval()
    return _DeepSetsStimulusModel(
        classes=tuple(class_names),
        scaler=scaler,
        torch_model=model,
        set_pooling=pooling_name,
    )


def _predict_deepsets_stimulus(
    *,
    model_bundle: _DeepSetsStimulusModel,
    bags: Sequence[_StimulusBag],
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import torch
    except Exception as exc:
        raise ImportError("DeepSets prediction requires torch.") from exc

    class_names = list(model_bundle.classes)
    if not bags:
        return np.zeros((0, len(class_names)), dtype=np.float32), np.array([], dtype=object)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_bundle.torch_model
    model.to(device)
    model.eval()

    probs_all: List[np.ndarray] = []
    with torch.no_grad():
        for bag in bags:
            scaled = model_bundle.scaler.transform(bag.features).astype(np.float32)
            xb = torch.from_numpy(scaled[None, :, :]).to(device)
            mb = torch.ones((1, scaled.shape[0]), dtype=torch.bool, device=device)
            logits = model(xb, mb)
            prob = torch.softmax(logits, dim=1).detach().cpu().numpy()[0].astype(np.float32)
            probs_all.append(prob)
    proba = np.vstack(probs_all).astype(np.float32)
    if len(class_names) == 2:
        preds = _binary_predictions_from_threshold(
            proba=proba,
            classes=class_names,
            threshold=float(threshold),
        )
    else:
        preds = _pred_from_proba(proba, classes=class_names)
    return proba, preds


def _evaluate_stimulus_level_deepsets_classifier(
    *,
    name: str,
    eeg_model: str,
    epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    stim_ids: np.ndarray,
    fs_hz: float,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    class_weight: Optional[str],
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
    fbcsp_n_components: int,
    fbcsp_oversample: Optional[str],
    set_pooling: str,
    mlp_hidden_dim: int,
    mlp_dropout: float,
    mlp_epochs: int,
    mlp_lr: float,
    mlp_weight_decay: float,
    mlp_patience: int,
    optimize_threshold: bool,
    threshold_metric: str,
    threshold_grid: Optional[np.ndarray],
    fixed_threshold: float,
    threshold_rows: Optional[List[Dict[str, object]]],
    require_all_classes_in_test_fold: bool,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    classes = sorted(set(labels.tolist()))
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(epochs, labels, groups)):
        logger.info(
            "%s fold=%d eeg_model=%s set_pooling=%s train_rows=%d test_rows=%d",
            name,
            int(fold_idx),
            eeg_model,
            set_pooling,
            int(train_idx.shape[0]),
            int(test_idx.shape[0]),
        )
        train_epochs = np.asarray(epochs[train_idx], dtype=np.float32)
        test_epochs = np.asarray(epochs[test_idx], dtype=np.float32)
        train_labels_rows = labels[train_idx].astype(object)
        test_labels_rows = labels[test_idx].astype(object)
        train_stims_rows = stim_ids[train_idx].astype(object)
        test_stims_rows = stim_ids[test_idx].astype(object)

        if eeg_model == "riemannfbts":
            train_row_features, test_row_features = _extract_riemann_fbts_features_train_test(
                train_epochs=train_epochs,
                test_epochs=test_epochs,
                fs_hz=fs_hz,
                cov_estimator=cov_estimator,
                metric=metric,
                filterbank_bands=filterbank_bands,
                pre_bandpass_low_hz=pre_bandpass_low_hz,
                pre_bandpass_high_hz=pre_bandpass_high_hz,
                notch_hz=notch_hz,
                notch_q=notch_q,
                train_channel_zscore=train_channel_zscore,
            )
        else:
            oversample_mode = _resolve_fbcsp_oversample_for_backend(
                backend=eeg_model,
                requested=fbcsp_oversample,
            )
            train_row_features, test_row_features = _extract_fbcsp_features_train_test(
                train_epochs=train_epochs,
                train_labels=train_labels_rows,
                test_epochs=test_epochs,
                fs_hz=fs_hz,
                filterbank_bands=filterbank_bands,
                n_components=fbcsp_n_components,
                fbcsp_oversample=oversample_mode,
                oversample_seed=seed + fold_idx,
                oversample_context=f"deepsets outer_fold={fold_idx} backend={eeg_model}",
            )

        train_bags = _build_stimulus_bags(
            row_features=train_row_features,
            row_labels=train_labels_rows,
            stim_ids=train_stims_rows,
            context=f"{name} fold={fold_idx} train bags",
        )
        test_bags = _build_stimulus_bags(
            row_features=test_row_features,
            row_labels=test_labels_rows,
            stim_ids=test_stims_rows,
            context=f"{name} fold={fold_idx} test bags",
        )
        _log_bag_statistics(model_name=name, fold_idx=fold_idx, split_name="train", bags=train_bags)
        _log_bag_statistics(model_name=name, fold_idx=fold_idx, split_name="test", bags=test_bags)

        y_train_stim = np.asarray([bag.label for bag in train_bags], dtype=object)
        y_test_stim = np.asarray([bag.label for bag in test_bags], dtype=object)
        train_stim_ids = np.asarray([bag.stim_id for bag in train_bags], dtype=object)
        if require_all_classes_in_test_fold:
            _assert_fold_has_all_classes(
                y_true=y_test_stim,
                classes=classes,
                fold_idx=fold_idx,
                model_name=name,
            )

        threshold_grid_local = (
            np.asarray(threshold_grid, dtype=np.float64)
            if threshold_grid is not None
            else np.round(np.linspace(0.10, 0.90, 17), 4).astype(np.float64)
        )
        fold_threshold = float(fixed_threshold)
        selected_metric = float("nan")
        if len(classes) == 2 and bool(optimize_threshold):
            unique_train_groups = np.unique(train_stim_ids)
            inner_splits = min(5, int(unique_train_groups.shape[0]))
            if inner_splits >= 2:
                oof_proba = np.zeros((len(train_bags), len(classes)), dtype=np.float32)
                oof_filled = np.zeros(len(train_bags), dtype=bool)
                rel_idx = np.arange(len(train_bags), dtype=np.int64)
                inner_splitter = GroupKFold(n_splits=inner_splits)
                for inner_fold_idx, (inner_train_rel, inner_val_rel) in enumerate(
                    inner_splitter.split(rel_idx, y_train_stim, train_stim_ids)
                ):
                    inner_train_bags = [train_bags[int(i)] for i in inner_train_rel.tolist()]
                    inner_val_bags = [train_bags[int(i)] for i in inner_val_rel.tolist()]
                    model_bundle = _train_deepsets_stimulus_model(
                        train_bags=inner_train_bags,
                        classes=classes,
                        set_pooling=set_pooling,
                        seed=seed + (fold_idx * 100) + inner_fold_idx,
                        class_weight=class_weight,
                        hidden_dim=int(mlp_hidden_dim),
                        dropout=float(mlp_dropout),
                        epochs=int(mlp_epochs),
                        lr=float(mlp_lr),
                        weight_decay=float(mlp_weight_decay),
                        patience=int(mlp_patience),
                        model_name=name,
                        fold_idx=fold_idx,
                    )
                    inner_proba, _ = _predict_deepsets_stimulus(
                        model_bundle=model_bundle,
                        bags=inner_val_bags,
                        threshold=float(fixed_threshold),
                    )
                    oof_proba[inner_val_rel] = inner_proba
                    oof_filled[inner_val_rel] = True
                if bool(np.all(oof_filled)):
                    fold_threshold, selected_metric = _select_binary_threshold(
                        proba=oof_proba,
                        y_true=y_train_stim.astype(object),
                        classes=classes,
                        threshold_grid=threshold_grid_local,
                        threshold_metric=threshold_metric,
                        fixed_threshold=float(fixed_threshold),
                    )

        model_bundle = _train_deepsets_stimulus_model(
            train_bags=train_bags,
            classes=classes,
            set_pooling=set_pooling,
            seed=seed + fold_idx,
            class_weight=class_weight,
            hidden_dim=int(mlp_hidden_dim),
            dropout=float(mlp_dropout),
            epochs=int(mlp_epochs),
            lr=float(mlp_lr),
            weight_decay=float(mlp_weight_decay),
            patience=int(mlp_patience),
            model_name=name,
            fold_idx=fold_idx,
        )
        proba, preds = _predict_deepsets_stimulus(
            model_bundle=model_bundle,
            bags=test_bags,
            threshold=float(fold_threshold),
        )
        if len(classes) == 2 and threshold_rows is not None:
            threshold_rows.append(
                {
                    "fold_id": int(fold_idx),
                    "model_name": str(name),
                    "selected_threshold": float(fold_threshold),
                    "inner_metric_best": float(selected_metric),
                    "threshold_metric": str(threshold_metric),
                }
            )
        logger.info(
            "%s fold=%d selected_threshold=%.4f (fixed=%.4f optimize=%s)",
            name,
            int(fold_idx),
            float(fold_threshold),
            float(fixed_threshold),
            bool(optimize_threshold),
        )

        acc = float(accuracy_score(y_test_stim, preds))
        macro = float(f1_score(y_test_stim, preds, average="macro", zero_division=0))
        balanced = float(balanced_accuracy_score(y_test_stim, preds))
        results.append(
            EvaluationResult(
                classifier=name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        report = classification_report(
            y_test_stim,
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        cm = confusion_matrix(y_test_stim, preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {fold_idx}")

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    return results


def _compute_stimulus_fold_outputs(
    *,
    model_name: str,
    fold_idx: int,
    output_dir: Path,
    classes: Sequence[str],
    stim_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Tuple[Dict[str, object], np.ndarray]:
    if stim_ids.shape[0] != y_true.shape[0]:
        raise ValueError(
            f"{model_name} fold={fold_idx}: stim_ids and y_true length mismatch "
            f"({stim_ids.shape[0]} vs {y_true.shape[0]})."
        )
    if y_proba.shape[0] != y_true.shape[0]:
        raise ValueError(
            f"{model_name} fold={fold_idx}: y_proba and y_true length mismatch "
            f"({y_proba.shape[0]} vs {y_true.shape[0]})."
        )
    if y_proba.ndim != 2 or y_proba.shape[1] != len(classes):
        raise ValueError(
            f"{model_name} fold={fold_idx}: y_proba shape must be (n_samples, {len(classes)}), "
            f"got {y_proba.shape}."
        )

    class_cols = [f"pred_prob_{str(label)}" for label in classes]
    frame = pd.DataFrame(
        {
            "stim_id": stim_ids.astype(object),
            "true_label": y_true.astype(object),
            "pred_label_row": y_pred.astype(object),
        }
    )
    for class_idx, class_name in enumerate(classes):
        frame[f"pred_prob_{str(class_name)}"] = y_proba[:, class_idx].astype(np.float32)

    stimulus_rows: List[Dict[str, object]] = []
    for stim_id, group in frame.groupby("stim_id", sort=True):
        true_values = sorted({str(value) for value in group["true_label"].astype(object)})
        if len(true_values) != 1:
            raise ValueError(
                f"{model_name} fold={fold_idx}: stim_id='{stim_id}' has conflicting true labels "
                f"after filtering: {true_values}"
            )
        prob_values = group[class_cols].to_numpy(dtype=np.float64).mean(axis=0)
        pred_idx = int(np.argmax(prob_values))
        row: Dict[str, object] = {
            "stim_id": stim_id,
            "true_label": true_values[0],
            "pred_label": str(classes[pred_idx]),
            "n_rows_aggregated": int(group.shape[0]),
        }
        for class_idx, class_name in enumerate(classes):
            row[f"pred_prob_{str(class_name)}"] = float(prob_values[class_idx])
        stimulus_rows.append(row)

    stimulus_df = pd.DataFrame(stimulus_rows).sort_values("stim_id").reset_index(drop=True)
    stim_pred_path = output_dir / f"stimulus_predictions_{model_name}_fold{fold_idx}.csv"
    stimulus_df.to_csv(stim_pred_path, index=False)

    y_true_stim = stimulus_df["true_label"].to_numpy(dtype=object)
    y_pred_stim = stimulus_df["pred_label"].to_numpy(dtype=object)

    report = classification_report(
        y_true_stim,
        y_pred_stim,
        labels=list(classes),
        output_dict=True,
        zero_division=0,
    )
    per_class_rows: List[Dict[str, object]] = []
    for label_name in classes:
        label_key = str(label_name)
        if label_key not in report:
            continue
        metrics_row = report[label_key]
        per_class_rows.append(
            {
                "classifier": model_name,
                "fold": int(fold_idx),
                "label": label_key,
                "precision": float(metrics_row.get("precision", 0.0)),
                "recall": float(metrics_row.get("recall", 0.0)),
                "f1": float(metrics_row.get("f1-score", 0.0)),
                "support": float(metrics_row.get("support", 0.0)),
            }
        )
    stim_per_class_path = output_dir / f"stimulus_per_class_report_{model_name}_fold{fold_idx}.csv"
    pd.DataFrame(per_class_rows).to_csv(stim_per_class_path, index=False)

    cm = confusion_matrix(y_true_stim, y_pred_stim, labels=list(classes))
    cm_path = output_dir / f"stimulus_confusion_matrix_{model_name}_fold{fold_idx}.png"
    _save_confusion_matrix(cm, list(classes), cm_path, title=f"{model_name} Stimulus Fold {fold_idx}")

    metrics_row = {
        "classifier": model_name,
        "fold": int(fold_idx),
        "n_stimuli": int(stimulus_df.shape[0]),
        "accuracy": float(accuracy_score(y_true_stim, y_pred_stim)),
        "macro_f1": float(f1_score(y_true_stim, y_pred_stim, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_stim, y_pred_stim)),
    }
    return metrics_row, cm


def _save_stimulus_metrics_artifacts(
    *,
    model_name: str,
    output_dir: Path,
    classes: Sequence[str],
    stimulus_metrics_rows: List[Dict[str, object]],
    stimulus_aggregate_cm: np.ndarray,
) -> None:
    if not stimulus_metrics_rows:
        return
    stimulus_metrics_path = output_dir / "stimulus_metrics.csv"
    pd.DataFrame(stimulus_metrics_rows).to_csv(stimulus_metrics_path, index=False)
    mean_cm_path = output_dir / f"stimulus_confusion_matrix_{model_name}_mean.png"
    _save_confusion_matrix(
        stimulus_aggregate_cm,
        list(classes),
        mean_cm_path,
        title=f"{model_name} Stimulus Mean",
    )


def _train_deep_fold(
    model_name: str,
    train_X: np.ndarray,
    train_y: np.ndarray,
    val_X: np.ndarray,
    val_y: np.ndarray,
    test_X: np.ndarray,
    test_y: np.ndarray,
    domain_labels: np.ndarray,
    val_domain_labels: np.ndarray,
    test_domain_labels: np.ndarray,
    output_dir: Path,
    fold_idx: int,
    max_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    use_dann: bool,
    dann_lambda: float,
    dann_hidden: int,
) -> Tuple[float, float]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    class EpochDataset(Dataset):
        def __init__(self, X: np.ndarray, y: np.ndarray, domains: np.ndarray) -> None:
            self.X = torch.tensor(X, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.long)
            self.domains = torch.tensor(domains, dtype=torch.long)

        def __len__(self) -> int:
            return self.X.shape[0]

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return self.X[idx], self.y[idx], self.domains[idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_channels = train_X.shape[1]
    n_samples = train_X.shape[2]
    n_classes = int(np.max(train_y)) + 1
    n_domains = int(np.max(domain_labels)) + 1

    model, used_braindecode = build_deep_model(
        model_name,
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=n_classes,
        use_dann=use_dann,
        dann_lambda=dann_lambda,
        dann_hidden=dann_hidden,
        num_domains=n_domains,
    )

    if use_dann and used_braindecode:
        raise ValueError("DANN requires custom backbone; braindecode model was selected")

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_loader = DataLoader(
        EpochDataset(train_X, train_y, domain_labels),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        EpochDataset(val_X, val_y, val_domain_labels),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    test_loader = DataLoader(
        EpochDataset(test_X, test_y, test_domain_labels),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    best_macro = -np.inf
    best_state: Optional[Dict[str, torch.Tensor]] = None
    epochs_without_improve = 0
    checkpoint_path = output_dir / f"best_{model_name}_fold{fold_idx}.pt"

    for epoch in range(max_epochs):
        model.train()
        for batch_X, batch_y, batch_domains in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            batch_domains = batch_domains.to(device)
            optimizer.zero_grad()
            if use_dann:
                label_logits, domain_logits = model(batch_X)
                label_loss = criterion(label_logits, batch_y)
                domain_loss = criterion(domain_logits, batch_domains)
                loss = label_loss + dann_lambda * domain_loss
            else:
                logits = model(batch_X)
                loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        if val_X.shape[0] == 0:
            continue

        model.eval()
        val_preds: List[int] = []
        val_true: List[int] = []
        with torch.no_grad():
            for batch_X, batch_y, _ in val_loader:
                batch_X = batch_X.to(device)
                logits = model(batch_X)
                if isinstance(logits, tuple):
                    logits = logits[0]
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().numpy().tolist())
                val_true.extend(batch_y.numpy().tolist())

        val_macro = f1_score(val_true, val_preds, average="macro", zero_division=0)
        if val_macro > best_macro:
            best_macro = val_macro
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
            torch.save(best_state, checkpoint_path)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                break

    if best_state is None:
        best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(best_state, checkpoint_path)

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    test_preds: List[int] = []
    test_true: List[int] = []
    with torch.no_grad():
        for batch_X, batch_y, _ in test_loader:
            batch_X = batch_X.to(device)
            logits = model(batch_X)
            if isinstance(logits, tuple):
                logits = logits[0]
            preds = torch.argmax(logits, dim=1)
            test_preds.extend(preds.cpu().numpy().tolist())
            test_true.extend(batch_y.numpy().tolist())

    acc = accuracy_score(test_true, test_preds)
    macro = f1_score(test_true, test_preds, average="macro", zero_division=0)
    return acc, macro


def _standardize_vector_split(
    train_X: np.ndarray,
    val_X: np.ndarray,
    test_X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = train_X.mean(axis=0, keepdims=True)
    std = train_X.std(axis=0, keepdims=True) + 1e-6
    train_std = (train_X - mean) / std
    val_std = (val_X - mean) / std
    test_std = (test_X - mean) / std
    return train_std.astype(np.float32), val_std.astype(np.float32), test_std.astype(np.float32)


def _train_fusion_fold(
    model_name: str,
    train_X_eeg: np.ndarray,
    train_X_pro: np.ndarray,
    train_y: np.ndarray,
    val_X_eeg: np.ndarray,
    val_X_pro: np.ndarray,
    val_y: np.ndarray,
    test_X_eeg: np.ndarray,
    test_X_pro: np.ndarray,
    test_y: np.ndarray,
    output_dir: Path,
    fold_idx: int,
    max_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
) -> Tuple[float, float, np.ndarray]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    class ModalDataset(Dataset):
        def __init__(self, X_eeg: np.ndarray, X_pro: np.ndarray, y: np.ndarray) -> None:
            self.X_eeg = torch.tensor(X_eeg, dtype=torch.float32)
            self.X_pro = torch.tensor(X_pro, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.long)

        def __len__(self) -> int:
            return self.y.shape[0]

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return self.X_eeg[idx], self.X_pro[idx], self.y[idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_classes = int(np.max(train_y)) + 1
    model = build_fusion_model(
        model_name=model_name,
        eeg_dim=train_X_eeg.shape[1],
        prosody_dim=train_X_pro.shape[1],
        n_classes=n_classes,
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_loader = DataLoader(
        ModalDataset(train_X_eeg, train_X_pro, train_y),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        ModalDataset(val_X_eeg, val_X_pro, val_y),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    test_loader = DataLoader(
        ModalDataset(test_X_eeg, test_X_pro, test_y),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    best_macro = -np.inf
    best_state: Optional[Dict[str, torch.Tensor]] = None
    epochs_without_improve = 0
    checkpoint_path = output_dir / f"best_{model_name}_fold{fold_idx}.pt"

    for _ in range(max_epochs):
        model.train()
        for batch_eeg, batch_pro, batch_y in train_loader:
            batch_eeg = batch_eeg.to(device)
            batch_pro = batch_pro.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_eeg, batch_pro)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        if val_y.shape[0] == 0:
            continue

        model.eval()
        val_preds: List[int] = []
        val_true: List[int] = []
        with torch.no_grad():
            for batch_eeg, batch_pro, batch_y in val_loader:
                batch_eeg = batch_eeg.to(device)
                batch_pro = batch_pro.to(device)
                logits = model(batch_eeg, batch_pro)
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().numpy().tolist())
                val_true.extend(batch_y.numpy().tolist())

        val_macro = f1_score(val_true, val_preds, average="macro", zero_division=0)
        if val_macro > best_macro:
            best_macro = val_macro
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
            torch.save(best_state, checkpoint_path)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                break

    if best_state is None:
        best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(best_state, checkpoint_path)

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    test_preds: List[int] = []
    test_true: List[int] = []
    with torch.no_grad():
        for batch_eeg, batch_pro, batch_y in test_loader:
            batch_eeg = batch_eeg.to(device)
            batch_pro = batch_pro.to(device)
            logits = model(batch_eeg, batch_pro)
            preds = torch.argmax(logits, dim=1)
            test_preds.extend(preds.cpu().numpy().tolist())
            test_true.extend(batch_y.numpy().tolist())

    acc = accuracy_score(test_true, test_preds)
    macro = f1_score(test_true, test_preds, average="macro", zero_division=0)
    return acc, macro, np.asarray(test_preds, dtype=np.int64)


def _fit_predict_prosody_logreg_proba(
    *,
    train_X: np.ndarray,
    train_y: np.ndarray,
    test_X: np.ndarray,
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
) -> Tuple[np.ndarray, np.ndarray]:
    estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            multi_class="auto",
            random_state=seed,
            class_weight=class_weight,
        ),
    )
    estimator.fit(train_X, train_y.astype(object))
    proba = _predict_proba_aligned(estimator, test_X, classes=classes)
    preds = _pred_from_proba(proba, classes=classes)
    return proba.astype(np.float32), preds.astype(object)


def _build_riemann_stimulus_artifacts(
    *,
    name: str,
    fold_idx: int,
    train_epochs: np.ndarray,
    train_labels_rows: np.ndarray,
    train_stims_rows: np.ndarray,
    test_epochs: np.ndarray,
    test_labels_rows: np.ndarray,
    test_stims_rows: np.ndarray,
    fs_hz: float,
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
) -> _RiemannStimulusArtifacts:
    train_row_features, test_row_features = _extract_riemann_fbts_features_train_test(
        train_epochs=train_epochs,
        test_epochs=test_epochs,
        fs_hz=fs_hz,
        cov_estimator=cov_estimator,
        metric=metric,
        filterbank_bands=filterbank_bands,
        pre_bandpass_low_hz=pre_bandpass_low_hz,
        pre_bandpass_high_hz=pre_bandpass_high_hz,
        notch_hz=notch_hz,
        notch_q=notch_q,
        train_channel_zscore=train_channel_zscore,
    )

    train_bags = _build_stimulus_bags(
        row_features=train_row_features,
        row_labels=train_labels_rows.astype(object),
        stim_ids=train_stims_rows.astype(object),
        context=f"{name} fold={int(fold_idx)} train bags",
    )
    test_bags = _build_stimulus_bags(
        row_features=test_row_features,
        row_labels=test_labels_rows.astype(object),
        stim_ids=test_stims_rows.astype(object),
        context=f"{name} fold={int(fold_idx)} test bags",
    )
    _log_bag_statistics(
        model_name=name,
        fold_idx=int(fold_idx),
        split_name="train",
        bags=train_bags,
    )
    _log_bag_statistics(
        model_name=name,
        fold_idx=int(fold_idx),
        split_name="test",
        bags=test_bags,
    )
    train_X_stim, _ = _pool_stimulus_bags(
        bags=train_bags,
        pooling="mean",
        trim_ratio=0.0,
        model_name=name,
        fold_idx=int(fold_idx),
        split_name="train",
    )
    test_X_stim, _ = _pool_stimulus_bags(
        bags=test_bags,
        pooling="mean",
        trim_ratio=0.0,
        model_name=name,
        fold_idx=int(fold_idx),
        split_name="test",
    )
    return _RiemannStimulusArtifacts(
        train_X_stim=np.asarray(train_X_stim, dtype=np.float32),
        test_X_stim=np.asarray(test_X_stim, dtype=np.float32),
        y_train_stim=np.asarray([bag.label for bag in train_bags], dtype=object),
        y_test_stim=np.asarray([bag.label for bag in test_bags], dtype=object),
        train_stim_ids=np.asarray([bag.stim_id for bag in train_bags], dtype=object),
        test_stim_ids=np.asarray([bag.stim_id for bag in test_bags], dtype=object),
        train_bags=train_bags,
        test_bags=test_bags,
    )


def _fit_predict_eeg_stimulus_linear_proba(
    *,
    train_X_stim: np.ndarray,
    train_y_stim: np.ndarray,
    train_stim_ids: np.ndarray,
    test_X_stim: np.ndarray,
    classes: Sequence[str],
    seed: int,
    class_weight: Optional[str],
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    return _fit_predict_stimulus_classifier_proba(
        stim_classifier="linear",
        stim_enhancer="none",
        stim_head_type="mlp",
        eeg_model="riemannfbts",
        train_X_stim=train_X_stim.astype(np.float32),
        train_y_stim=train_y_stim.astype(object),
        train_groups=train_stim_ids.astype(object),
        test_X_stim=test_X_stim.astype(np.float32),
        classes=classes,
        seed=int(seed),
        class_weight=class_weight,
        fixed_threshold=float(threshold),
        mlp_hidden_dim=64,
        fbcsp_bottleneck_dim=32,
        mlp_dropout=0.2,
        mlp_epochs=60,
        mlp_lr=1e-3,
        mlp_weight_decay=1e-4,
        mlp_patience=10,
        loss_type="ce",
        class_balance="none",
        focal_gamma=2.0,
        enhancer_hidden_dim=32,
        enhancer_dropout=0.1,
        model_name="fusion_eeg_stim_linear",
        fold_idx=0,
    )


def _safe_logit(prob: np.ndarray) -> np.ndarray:
    clipped = np.clip(prob.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).astype(np.float32)


def _compose_binary_proba_from_positive(
    *,
    positive_proba: np.ndarray,
    classes: Sequence[str],
) -> np.ndarray:
    class_names = [str(value) for value in classes]
    if len(class_names) != 2:
        raise ValueError("_compose_binary_proba_from_positive requires exactly 2 classes")
    positive_label = _resolve_binary_positive_label(class_names)
    positive_idx = class_names.index(positive_label)
    negative_idx = 1 - positive_idx
    prob_pos = np.clip(positive_proba.astype(np.float32), 0.0, 1.0)
    out = np.zeros((prob_pos.shape[0], 2), dtype=np.float32)
    out[:, positive_idx] = prob_pos
    out[:, negative_idx] = 1.0 - prob_pos
    return out


def _build_gate_feature_matrix(
    *,
    prosody_proba: np.ndarray,
    eeg_proba: np.ndarray,
) -> np.ndarray:
    prosody_feats = _prosody_gate_features(prosody_proba.astype(np.float32))
    eeg_max = np.max(eeg_proba.astype(np.float32), axis=1, keepdims=True)
    delta_conf = np.abs(
        np.max(prosody_proba.astype(np.float32), axis=1, keepdims=True) - eeg_max
    ).astype(np.float32)
    return np.concatenate([prosody_feats, eeg_max, delta_conf], axis=1).astype(np.float32)


def _bags_to_padded_sequences(
    *,
    bags: Sequence[_StimulusBag],
    ordered_stim_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    bag_map: Dict[str, np.ndarray] = {str(bag.stim_id): np.asarray(bag.features, dtype=np.float32) for bag in bags}
    if ordered_stim_ids.shape[0] == 0:
        return np.zeros((0, 1, 1), dtype=np.float32), np.zeros(0, dtype=np.int64)
    missing = [str(stim) for stim in ordered_stim_ids.tolist() if str(stim) not in bag_map]
    if missing:
        raise ValueError(f"Missing bags for stimuli: {missing[:10]}")
    lengths = np.asarray([bag_map[str(stim)].shape[0] for stim in ordered_stim_ids.tolist()], dtype=np.int64)
    feat_dim = int(bag_map[str(ordered_stim_ids[0])].shape[1])
    max_len = int(max(1, lengths.max()))
    seq = np.zeros((ordered_stim_ids.shape[0], max_len, feat_dim), dtype=np.float32)
    for row_idx, stim in enumerate(ordered_stim_ids.tolist()):
        values = bag_map[str(stim)]
        seq[row_idx, : values.shape[0], :] = values
    return seq, lengths


def _train_predict_residual_gate_fusion(
    *,
    train_gate: np.ndarray,
    train_prosody_logit: np.ndarray,
    train_delta_eeg: np.ndarray,
    train_target_binary: np.ndarray,
    train_groups: np.ndarray,
    test_gate: np.ndarray,
    test_prosody_logit: np.ndarray,
    test_delta_eeg: np.ndarray,
    classes: Sequence[str],
    seed: int,
    hidden_dim: int,
    dropout: float,
    zero_init: bool,
    max_epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    model_name: str,
    fold_idx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import torch
        from torch import nn
    except Exception as exc:
        raise ImportError(
            "Fusion model residual_gate requires torch. Install PyTorch to enable this baseline."
        ) from exc

    class _ResidualGateNet(nn.Module):
        def __init__(self, in_dim: int, hidden: int, drop: float, use_zero_init: bool) -> None:
            super().__init__()
            self.fc1 = nn.Linear(in_dim, hidden)
            self.fc2 = nn.Linear(hidden, 1)
            self.drop = nn.Dropout(drop)
            if use_zero_init:
                nn.init.zeros_(self.fc2.weight)
                nn.init.constant_(self.fc2.bias, -6.0)

        def forward(
            self,
            gate_x: "torch.Tensor",
            prosody_logit: "torch.Tensor",
            delta_eeg: "torch.Tensor",
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
            hidden = torch.relu(self.fc1(gate_x))
            hidden = self.drop(hidden)
            alpha = torch.sigmoid(self.fc2(hidden)).squeeze(1)
            final_logit = prosody_logit + (alpha * delta_eeg)
            return final_logit, alpha

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = _ResidualGateNet(
        in_dim=int(train_gate.shape[1]),
        hidden=int(hidden_dim),
        drop=float(dropout),
        use_zero_init=bool(zero_init),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    criterion = nn.BCEWithLogitsLoss()

    n_train = int(train_target_binary.shape[0])
    full_idx = np.arange(n_train, dtype=np.int64)
    train_fit_idx, val_idx = _train_val_split(
        train_idx=full_idx,
        groups=train_groups.astype(object),
        seed=int(seed),
        val_fraction=0.2,
    )
    if train_fit_idx.size == 0:
        train_fit_idx = full_idx.copy()
        val_idx = np.array([], dtype=np.int64)

    gate_train_t = torch.from_numpy(train_gate.astype(np.float32)).to(device)
    pro_logit_train_t = torch.from_numpy(train_prosody_logit.astype(np.float32)).to(device)
    delta_train_t = torch.from_numpy(train_delta_eeg.astype(np.float32)).to(device)
    y_train_t = torch.from_numpy(train_target_binary.astype(np.float32)).to(device)

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_loss = float("inf")
    epochs_no_improve = 0
    final_epoch = 0
    early_stopped = False

    for epoch in range(1, int(max_epochs) + 1):
        final_epoch = int(epoch)
        model.train()
        optimizer.zero_grad()
        logits_fit, _ = model(
            gate_train_t[train_fit_idx],
            pro_logit_train_t[train_fit_idx],
            delta_train_t[train_fit_idx],
        )
        train_loss = criterion(logits_fit, y_train_t[train_fit_idx])
        train_loss.backward()
        optimizer.step()

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                logits_val, _ = model(
                    gate_train_t[val_idx],
                    pro_logit_train_t[val_idx],
                    delta_train_t[val_idx],
                )
                val_loss = float(criterion(logits_val, y_train_t[val_idx]).item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(max_epochs):
            logger.info(
                "%s fold=%d residual_gate epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                int(epoch),
                int(max_epochs),
                float(train_loss.item()),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )

        if val_idx.size > 0 and epochs_no_improve >= int(patience):
            early_stopped = True
            logger.info(
                "%s fold=%d residual_gate early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                int(epoch),
                float(best_val_loss),
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info(
        "%s fold=%d residual_gate training complete final_epoch=%d early_stopped=%s best_val_loss=%s",
        model_name,
        int(fold_idx),
        int(final_epoch),
        bool(early_stopped),
        f"{best_val_loss:.6f}" if np.isfinite(best_val_loss) else "nan",
    )

    model.eval()
    with torch.no_grad():
        train_logits, _ = model(gate_train_t, pro_logit_train_t, delta_train_t)
        gate_test_t = torch.from_numpy(test_gate.astype(np.float32)).to(device)
        pro_logit_test_t = torch.from_numpy(test_prosody_logit.astype(np.float32)).to(device)
        delta_test_t = torch.from_numpy(test_delta_eeg.astype(np.float32)).to(device)
        test_logits, test_alpha = model(gate_test_t, pro_logit_test_t, delta_test_t)
        train_prob_pos = torch.sigmoid(train_logits).cpu().numpy().astype(np.float32)
        test_prob_pos = torch.sigmoid(test_logits).cpu().numpy().astype(np.float32)
        alpha_test = test_alpha.cpu().numpy().astype(np.float32)

    return (
        _compose_binary_proba_from_positive(positive_proba=test_prob_pos, classes=classes),
        alpha_test,
        _compose_binary_proba_from_positive(positive_proba=train_prob_pos, classes=classes),
    )


def _train_predict_token_transformer_fusion(
    *,
    train_prosody_token: np.ndarray,
    train_eeg_token: np.ndarray,
    train_uncertainty_token: np.ndarray,
    train_prosody_logit: np.ndarray,
    train_target_binary: np.ndarray,
    train_groups: np.ndarray,
    test_prosody_token: np.ndarray,
    test_eeg_token: np.ndarray,
    test_uncertainty_token: np.ndarray,
    test_prosody_logit: np.ndarray,
    classes: Sequence[str],
    seed: int,
    hidden_dim: int,
    n_heads: int,
    n_layers: int,
    dropout: float,
    max_epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    gate_zero_init: bool,
    model_name: str,
    fold_idx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import torch
        from torch import nn
    except Exception as exc:
        raise ImportError(
            "Fusion model token_transformer requires torch. Install PyTorch to enable this baseline."
        ) from exc

    if int(hidden_dim) % int(n_heads) != 0:
        raise ValueError("--transformer-hidden-dim must be divisible by --transformer-heads")

    class _TokenTransformerCorrector(nn.Module):
        def __init__(
            self,
            prosody_dim: int,
            eeg_dim: int,
            uncertainty_dim: int,
            hidden: int,
            heads: int,
            layers: int,
            drop: float,
            zero_init: bool,
        ) -> None:
            super().__init__()
            self.pros_proj = nn.Linear(prosody_dim, hidden)
            self.eeg_proj = nn.Linear(eeg_dim, hidden)
            self.unc_proj = nn.Linear(uncertainty_dim, hidden)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=heads,
                dim_feedforward=max(hidden * 2, 16),
                dropout=drop,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
            self.norm = nn.LayerNorm(hidden)
            self.correction_head = nn.Linear(hidden, 1)
            self.alpha_head = nn.Linear(hidden, 1)
            if zero_init:
                nn.init.zeros_(self.correction_head.weight)
                nn.init.zeros_(self.correction_head.bias)
                nn.init.zeros_(self.alpha_head.weight)
                nn.init.constant_(self.alpha_head.bias, -6.0)

        def forward(
            self,
            prosody_token: "torch.Tensor",
            eeg_token: "torch.Tensor",
            uncertainty_token: "torch.Tensor",
            prosody_logit: "torch.Tensor",
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
            tokens = torch.stack(
                [
                    self.pros_proj(prosody_token),
                    self.eeg_proj(eeg_token),
                    self.unc_proj(uncertainty_token),
                ],
                dim=1,
            )
            encoded = self.encoder(tokens)
            pooled = self.norm(encoded.mean(dim=1))
            correction = self.correction_head(pooled).squeeze(1)
            alpha = torch.sigmoid(self.alpha_head(pooled)).squeeze(1)
            final_logit = prosody_logit + (alpha * correction)
            return final_logit, alpha

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _TokenTransformerCorrector(
        prosody_dim=int(train_prosody_token.shape[1]),
        eeg_dim=int(train_eeg_token.shape[1]),
        uncertainty_dim=int(train_uncertainty_token.shape[1]),
        hidden=int(hidden_dim),
        heads=int(n_heads),
        layers=int(n_layers),
        drop=float(dropout),
        zero_init=bool(gate_zero_init),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    criterion = nn.BCEWithLogitsLoss()

    n_train = int(train_target_binary.shape[0])
    full_idx = np.arange(n_train, dtype=np.int64)
    train_fit_idx, val_idx = _train_val_split(
        train_idx=full_idx,
        groups=train_groups.astype(object),
        seed=int(seed),
        val_fraction=0.2,
    )
    if train_fit_idx.size == 0:
        train_fit_idx = full_idx.copy()
        val_idx = np.array([], dtype=np.int64)

    pro_tok_train_t = torch.from_numpy(train_prosody_token.astype(np.float32)).to(device)
    eeg_tok_train_t = torch.from_numpy(train_eeg_token.astype(np.float32)).to(device)
    unc_tok_train_t = torch.from_numpy(train_uncertainty_token.astype(np.float32)).to(device)
    pro_logit_train_t = torch.from_numpy(train_prosody_logit.astype(np.float32)).to(device)
    y_train_t = torch.from_numpy(train_target_binary.astype(np.float32)).to(device)

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_loss = float("inf")
    epochs_no_improve = 0
    final_epoch = 0
    early_stopped = False

    for epoch in range(1, int(max_epochs) + 1):
        final_epoch = int(epoch)
        model.train()
        optimizer.zero_grad()
        logits_fit, _ = model(
            pro_tok_train_t[train_fit_idx],
            eeg_tok_train_t[train_fit_idx],
            unc_tok_train_t[train_fit_idx],
            pro_logit_train_t[train_fit_idx],
        )
        train_loss = criterion(logits_fit, y_train_t[train_fit_idx])
        train_loss.backward()
        optimizer.step()

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                logits_val, _ = model(
                    pro_tok_train_t[val_idx],
                    eeg_tok_train_t[val_idx],
                    unc_tok_train_t[val_idx],
                    pro_logit_train_t[val_idx],
                )
                val_loss = float(criterion(logits_val, y_train_t[val_idx]).item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(max_epochs):
            logger.info(
                "%s fold=%d token_transformer epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                int(epoch),
                int(max_epochs),
                float(train_loss.item()),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )

        if val_idx.size > 0 and epochs_no_improve >= int(patience):
            early_stopped = True
            logger.info(
                "%s fold=%d token_transformer early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                int(epoch),
                float(best_val_loss),
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info(
        "%s fold=%d token_transformer training complete final_epoch=%d early_stopped=%s best_val_loss=%s",
        model_name,
        int(fold_idx),
        int(final_epoch),
        bool(early_stopped),
        f"{best_val_loss:.6f}" if np.isfinite(best_val_loss) else "nan",
    )

    model.eval()
    with torch.no_grad():
        train_logits, _ = model(
            pro_tok_train_t,
            eeg_tok_train_t,
            unc_tok_train_t,
            pro_logit_train_t,
        )
        test_logits, test_alpha = model(
            torch.from_numpy(test_prosody_token.astype(np.float32)).to(device),
            torch.from_numpy(test_eeg_token.astype(np.float32)).to(device),
            torch.from_numpy(test_uncertainty_token.astype(np.float32)).to(device),
            torch.from_numpy(test_prosody_logit.astype(np.float32)).to(device),
        )
        train_prob_pos = torch.sigmoid(train_logits).cpu().numpy().astype(np.float32)
        test_prob_pos = torch.sigmoid(test_logits).cpu().numpy().astype(np.float32)
        alpha_test = test_alpha.cpu().numpy().astype(np.float32)

    return (
        _compose_binary_proba_from_positive(positive_proba=test_prob_pos, classes=classes),
        alpha_test,
        _compose_binary_proba_from_positive(positive_proba=train_prob_pos, classes=classes),
    )


def _train_predict_crnn_residual_fusion(
    *,
    train_sequences: np.ndarray,
    train_lengths: np.ndarray,
    train_gate: np.ndarray,
    train_prosody_logit: np.ndarray,
    train_target_binary: np.ndarray,
    train_groups: np.ndarray,
    test_sequences: np.ndarray,
    test_lengths: np.ndarray,
    test_gate: np.ndarray,
    test_prosody_logit: np.ndarray,
    classes: Sequence[str],
    seed: int,
    hidden_dim: int,
    dropout: float,
    gate_hidden_dim: int,
    gate_zero_init: bool,
    max_epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    model_name: str,
    fold_idx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import torch
        from torch import nn
        from torch.nn.utils.rnn import pack_padded_sequence
    except Exception as exc:
        raise ImportError(
            "Fusion model crnn_residual requires torch. Install PyTorch to enable this baseline."
        ) from exc

    class _CRNNResidualNet(nn.Module):
        def __init__(
            self,
            seq_dim: int,
            hidden: int,
            gate_dim: int,
            gate_hidden: int,
            drop: float,
            zero_init: bool,
        ) -> None:
            super().__init__()
            self.conv = nn.Conv1d(seq_dim, hidden, kernel_size=3, padding=1)
            self.drop = nn.Dropout(drop)
            self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
            self.delta_head = nn.Linear(hidden, 1)
            self.gate_fc1 = nn.Linear(gate_dim, gate_hidden)
            self.gate_fc2 = nn.Linear(gate_hidden, 1)
            if zero_init:
                nn.init.zeros_(self.gate_fc2.weight)
                nn.init.constant_(self.gate_fc2.bias, -6.0)

        def forward(
            self,
            seq_x: "torch.Tensor",
            seq_lengths: "torch.Tensor",
            gate_x: "torch.Tensor",
            prosody_logit: "torch.Tensor",
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
            conv_in = seq_x.transpose(1, 2)
            conv_out = torch.relu(self.conv(conv_in)).transpose(1, 2)
            conv_out = self.drop(conv_out)
            packed = pack_padded_sequence(
                conv_out,
                lengths=seq_lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, hidden = self.gru(packed)
            eeg_emb = hidden[-1]
            delta = self.delta_head(eeg_emb).squeeze(1)
            gate_hidden = self.drop(torch.relu(self.gate_fc1(gate_x)))
            alpha = torch.sigmoid(self.gate_fc2(gate_hidden)).squeeze(1)
            final_logit = prosody_logit + (alpha * delta)
            return final_logit, alpha

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _CRNNResidualNet(
        seq_dim=int(train_sequences.shape[2]),
        hidden=int(hidden_dim),
        gate_dim=int(train_gate.shape[1]),
        gate_hidden=int(gate_hidden_dim),
        drop=float(dropout),
        zero_init=bool(gate_zero_init),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    criterion = nn.BCEWithLogitsLoss()

    n_train = int(train_target_binary.shape[0])
    full_idx = np.arange(n_train, dtype=np.int64)
    train_fit_idx, val_idx = _train_val_split(
        train_idx=full_idx,
        groups=train_groups.astype(object),
        seed=int(seed),
        val_fraction=0.2,
    )
    if train_fit_idx.size == 0:
        train_fit_idx = full_idx.copy()
        val_idx = np.array([], dtype=np.int64)

    seq_train_t = torch.from_numpy(train_sequences.astype(np.float32)).to(device)
    len_train_t = torch.from_numpy(train_lengths.astype(np.int64)).to(device)
    gate_train_t = torch.from_numpy(train_gate.astype(np.float32)).to(device)
    pro_logit_train_t = torch.from_numpy(train_prosody_logit.astype(np.float32)).to(device)
    y_train_t = torch.from_numpy(train_target_binary.astype(np.float32)).to(device)

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_loss = float("inf")
    epochs_no_improve = 0
    final_epoch = 0
    early_stopped = False

    for epoch in range(1, int(max_epochs) + 1):
        final_epoch = int(epoch)
        model.train()
        optimizer.zero_grad()
        logits_fit, _ = model(
            seq_train_t[train_fit_idx],
            len_train_t[train_fit_idx],
            gate_train_t[train_fit_idx],
            pro_logit_train_t[train_fit_idx],
        )
        train_loss = criterion(logits_fit, y_train_t[train_fit_idx])
        train_loss.backward()
        optimizer.step()

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                logits_val, _ = model(
                    seq_train_t[val_idx],
                    len_train_t[val_idx],
                    gate_train_t[val_idx],
                    pro_logit_train_t[val_idx],
                )
                val_loss = float(criterion(logits_val, y_train_t[val_idx]).item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(max_epochs):
            logger.info(
                "%s fold=%d crnn_residual epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                int(epoch),
                int(max_epochs),
                float(train_loss.item()),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )

        if val_idx.size > 0 and epochs_no_improve >= int(patience):
            early_stopped = True
            logger.info(
                "%s fold=%d crnn_residual early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                int(epoch),
                float(best_val_loss),
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info(
        "%s fold=%d crnn_residual training complete final_epoch=%d early_stopped=%s best_val_loss=%s",
        model_name,
        int(fold_idx),
        int(final_epoch),
        bool(early_stopped),
        f"{best_val_loss:.6f}" if np.isfinite(best_val_loss) else "nan",
    )

    model.eval()
    with torch.no_grad():
        train_logits, _ = model(seq_train_t, len_train_t, gate_train_t, pro_logit_train_t)
        test_logits, test_alpha = model(
            torch.from_numpy(test_sequences.astype(np.float32)).to(device),
            torch.from_numpy(test_lengths.astype(np.int64)).to(device),
            torch.from_numpy(test_gate.astype(np.float32)).to(device),
            torch.from_numpy(test_prosody_logit.astype(np.float32)).to(device),
        )
        train_prob_pos = torch.sigmoid(train_logits).cpu().numpy().astype(np.float32)
        test_prob_pos = torch.sigmoid(test_logits).cpu().numpy().astype(np.float32)
        alpha_test = test_alpha.cpu().numpy().astype(np.float32)

    return (
        _compose_binary_proba_from_positive(positive_proba=test_prob_pos, classes=classes),
        alpha_test,
        _compose_binary_proba_from_positive(positive_proba=train_prob_pos, classes=classes),
    )


def _train_predict_token_transformer_crnn_fusion(
    *,
    train_sequences: np.ndarray,
    train_lengths: np.ndarray,
    train_prosody_token: np.ndarray,
    train_uncertainty_token: np.ndarray,
    train_prosody_logit: np.ndarray,
    train_target_binary: np.ndarray,
    train_groups: np.ndarray,
    test_sequences: np.ndarray,
    test_lengths: np.ndarray,
    test_prosody_token: np.ndarray,
    test_uncertainty_token: np.ndarray,
    test_prosody_logit: np.ndarray,
    classes: Sequence[str],
    seed: int,
    crnn_hidden_dim: int,
    transformer_hidden_dim: int,
    transformer_heads: int,
    transformer_layers: int,
    dropout: float,
    gate_zero_init: bool,
    max_epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    model_name: str,
    fold_idx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import torch
        from torch import nn
        from torch.nn.utils.rnn import pack_padded_sequence
    except Exception as exc:
        raise ImportError(
            "Fusion model token_transformer_crnn requires torch. Install PyTorch to enable this baseline."
        ) from exc

    if int(transformer_hidden_dim) % int(transformer_heads) != 0:
        raise ValueError("--transformer-hidden-dim must be divisible by --transformer-heads")

    class _TokenTransformerCRNNCorrector(nn.Module):
        def __init__(
            self,
            seq_dim: int,
            prosody_dim: int,
            uncertainty_dim: int,
            crnn_hidden: int,
            tf_hidden: int,
            tf_heads: int,
            tf_layers: int,
            drop: float,
            zero_init: bool,
        ) -> None:
            super().__init__()
            self.conv = nn.Conv1d(seq_dim, crnn_hidden, kernel_size=3, padding=1)
            self.gru = nn.GRU(crnn_hidden, crnn_hidden, num_layers=1, batch_first=True)
            self.drop = nn.Dropout(drop)

            self.pros_proj = nn.Linear(prosody_dim, tf_hidden)
            self.eeg_proj = nn.Linear(crnn_hidden, tf_hidden)
            self.unc_proj = nn.Linear(uncertainty_dim, tf_hidden)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=tf_hidden,
                nhead=tf_heads,
                dim_feedforward=max(tf_hidden * 2, 16),
                dropout=drop,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=tf_layers)
            self.norm = nn.LayerNorm(tf_hidden)
            self.correction_head = nn.Linear(tf_hidden, 1)
            self.alpha_head = nn.Linear(tf_hidden, 1)
            if zero_init:
                nn.init.zeros_(self.correction_head.weight)
                nn.init.zeros_(self.correction_head.bias)
                nn.init.zeros_(self.alpha_head.weight)
                nn.init.constant_(self.alpha_head.bias, -6.0)

        def forward(
            self,
            seq_x: "torch.Tensor",
            seq_lengths: "torch.Tensor",
            prosody_token: "torch.Tensor",
            uncertainty_token: "torch.Tensor",
            prosody_logit: "torch.Tensor",
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
            conv_in = seq_x.transpose(1, 2)
            conv_out = torch.relu(self.conv(conv_in)).transpose(1, 2)
            conv_out = self.drop(conv_out)
            packed = pack_padded_sequence(
                conv_out,
                lengths=seq_lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, hidden = self.gru(packed)
            eeg_emb = hidden[-1]

            tokens = torch.stack(
                [
                    self.pros_proj(prosody_token),
                    self.eeg_proj(eeg_emb),
                    self.unc_proj(uncertainty_token),
                ],
                dim=1,
            )
            encoded = self.encoder(tokens)
            pooled = self.norm(encoded.mean(dim=1))
            correction = self.correction_head(pooled).squeeze(1)
            alpha = torch.sigmoid(self.alpha_head(pooled)).squeeze(1)
            final_logit = prosody_logit + (alpha * correction)
            return final_logit, alpha

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _TokenTransformerCRNNCorrector(
        seq_dim=int(train_sequences.shape[2]),
        prosody_dim=int(train_prosody_token.shape[1]),
        uncertainty_dim=int(train_uncertainty_token.shape[1]),
        crnn_hidden=int(crnn_hidden_dim),
        tf_hidden=int(transformer_hidden_dim),
        tf_heads=int(transformer_heads),
        tf_layers=int(transformer_layers),
        drop=float(dropout),
        zero_init=bool(gate_zero_init),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    criterion = nn.BCEWithLogitsLoss()

    n_train = int(train_target_binary.shape[0])
    full_idx = np.arange(n_train, dtype=np.int64)
    train_fit_idx, val_idx = _train_val_split(
        train_idx=full_idx,
        groups=train_groups.astype(object),
        seed=int(seed),
        val_fraction=0.2,
    )
    if train_fit_idx.size == 0:
        train_fit_idx = full_idx.copy()
        val_idx = np.array([], dtype=np.int64)

    seq_train_t = torch.from_numpy(train_sequences.astype(np.float32)).to(device)
    len_train_t = torch.from_numpy(train_lengths.astype(np.int64)).to(device)
    pro_tok_train_t = torch.from_numpy(train_prosody_token.astype(np.float32)).to(device)
    unc_tok_train_t = torch.from_numpy(train_uncertainty_token.astype(np.float32)).to(device)
    pro_logit_train_t = torch.from_numpy(train_prosody_logit.astype(np.float32)).to(device)
    y_train_t = torch.from_numpy(train_target_binary.astype(np.float32)).to(device)

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_loss = float("inf")
    epochs_no_improve = 0
    final_epoch = 0
    early_stopped = False

    for epoch in range(1, int(max_epochs) + 1):
        final_epoch = int(epoch)
        model.train()
        optimizer.zero_grad()
        logits_fit, _ = model(
            seq_train_t[train_fit_idx],
            len_train_t[train_fit_idx],
            pro_tok_train_t[train_fit_idx],
            unc_tok_train_t[train_fit_idx],
            pro_logit_train_t[train_fit_idx],
        )
        train_loss = criterion(logits_fit, y_train_t[train_fit_idx])
        train_loss.backward()
        optimizer.step()

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                logits_val, _ = model(
                    seq_train_t[val_idx],
                    len_train_t[val_idx],
                    pro_tok_train_t[val_idx],
                    unc_tok_train_t[val_idx],
                    pro_logit_train_t[val_idx],
                )
                val_loss = float(criterion(logits_val, y_train_t[val_idx]).item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(max_epochs):
            logger.info(
                "%s fold=%d token_transformer_crnn epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                int(epoch),
                int(max_epochs),
                float(train_loss.item()),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )

        if val_idx.size > 0 and epochs_no_improve >= int(patience):
            early_stopped = True
            logger.info(
                "%s fold=%d token_transformer_crnn early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                int(epoch),
                float(best_val_loss),
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info(
        "%s fold=%d token_transformer_crnn training complete final_epoch=%d early_stopped=%s best_val_loss=%s",
        model_name,
        int(fold_idx),
        int(final_epoch),
        bool(early_stopped),
        f"{best_val_loss:.6f}" if np.isfinite(best_val_loss) else "nan",
    )

    model.eval()
    with torch.no_grad():
        train_logits, _ = model(
            seq_train_t,
            len_train_t,
            pro_tok_train_t,
            unc_tok_train_t,
            pro_logit_train_t,
        )
        test_logits, test_alpha = model(
            torch.from_numpy(test_sequences.astype(np.float32)).to(device),
            torch.from_numpy(test_lengths.astype(np.int64)).to(device),
            torch.from_numpy(test_prosody_token.astype(np.float32)).to(device),
            torch.from_numpy(test_uncertainty_token.astype(np.float32)).to(device),
            torch.from_numpy(test_prosody_logit.astype(np.float32)).to(device),
        )
        train_prob_pos = torch.sigmoid(train_logits).cpu().numpy().astype(np.float32)
        test_prob_pos = torch.sigmoid(test_logits).cpu().numpy().astype(np.float32)
        alpha_test = test_alpha.cpu().numpy().astype(np.float32)

    return (
        _compose_binary_proba_from_positive(positive_proba=test_prob_pos, classes=classes),
        alpha_test,
        _compose_binary_proba_from_positive(positive_proba=train_prob_pos, classes=classes),
    )


def _train_predict_wrong_detector(
    *,
    train_X: np.ndarray,
    train_y_wrong: np.ndarray,
    train_groups: np.ndarray,
    test_X: np.ndarray,
    seed: int,
    hidden_dim: int,
    max_epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    model_name: str,
    fold_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if np.unique(train_y_wrong.astype(np.int64)).shape[0] < 2:
        constant_value = float(np.mean(train_y_wrong.astype(np.float32))) if train_y_wrong.size else 0.0
        logger.info(
            "%s fold=%d two_stage detector uses constant score=%.4f (single OOF class).",
            model_name,
            int(fold_idx),
            constant_value,
        )
        train_prob = np.full(train_y_wrong.shape[0], constant_value, dtype=np.float32)
        test_prob = np.full(test_X.shape[0], constant_value, dtype=np.float32)
        return train_prob, test_prob

    try:
        import torch
        from torch import nn
    except Exception as exc:
        raise ImportError(
            "two_stage_gate detector requires torch. Install PyTorch to enable this baseline."
        ) from exc

    class _WrongDetectorNet(nn.Module):
        def __init__(self, in_dim: int, hidden: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, 1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x).squeeze(1)

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _WrongDetectorNet(in_dim=int(train_X.shape[1]), hidden=int(hidden_dim)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    criterion = nn.BCEWithLogitsLoss()

    n_train = int(train_y_wrong.shape[0])
    full_idx = np.arange(n_train, dtype=np.int64)
    train_fit_idx, val_idx = _train_val_split(
        train_idx=full_idx,
        groups=train_groups.astype(object),
        seed=int(seed),
        val_fraction=0.2,
    )
    if train_fit_idx.size == 0:
        train_fit_idx = full_idx.copy()
        val_idx = np.array([], dtype=np.int64)

    X_train_t = torch.from_numpy(train_X.astype(np.float32)).to(device)
    y_train_t = torch.from_numpy(train_y_wrong.astype(np.float32)).to(device)

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_loss = float("inf")
    epochs_no_improve = 0
    final_epoch = 0
    early_stopped = False

    for epoch in range(1, int(max_epochs) + 1):
        final_epoch = int(epoch)
        model.train()
        optimizer.zero_grad()
        logits_fit = model(X_train_t[train_fit_idx])
        train_loss = criterion(logits_fit, y_train_t[train_fit_idx])
        train_loss.backward()
        optimizer.step()

        val_loss = float("nan")
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                logits_val = model(X_train_t[val_idx])
                val_loss = float(criterion(logits_val, y_train_t[val_idx]).item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0

        if epoch == 1 or epoch % 5 == 0 or epoch == int(max_epochs):
            logger.info(
                "%s fold=%d two_stage_detector epoch=%d/%d train_loss=%.6f val_loss=%s",
                model_name,
                int(fold_idx),
                int(epoch),
                int(max_epochs),
                float(train_loss.item()),
                f"{val_loss:.6f}" if np.isfinite(val_loss) else "nan",
            )
        if val_idx.size > 0 and epochs_no_improve >= int(patience):
            early_stopped = True
            logger.info(
                "%s fold=%d two_stage_detector early-stopping at epoch=%d best_val_loss=%.6f",
                model_name,
                int(fold_idx),
                int(epoch),
                float(best_val_loss),
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info(
        "%s fold=%d two_stage_detector training complete final_epoch=%d early_stopped=%s best_val_loss=%s",
        model_name,
        int(fold_idx),
        int(final_epoch),
        bool(early_stopped),
        f"{best_val_loss:.6f}" if np.isfinite(best_val_loss) else "nan",
    )

    model.eval()
    with torch.no_grad():
        train_prob = torch.sigmoid(model(X_train_t)).cpu().numpy().astype(np.float32)
        test_prob = torch.sigmoid(
            model(torch.from_numpy(test_X.astype(np.float32)).to(device))
        ).cpu().numpy().astype(np.float32)
    return train_prob, test_prob


def _evaluate_refined_fusion_classifier(
    *,
    name: str,
    fusion_model: str,
    X_prosody: np.ndarray,
    X_eeg_epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    stim_ids: np.ndarray,
    fs_hz: float,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    class_weight: Optional[str],
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
    optimize_threshold: bool,
    threshold_metric: str,
    threshold_grid: Optional[np.ndarray],
    fixed_threshold: float,
    threshold_rows: Optional[List[Dict[str, object]]],
    diagnostics: bool,
    diagnostics_rows: Optional[List[Dict[str, object]]],
    prosody_wrong_rows: Optional[List[Dict[str, object]]],
    gate_hidden_dim: int,
    gate_dropout: float,
    gate_zero_init: bool,
    transformer_hidden_dim: int,
    transformer_heads: int,
    transformer_layers: int,
    transformer_dropout: float,
    crnn_hidden_dim: int,
    crnn_dropout: float,
    crnn_epochs: int,
    crnn_lr: float,
    crnn_weight_decay: float,
    crnn_patience: int,
    two_stage_mode: str,
    wrong_detector_hidden_dim: int,
    wrong_detector_threshold: float,
    max_epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    uncertainty_metric: str,
    uncertainty_threshold: float,
) -> Tuple[List[EvaluationResult], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    classes = sorted(set(labels.tolist()))
    if len(classes) != 2:
        raise ValueError("fusion-model baselines currently support binary tasks only.")

    positive_label = _resolve_binary_positive_label(classes)
    positive_idx = [str(value) for value in classes].index(positive_label)
    results: List[EvaluationResult] = []
    gate_rows: List[Dict[str, object]] = []
    detector_rows: List[Dict[str, object]] = []
    conditional_rows: List[Dict[str, object]] = []

    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X_prosody, labels, groups)):
        logger.info(
            "%s fold=%d fusion_model=%s train_rows=%d test_rows=%d",
            name,
            int(fold_idx),
            fusion_model,
            int(train_idx.shape[0]),
            int(test_idx.shape[0]),
        )
        y_train_rows = labels[train_idx].astype(object)
        y_test_rows = labels[test_idx].astype(object)
        train_stims_rows = stim_ids[train_idx].astype(object)
        test_stims_rows = stim_ids[test_idx].astype(object)

        prosody_train_row_proba, _ = _fit_predict_prosody_logreg_proba(
            train_X=X_prosody[train_idx],
            train_y=y_train_rows,
            test_X=X_prosody[train_idx],
            classes=classes,
            seed=int(seed),
            class_weight=class_weight,
        )
        prosody_test_row_proba, _ = _fit_predict_prosody_logreg_proba(
            train_X=X_prosody[train_idx],
            train_y=y_train_rows,
            test_X=X_prosody[test_idx],
            classes=classes,
            seed=int(seed),
            class_weight=class_weight,
        )
        prosody_train_stim_proba, y_train_stim, train_stim_ids, _ = _aggregate_probabilities_by_stimulus(
            proba=prosody_train_row_proba,
            labels=y_train_rows,
            stim_ids=train_stims_rows,
            classes=classes,
            context=f"{name} fold={int(fold_idx)} prosody-train aggregate",
        )
        prosody_test_stim_proba, y_test_stim, test_stim_ids, _ = _aggregate_probabilities_by_stimulus(
            proba=prosody_test_row_proba,
            labels=y_test_rows,
            stim_ids=test_stims_rows,
            classes=classes,
            context=f"{name} fold={int(fold_idx)} prosody-test aggregate",
        )
        prosody_test_pred = _pred_from_proba(prosody_test_stim_proba, classes=classes)

        eeg_artifacts = _build_riemann_stimulus_artifacts(
            name=name,
            fold_idx=int(fold_idx),
            train_epochs=np.asarray(X_eeg_epochs[train_idx], dtype=np.float32),
            train_labels_rows=y_train_rows,
            train_stims_rows=train_stims_rows,
            test_epochs=np.asarray(X_eeg_epochs[test_idx], dtype=np.float32),
            test_labels_rows=y_test_rows,
            test_stims_rows=test_stims_rows,
            fs_hz=float(fs_hz),
            cov_estimator=cov_estimator,
            metric=metric,
            filterbank_bands=filterbank_bands,
            pre_bandpass_low_hz=float(pre_bandpass_low_hz),
            pre_bandpass_high_hz=float(pre_bandpass_high_hz),
            notch_hz=float(notch_hz),
            notch_q=float(notch_q),
            train_channel_zscore=bool(train_channel_zscore),
        )
        if not np.array_equal(train_stim_ids, eeg_artifacts.train_stim_ids):
            raise RuntimeError(f"{name} fold={fold_idx} train stimulus alignment mismatch (prosody vs EEG).")
        if not np.array_equal(test_stim_ids, eeg_artifacts.test_stim_ids):
            raise RuntimeError(f"{name} fold={fold_idx} test stimulus alignment mismatch (prosody vs EEG).")
        if not np.array_equal(y_train_stim, eeg_artifacts.y_train_stim):
            raise RuntimeError(f"{name} fold={fold_idx} train labels mismatch (prosody vs EEG).")
        if not np.array_equal(y_test_stim, eeg_artifacts.y_test_stim):
            raise RuntimeError(f"{name} fold={fold_idx} test labels mismatch (prosody vs EEG).")

        eeg_train_stim_proba, _ = _fit_predict_eeg_stimulus_linear_proba(
            train_X_stim=eeg_artifacts.train_X_stim,
            train_y_stim=eeg_artifacts.y_train_stim,
            train_stim_ids=eeg_artifacts.train_stim_ids,
            test_X_stim=eeg_artifacts.train_X_stim,
            classes=classes,
            seed=int(seed) + (int(fold_idx) * 100) + 7,
            class_weight=class_weight,
            threshold=float(fixed_threshold),
        )
        eeg_test_stim_proba, eeg_test_pred = _fit_predict_eeg_stimulus_linear_proba(
            train_X_stim=eeg_artifacts.train_X_stim,
            train_y_stim=eeg_artifacts.y_train_stim,
            train_stim_ids=eeg_artifacts.train_stim_ids,
            test_X_stim=eeg_artifacts.test_X_stim,
            classes=classes,
            seed=int(seed) + (int(fold_idx) * 100) + 11,
            class_weight=class_weight,
            threshold=float(fixed_threshold),
        )

        prosody_train_logit = _safe_logit(prosody_train_stim_proba[:, positive_idx])
        prosody_test_logit = _safe_logit(prosody_test_stim_proba[:, positive_idx])
        eeg_train_logit = _safe_logit(eeg_train_stim_proba[:, positive_idx])
        eeg_test_logit = _safe_logit(eeg_test_stim_proba[:, positive_idx])
        delta_train = (eeg_train_logit - prosody_train_logit).astype(np.float32)
        delta_test = (eeg_test_logit - prosody_test_logit).astype(np.float32)

        y_train_binary = (y_train_stim.astype(object) == str(positive_label)).astype(np.float32)
        y_test_binary = (y_test_stim.astype(object) == str(positive_label)).astype(np.float32)

        gate_train = _build_gate_feature_matrix(
            prosody_proba=prosody_train_stim_proba,
            eeg_proba=eeg_train_stim_proba,
        )
        gate_test = _build_gate_feature_matrix(
            prosody_proba=prosody_test_stim_proba,
            eeg_proba=eeg_test_stim_proba,
        )

        fusion_train_proba: Optional[np.ndarray] = None
        if fusion_model == "residual_gate":
            fusion_test_proba, alpha_test, fusion_train_proba = _train_predict_residual_gate_fusion(
                train_gate=gate_train,
                train_prosody_logit=prosody_train_logit,
                train_delta_eeg=delta_train,
                train_target_binary=y_train_binary,
                train_groups=train_stim_ids,
                test_gate=gate_test,
                test_prosody_logit=prosody_test_logit,
                test_delta_eeg=delta_test,
                classes=classes,
                seed=int(seed) + (int(fold_idx) * 1000) + 31,
                hidden_dim=int(gate_hidden_dim),
                dropout=float(gate_dropout),
                zero_init=bool(gate_zero_init),
                max_epochs=int(max_epochs),
                lr=float(lr),
                weight_decay=float(weight_decay),
                patience=int(patience),
                model_name=name,
                fold_idx=int(fold_idx),
            )
        elif fusion_model == "token_transformer":
            prosody_token_train = np.stack(
                [prosody_train_logit, np.max(prosody_train_stim_proba, axis=1).astype(np.float32)],
                axis=1,
            ).astype(np.float32)
            eeg_token_train = np.stack(
                [eeg_train_logit, np.max(eeg_train_stim_proba, axis=1).astype(np.float32)],
                axis=1,
            ).astype(np.float32)
            uncertainty_train = np.concatenate(
                [
                    _prosody_gate_features(prosody_train_stim_proba.astype(np.float32)),
                    np.max(eeg_train_stim_proba, axis=1, keepdims=True).astype(np.float32),
                ],
                axis=1,
            ).astype(np.float32)
            prosody_token_test = np.stack(
                [prosody_test_logit, np.max(prosody_test_stim_proba, axis=1).astype(np.float32)],
                axis=1,
            ).astype(np.float32)
            eeg_token_test = np.stack(
                [eeg_test_logit, np.max(eeg_test_stim_proba, axis=1).astype(np.float32)],
                axis=1,
            ).astype(np.float32)
            uncertainty_test = np.concatenate(
                [
                    _prosody_gate_features(prosody_test_stim_proba.astype(np.float32)),
                    np.max(eeg_test_stim_proba, axis=1, keepdims=True).astype(np.float32),
                ],
                axis=1,
            ).astype(np.float32)
            fusion_test_proba, alpha_test, fusion_train_proba = _train_predict_token_transformer_fusion(
                train_prosody_token=prosody_token_train,
                train_eeg_token=eeg_token_train,
                train_uncertainty_token=uncertainty_train,
                train_prosody_logit=prosody_train_logit,
                train_target_binary=y_train_binary,
                train_groups=train_stim_ids,
                test_prosody_token=prosody_token_test,
                test_eeg_token=eeg_token_test,
                test_uncertainty_token=uncertainty_test,
                test_prosody_logit=prosody_test_logit,
                classes=classes,
                seed=int(seed) + (int(fold_idx) * 1000) + 43,
                hidden_dim=int(transformer_hidden_dim),
                n_heads=int(transformer_heads),
                n_layers=int(transformer_layers),
                dropout=float(transformer_dropout),
                max_epochs=int(max_epochs),
                lr=float(lr),
                weight_decay=float(weight_decay),
                patience=int(patience),
                gate_zero_init=bool(gate_zero_init),
                model_name=name,
                fold_idx=int(fold_idx),
            )
        elif fusion_model in {"crnn_residual", "residual_gate_crnn"}:
            logger.info(
                "%s fold=%d %s input mode=riemann_row_feature_sequence (fallback from raw EEG).",
                name,
                int(fold_idx),
                str(fusion_model),
            )
            train_seq, train_lengths = _bags_to_padded_sequences(
                bags=eeg_artifacts.train_bags,
                ordered_stim_ids=train_stim_ids,
            )
            test_seq, test_lengths = _bags_to_padded_sequences(
                bags=eeg_artifacts.test_bags,
                ordered_stim_ids=test_stim_ids,
            )
            fusion_test_proba, alpha_test, fusion_train_proba = _train_predict_crnn_residual_fusion(
                train_sequences=train_seq,
                train_lengths=train_lengths,
                train_gate=gate_train,
                train_prosody_logit=prosody_train_logit,
                train_target_binary=y_train_binary,
                train_groups=train_stim_ids,
                test_sequences=test_seq,
                test_lengths=test_lengths,
                test_gate=gate_test,
                test_prosody_logit=prosody_test_logit,
                classes=classes,
                seed=int(seed) + (int(fold_idx) * 1000) + 59,
                hidden_dim=int(crnn_hidden_dim),
                dropout=float(crnn_dropout),
                gate_hidden_dim=int(gate_hidden_dim),
                gate_zero_init=bool(gate_zero_init),
                max_epochs=int(crnn_epochs),
                lr=float(crnn_lr),
                weight_decay=float(crnn_weight_decay),
                patience=int(crnn_patience),
                model_name=name,
                fold_idx=int(fold_idx),
            )
        elif fusion_model == "token_transformer_crnn":
            logger.info(
                "%s fold=%d token_transformer_crnn input mode=riemann_row_feature_sequence (fallback from raw EEG).",
                name,
                int(fold_idx),
            )
            train_seq, train_lengths = _bags_to_padded_sequences(
                bags=eeg_artifacts.train_bags,
                ordered_stim_ids=train_stim_ids,
            )
            test_seq, test_lengths = _bags_to_padded_sequences(
                bags=eeg_artifacts.test_bags,
                ordered_stim_ids=test_stim_ids,
            )
            prosody_token_train = np.stack(
                [prosody_train_logit, np.max(prosody_train_stim_proba, axis=1).astype(np.float32)],
                axis=1,
            ).astype(np.float32)
            prosody_token_test = np.stack(
                [prosody_test_logit, np.max(prosody_test_stim_proba, axis=1).astype(np.float32)],
                axis=1,
            ).astype(np.float32)
            uncertainty_train = np.concatenate(
                [
                    _prosody_gate_features(prosody_train_stim_proba.astype(np.float32)),
                    np.max(eeg_train_stim_proba, axis=1, keepdims=True).astype(np.float32),
                ],
                axis=1,
            ).astype(np.float32)
            uncertainty_test = np.concatenate(
                [
                    _prosody_gate_features(prosody_test_stim_proba.astype(np.float32)),
                    np.max(eeg_test_stim_proba, axis=1, keepdims=True).astype(np.float32),
                ],
                axis=1,
            ).astype(np.float32)
            fusion_test_proba, alpha_test, fusion_train_proba = _train_predict_token_transformer_crnn_fusion(
                train_sequences=train_seq,
                train_lengths=train_lengths,
                train_prosody_token=prosody_token_train,
                train_uncertainty_token=uncertainty_train,
                train_prosody_logit=prosody_train_logit,
                train_target_binary=y_train_binary,
                train_groups=train_stim_ids,
                test_sequences=test_seq,
                test_lengths=test_lengths,
                test_prosody_token=prosody_token_test,
                test_uncertainty_token=uncertainty_test,
                test_prosody_logit=prosody_test_logit,
                classes=classes,
                seed=int(seed) + (int(fold_idx) * 1000) + 67,
                crnn_hidden_dim=int(crnn_hidden_dim),
                transformer_hidden_dim=int(transformer_hidden_dim),
                transformer_heads=int(transformer_heads),
                transformer_layers=int(transformer_layers),
                dropout=float(transformer_dropout),
                gate_zero_init=bool(gate_zero_init),
                max_epochs=int(max_epochs),
                lr=float(lr),
                weight_decay=float(weight_decay),
                patience=int(patience),
                model_name=name,
                fold_idx=int(fold_idx),
            )
        elif fusion_model == "two_stage_gate":
            inner_train_stims = train_stims_rows.astype(object)
            unique_inner_stims = np.unique(inner_train_stims)
            inner_splits = min(5, int(unique_inner_stims.shape[0]))
            if inner_splits < 2:
                raise ValueError("two_stage_gate requires at least 2 unique stimuli in outer train split.")
            inner_splitter = GroupKFold(n_splits=inner_splits)
            inner_rel = np.arange(train_idx.shape[0], dtype=np.int64)
            oof_map: Dict[str, Tuple[np.ndarray, str]] = {}
            for inner_fold_idx, (inner_train_rel, inner_val_rel) in enumerate(
                inner_splitter.split(inner_rel, y_train_rows, inner_train_stims)
            ):
                inner_train_abs = train_idx[inner_train_rel]
                inner_val_abs = train_idx[inner_val_rel]
                inner_val_stims = stim_ids[inner_val_abs].astype(object)
                inner_proba_rows, _ = _fit_predict_prosody_logreg_proba(
                    train_X=X_prosody[inner_train_abs],
                    train_y=labels[inner_train_abs].astype(object),
                    test_X=X_prosody[inner_val_abs],
                    classes=classes,
                    seed=int(seed) + (int(fold_idx) * 100) + int(inner_fold_idx),
                    class_weight=class_weight,
                )
                inner_proba_stim, inner_y_stim, inner_stim_ids, _ = _aggregate_probabilities_by_stimulus(
                    proba=inner_proba_rows,
                    labels=labels[inner_val_abs].astype(object),
                    stim_ids=inner_val_stims,
                    classes=classes,
                    context=f"{name} fold={int(fold_idx)} two-stage oof inner={int(inner_fold_idx)}",
                )
                for row_i, stim in enumerate(inner_stim_ids.tolist()):
                    oof_map[str(stim)] = (
                        inner_proba_stim[row_i].astype(np.float32),
                        str(inner_y_stim[row_i]),
                    )
            if len(oof_map) != int(train_stim_ids.shape[0]):
                missing = [stim for stim in train_stim_ids.tolist() if str(stim) not in oof_map]
                raise RuntimeError(
                    f"{name} fold={fold_idx} two-stage OOF prosody map incomplete; missing={missing[:10]}"
                )
            oof_prosody_train = np.vstack([oof_map[str(stim)][0] for stim in train_stim_ids.tolist()]).astype(np.float32)
            oof_labels_train = np.asarray([oof_map[str(stim)][1] for stim in train_stim_ids.tolist()], dtype=object)
            oof_pred_train = _pred_from_proba(oof_prosody_train, classes=classes)
            detector_target_train = (oof_pred_train != oof_labels_train).astype(np.float32)
            detector_X_train = _prosody_gate_features(oof_prosody_train.astype(np.float32))
            detector_X_test = _prosody_gate_features(prosody_test_stim_proba.astype(np.float32))
            detector_prob_train, detector_prob_test = _train_predict_wrong_detector(
                train_X=detector_X_train,
                train_y_wrong=detector_target_train,
                train_groups=train_stim_ids,
                test_X=detector_X_test,
                seed=int(seed) + (int(fold_idx) * 1000) + 73,
                hidden_dim=int(wrong_detector_hidden_dim),
                max_epochs=int(max_epochs),
                lr=float(lr),
                weight_decay=float(weight_decay),
                patience=int(patience),
                model_name=name,
                fold_idx=int(fold_idx),
            )
            flagged_wrong = detector_prob_test >= float(wrong_detector_threshold)
            y_wrong_test = (prosody_test_pred != y_test_stim.astype(object)).astype(np.int64)
            detector_pred_test = flagged_wrong.astype(np.int64)
            detector_auc = float("nan")
            if np.unique(y_wrong_test).shape[0] > 1:
                detector_auc = float(roc_auc_score(y_wrong_test, detector_prob_test.astype(np.float64)))
            detector_bal_acc = (
                float(balanced_accuracy_score(y_wrong_test, detector_pred_test))
                if np.unique(y_wrong_test).shape[0] > 1
                else float("nan")
            )
            detector_precision = float(precision_score(y_wrong_test, detector_pred_test, zero_division=0))
            detector_recall = float(recall_score(y_wrong_test, detector_pred_test, zero_division=0))
            detector_rows.append(
                {
                    "fold_id": int(fold_idx),
                    "detector_auc": detector_auc,
                    "detector_balanced_accuracy": detector_bal_acc,
                    "detector_precision": detector_precision,
                    "detector_recall": detector_recall,
                    "proportion_flagged_wrong": float(np.mean(flagged_wrong.astype(np.float32))),
                }
            )
            if two_stage_mode == "replace":
                fusion_test_proba = prosody_test_stim_proba.astype(np.float32).copy()
                fusion_test_proba[flagged_wrong] = eeg_test_stim_proba[flagged_wrong]
                fusion_train_proba = prosody_train_stim_proba.astype(np.float32).copy()
                train_flagged = detector_prob_train >= float(wrong_detector_threshold)
                fusion_train_proba[train_flagged] = eeg_train_stim_proba[train_flagged]
                alpha_test = detector_prob_test.astype(np.float32)
            else:
                final_test_logit = prosody_test_logit + detector_prob_test.astype(np.float32) * delta_test
                final_train_logit = prosody_train_logit + detector_prob_train.astype(np.float32) * delta_train
                fusion_test_proba = _compose_binary_proba_from_positive(
                    positive_proba=(1.0 / (1.0 + np.exp(-final_test_logit))).astype(np.float32),
                    classes=classes,
                )
                fusion_train_proba = _compose_binary_proba_from_positive(
                    positive_proba=(1.0 / (1.0 + np.exp(-final_train_logit))).astype(np.float32),
                    classes=classes,
                )
                alpha_test = detector_prob_test.astype(np.float32)
        else:
            raise ValueError(f"Unknown fusion model: {fusion_model}")

        if fusion_train_proba is None:
            raise RuntimeError("Internal fusion error: missing fusion_train_proba.")
        fold_threshold = float(fixed_threshold)
        selected_metric = float("nan")
        if bool(optimize_threshold):
            fold_threshold, selected_metric = _select_binary_threshold(
                proba=fusion_train_proba,
                y_true=y_train_stim.astype(object),
                classes=classes,
                threshold_grid=np.asarray(
                    threshold_grid if threshold_grid is not None else np.round(np.linspace(0.10, 0.90, 17), 4),
                    dtype=np.float64,
                ),
                threshold_metric=str(threshold_metric),
                fixed_threshold=float(fixed_threshold),
            )
        preds = _binary_predictions_from_threshold(
            proba=fusion_test_proba,
            classes=classes,
            threshold=float(fold_threshold),
        )
        if threshold_rows is not None:
            threshold_rows.append(
                {
                    "fold_id": int(fold_idx),
                    "model_name": str(name),
                    "selected_threshold": float(fold_threshold),
                    "inner_metric_best": float(selected_metric),
                    "threshold_metric": str(threshold_metric),
                }
            )
        logger.info(
            "%s fold=%d fusion selected_threshold=%.4f (fixed=%.4f optimize=%s)",
            name,
            int(fold_idx),
            float(fold_threshold),
            float(fixed_threshold),
            bool(optimize_threshold),
        )

        acc = float(accuracy_score(y_test_stim, preds))
        macro = float(f1_score(y_test_stim, preds, average="macro", zero_division=0))
        balanced = float(balanced_accuracy_score(y_test_stim, preds))
        results.append(
            EvaluationResult(
                classifier=name,
                fold=int(fold_idx),
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        gate_rows.append(
            {
                "model_name": str(name),
                "fold_id": int(fold_idx),
                "mean_alpha": float(np.mean(alpha_test)) if alpha_test.size else float("nan"),
                "median_alpha": float(np.median(alpha_test)) if alpha_test.size else float("nan"),
                "proportion_alpha_gt_0.1": float(np.mean(alpha_test > 0.1)) if alpha_test.size else float("nan"),
                "proportion_alpha_gt_0.3": float(np.mean(alpha_test > 0.3)) if alpha_test.size else float("nan"),
                "proportion_alpha_gt_0.5": float(np.mean(alpha_test > 0.5)) if alpha_test.size else float("nan"),
            }
        )

        if fusion_model == "two_stage_gate":
            flagged = alpha_test >= float(wrong_detector_threshold)
            flagged_true = y_test_stim[flagged]
            flagged_pred = preds[flagged]
            conditional_rows.append(
                {
                    "fold_id": int(fold_idx),
                    "n_flagged": int(np.sum(flagged)),
                    "accuracy_on_flagged": float(accuracy_score(flagged_true, flagged_pred))
                    if flagged_true.shape[0] > 0
                    else float("nan"),
                    "macro_f1_on_flagged": float(f1_score(flagged_true, flagged_pred, average="macro", zero_division=0))
                    if flagged_true.shape[0] > 0
                    else float("nan"),
                    "balanced_accuracy_on_flagged": float(balanced_accuracy_score(flagged_true, flagged_pred))
                    if flagged_true.shape[0] > 0 and np.unique(flagged_true).shape[0] > 1
                    else float("nan"),
                    "overall_accuracy": acc,
                    "overall_macro_f1": macro,
                    "overall_balanced_accuracy": balanced,
                }
            )

        report = classification_report(
            y_test_stim,
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": int(fold_idx),
                    "label": str(label_name),
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        prosody_wrong_mask = prosody_test_pred.astype(object) != y_test_stim.astype(object)
        gate_coverage = float(np.mean(alpha_test >= 0.5)) if alpha_test.size else float("nan")
        gate_correct_rate = (
            float(np.mean(preds[prosody_wrong_mask] == y_test_stim[prosody_wrong_mask]))
            if bool(np.any(prosody_wrong_mask))
            else float("nan")
        )
        if diagnostics:
            rows = _build_diagnostics_rows(
                classifier=name,
                fold=int(fold_idx),
                y_true=y_test_stim.astype(object),
                y_pred_model=preds.astype(object),
                y_pred_prosody=prosody_test_pred.astype(object),
                prosody_proba=prosody_test_stim_proba.astype(np.float32),
                classes=classes,
                uncertainty_metric=uncertainty_metric,
                uncertainty_threshold=uncertainty_threshold,
                gate_coverage=gate_coverage,
                gate_correct_rate=gate_correct_rate,
            )
            if diagnostics_rows is not None:
                diagnostics_rows.extend(rows)
        if prosody_wrong_rows is not None and len(classes) == 2:
            _append_prosody_wrong_analysis(
                rows=prosody_wrong_rows,
                output_dir=output_dir,
                fold_idx=int(fold_idx),
                model_name=str(name),
                classes=classes,
                stim_ids=test_stim_ids,
                y_true=y_test_stim.astype(object),
                prosody_pred=prosody_test_pred.astype(object),
                model_pred=preds.astype(object),
                model_proba=fusion_test_proba.astype(np.float32),
                threshold_used=float(fold_threshold),
            )

        cm = confusion_matrix(y_test_stim, preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{int(fold_idx)}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {int(fold_idx)}")

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    return results, gate_rows, detector_rows, conditional_rows


def _evaluate_fusion_classifier(
    model_name: str,
    X_eeg: np.ndarray,
    X_pro: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    max_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    val_fraction: float,
) -> List[EvaluationResult]:
    encoded_labels, label_to_idx = _encode_labels(labels)
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    classes = [idx_to_label[idx] for idx in sorted(idx_to_label)]

    results: List[EvaluationResult] = []
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        _splitter(split_strategy, n_splits, encoded_labels, groups)
    ):
        train_idx, val_idx = _train_val_split(train_idx, groups, seed=seed, val_fraction=val_fraction)

        train_X_eeg = X_eeg[train_idx]
        train_X_pro = X_pro[train_idx]
        train_y = encoded_labels[train_idx]

        val_X_eeg = X_eeg[val_idx] if val_idx.size else X_eeg[:0]
        val_X_pro = X_pro[val_idx] if val_idx.size else X_pro[:0]
        val_y = encoded_labels[val_idx] if val_idx.size else encoded_labels[:0]

        test_X_eeg = X_eeg[test_idx]
        test_X_pro = X_pro[test_idx]
        test_y = encoded_labels[test_idx]

        train_X_eeg, val_X_eeg, test_X_eeg = _standardize_vector_split(
            train_X_eeg,
            val_X_eeg,
            test_X_eeg,
        )
        train_X_pro, val_X_pro, test_X_pro = _standardize_vector_split(
            train_X_pro,
            val_X_pro,
            test_X_pro,
        )

        acc, macro, preds_idx = _train_fusion_fold(
            model_name=model_name,
            train_X_eeg=train_X_eeg,
            train_X_pro=train_X_pro,
            train_y=train_y,
            val_X_eeg=val_X_eeg,
            val_X_pro=val_X_pro,
            val_y=val_y,
            test_X_eeg=test_X_eeg,
            test_X_pro=test_X_pro,
            test_y=test_y,
            output_dir=output_dir,
            fold_idx=fold_idx,
            max_epochs=max_epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
        )
        balanced = balanced_accuracy_score(test_y, preds_idx)
        results.append(
            EvaluationResult(
                classifier=model_name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        true_labels = labels[test_idx]
        pred_labels = np.array([idx_to_label[int(idx)] for idx in preds_idx])
        report = classification_report(
            true_labels,
            pred_labels,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": model_name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        cm = confusion_matrix(true_labels, pred_labels, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{model_name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{model_name} Fold {fold_idx}")

    per_class_path = output_dir / f"per_class_report_{model_name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{model_name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{model_name} Mean")
    return results


def _evaluate_estimator(
    name: str,
    estimator,
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    add_scaler: bool = True,
    diagnostics: bool = False,
    diagnostics_rows: Optional[List[Dict[str, object]]] = None,
    prosody_features: Optional[np.ndarray] = None,
    seed: int = 7,
    class_weight: Optional[str] = None,
    uncertainty_metric: str = "maxprob",
    uncertainty_threshold: float = 0.6,
    stim_ids: Optional[np.ndarray] = None,
    collect_stimulus_metrics: bool = False,
    require_all_classes_in_test_fold: bool = False,
    optimize_threshold: bool = False,
    threshold_metric: str = "balanced_accuracy",
    threshold_grid: Optional[np.ndarray] = None,
    fixed_threshold: float = 0.5,
    threshold_rows: Optional[List[Dict[str, object]]] = None,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels))
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []
    stimulus_metrics_rows: List[Dict[str, object]] = []
    stimulus_aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(features, labels, groups)):
        model = make_pipeline(StandardScaler(), clone(estimator)) if add_scaler else clone(estimator)
        model.fit(features[train_idx], labels[train_idx])
        fold_threshold = float(fixed_threshold)
        if threshold_grid is None:
            threshold_grid_local = np.round(np.linspace(0.10, 0.90, 17), 4).astype(np.float64)
        else:
            threshold_grid_local = np.asarray(threshold_grid, dtype=np.float64)

        if len(classes) == 2 and hasattr(model, "predict_proba"):
            selected_metric = float("nan")
            if bool(optimize_threshold):
                train_groups = groups[train_idx]
                y_train_outer = labels[train_idx]
                unique_train_groups = np.unique(train_groups)
                inner_splits = min(5, int(unique_train_groups.shape[0]))
                if inner_splits >= 2:
                    inner_oof = np.zeros((train_idx.shape[0], len(classes)), dtype=np.float32)
                    inner_filled = np.zeros(train_idx.shape[0], dtype=bool)
                    rel_idx = np.arange(train_idx.shape[0], dtype=np.int64)
                    inner_splitter = GroupKFold(n_splits=inner_splits)
                    for inner_train_rel, inner_val_rel in inner_splitter.split(
                        rel_idx,
                        y_train_outer,
                        train_groups,
                    ):
                        inner_model = (
                            make_pipeline(StandardScaler(), clone(estimator))
                            if add_scaler
                            else clone(estimator)
                        )
                        inner_model.fit(
                            features[train_idx[inner_train_rel]],
                            labels[train_idx[inner_train_rel]],
                        )
                        inner_oof[inner_val_rel] = _predict_proba_aligned(
                            inner_model,
                            features[train_idx[inner_val_rel]],
                            classes=classes,
                        )
                        inner_filled[inner_val_rel] = True
                    if bool(np.all(inner_filled)):
                        fold_threshold, selected_metric = _select_binary_threshold(
                            proba=inner_oof,
                            y_true=y_train_outer.astype(object),
                            classes=classes,
                            threshold_grid=threshold_grid_local,
                            threshold_metric=threshold_metric,
                            fixed_threshold=float(fixed_threshold),
                        )
                    else:
                        logger.warning(
                            "%s fold=%d threshold optimization incomplete; using fixed threshold %.3f",
                            name,
                            int(fold_idx),
                            float(fixed_threshold),
                        )
                else:
                    logger.warning(
                        "%s fold=%d has <2 inner groups; using fixed threshold %.3f",
                        name,
                        int(fold_idx),
                        float(fixed_threshold),
                    )
            proba_test = _predict_proba_aligned(model, features[test_idx], classes=classes)
            preds = _binary_predictions_from_threshold(
                proba=proba_test,
                classes=classes,
                threshold=float(fold_threshold),
            )
            if threshold_rows is not None:
                threshold_rows.append(
                    {
                        "fold_id": int(fold_idx),
                        "model_name": str(name),
                        "selected_threshold": float(fold_threshold),
                        "inner_metric_best": float(selected_metric),
                        "threshold_metric": str(threshold_metric),
                    }
                )
            logger.info(
                "%s fold=%d selected_threshold=%.4f (fixed=%.4f optimize=%s)",
                name,
                int(fold_idx),
                float(fold_threshold),
                float(fixed_threshold),
                bool(optimize_threshold),
            )
        else:
            preds = model.predict(features[test_idx])
            proba_test = None
        if require_all_classes_in_test_fold:
            _assert_fold_has_all_classes(
                y_true=labels[test_idx],
                classes=classes,
                fold_idx=fold_idx,
                model_name=name,
            )
        acc = accuracy_score(labels[test_idx], preds)
        macro = f1_score(labels[test_idx], preds, average="macro")
        balanced = balanced_accuracy_score(labels[test_idx], preds)
        results.append(
            EvaluationResult(
                classifier=name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )
        report = classification_report(
            labels[test_idx],
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )
        cm = confusion_matrix(labels[test_idx], preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {fold_idx}")

        if collect_stimulus_metrics:
            if stim_ids is None:
                raise ValueError("collect_stimulus_metrics=True requires stim_ids in _evaluate_estimator")
            if proba_test is None:
                if hasattr(model, "predict_proba"):
                    proba_test = _predict_proba_aligned(model, features[test_idx], classes=classes)
                else:
                    proba_test = _one_hot_proba_from_preds(preds.astype(object), classes=classes)
            stim_row, stim_cm = _compute_stimulus_fold_outputs(
                model_name=name,
                fold_idx=fold_idx,
                output_dir=output_dir,
                classes=classes,
                stim_ids=stim_ids[test_idx],
                y_true=labels[test_idx].astype(object),
                y_pred=preds.astype(object),
                y_proba=proba_test.astype(np.float32),
            )
            stimulus_metrics_rows.append(stim_row)
            stimulus_aggregate_cm += stim_cm

        if diagnostics:
            if prosody_features is None:
                raise ValueError("diagnostics=1 requires prosody_features for fold partitioning.")
            prosody_estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    multi_class="auto",
                    random_state=seed,
                    class_weight=class_weight,
                ),
            )
            prosody_estimator.fit(prosody_features[train_idx], labels[train_idx])
            prosody_proba = _predict_proba_aligned(
                prosody_estimator,
                prosody_features[test_idx],
                classes=classes,
            )
            prosody_pred = np.asarray(
                [str(classes[int(i)]) for i in np.argmax(prosody_proba, axis=1)],
                dtype=object,
            )
            rows = _build_diagnostics_rows(
                classifier=name,
                fold=fold_idx,
                y_true=labels[test_idx].astype(object),
                y_pred_model=preds.astype(object),
                y_pred_prosody=prosody_pred,
                prosody_proba=prosody_proba,
                classes=classes,
                uncertainty_metric=uncertainty_metric,
                uncertainty_threshold=uncertainty_threshold,
            )
            if diagnostics_rows is not None:
                diagnostics_rows.extend(rows)

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    if collect_stimulus_metrics:
        _save_stimulus_metrics_artifacts(
            model_name=name,
            output_dir=output_dir,
            classes=classes,
            stimulus_metrics_rows=stimulus_metrics_rows,
            stimulus_aggregate_cm=stimulus_aggregate_cm,
        )
    return results


def _evaluate_filterbank_riemann_classifier(
    name: str,
    backend: str,
    epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    fs_hz: float,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    cov_estimator: str = "oas",
    metric: str = "riemann",
    filterbank_bands: Sequence[Tuple[str, float, float]] = (
        ("delta", 1.0, 4.0),
        ("theta", 4.0, 8.0),
        ("alpha", 8.0, 13.0),
        ("beta", 13.0, 30.0),
        ("gamma", 30.0, 45.0),
    ),
    pre_bandpass_low_hz: float = 1.0,
    pre_bandpass_high_hz: float = 40.0,
    notch_hz: float = 0.0,
    notch_q: float = 30.0,
    train_channel_zscore: bool = True,
    class_weight: Optional[str] = None,
    diagnostics: bool = False,
    diagnostics_rows: Optional[List[Dict[str, object]]] = None,
    prosody_features: Optional[np.ndarray] = None,
    uncertainty_metric: str = "maxprob",
    uncertainty_threshold: float = 0.6,
    stim_ids: Optional[np.ndarray] = None,
    collect_stimulus_metrics: bool = False,
    require_all_classes_in_test_fold: bool = False,
    optimize_threshold: bool = False,
    threshold_metric: str = "balanced_accuracy",
    threshold_grid: Optional[np.ndarray] = None,
    fixed_threshold: float = 0.5,
    threshold_rows: Optional[List[Dict[str, object]]] = None,
    prosody_wrong_rows: Optional[List[Dict[str, object]]] = None,
) -> List[EvaluationResult]:
    try:
        from pyriemann.classification import FgMDM, MDM
    except Exception as exc:
        raise ImportError(
            "Riemann models require pyriemann. Install with `pip install pyriemann` "
            "or `pip install -e .[emotion_riemann]`."
        ) from exc

    results: List[EvaluationResult] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels))
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []
    stimulus_metrics_rows: List[Dict[str, object]] = []
    stimulus_aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(epochs, labels, groups)):
        logger.info(
            "Riemann fold=%d backend=%s train=%d test=%d",
            fold_idx,
            backend,
            train_idx.shape[0],
            test_idx.shape[0],
        )
        train_epochs = np.asarray(epochs[train_idx], dtype=np.float32)
        test_epochs = np.asarray(epochs[test_idx], dtype=np.float32)

        if threshold_grid is None:
            threshold_grid_local = np.round(np.linspace(0.10, 0.90, 17), 4).astype(np.float64)
        else:
            threshold_grid_local = np.asarray(threshold_grid, dtype=np.float64)

        if backend == "tslogreg":
            proba_test, preds = _fit_predict_riemann_fbts_proba(
                train_epochs=train_epochs,
                train_labels=labels[train_idx],
                test_epochs=test_epochs,
                fs_hz=fs_hz,
                classes=classes,
                seed=seed,
                class_weight=class_weight,
                cov_estimator=cov_estimator,
                metric=metric,
                filterbank_bands=filterbank_bands,
                pre_bandpass_low_hz=pre_bandpass_low_hz,
                pre_bandpass_high_hz=pre_bandpass_high_hz,
                notch_hz=notch_hz,
                notch_q=notch_q,
                train_channel_zscore=train_channel_zscore,
            )
        else:
            # Trial-wise centering is standard before covariance estimation.
            train_epochs = _demean_epochs_per_channel(train_epochs)
            test_epochs = _demean_epochs_per_channel(test_epochs)

            if pre_bandpass_low_hz > 0 and pre_bandpass_high_hz > pre_bandpass_low_hz:
                train_epochs = _apply_sos_bandpass(
                    train_epochs,
                    fs_hz=fs_hz,
                    low_hz=pre_bandpass_low_hz,
                    high_hz=pre_bandpass_high_hz,
                )
                test_epochs = _apply_sos_bandpass(
                    test_epochs,
                    fs_hz=fs_hz,
                    low_hz=pre_bandpass_low_hz,
                    high_hz=pre_bandpass_high_hz,
                )

            if notch_hz > 0:
                train_epochs = _apply_notch_filter(train_epochs, fs_hz=fs_hz, notch_hz=notch_hz, notch_q=notch_q)
                test_epochs = _apply_notch_filter(test_epochs, fs_hz=fs_hz, notch_hz=notch_hz, notch_q=notch_q)

            if train_channel_zscore:
                train_epochs, test_epochs = _train_channel_standardize(train_epochs, test_epochs)

            train_cov_bands, test_cov_bands = _filterbank_covariances(
                train_epochs=train_epochs,
                test_epochs=test_epochs,
                fs_hz=fs_hz,
                cov_estimator=cov_estimator,
                filterbank_bands=filterbank_bands,
            )

            if backend == "mdm":
                band_predictions: List[np.ndarray] = []
                for train_cov, test_cov in zip(train_cov_bands, test_cov_bands):
                    estimator = MDM(metric=metric, n_jobs=1)
                    estimator.fit(train_cov, labels[train_idx])
                    band_predictions.append(estimator.predict(test_cov))
                preds = _majority_vote_predictions(band_predictions, classes=classes)
            elif backend == "fgmdm":
                band_predictions = []
                for train_cov, test_cov in zip(train_cov_bands, test_cov_bands):
                    estimator = FgMDM(metric=metric, n_jobs=1)
                    estimator.fit(train_cov, labels[train_idx])
                    band_predictions.append(estimator.predict(test_cov))
                preds = _majority_vote_predictions(band_predictions, classes=classes)
            else:
                raise ValueError(f"Unknown Riemann backend: {backend}")
            proba_test = _one_hot_proba_from_preds(preds.astype(object), classes=classes)

        fold_threshold = float(fixed_threshold)
        selected_metric = float("nan")
        if len(classes) == 2:
            if bool(optimize_threshold):
                y_train_outer = labels[train_idx].astype(object)
                groups_train = groups[train_idx]
                unique_groups = np.unique(groups_train)
                inner_splits = min(5, int(unique_groups.shape[0]))
                if inner_splits >= 2:
                    inner_oof = np.zeros((train_idx.shape[0], len(classes)), dtype=np.float32)
                    inner_filled = np.zeros(train_idx.shape[0], dtype=bool)
                    rel_idx = np.arange(train_idx.shape[0], dtype=np.int64)
                    inner_splitter = GroupKFold(n_splits=inner_splits)
                    for inner_fold_idx, (inner_train_rel, inner_val_rel) in enumerate(
                        inner_splitter.split(rel_idx, y_train_outer, groups_train)
                    ):
                        inner_train_abs = train_idx[inner_train_rel]
                        inner_val_abs = train_idx[inner_val_rel]
                        if backend == "tslogreg":
                            inner_proba, _ = _fit_predict_riemann_fbts_proba(
                                train_epochs=np.asarray(epochs[inner_train_abs], dtype=np.float32),
                                train_labels=labels[inner_train_abs],
                                test_epochs=np.asarray(epochs[inner_val_abs], dtype=np.float32),
                                fs_hz=fs_hz,
                                classes=classes,
                                seed=seed,
                                class_weight=class_weight,
                                cov_estimator=cov_estimator,
                                metric=metric,
                                filterbank_bands=filterbank_bands,
                                pre_bandpass_low_hz=pre_bandpass_low_hz,
                                pre_bandpass_high_hz=pre_bandpass_high_hz,
                                notch_hz=notch_hz,
                                notch_q=notch_q,
                                train_channel_zscore=train_channel_zscore,
                            )
                        else:
                            inner_train_epochs = np.asarray(epochs[inner_train_abs], dtype=np.float32)
                            inner_val_epochs = np.asarray(epochs[inner_val_abs], dtype=np.float32)
                            inner_train_epochs = _demean_epochs_per_channel(inner_train_epochs)
                            inner_val_epochs = _demean_epochs_per_channel(inner_val_epochs)
                            if pre_bandpass_low_hz > 0 and pre_bandpass_high_hz > pre_bandpass_low_hz:
                                inner_train_epochs = _apply_sos_bandpass(
                                    inner_train_epochs,
                                    fs_hz=fs_hz,
                                    low_hz=pre_bandpass_low_hz,
                                    high_hz=pre_bandpass_high_hz,
                                )
                                inner_val_epochs = _apply_sos_bandpass(
                                    inner_val_epochs,
                                    fs_hz=fs_hz,
                                    low_hz=pre_bandpass_low_hz,
                                    high_hz=pre_bandpass_high_hz,
                                )
                            if notch_hz > 0:
                                inner_train_epochs = _apply_notch_filter(
                                    inner_train_epochs,
                                    fs_hz=fs_hz,
                                    notch_hz=notch_hz,
                                    notch_q=notch_q,
                                )
                                inner_val_epochs = _apply_notch_filter(
                                    inner_val_epochs,
                                    fs_hz=fs_hz,
                                    notch_hz=notch_hz,
                                    notch_q=notch_q,
                                )
                            if train_channel_zscore:
                                inner_train_epochs, inner_val_epochs = _train_channel_standardize(
                                    inner_train_epochs,
                                    inner_val_epochs,
                                )
                            inner_train_cov_bands, inner_val_cov_bands = _filterbank_covariances(
                                train_epochs=inner_train_epochs,
                                test_epochs=inner_val_epochs,
                                fs_hz=fs_hz,
                                cov_estimator=cov_estimator,
                                filterbank_bands=filterbank_bands,
                            )
                            band_preds: List[np.ndarray] = []
                            if backend == "mdm":
                                for train_cov, val_cov in zip(inner_train_cov_bands, inner_val_cov_bands):
                                    estimator = MDM(metric=metric, n_jobs=1)
                                    estimator.fit(train_cov, labels[inner_train_abs])
                                    band_preds.append(estimator.predict(val_cov))
                            elif backend == "fgmdm":
                                for train_cov, val_cov in zip(inner_train_cov_bands, inner_val_cov_bands):
                                    estimator = FgMDM(metric=metric, n_jobs=1)
                                    estimator.fit(train_cov, labels[inner_train_abs])
                                    band_preds.append(estimator.predict(val_cov))
                            else:
                                raise ValueError(f"Unknown Riemann backend: {backend}")
                            inner_pred = _majority_vote_predictions(band_preds, classes=classes)
                            inner_proba = _one_hot_proba_from_preds(inner_pred.astype(object), classes=classes)
                        inner_oof[inner_val_rel] = inner_proba
                        inner_filled[inner_val_rel] = True
                    if bool(np.all(inner_filled)):
                        fold_threshold, selected_metric = _select_binary_threshold(
                            proba=inner_oof,
                            y_true=y_train_outer,
                            classes=classes,
                            threshold_grid=threshold_grid_local,
                            threshold_metric=threshold_metric,
                            fixed_threshold=float(fixed_threshold),
                        )
                    else:
                        logger.warning(
                            "%s fold=%d threshold optimization incomplete; using fixed threshold %.3f",
                            name,
                            int(fold_idx),
                            float(fixed_threshold),
                        )
                else:
                    logger.warning(
                        "%s fold=%d has <2 inner groups; using fixed threshold %.3f",
                        name,
                        int(fold_idx),
                        float(fixed_threshold),
                    )
            preds = _binary_predictions_from_threshold(
                proba=proba_test,
                classes=classes,
                threshold=float(fold_threshold),
            )
            if threshold_rows is not None:
                threshold_rows.append(
                    {
                        "fold_id": int(fold_idx),
                        "model_name": str(name),
                        "selected_threshold": float(fold_threshold),
                        "inner_metric_best": float(selected_metric),
                        "threshold_metric": str(threshold_metric),
                    }
                )
            logger.info(
                "%s fold=%d selected_threshold=%.4f (fixed=%.4f optimize=%s)",
                name,
                int(fold_idx),
                float(fold_threshold),
                float(fixed_threshold),
                bool(optimize_threshold),
            )

        if require_all_classes_in_test_fold:
            _assert_fold_has_all_classes(
                y_true=labels[test_idx],
                classes=classes,
                fold_idx=fold_idx,
                model_name=name,
            )
        acc = accuracy_score(labels[test_idx], preds)
        macro = f1_score(labels[test_idx], preds, average="macro", zero_division=0)
        balanced = balanced_accuracy_score(labels[test_idx], preds)
        results.append(
            EvaluationResult(
                classifier=name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        report = classification_report(
            labels[test_idx],
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        cm = confusion_matrix(labels[test_idx], preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {fold_idx}")

        if collect_stimulus_metrics:
            if stim_ids is None:
                raise ValueError(
                    "collect_stimulus_metrics=True requires stim_ids in _evaluate_filterbank_riemann_classifier"
                )
            stim_row, stim_cm = _compute_stimulus_fold_outputs(
                model_name=name,
                fold_idx=fold_idx,
                output_dir=output_dir,
                classes=classes,
                stim_ids=stim_ids[test_idx],
                y_true=labels[test_idx].astype(object),
                y_pred=preds.astype(object),
                y_proba=proba_test.astype(np.float32),
            )
            stimulus_metrics_rows.append(stim_row)
            stimulus_aggregate_cm += stim_cm

        prosody_pred: Optional[np.ndarray] = None
        if prosody_features is not None and (diagnostics or prosody_wrong_rows is not None):
            prosody_estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    multi_class="auto",
                    random_state=seed,
                    class_weight=class_weight,
                ),
            )
            prosody_estimator.fit(prosody_features[train_idx], labels[train_idx])
            prosody_proba = _predict_proba_aligned(
                prosody_estimator,
                prosody_features[test_idx],
                classes=classes,
            )
            prosody_pred = np.asarray(
                [str(classes[int(i)]) for i in np.argmax(prosody_proba, axis=1)],
                dtype=object,
            )
        if diagnostics:
            if prosody_features is None:
                raise ValueError("diagnostics=1 requires prosody_features for fold partitioning.")
            if prosody_pred is None:
                raise RuntimeError("Internal error: missing prosody predictions for diagnostics.")
            rows = _build_diagnostics_rows(
                classifier=name,
                fold=fold_idx,
                y_true=labels[test_idx].astype(object),
                y_pred_model=preds.astype(object),
                y_pred_prosody=prosody_pred,
                prosody_proba=prosody_proba,
                classes=classes,
                uncertainty_metric=uncertainty_metric,
                uncertainty_threshold=uncertainty_threshold,
            )
            if diagnostics_rows is not None:
                diagnostics_rows.extend(rows)
        if prosody_wrong_rows is not None and len(classes) == 2:
            if prosody_pred is None:
                raise ValueError("prosody_wrong analysis requires prosody_features.")
            fold_stim_ids = (
                stim_ids[test_idx].astype(object)
                if stim_ids is not None
                else np.asarray([f"row_{i}" for i in test_idx], dtype=object)
            )
            _append_prosody_wrong_analysis(
                rows=prosody_wrong_rows,
                output_dir=output_dir,
                fold_idx=fold_idx,
                model_name=name,
                classes=classes,
                stim_ids=fold_stim_ids,
                y_true=labels[test_idx].astype(object),
                prosody_pred=prosody_pred.astype(object),
                model_pred=preds.astype(object),
                model_proba=proba_test.astype(np.float32),
                threshold_used=float(fold_threshold),
            )

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    if collect_stimulus_metrics:
        _save_stimulus_metrics_artifacts(
            model_name=name,
            output_dir=output_dir,
            classes=classes,
            stimulus_metrics_rows=stimulus_metrics_rows,
            stimulus_aggregate_cm=stimulus_aggregate_cm,
        )
    return results


def _evaluate_fbcsp_classifier(
    *,
    name: str,
    backend: str,
    epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    fs_hz: float,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    class_weight: Optional[str],
    filterbank_bands: Sequence[Tuple[str, float, float]],
    fbcsp_n_components: int,
    fbcsp_oversample: Optional[str] = None,
    diagnostics: bool = False,
    diagnostics_rows: Optional[List[Dict[str, object]]] = None,
    prosody_features: Optional[np.ndarray] = None,
    uncertainty_metric: str = "maxprob",
    uncertainty_threshold: float = 0.6,
    stim_ids: Optional[np.ndarray] = None,
    collect_stimulus_metrics: bool = False,
    require_all_classes_in_test_fold: bool = False,
    optimize_threshold: bool = False,
    threshold_metric: str = "balanced_accuracy",
    threshold_grid: Optional[np.ndarray] = None,
    fixed_threshold: float = 0.5,
    threshold_rows: Optional[List[Dict[str, object]]] = None,
    prosody_wrong_rows: Optional[List[Dict[str, object]]] = None,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels))
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []
    stimulus_metrics_rows: List[Dict[str, object]] = []
    stimulus_aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(epochs, labels, groups)):
        logger.info(
            "FBCSP fold=%d backend=%s train=%d test=%d",
            fold_idx,
            backend,
            train_idx.shape[0],
            test_idx.shape[0],
        )
        if threshold_grid is None:
            threshold_grid_local = np.round(np.linspace(0.10, 0.90, 17), 4).astype(np.float64)
        else:
            threshold_grid_local = np.asarray(threshold_grid, dtype=np.float64)

        proba, preds = _fit_predict_fbcsp_proba(
            train_epochs=np.asarray(epochs[train_idx], dtype=np.float32),
            train_labels=labels[train_idx],
            test_epochs=np.asarray(epochs[test_idx], dtype=np.float32),
            fs_hz=fs_hz,
            classes=classes,
            seed=seed,
            class_weight=class_weight,
            filterbank_bands=filterbank_bands,
            n_components=fbcsp_n_components,
            backend=backend,
            fbcsp_oversample=_resolve_fbcsp_oversample_for_backend(
                backend=backend,
                requested=fbcsp_oversample,
            ),
            oversample_seed=seed + fold_idx,
            oversample_context=f"outer_fold={fold_idx} backend={backend}",
        )
        fold_threshold = float(fixed_threshold)
        selected_metric = float("nan")
        if len(classes) == 2:
            if bool(optimize_threshold):
                y_train_outer = labels[train_idx].astype(object)
                groups_train = groups[train_idx]
                unique_groups = np.unique(groups_train)
                inner_splits = min(5, int(unique_groups.shape[0]))
                if inner_splits >= 2:
                    inner_oof = np.zeros((train_idx.shape[0], len(classes)), dtype=np.float32)
                    inner_filled = np.zeros(train_idx.shape[0], dtype=bool)
                    rel_idx = np.arange(train_idx.shape[0], dtype=np.int64)
                    inner_splitter = GroupKFold(n_splits=inner_splits)
                    for inner_fold_idx, (inner_train_rel, inner_val_rel) in enumerate(
                        inner_splitter.split(rel_idx, y_train_outer, groups_train)
                    ):
                        inner_train_abs = train_idx[inner_train_rel]
                        inner_val_abs = train_idx[inner_val_rel]
                        inner_proba, _ = _fit_predict_fbcsp_proba(
                            train_epochs=np.asarray(epochs[inner_train_abs], dtype=np.float32),
                            train_labels=labels[inner_train_abs],
                            test_epochs=np.asarray(epochs[inner_val_abs], dtype=np.float32),
                            fs_hz=fs_hz,
                            classes=classes,
                            seed=seed,
                            class_weight=class_weight,
                            filterbank_bands=filterbank_bands,
                            n_components=fbcsp_n_components,
                            backend=backend,
                            fbcsp_oversample=_resolve_fbcsp_oversample_for_backend(
                                backend=backend,
                                requested=fbcsp_oversample,
                            ),
                            oversample_seed=seed + (fold_idx * 100) + inner_fold_idx,
                            oversample_context=(
                                f"inner_opt outer_fold={fold_idx} inner_fold={inner_fold_idx} backend={backend}"
                            ),
                        )
                        inner_oof[inner_val_rel] = inner_proba
                        inner_filled[inner_val_rel] = True
                    if bool(np.all(inner_filled)):
                        fold_threshold, selected_metric = _select_binary_threshold(
                            proba=inner_oof,
                            y_true=y_train_outer,
                            classes=classes,
                            threshold_grid=threshold_grid_local,
                            threshold_metric=threshold_metric,
                            fixed_threshold=float(fixed_threshold),
                        )
                    else:
                        logger.warning(
                            "%s fold=%d threshold optimization incomplete; using fixed threshold %.3f",
                            name,
                            int(fold_idx),
                            float(fixed_threshold),
                        )
                else:
                    logger.warning(
                        "%s fold=%d has <2 inner groups; using fixed threshold %.3f",
                        name,
                        int(fold_idx),
                        float(fixed_threshold),
                    )
            preds = _binary_predictions_from_threshold(
                proba=proba,
                classes=classes,
                threshold=float(fold_threshold),
            )
            if threshold_rows is not None:
                threshold_rows.append(
                    {
                        "fold_id": int(fold_idx),
                        "model_name": str(name),
                        "selected_threshold": float(fold_threshold),
                        "inner_metric_best": float(selected_metric),
                        "threshold_metric": str(threshold_metric),
                    }
                )
            logger.info(
                "%s fold=%d selected_threshold=%.4f (fixed=%.4f optimize=%s)",
                name,
                int(fold_idx),
                float(fold_threshold),
                float(fixed_threshold),
                bool(optimize_threshold),
            )
        if require_all_classes_in_test_fold:
            _assert_fold_has_all_classes(
                y_true=labels[test_idx],
                classes=classes,
                fold_idx=fold_idx,
                model_name=name,
            )
        acc = accuracy_score(labels[test_idx], preds)
        macro = f1_score(labels[test_idx], preds, average="macro", zero_division=0)
        balanced = balanced_accuracy_score(labels[test_idx], preds)
        results.append(
            EvaluationResult(
                classifier=name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        report = classification_report(
            labels[test_idx],
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        cm = confusion_matrix(labels[test_idx], preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {fold_idx}")

        if collect_stimulus_metrics:
            if stim_ids is None:
                raise ValueError("collect_stimulus_metrics=True requires stim_ids in _evaluate_fbcsp_classifier")
            stim_row, stim_cm = _compute_stimulus_fold_outputs(
                model_name=name,
                fold_idx=fold_idx,
                output_dir=output_dir,
                classes=classes,
                stim_ids=stim_ids[test_idx],
                y_true=labels[test_idx].astype(object),
                y_pred=preds.astype(object),
                y_proba=proba.astype(np.float32),
            )
            stimulus_metrics_rows.append(stim_row)
            stimulus_aggregate_cm += stim_cm

        prosody_pred: Optional[np.ndarray] = None
        if prosody_features is not None and (diagnostics or prosody_wrong_rows is not None):
            prosody_estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    multi_class="auto",
                    random_state=seed,
                    class_weight=class_weight,
                ),
            )
            prosody_estimator.fit(prosody_features[train_idx], labels[train_idx])
            prosody_proba = _predict_proba_aligned(
                prosody_estimator,
                prosody_features[test_idx],
                classes=classes,
            )
            prosody_pred = np.asarray(
                [str(classes[int(i)]) for i in np.argmax(prosody_proba, axis=1)],
                dtype=object,
            )
        if diagnostics:
            if prosody_features is None:
                raise ValueError("diagnostics requires prosody_features for FBCSP evaluation.")
            if prosody_pred is None:
                raise RuntimeError("Internal error: missing prosody predictions for diagnostics.")
            rows = _build_diagnostics_rows(
                classifier=name,
                fold=fold_idx,
                y_true=labels[test_idx].astype(object),
                y_pred_model=preds.astype(object),
                y_pred_prosody=prosody_pred,
                prosody_proba=prosody_proba,
                classes=classes,
                uncertainty_metric=uncertainty_metric,
                uncertainty_threshold=uncertainty_threshold,
            )
            if diagnostics_rows is not None:
                diagnostics_rows.extend(rows)
        if prosody_wrong_rows is not None and len(classes) == 2:
            if prosody_pred is None:
                raise ValueError("prosody_wrong analysis requires prosody_features.")
            fold_stim_ids = (
                stim_ids[test_idx].astype(object)
                if stim_ids is not None
                else np.asarray([f"row_{i}" for i in test_idx], dtype=object)
            )
            _append_prosody_wrong_analysis(
                rows=prosody_wrong_rows,
                output_dir=output_dir,
                fold_idx=fold_idx,
                model_name=name,
                classes=classes,
                stim_ids=fold_stim_ids,
                y_true=labels[test_idx].astype(object),
                prosody_pred=prosody_pred.astype(object),
                model_pred=preds.astype(object),
                model_proba=proba.astype(np.float32),
                threshold_used=float(fold_threshold),
            )

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    if collect_stimulus_metrics:
        _save_stimulus_metrics_artifacts(
            model_name=name,
            output_dir=output_dir,
            classes=classes,
            stimulus_metrics_rows=stimulus_metrics_rows,
            stimulus_aggregate_cm=stimulus_aggregate_cm,
        )
    return results


def _evaluate_stimulus_level_eeg_classifier(
    *,
    name: str,
    eeg_model: str,
    epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    stim_ids: np.ndarray,
    fs_hz: float,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    class_weight: Optional[str],
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
    fbcsp_n_components: int,
    fbcsp_oversample: Optional[str],
    optimize_threshold: bool,
    threshold_metric: str,
    threshold_grid: Optional[np.ndarray],
    fixed_threshold: float,
    threshold_rows: Optional[List[Dict[str, object]]],
    require_all_classes_in_test_fold: bool,
    diagnostics: bool,
    diagnostics_rows: Optional[List[Dict[str, object]]],
    prosody_features: Optional[np.ndarray],
    uncertainty_metric: str,
    uncertainty_threshold: float,
    prosody_wrong_rows: Optional[List[Dict[str, object]]],
    stim_pooling: str = "mean",
    trim_ratio: float = 0.2,
    stim_classifier: str = "linear",
    fbcsp_head: str = "linear",
    fbcsp_bottleneck_dim: int = 32,
    fbcsp_dropout: float = 0.2,
    loss_type: str = "ce",
    class_balance: str = "none",
    focal_gamma: float = 2.0,
    stim_enhancer: str = "none",
    enhancer_hidden_dim: int = 32,
    enhancer_dropout: float = 0.1,
    mlp_hidden_dim: int = 64,
    mlp_dropout: float = 0.2,
    mlp_epochs: int = 60,
    mlp_lr: float = 1e-3,
    mlp_weight_decay: float = 1e-4,
    mlp_patience: int = 10,
    attn_hidden_dim: int = 32,
    attn_dropout: float = 0.1,
    attn_epochs: int = 50,
    attn_lr: float = 1e-3,
    attn_weight_decay: float = 1e-4,
    attn_patience: int = 8,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels.tolist()))
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []
    fbcsp_head_name = _parse_fbcsp_head(fbcsp_head)
    loss_type_name = _parse_loss_type(loss_type)
    class_balance_name = _parse_class_balance(class_balance)
    focal_gamma_value = float(focal_gamma)

    effective_stim_classifier = str(stim_classifier)
    effective_stim_head_type = "mlp"
    effective_mlp_dropout = float(mlp_dropout)
    effective_loss_type = "ce"
    effective_class_balance = "none"
    effective_focal_gamma = 2.0
    if eeg_model in {"fbcsp_lda", "fbcsp_logreg"} and stim_pooling == "mean":
        selected_head = fbcsp_head_name
        if selected_head == "linear" and str(stim_classifier).strip().lower() == "mlp":
            selected_head = "mlp"
        if selected_head == "linear":
            effective_stim_classifier = "linear"
            effective_stim_head_type = "mlp"
        else:
            effective_stim_classifier = "mlp"
            effective_stim_head_type = selected_head
            effective_mlp_dropout = float(fbcsp_dropout)
        effective_loss_type = loss_type_name
        effective_class_balance = class_balance_name
        effective_focal_gamma = float(focal_gamma_value)
        logger.info(
            "%s fbcsp stimulus-head config: head=%s classifier=%s loss=%s class_balance=%s bottleneck_dim=%d dropout=%.3f focal_gamma=%.3f",
            name,
            selected_head,
            effective_stim_classifier,
            effective_loss_type,
            effective_class_balance,
            int(fbcsp_bottleneck_dim),
            float(effective_mlp_dropout),
            float(effective_focal_gamma),
        )
    else:
        if fbcsp_head_name != "linear":
            logger.warning(
                "%s --fbcsp-head=%s applies only to FBCSP stimulus mean-pooling runs; current eeg_model=%s pooling=%s.",
                name,
                fbcsp_head_name,
                eeg_model,
                stim_pooling,
            )
        if loss_type_name != "ce" or class_balance_name != "none":
            logger.warning(
                "%s --loss-type/--class-balance are applied only to FBCSP stimulus heads; using default CE for current setup.",
                name,
            )

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(epochs, labels, groups)):
        logger.info(
            "Stimulus-level EEG fold=%d model=%s pooling=%s classifier=%s head_type=%s enhancer=%s train_rows=%d test_rows=%d",
            fold_idx,
            eeg_model,
            stim_pooling,
            effective_stim_classifier,
            effective_stim_head_type,
            stim_enhancer,
            train_idx.shape[0],
            test_idx.shape[0],
        )

        train_epochs = np.asarray(epochs[train_idx], dtype=np.float32)
        test_epochs = np.asarray(epochs[test_idx], dtype=np.float32)
        train_labels_rows = labels[train_idx].astype(object)
        test_labels_rows = labels[test_idx].astype(object)
        train_stims_rows = stim_ids[train_idx].astype(object)
        test_stims_rows = stim_ids[test_idx].astype(object)

        if eeg_model == "riemannfbts":
            train_row_features, test_row_features = _extract_riemann_fbts_features_train_test(
                train_epochs=train_epochs,
                test_epochs=test_epochs,
                fs_hz=fs_hz,
                cov_estimator=cov_estimator,
                metric=metric,
                filterbank_bands=filterbank_bands,
                pre_bandpass_low_hz=pre_bandpass_low_hz,
                pre_bandpass_high_hz=pre_bandpass_high_hz,
                notch_hz=notch_hz,
                notch_q=notch_q,
                train_channel_zscore=train_channel_zscore,
            )
        elif eeg_model in {"fbcsp_lda", "fbcsp_logreg"}:
            oversample_mode = _resolve_fbcsp_oversample_for_backend(
                backend=eeg_model,
                requested=fbcsp_oversample,
            )
            train_row_features, test_row_features = _extract_fbcsp_features_train_test(
                train_epochs=train_epochs,
                train_labels=train_labels_rows,
                test_epochs=test_epochs,
                fs_hz=fs_hz,
                filterbank_bands=filterbank_bands,
                n_components=fbcsp_n_components,
                fbcsp_oversample=oversample_mode,
                oversample_seed=seed + fold_idx,
                oversample_context=f"stimulus_level outer_fold={fold_idx} backend={eeg_model}",
            )
        else:
            raise ValueError(f"Stimulus-level EEG mode unsupported eeg_model={eeg_model}")

        train_bags = _build_stimulus_bags(
            row_features=train_row_features,
            row_labels=train_labels_rows,
            stim_ids=train_stims_rows,
            context=f"{name} fold={fold_idx} train bags",
        )
        test_bags = _build_stimulus_bags(
            row_features=test_row_features,
            row_labels=test_labels_rows,
            stim_ids=test_stims_rows,
            context=f"{name} fold={fold_idx} test bags",
        )
        _log_bag_statistics(
            model_name=name,
            fold_idx=fold_idx,
            split_name="train",
            bags=train_bags,
        )
        _log_bag_statistics(
            model_name=name,
            fold_idx=fold_idx,
            split_name="test",
            bags=test_bags,
        )

        y_train_stim = np.asarray([bag.label for bag in train_bags], dtype=object)
        y_test_stim = np.asarray([bag.label for bag in test_bags], dtype=object)
        train_stim_ids = np.asarray([bag.stim_id for bag in train_bags], dtype=object)
        test_stim_ids = np.asarray([bag.stim_id for bag in test_bags], dtype=object)
        train_counts = np.asarray([int(bag.features.shape[0]) for bag in train_bags], dtype=np.int64)
        test_counts = np.asarray([int(bag.features.shape[0]) for bag in test_bags], dtype=np.int64)

        if require_all_classes_in_test_fold:
            _assert_fold_has_all_classes(
                y_true=y_test_stim,
                classes=classes,
                fold_idx=fold_idx,
                model_name=name,
            )
        logger.info(
            "%s fold=%d aggregated rows->stimuli: train %d->%d (mean_rows_per_stim=%.2f), "
            "test %d->%d (mean_rows_per_stim=%.2f)",
            name,
            int(fold_idx),
            int(train_idx.shape[0]),
            int(len(train_bags)),
            float(train_counts.mean()) if train_counts.size else 0.0,
            int(test_idx.shape[0]),
            int(len(test_bags)),
            float(test_counts.mean()) if test_counts.size else 0.0,
        )

        if threshold_grid is None:
            threshold_grid_local = np.round(np.linspace(0.10, 0.90, 17), 4).astype(np.float64)
        else:
            threshold_grid_local = np.asarray(threshold_grid, dtype=np.float64)

        fold_threshold = float(fixed_threshold)
        selected_metric = float("nan")
        if stim_pooling in {"mean", "median", "trimmed_mean"}:
            train_X_stim, train_trim_fallback = _pool_stimulus_bags(
                bags=train_bags,
                pooling=stim_pooling,
                trim_ratio=float(trim_ratio),
                model_name=name,
                fold_idx=fold_idx,
                split_name="train",
                trimmed_fallback="mean",
            )
            test_X_stim, test_trim_fallback = _pool_stimulus_bags(
                bags=test_bags,
                pooling=stim_pooling,
                trim_ratio=float(trim_ratio),
                model_name=name,
                fold_idx=fold_idx,
                split_name="test",
                trimmed_fallback="mean",
            )
            if stim_pooling == "trimmed_mean":
                logger.info(
                    "%s fold=%d trimmed_mean fallback summary: train=%d/%d test=%d/%d",
                    name,
                    int(fold_idx),
                    int(train_trim_fallback),
                    int(len(train_bags)),
                    int(test_trim_fallback),
                    int(len(test_bags)),
                )

            if len(classes) == 2 and bool(optimize_threshold):
                unique_train_groups = np.unique(train_stim_ids)
                inner_splits = min(5, int(unique_train_groups.shape[0]))
                if inner_splits >= 2:
                    inner_oof = np.zeros((train_X_stim.shape[0], len(classes)), dtype=np.float32)
                    inner_filled = np.zeros(train_X_stim.shape[0], dtype=bool)
                    rel_idx = np.arange(train_X_stim.shape[0], dtype=np.int64)
                    inner_splitter = GroupKFold(n_splits=inner_splits)
                    for inner_fold_idx, (inner_train_rel, inner_val_rel) in enumerate(
                        inner_splitter.split(
                            rel_idx,
                            y_train_stim,
                            train_stim_ids,
                        )
                    ):
                        inner_proba, _ = _fit_predict_stimulus_classifier_proba(
                            stim_classifier=effective_stim_classifier,
                            stim_enhancer=stim_enhancer,
                            stim_head_type=effective_stim_head_type,
                            eeg_model=eeg_model,
                            train_X_stim=train_X_stim[inner_train_rel],
                            train_y_stim=y_train_stim[inner_train_rel],
                            train_groups=train_stim_ids[inner_train_rel],
                            test_X_stim=train_X_stim[inner_val_rel],
                            classes=classes,
                            seed=seed + (fold_idx * 100) + int(inner_fold_idx),
                            class_weight=class_weight,
                            fixed_threshold=float(fixed_threshold),
                            mlp_hidden_dim=int(mlp_hidden_dim),
                            fbcsp_bottleneck_dim=int(fbcsp_bottleneck_dim),
                            mlp_dropout=float(effective_mlp_dropout),
                            mlp_epochs=int(mlp_epochs),
                            mlp_lr=float(mlp_lr),
                            mlp_weight_decay=float(mlp_weight_decay),
                            mlp_patience=int(mlp_patience),
                            loss_type=effective_loss_type,
                            class_balance=effective_class_balance,
                            focal_gamma=float(effective_focal_gamma),
                            enhancer_hidden_dim=int(enhancer_hidden_dim),
                            enhancer_dropout=float(enhancer_dropout),
                            model_name=name,
                            fold_idx=fold_idx,
                        )
                        inner_oof[inner_val_rel] = inner_proba
                        inner_filled[inner_val_rel] = True
                    if bool(np.all(inner_filled)):
                        fold_threshold, selected_metric = _select_binary_threshold(
                            proba=inner_oof,
                            y_true=y_train_stim.astype(object),
                            classes=classes,
                            threshold_grid=threshold_grid_local,
                            threshold_metric=threshold_metric,
                            fixed_threshold=float(fixed_threshold),
                        )
                    else:
                        logger.warning(
                            "%s fold=%d threshold optimization incomplete; using fixed threshold %.3f",
                            name,
                            int(fold_idx),
                            float(fixed_threshold),
                        )
                else:
                    logger.warning(
                        "%s fold=%d has <2 inner groups; using fixed threshold %.3f",
                        name,
                        int(fold_idx),
                        float(fixed_threshold),
                    )
            test_proba, preds = _fit_predict_stimulus_classifier_proba(
                stim_classifier=effective_stim_classifier,
                stim_enhancer=stim_enhancer,
                stim_head_type=effective_stim_head_type,
                eeg_model=eeg_model,
                train_X_stim=train_X_stim,
                train_y_stim=y_train_stim,
                train_groups=train_stim_ids,
                test_X_stim=test_X_stim,
                classes=classes,
                seed=seed + (fold_idx * 1000) + 17,
                class_weight=class_weight,
                fixed_threshold=float(fold_threshold),
                mlp_hidden_dim=int(mlp_hidden_dim),
                fbcsp_bottleneck_dim=int(fbcsp_bottleneck_dim),
                mlp_dropout=float(effective_mlp_dropout),
                mlp_epochs=int(mlp_epochs),
                mlp_lr=float(mlp_lr),
                mlp_weight_decay=float(mlp_weight_decay),
                mlp_patience=int(mlp_patience),
                loss_type=effective_loss_type,
                class_balance=effective_class_balance,
                focal_gamma=float(effective_focal_gamma),
                enhancer_hidden_dim=int(enhancer_hidden_dim),
                enhancer_dropout=float(enhancer_dropout),
                model_name=name,
                fold_idx=fold_idx,
            )
        elif stim_pooling == "attention":
            if len(classes) == 2 and bool(optimize_threshold):
                unique_train_groups = np.unique(train_stim_ids)
                inner_splits = min(5, int(unique_train_groups.shape[0]))
                if inner_splits >= 2:
                    inner_oof = np.zeros((len(train_bags), len(classes)), dtype=np.float32)
                    inner_filled = np.zeros(len(train_bags), dtype=bool)
                    rel_idx = np.arange(len(train_bags), dtype=np.int64)
                    inner_splitter = GroupKFold(n_splits=inner_splits)
                    for inner_fold_idx, (inner_train_rel, inner_val_rel) in enumerate(
                        inner_splitter.split(rel_idx, y_train_stim, train_stim_ids)
                    ):
                        inner_train_bags = [train_bags[int(i)] for i in inner_train_rel.tolist()]
                        inner_val_bags = [train_bags[int(i)] for i in inner_val_rel.tolist()]
                        attn_bundle = _train_attention_stimulus_model(
                            train_bags=inner_train_bags,
                            classes=classes,
                            seed=seed + (fold_idx * 100) + inner_fold_idx,
                            class_weight=class_weight,
                            hidden_dim=int(attn_hidden_dim),
                            dropout=float(attn_dropout),
                            epochs=int(attn_epochs),
                            lr=float(attn_lr),
                            weight_decay=float(attn_weight_decay),
                            patience=int(attn_patience),
                            model_name=name,
                            fold_idx=fold_idx,
                        )
                        inner_proba, _ = _predict_attention_stimulus(
                            model_bundle=attn_bundle,
                            bags=inner_val_bags,
                            threshold=float(fixed_threshold),
                            output_weights_path=None,
                        )
                        inner_oof[inner_val_rel] = inner_proba
                        inner_filled[inner_val_rel] = True
                    if bool(np.all(inner_filled)):
                        fold_threshold, selected_metric = _select_binary_threshold(
                            proba=inner_oof,
                            y_true=y_train_stim.astype(object),
                            classes=classes,
                            threshold_grid=threshold_grid_local,
                            threshold_metric=threshold_metric,
                            fixed_threshold=float(fixed_threshold),
                        )
                    else:
                        logger.warning(
                            "%s fold=%d attention threshold optimization incomplete; using fixed threshold %.3f",
                            name,
                            int(fold_idx),
                            float(fixed_threshold),
                        )
                else:
                    logger.warning(
                        "%s fold=%d has <2 inner groups; using fixed threshold %.3f",
                        name,
                        int(fold_idx),
                        float(fixed_threshold),
                    )
            attn_model = _train_attention_stimulus_model(
                train_bags=train_bags,
                classes=classes,
                seed=seed + fold_idx,
                class_weight=class_weight,
                hidden_dim=int(attn_hidden_dim),
                dropout=float(attn_dropout),
                epochs=int(attn_epochs),
                lr=float(attn_lr),
                weight_decay=float(attn_weight_decay),
                patience=int(attn_patience),
                model_name=name,
                fold_idx=fold_idx,
            )
            weights_path = output_dir / f"attention_weights_{name}_fold{fold_idx}.csv"
            test_proba, preds = _predict_attention_stimulus(
                model_bundle=attn_model,
                bags=test_bags,
                threshold=float(fold_threshold),
                output_weights_path=weights_path,
            )
            logger.info("%s fold=%d saved attention weights to %s", name, int(fold_idx), weights_path)
        else:
            raise ValueError(f"Unknown stimulus pooling mode: {stim_pooling}")

        if len(classes) == 2:
            if threshold_rows is not None:
                threshold_rows.append(
                    {
                        "fold_id": int(fold_idx),
                        "model_name": str(name),
                        "selected_threshold": float(fold_threshold),
                        "inner_metric_best": float(selected_metric),
                        "threshold_metric": str(threshold_metric),
                    }
                )
            logger.info(
                "%s fold=%d selected_threshold=%.4f (fixed=%.4f optimize=%s)",
                name,
                int(fold_idx),
                float(fold_threshold),
                float(fixed_threshold),
                bool(optimize_threshold),
            )

        acc = float(accuracy_score(y_test_stim, preds))
        macro = float(f1_score(y_test_stim, preds, average="macro", zero_division=0))
        balanced = float(balanced_accuracy_score(y_test_stim, preds))
        results.append(
            EvaluationResult(
                classifier=name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        report = classification_report(
            y_test_stim,
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        if prosody_features is not None and (diagnostics or prosody_wrong_rows is not None):
            prosody_estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    multi_class="auto",
                    random_state=seed,
                    class_weight=class_weight,
                ),
            )
            prosody_estimator.fit(prosody_features[train_idx], labels[train_idx])
            prosody_test_row_proba = _predict_proba_aligned(
                prosody_estimator,
                prosody_features[test_idx],
                classes=classes,
            )
            prosody_test_proba_stim, prosody_y_stim, prosody_stims, _ = _aggregate_probabilities_by_stimulus(
                proba=prosody_test_row_proba,
                labels=test_labels_rows,
                stim_ids=test_stims_rows,
                classes=classes,
                context=f"{name} fold={fold_idx} prosody aggregation",
            )
            if not np.array_equal(prosody_stims, test_stim_ids) or not np.array_equal(prosody_y_stim, y_test_stim):
                raise RuntimeError(
                    f"{name} fold={fold_idx} prosody stimulus alignment mismatch."
                )
            prosody_pred_stim = _pred_from_proba(prosody_test_proba_stim, classes=classes)

            if diagnostics:
                rows = _build_diagnostics_rows(
                    classifier=name,
                    fold=fold_idx,
                    y_true=y_test_stim.astype(object),
                    y_pred_model=preds.astype(object),
                    y_pred_prosody=prosody_pred_stim.astype(object),
                    prosody_proba=prosody_test_proba_stim.astype(np.float32),
                    classes=classes,
                    uncertainty_metric=uncertainty_metric,
                    uncertainty_threshold=uncertainty_threshold,
                )
                if diagnostics_rows is not None:
                    diagnostics_rows.extend(rows)

            if prosody_wrong_rows is not None and len(classes) == 2:
                _append_prosody_wrong_analysis(
                    rows=prosody_wrong_rows,
                    output_dir=output_dir,
                    fold_idx=fold_idx,
                    model_name=name,
                    classes=classes,
                    stim_ids=test_stim_ids.astype(object),
                    y_true=y_test_stim.astype(object),
                    prosody_pred=prosody_pred_stim.astype(object),
                    model_pred=preds.astype(object),
                    model_proba=test_proba.astype(np.float32),
                    threshold_used=float(fold_threshold),
                )

        cm = confusion_matrix(y_test_stim, preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {fold_idx}")

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    return results


def _evaluate_stacking_classifier(
    name: str,
    X_prosody: np.ndarray,
    X_eeg_epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    fs_hz: float,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    class_weight: Optional[str],
    eeg_models: Sequence[str],
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
    fbcsp_n_components: int,
    fbcsp_oversample: Optional[str] = None,
    calibration: str = "temperature",
    calibration_min_samples: int = 100,
    inner_n_splits: int = 5,
    diagnostics: bool = False,
    diagnostics_rows: Optional[List[Dict[str, object]]] = None,
    calibration_rows: Optional[List[Dict[str, object]]] = None,
    uncertainty_metric: str = "maxprob",
    uncertainty_threshold: float = 0.6,
    stim_ids: Optional[np.ndarray] = None,
    collect_stimulus_metrics: bool = False,
    require_all_classes_in_test_fold: bool = False,
    optimize_threshold: bool = False,
    threshold_metric: str = "balanced_accuracy",
    threshold_grid: Optional[np.ndarray] = None,
    fixed_threshold: float = 0.5,
    threshold_rows: Optional[List[Dict[str, object]]] = None,
    prosody_wrong_rows: Optional[List[Dict[str, object]]] = None,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels.tolist()))
    eeg_expert_list = [str(model_name) for model_name in eeg_models]
    if not eeg_expert_list:
        raise ValueError("Stacking requires at least one EEG expert.")
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []
    base_rows: List[Dict[str, object]] = []
    stimulus_metrics_rows: List[Dict[str, object]] = []
    stimulus_aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X_prosody, labels, groups)):
        logger.info(
            "Stacking fold=%d train=%d test=%d",
            fold_idx,
            train_idx.shape[0],
            test_idx.shape[0],
        )
        y_train = labels[train_idx]
        y_test = labels[test_idx]
        if require_all_classes_in_test_fold:
            _assert_fold_has_all_classes(
                y_true=y_test,
                classes=classes,
                fold_idx=fold_idx,
                model_name=name,
            )
        groups_train = groups[train_idx]
        n_train = train_idx.shape[0]

        unique_train_groups = np.unique(groups_train)
        effective_inner_splits = min(int(inner_n_splits), int(unique_train_groups.shape[0]))
        if effective_inner_splits < 2:
            raise ValueError(
                "Stacking requires at least 2 unique groups in outer-train split for inner GroupKFold."
            )

        oof_prosody = np.zeros((n_train, len(classes)), dtype=np.float32)
        oof_eeg_map: Dict[str, np.ndarray] = {
            eeg_model: np.zeros((n_train, len(classes)), dtype=np.float32)
            for eeg_model in eeg_expert_list
        }
        oof_filled = np.zeros(n_train, dtype=bool)

        inner_splitter = GroupKFold(n_splits=effective_inner_splits)
        inner_indices = np.arange(n_train, dtype=np.int64)
        for inner_fold_idx, (inner_train_rel, inner_val_rel) in enumerate(
            inner_splitter.split(inner_indices, y_train, groups_train)
        ):
            inner_train_idx = train_idx[inner_train_rel]
            inner_val_idx = train_idx[inner_val_rel]

            prosody_estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    multi_class="auto",
                    random_state=seed,
                    class_weight=class_weight,
                ),
            )
            prosody_estimator.fit(X_prosody[inner_train_idx], labels[inner_train_idx])
            oof_prosody[inner_val_rel] = _predict_proba_aligned(
                prosody_estimator,
                X_prosody[inner_val_idx],
                classes=classes,
            )

            for eeg_model in eeg_expert_list:
                eeg_proba, _ = _fit_predict_eeg_expert_proba(
                    eeg_model=eeg_model,
                    train_epochs=X_eeg_epochs[inner_train_idx],
                    train_labels=labels[inner_train_idx],
                    test_epochs=X_eeg_epochs[inner_val_idx],
                    fs_hz=fs_hz,
                    classes=classes,
                    seed=seed,
                    class_weight=class_weight,
                    cov_estimator=cov_estimator,
                    metric=metric,
                    filterbank_bands=filterbank_bands,
                    pre_bandpass_low_hz=pre_bandpass_low_hz,
                    pre_bandpass_high_hz=pre_bandpass_high_hz,
                    notch_hz=notch_hz,
                    notch_q=notch_q,
                    train_channel_zscore=train_channel_zscore,
                    fbcsp_n_components=fbcsp_n_components,
                    fbcsp_oversample=fbcsp_oversample,
                    oversample_seed=seed + (fold_idx * 100) + inner_fold_idx,
                    oversample_context=(
                        f"stacking outer_fold={fold_idx} inner_fold={inner_fold_idx} "
                        f"expert={eeg_model}"
                    ),
                )
                oof_eeg_map[eeg_model][inner_val_rel] = eeg_proba
            oof_filled[inner_val_rel] = True

        if not bool(np.all(oof_filled)):
            missing = int((~oof_filled).sum())
            raise RuntimeError(f"Stacking OOF generation incomplete: missing {missing} samples.")

        prosody_calibrator = _fit_probability_calibrator(
            raw_proba=oof_prosody,
            y_true=y_train.astype(object),
            classes=classes,
            method=calibration,
            min_samples=calibration_min_samples,
            model_name="prosody",
            fold_idx=fold_idx,
        )
        _append_calibration_row(
            calibration_rows,
            fold_id=fold_idx,
            model_name="prosody",
            bundle=prosody_calibrator,
        )
        oof_meta_parts: List[np.ndarray] = [prosody_calibrator.transform(oof_prosody)]
        eeg_calibrators: Dict[str, _CalibrationBundle] = {}
        for eeg_model in eeg_expert_list:
            calibrator = _fit_probability_calibrator(
                raw_proba=oof_eeg_map[eeg_model],
                y_true=y_train.astype(object),
                classes=classes,
                method=calibration,
                min_samples=calibration_min_samples,
                model_name=eeg_model,
                fold_idx=fold_idx,
            )
            eeg_calibrators[eeg_model] = calibrator
            _append_calibration_row(
                calibration_rows,
                fold_id=fold_idx,
                model_name=eeg_model,
                bundle=calibrator,
            )
            oof_meta_parts.append(calibrator.transform(oof_eeg_map[eeg_model]))

        X_meta_train = np.concatenate(oof_meta_parts, axis=1)
        meta_estimator = LogisticRegression(
            max_iter=1000,
            multi_class="auto",
            random_state=seed,
            class_weight=class_weight,
        )
        meta_estimator.fit(X_meta_train, y_train)
        if calibration_rows is not None:
            calibration_rows.append(
                {
                    "fold_id": int(fold_idx),
                    "model_name": "meta",
                    "calibration_method_requested": "none",
                    "calibration_method_used": "none",
                    "fallback_used": False,
                    "calibration_sample_count": int(n_train),
                    "pre_log_loss": float("nan"),
                    "post_log_loss": float("nan"),
                }
            )

        prosody_full = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                multi_class="auto",
                random_state=seed,
                class_weight=class_weight,
            ),
        )
        prosody_full.fit(X_prosody[train_idx], y_train)
        prosody_test_raw = _predict_proba_aligned(prosody_full, X_prosody[test_idx], classes=classes)
        prosody_test_proba = prosody_calibrator.transform(prosody_test_raw)
        prosody_test_pred = _pred_from_proba(prosody_test_proba, classes=classes)

        eeg_test_proba_map: Dict[str, np.ndarray] = {}
        eeg_test_pred_map: Dict[str, np.ndarray] = {}
        for eeg_model in eeg_expert_list:
            eeg_test_raw, _ = _fit_predict_eeg_expert_proba(
                eeg_model=eeg_model,
                train_epochs=X_eeg_epochs[train_idx],
                train_labels=y_train,
                test_epochs=X_eeg_epochs[test_idx],
                fs_hz=fs_hz,
                classes=classes,
                seed=seed,
                class_weight=class_weight,
                cov_estimator=cov_estimator,
                metric=metric,
                filterbank_bands=filterbank_bands,
                pre_bandpass_low_hz=pre_bandpass_low_hz,
                pre_bandpass_high_hz=pre_bandpass_high_hz,
                notch_hz=notch_hz,
                notch_q=notch_q,
                train_channel_zscore=train_channel_zscore,
                fbcsp_n_components=fbcsp_n_components,
                fbcsp_oversample=fbcsp_oversample,
                oversample_seed=seed + (fold_idx * 100) + 77,
                oversample_context=f"stacking outer_fold={fold_idx} outer_refit expert={eeg_model}",
            )
            eeg_test_cal = eeg_calibrators[eeg_model].transform(eeg_test_raw)
            eeg_test_proba_map[eeg_model] = eeg_test_cal
            eeg_test_pred_map[eeg_model] = _pred_from_proba(eeg_test_cal, classes=classes)

        X_meta_test = np.concatenate(
            [prosody_test_proba] + [eeg_test_proba_map[eeg_model] for eeg_model in eeg_expert_list],
            axis=1,
        )
        fold_threshold = float(fixed_threshold)
        selected_metric = float("nan")
        if threshold_grid is None:
            threshold_grid_local = np.round(np.linspace(0.10, 0.90, 17), 4).astype(np.float64)
        else:
            threshold_grid_local = np.asarray(threshold_grid, dtype=np.float64)
        if hasattr(meta_estimator, "predict_proba"):
            test_proba = _predict_proba_aligned(meta_estimator, X_meta_test, classes=classes)
        else:
            test_proba = _one_hot_proba_from_preds(
                meta_estimator.predict(X_meta_test).astype(object),
                classes=classes,
            )

        if len(classes) == 2:
            if bool(optimize_threshold):
                unique_train_groups = np.unique(groups_train)
                inner_threshold_splits = min(5, int(unique_train_groups.shape[0]))
                if inner_threshold_splits >= 2:
                    meta_oof = np.zeros((X_meta_train.shape[0], len(classes)), dtype=np.float32)
                    meta_filled = np.zeros(X_meta_train.shape[0], dtype=bool)
                    rel_idx = np.arange(X_meta_train.shape[0], dtype=np.int64)
                    meta_inner_splitter = GroupKFold(n_splits=inner_threshold_splits)
                    for inner_train_rel, inner_val_rel in meta_inner_splitter.split(
                        rel_idx,
                        y_train,
                        groups_train,
                    ):
                        meta_inner = LogisticRegression(
                            max_iter=1000,
                            multi_class="auto",
                            random_state=seed,
                            class_weight=class_weight,
                        )
                        meta_inner.fit(X_meta_train[inner_train_rel], y_train[inner_train_rel])
                        meta_oof[inner_val_rel] = _predict_proba_aligned(
                            meta_inner,
                            X_meta_train[inner_val_rel],
                            classes=classes,
                        )
                        meta_filled[inner_val_rel] = True
                    if bool(np.all(meta_filled)):
                        fold_threshold, selected_metric = _select_binary_threshold(
                            proba=meta_oof,
                            y_true=y_train.astype(object),
                            classes=classes,
                            threshold_grid=threshold_grid_local,
                            threshold_metric=threshold_metric,
                            fixed_threshold=float(fixed_threshold),
                        )
                    else:
                        logger.warning(
                            "%s fold=%d threshold optimization incomplete; using fixed threshold %.3f",
                            name,
                            int(fold_idx),
                            float(fixed_threshold),
                        )
                else:
                    logger.warning(
                        "%s fold=%d has <2 inner groups; using fixed threshold %.3f",
                        name,
                        int(fold_idx),
                        float(fixed_threshold),
                    )
            preds = _binary_predictions_from_threshold(
                proba=test_proba,
                classes=classes,
                threshold=float(fold_threshold),
            )
            if threshold_rows is not None:
                threshold_rows.append(
                    {
                        "fold_id": int(fold_idx),
                        "model_name": str(name),
                        "selected_threshold": float(fold_threshold),
                        "inner_metric_best": float(selected_metric),
                        "threshold_metric": str(threshold_metric),
                    }
                )
            logger.info(
                "%s fold=%d selected_threshold=%.4f (fixed=%.4f optimize=%s)",
                name,
                int(fold_idx),
                float(fold_threshold),
                float(fixed_threshold),
                bool(optimize_threshold),
            )
        else:
            preds = meta_estimator.predict(X_meta_test).astype(object)

        acc = accuracy_score(y_test, preds)
        macro = f1_score(y_test, preds, average="macro", zero_division=0)
        balanced = balanced_accuracy_score(y_test, preds)
        results.append(
            EvaluationResult(
                classifier=name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        report = classification_report(
            y_test,
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        base_rows.append(
            {
                "classifier": "StackingBaseProsodyLogReg",
                "fold": fold_idx,
                "accuracy": accuracy_score(y_test, prosody_test_pred),
                "macro_f1": f1_score(y_test, prosody_test_pred, average="macro", zero_division=0),
            }
        )
        for eeg_model in eeg_expert_list:
            base_rows.append(
                {
                    "classifier": f"StackingBaseEEG_{eeg_model}",
                    "fold": fold_idx,
                    "accuracy": accuracy_score(y_test, eeg_test_pred_map[eeg_model]),
                    "macro_f1": f1_score(
                        y_test,
                        eeg_test_pred_map[eeg_model],
                        average="macro",
                        zero_division=0,
                    ),
                }
            )

        if diagnostics:
            rows = _build_diagnostics_rows(
                classifier=name,
                fold=fold_idx,
                y_true=y_test.astype(object),
                y_pred_model=preds.astype(object),
                y_pred_prosody=prosody_test_pred.astype(object),
                prosody_proba=prosody_test_proba,
                classes=classes,
                uncertainty_metric=uncertainty_metric,
                uncertainty_threshold=uncertainty_threshold,
            )
            if diagnostics_rows is not None:
                diagnostics_rows.extend(rows)
        if prosody_wrong_rows is not None and len(classes) == 2:
            fold_stim_ids = (
                stim_ids[test_idx].astype(object)
                if stim_ids is not None
                else np.asarray([f"row_{i}" for i in test_idx], dtype=object)
            )
            _append_prosody_wrong_analysis(
                rows=prosody_wrong_rows,
                output_dir=output_dir,
                fold_idx=fold_idx,
                model_name=name,
                classes=classes,
                stim_ids=fold_stim_ids,
                y_true=y_test.astype(object),
                prosody_pred=prosody_test_pred.astype(object),
                model_pred=preds.astype(object),
                model_proba=test_proba.astype(np.float32),
                threshold_used=float(fold_threshold),
            )

        cm = confusion_matrix(y_test, preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {fold_idx}")

        if collect_stimulus_metrics:
            if stim_ids is None:
                raise ValueError("collect_stimulus_metrics=True requires stim_ids in _evaluate_stacking_classifier")
            stim_row, stim_cm = _compute_stimulus_fold_outputs(
                model_name=name,
                fold_idx=fold_idx,
                output_dir=output_dir,
                classes=classes,
                stim_ids=stim_ids[test_idx],
                y_true=y_test.astype(object),
                y_pred=preds.astype(object),
                y_proba=test_proba.astype(np.float32),
            )
            stimulus_metrics_rows.append(stim_row)
            stimulus_aggregate_cm += stim_cm

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    if collect_stimulus_metrics:
        _save_stimulus_metrics_artifacts(
            model_name=name,
            output_dir=output_dir,
            classes=classes,
            stimulus_metrics_rows=stimulus_metrics_rows,
            stimulus_aggregate_cm=stimulus_aggregate_cm,
        )
    metrics_bases_path = output_dir / "metrics_bases.csv"
    pd.DataFrame(base_rows).to_csv(metrics_bases_path, index=False)
    logger.info("Saved stacking base metrics to %s", metrics_bases_path)
    return results


def _evaluate_correction_classifier(
    name: str,
    X_prosody: np.ndarray,
    X_eeg_epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    fs_hz: float,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    class_weight: Optional[str],
    eeg_model: str,
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
    fbcsp_n_components: int,
    fbcsp_oversample: Optional[str] = None,
    uncertainty_metric: str = "maxprob",
    uncertainty_threshold: float = 0.6,
    diagnostics: bool = False,
    diagnostics_rows: Optional[List[Dict[str, object]]] = None,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels.tolist()))
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []
    base_rows: List[Dict[str, object]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X_prosody, labels, groups)):
        logger.info(
            "Correction fold=%d train=%d test=%d",
            fold_idx,
            train_idx.shape[0],
            test_idx.shape[0],
        )
        y_train = labels[train_idx]
        y_test = labels[test_idx]

        prosody_estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                multi_class="auto",
                random_state=seed,
                class_weight=class_weight,
            ),
        )
        prosody_estimator.fit(X_prosody[train_idx], y_train)
        prosody_test_proba = _predict_proba_aligned(prosody_estimator, X_prosody[test_idx], classes=classes)
        prosody_test_pred = np.asarray(
            [str(classes[int(i)]) for i in np.argmax(prosody_test_proba, axis=1)],
            dtype=object,
        )

        _, eeg_test_pred = _fit_predict_eeg_expert_proba(
            eeg_model=eeg_model,
            train_epochs=X_eeg_epochs[train_idx],
            train_labels=y_train,
            test_epochs=X_eeg_epochs[test_idx],
            fs_hz=fs_hz,
            classes=classes,
            seed=seed,
            class_weight=class_weight,
            cov_estimator=cov_estimator,
            metric=metric,
            filterbank_bands=filterbank_bands,
            pre_bandpass_low_hz=pre_bandpass_low_hz,
            pre_bandpass_high_hz=pre_bandpass_high_hz,
            notch_hz=notch_hz,
            notch_q=notch_q,
            train_channel_zscore=train_channel_zscore,
            fbcsp_n_components=fbcsp_n_components,
            fbcsp_oversample=fbcsp_oversample,
            oversample_seed=seed + fold_idx,
            oversample_context=f"correction outer_fold={fold_idx} expert={eeg_model}",
        )

        uncertainty_scores = _compute_uncertainty_values(prosody_test_proba, uncertainty_metric)
        confident_mask = _confidence_mask_from_values(
            uncertainty_scores,
            metric=uncertainty_metric,
            threshold=float(uncertainty_threshold),
        )
        preds = np.where(confident_mask, prosody_test_pred, eeg_test_pred).astype(object)

        acc = accuracy_score(y_test, preds)
        macro = f1_score(y_test, preds, average="macro", zero_division=0)
        balanced = balanced_accuracy_score(y_test, preds)
        results.append(
            EvaluationResult(
                classifier=name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        report = classification_report(
            y_test,
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        base_rows.append(
            {
                "classifier": "CorrectionBaseProsodyLogReg",
                "fold": fold_idx,
                "accuracy": accuracy_score(y_test, prosody_test_pred),
                "macro_f1": f1_score(y_test, prosody_test_pred, average="macro", zero_division=0),
            }
        )
        base_rows.append(
            {
                "classifier": f"CorrectionBaseEEG_{eeg_model}",
                "fold": fold_idx,
                "accuracy": accuracy_score(y_test, eeg_test_pred),
                "macro_f1": f1_score(y_test, eeg_test_pred, average="macro", zero_division=0),
            }
        )

        if diagnostics:
            rows = _build_diagnostics_rows(
                classifier=name,
                fold=fold_idx,
                y_true=y_test.astype(object),
                y_pred_model=preds.astype(object),
                y_pred_prosody=prosody_test_pred.astype(object),
                prosody_proba=prosody_test_proba,
                classes=classes,
                uncertainty_metric=uncertainty_metric,
                uncertainty_threshold=uncertainty_threshold,
            )
            if diagnostics_rows is not None:
                diagnostics_rows.extend(rows)

        cm = confusion_matrix(y_test, preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {fold_idx}")

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    metrics_bases_path = output_dir / "metrics_bases.csv"
    pd.DataFrame(base_rows).to_csv(metrics_bases_path, index=False)
    logger.info("Saved correction base metrics to %s", metrics_bases_path)
    return results


def _evaluate_moe_gating_classifier(
    *,
    name: str,
    X_prosody: np.ndarray,
    X_eeg_epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    fs_hz: float,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    class_weight: Optional[str],
    eeg_model: str,
    cov_estimator: str,
    metric: str,
    filterbank_bands: Sequence[Tuple[str, float, float]],
    pre_bandpass_low_hz: float,
    pre_bandpass_high_hz: float,
    notch_hz: float,
    notch_q: float,
    train_channel_zscore: bool,
    fbcsp_n_components: int,
    fbcsp_oversample: Optional[str],
    calibration: str,
    calibration_min_samples: int,
    uncertainty_metric: str,
    uncertainty_threshold: float,
    inner_n_splits: int = 5,
    diagnostics: bool = False,
    diagnostics_rows: Optional[List[Dict[str, object]]] = None,
    calibration_rows: Optional[List[Dict[str, object]]] = None,
    speaker_gender: Optional[np.ndarray] = None,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels.tolist()))
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []
    base_rows: List[Dict[str, object]] = []
    gate_rows: List[Dict[str, object]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X_prosody, labels, groups)):
        logger.info(
            "MoE-gating fold=%d train=%d test=%d",
            fold_idx,
            train_idx.shape[0],
            test_idx.shape[0],
        )
        y_train = labels[train_idx].astype(object)
        y_test = labels[test_idx].astype(object)
        groups_train = groups[train_idx]

        unique_train_groups = np.unique(groups_train)
        effective_inner_splits = min(int(inner_n_splits), int(unique_train_groups.shape[0]))
        if effective_inner_splits < 2:
            raise ValueError(
                "moe_gating requires at least 2 unique groups in outer-train split for inner GroupKFold."
            )

        n_train = int(train_idx.shape[0])
        oof_prosody = np.zeros((n_train, len(classes)), dtype=np.float32)
        oof_eeg = np.zeros((n_train, len(classes)), dtype=np.float32)
        oof_filled = np.zeros(n_train, dtype=bool)

        inner_splitter = GroupKFold(n_splits=effective_inner_splits)
        inner_indices = np.arange(n_train, dtype=np.int64)
        for inner_fold_idx, (inner_train_rel, inner_val_rel) in enumerate(
            inner_splitter.split(inner_indices, y_train, groups_train)
        ):
            inner_train_idx = train_idx[inner_train_rel]
            inner_val_idx = train_idx[inner_val_rel]

            prosody_estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    multi_class="auto",
                    random_state=seed,
                    class_weight=class_weight,
                ),
            )
            prosody_estimator.fit(X_prosody[inner_train_idx], labels[inner_train_idx])
            oof_prosody[inner_val_rel] = _predict_proba_aligned(
                prosody_estimator,
                X_prosody[inner_val_idx],
                classes=classes,
            )

            eeg_proba, _ = _fit_predict_eeg_expert_proba(
                eeg_model=eeg_model,
                train_epochs=X_eeg_epochs[inner_train_idx],
                train_labels=labels[inner_train_idx],
                test_epochs=X_eeg_epochs[inner_val_idx],
                fs_hz=fs_hz,
                classes=classes,
                seed=seed,
                class_weight=class_weight,
                cov_estimator=cov_estimator,
                metric=metric,
                filterbank_bands=filterbank_bands,
                pre_bandpass_low_hz=pre_bandpass_low_hz,
                pre_bandpass_high_hz=pre_bandpass_high_hz,
                notch_hz=notch_hz,
                notch_q=notch_q,
                train_channel_zscore=train_channel_zscore,
                fbcsp_n_components=fbcsp_n_components,
                fbcsp_oversample=fbcsp_oversample,
                oversample_seed=seed + (fold_idx * 100) + inner_fold_idx,
                oversample_context=(
                    f"moe outer_fold={fold_idx} inner_fold={inner_fold_idx} "
                    f"expert={eeg_model}"
                ),
            )
            oof_eeg[inner_val_rel] = eeg_proba
            oof_filled[inner_val_rel] = True

        if not bool(np.all(oof_filled)):
            missing = int((~oof_filled).sum())
            raise RuntimeError(f"MoE-gating OOF generation incomplete: missing {missing} samples.")

        prosody_calibrator = _fit_probability_calibrator(
            raw_proba=oof_prosody,
            y_true=y_train.astype(object),
            classes=classes,
            method=calibration,
            min_samples=calibration_min_samples,
            model_name="prosody",
            fold_idx=fold_idx,
        )
        eeg_calibrator = _fit_probability_calibrator(
            raw_proba=oof_eeg,
            y_true=y_train.astype(object),
            classes=classes,
            method=calibration,
            min_samples=calibration_min_samples,
            model_name=eeg_model,
            fold_idx=fold_idx,
        )
        _append_calibration_row(
            calibration_rows,
            fold_id=fold_idx,
            model_name="prosody",
            bundle=prosody_calibrator,
        )
        _append_calibration_row(
            calibration_rows,
            fold_id=fold_idx,
            model_name=eeg_model,
            bundle=eeg_calibrator,
        )

        oof_prosody_cal = prosody_calibrator.transform(oof_prosody)
        oof_eeg_cal = eeg_calibrator.transform(oof_eeg)
        oof_prosody_pred = _pred_from_proba(oof_prosody_cal, classes=classes)
        oof_eeg_pred = _pred_from_proba(oof_eeg_cal, classes=classes)
        gate_target = (
            (oof_eeg_pred == y_train) & (oof_prosody_pred != y_train)
        ).astype(np.int64)
        gate_gender_train = speaker_gender[train_idx] if speaker_gender is not None else None
        gate_X_train = _prosody_gate_features(oof_prosody_cal, speaker_gender=gate_gender_train)

        gate_estimator = None
        gate_constant_weight: Optional[float] = None
        if np.unique(gate_target).shape[0] < 2:
            gate_constant_weight = float(gate_target.mean()) if gate_target.size else 0.0
            logger.info(
                "MoE gate fold=%d has a single target class; using constant weight=%.3f",
                fold_idx,
                gate_constant_weight,
            )
        else:
            gate_estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    random_state=seed,
                    class_weight=class_weight,
                ),
            )
            gate_estimator.fit(gate_X_train, gate_target)
        if calibration_rows is not None:
            calibration_rows.append(
                {
                    "fold_id": int(fold_idx),
                    "model_name": "gate",
                    "calibration_method_requested": "none",
                    "calibration_method_used": "none",
                    "fallback_used": False,
                    "calibration_sample_count": int(n_train),
                    "pre_log_loss": float("nan"),
                    "post_log_loss": float("nan"),
                }
            )

        prosody_full = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                multi_class="auto",
                random_state=seed,
                class_weight=class_weight,
            ),
        )
        prosody_full.fit(X_prosody[train_idx], y_train)
        prosody_test_raw = _predict_proba_aligned(prosody_full, X_prosody[test_idx], classes=classes)
        prosody_test_proba = prosody_calibrator.transform(prosody_test_raw)
        prosody_test_pred = _pred_from_proba(prosody_test_proba, classes=classes)

        eeg_test_raw, _ = _fit_predict_eeg_expert_proba(
            eeg_model=eeg_model,
            train_epochs=X_eeg_epochs[train_idx],
            train_labels=y_train,
            test_epochs=X_eeg_epochs[test_idx],
            fs_hz=fs_hz,
            classes=classes,
            seed=seed,
            class_weight=class_weight,
            cov_estimator=cov_estimator,
            metric=metric,
            filterbank_bands=filterbank_bands,
            pre_bandpass_low_hz=pre_bandpass_low_hz,
            pre_bandpass_high_hz=pre_bandpass_high_hz,
            notch_hz=notch_hz,
            notch_q=notch_q,
            train_channel_zscore=train_channel_zscore,
            fbcsp_n_components=fbcsp_n_components,
            fbcsp_oversample=fbcsp_oversample,
            oversample_seed=seed + fold_idx,
            oversample_context=f"moe outer_fold={fold_idx} outer_refit expert={eeg_model}",
        )
        eeg_test_proba = eeg_calibrator.transform(eeg_test_raw)
        eeg_test_pred = _pred_from_proba(eeg_test_proba, classes=classes)

        gate_gender_test = speaker_gender[test_idx] if speaker_gender is not None else None
        gate_X_test = _prosody_gate_features(prosody_test_proba, speaker_gender=gate_gender_test)
        if gate_estimator is None:
            w_test = np.full(gate_X_test.shape[0], float(gate_constant_weight or 0.0), dtype=np.float32)
        else:
            gate_proba = gate_estimator.predict_proba(gate_X_test)
            gate_classes = [int(value) for value in gate_estimator.named_steps["logisticregression"].classes_]
            if 1 in gate_classes:
                w_test = gate_proba[:, gate_classes.index(1)].astype(np.float32)
            else:
                w_test = np.zeros(gate_X_test.shape[0], dtype=np.float32)

        final_proba = (
            w_test[:, None] * eeg_test_proba.astype(np.float32)
            + (1.0 - w_test[:, None]) * prosody_test_proba.astype(np.float32)
        )
        preds = _pred_from_proba(final_proba, classes=classes)

        acc = float(accuracy_score(y_test, preds))
        macro = float(f1_score(y_test, preds, average="macro", zero_division=0))
        balanced = float(balanced_accuracy_score(y_test, preds))
        results.append(
            EvaluationResult(
                classifier=name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
                balanced_accuracy=balanced,
            )
        )

        report = classification_report(
            y_test,
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        for label_name in classes:
            if label_name not in report:
                continue
            metrics_row = report[label_name]
            per_class_rows.append(
                {
                    "classifier": name,
                    "fold": fold_idx,
                    "label": label_name,
                    "precision": metrics_row.get("precision", 0.0),
                    "recall": metrics_row.get("recall", 0.0),
                    "f1": metrics_row.get("f1-score", 0.0),
                    "support": metrics_row.get("support", 0.0),
                }
            )

        base_rows.append(
            {
                "classifier": "MoEBaseProsodyLogReg",
                "fold": fold_idx,
                "accuracy": accuracy_score(y_test, prosody_test_pred),
                "macro_f1": f1_score(y_test, prosody_test_pred, average="macro", zero_division=0),
            }
        )
        base_rows.append(
            {
                "classifier": f"MoEBaseEEG_{eeg_model}",
                "fold": fold_idx,
                "accuracy": accuracy_score(y_test, eeg_test_pred),
                "macro_f1": f1_score(y_test, eeg_test_pred, average="macro", zero_division=0),
            }
        )

        gate_coverage = float(np.mean(w_test >= 0.5)) if w_test.size else float("nan")
        prosody_wrong_mask = prosody_test_pred != y_test
        gate_correct_rate = (
            float(np.mean(preds[prosody_wrong_mask] == y_test[prosody_wrong_mask]))
            if bool(np.any(prosody_wrong_mask))
            else float("nan")
        )
        gate_rows.append(
            {
                "classifier": name,
                "fold": fold_idx,
                "gate_coverage": gate_coverage,
                "gate_correct_rate": gate_correct_rate,
            }
        )

        if diagnostics:
            rows = _build_diagnostics_rows(
                classifier=name,
                fold=fold_idx,
                y_true=y_test.astype(object),
                y_pred_model=preds.astype(object),
                y_pred_prosody=prosody_test_pred.astype(object),
                prosody_proba=prosody_test_proba,
                classes=classes,
                uncertainty_metric=uncertainty_metric,
                uncertainty_threshold=uncertainty_threshold,
                gate_coverage=gate_coverage,
                gate_correct_rate=gate_correct_rate,
            )
            if diagnostics_rows is not None:
                diagnostics_rows.extend(rows)

        cm = confusion_matrix(y_test, preds, labels=classes)
        aggregate_cm += cm
        cm_path = output_dir / f"confusion_matrix_{name}_fold{fold_idx}.png"
        _save_confusion_matrix(cm, classes, cm_path, title=f"{name} Fold {fold_idx}")

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    metrics_bases_path = output_dir / "metrics_bases.csv"
    pd.DataFrame(base_rows).to_csv(metrics_bases_path, index=False)
    gate_metrics_path = output_dir / "gate_metrics.csv"
    pd.DataFrame(gate_rows).to_csv(gate_metrics_path, index=False)
    logger.info("Saved MoE base metrics to %s", metrics_bases_path)
    logger.info("Saved MoE gate metrics to %s", gate_metrics_path)
    return results


def _evaluate_deep_classifier(
    model_name: str,
    epochs: np.ndarray,
    labels: np.ndarray,
    cv_groups: np.ndarray,
    subject_groups: np.ndarray,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
    seed: int,
    max_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    val_fraction: float,
    use_dann: bool,
    dann_lambda: float,
    dann_hidden: int,
) -> List[EvaluationResult]:
    encoded_labels, _ = _encode_labels(labels)
    if cv_groups.shape[0] != subject_groups.shape[0]:
        raise ValueError("cv_groups and subject_groups must have the same length")
    domain_mapping = {subject: idx for idx, subject in enumerate(sorted(set(subject_groups.tolist())))}
    domain_labels = np.array([domain_mapping[subj] for subj in subject_groups], dtype=np.int64)
    results: List[EvaluationResult] = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        _splitter(split_strategy, n_splits, encoded_labels, cv_groups)
    ):
        train_idx, val_idx = _train_val_split(train_idx, cv_groups, seed=seed, val_fraction=val_fraction)
        train_X = epochs[train_idx]
        train_y = encoded_labels[train_idx]
        train_domains = domain_labels[train_idx]

        val_X = epochs[val_idx] if val_idx.size else epochs[:0]
        val_y = encoded_labels[val_idx] if val_idx.size else encoded_labels[:0]
        val_domains = domain_labels[val_idx] if val_idx.size else domain_labels[:0]

        test_X = epochs[test_idx]
        test_y = encoded_labels[test_idx]
        test_domains = domain_labels[test_idx]

        stats, global_stats = _compute_subject_stats(train_X, subject_groups[train_idx])
        train_X = _apply_subject_normalization(train_X, subject_groups[train_idx], stats, global_stats)
        val_X = (
            _apply_subject_normalization(val_X, subject_groups[val_idx], stats, global_stats)
            if val_idx.size
            else val_X
        )
        test_X = _apply_subject_normalization(test_X, subject_groups[test_idx], stats, global_stats)

        acc, macro = _train_deep_fold(
            model_name=model_name,
            train_X=train_X,
            train_y=train_y,
            val_X=val_X,
            val_y=val_y,
            test_X=test_X,
            test_y=test_y,
            domain_labels=train_domains,
            val_domain_labels=val_domains,
            test_domain_labels=test_domains,
            output_dir=output_dir,
            fold_idx=fold_idx,
            max_epochs=max_epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            use_dann=use_dann,
            dann_lambda=dann_lambda,
            dann_hidden=dann_hidden,
        )
        results.append(
            EvaluationResult(
                classifier=model_name,
                fold=fold_idx,
                accuracy=acc,
                macro_f1=macro,
            )
        )

    return results


def _save_diagnostics_rows(
    diagnostics_rows: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    diagnostics_path = output_dir / "diagnostics.csv"
    columns = [
        "classifier",
        "fold",
        "subset",
        "n_samples",
        "accuracy",
        "macro_f1",
        "per_class_f1",
        "gate_coverage",
        "gate_correct_rate",
    ]
    if diagnostics_rows:
        frame = pd.DataFrame(diagnostics_rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = np.nan
        frame[columns].to_csv(diagnostics_path, index=False)
    else:
        pd.DataFrame(columns=columns).to_csv(diagnostics_path, index=False)
    logger.info("Saved diagnostics to %s", diagnostics_path)


def _save_calibration_rows(
    calibration_rows: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    calibration_path = output_dir / "calibration_report.csv"
    columns = [
        "fold_id",
        "model_name",
        "calibration_method_requested",
        "calibration_method_used",
        "fallback_used",
        "calibration_sample_count",
        "pre_log_loss",
        "post_log_loss",
    ]
    if calibration_rows:
        frame = pd.DataFrame(calibration_rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = np.nan
        frame[columns].to_csv(calibration_path, index=False)
    else:
        pd.DataFrame(columns=columns).to_csv(calibration_path, index=False)
    logger.info("Saved calibration report to %s", calibration_path)


def _save_threshold_rows(
    threshold_rows: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    threshold_path = output_dir / "threshold_report.csv"
    columns = [
        "fold_id",
        "model_name",
        "selected_threshold",
        "inner_metric_best",
        "threshold_metric",
    ]
    if threshold_rows:
        frame = pd.DataFrame(threshold_rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = np.nan
        frame[columns].to_csv(threshold_path, index=False)
    else:
        pd.DataFrame(columns=columns).to_csv(threshold_path, index=False)
    logger.info("Saved threshold report to %s", threshold_path)


def _save_gate_usage_rows(
    rows: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    path = output_dir / "gate_usage_report.csv"
    columns = [
        "model_name",
        "fold_id",
        "mean_alpha",
        "median_alpha",
        "proportion_alpha_gt_0.1",
        "proportion_alpha_gt_0.3",
        "proportion_alpha_gt_0.5",
    ]
    if rows:
        frame = pd.DataFrame(rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = np.nan
        frame[columns].to_csv(path, index=False)
    else:
        pd.DataFrame(columns=columns).to_csv(path, index=False)
    logger.info("Saved gate usage report to %s", path)


def _save_wrong_detector_rows(
    rows: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    path = output_dir / "prosody_wrong_detector_report.csv"
    columns = [
        "fold_id",
        "detector_auc",
        "detector_balanced_accuracy",
        "detector_precision",
        "detector_recall",
        "proportion_flagged_wrong",
    ]
    if rows:
        frame = pd.DataFrame(rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = np.nan
        frame[columns].to_csv(path, index=False)
    else:
        pd.DataFrame(columns=columns).to_csv(path, index=False)
    logger.info("Saved prosody_wrong detector report to %s", path)


def _save_conditional_fusion_rows(
    rows: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    path = output_dir / "conditional_fusion_report.csv"
    columns = [
        "fold_id",
        "n_flagged",
        "accuracy_on_flagged",
        "macro_f1_on_flagged",
        "balanced_accuracy_on_flagged",
        "overall_accuracy",
        "overall_macro_f1",
        "overall_balanced_accuracy",
    ]
    if rows:
        frame = pd.DataFrame(rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = np.nan
        frame[columns].to_csv(path, index=False)
    else:
        pd.DataFrame(columns=columns).to_csv(path, index=False)
    logger.info("Saved conditional fusion report to %s", path)


def _append_prosody_wrong_analysis(
    *,
    rows: Optional[List[Dict[str, object]]],
    output_dir: Path,
    fold_idx: int,
    model_name: str,
    classes: Sequence[str],
    stim_ids: np.ndarray,
    y_true: np.ndarray,
    prosody_pred: np.ndarray,
    model_pred: np.ndarray,
    model_proba: np.ndarray,
    threshold_used: float,
) -> None:
    if rows is None:
        return

    prosody_correct = (prosody_pred == y_true)
    proba_high_label = _resolve_binary_positive_label(classes)
    class_names = [str(value) for value in classes]
    high_idx = class_names.index(proba_high_label)

    pred_frame = pd.DataFrame(
        {
            "stim_id": stim_ids.astype(object),
            "true_label": y_true.astype(object),
            "prosody_pred": prosody_pred.astype(object),
            "prosody_correct_flag": prosody_correct.astype(bool),
            "current_model_pred": model_pred.astype(object),
            "current_model_prob_high_a": model_proba[:, high_idx].astype(np.float32),
            "threshold_used": float(threshold_used),
        }
    )
    pred_path = output_dir / f"prosody_wrong_predictions_{model_name}_fold{int(fold_idx)}.csv"
    pred_frame.to_csv(pred_path, index=False)

    subsets = {
        "all": np.ones(y_true.shape[0], dtype=bool),
        "prosody_wrong": ~prosody_correct,
        "prosody_correct": prosody_correct,
    }
    for subset_name, mask in subsets.items():
        subset_true = y_true[mask]
        subset_pred = model_pred[mask]
        if subset_true.shape[0] == 0:
            rows.append(
                {
                    "fold_id": int(fold_idx),
                    "subset": subset_name,
                    "model_name": model_name,
                    "n_samples": 0,
                    "accuracy": float("nan"),
                    "macro_f1": float("nan"),
                    "balanced_accuracy": float("nan"),
                }
            )
            continue
        rows.append(
            {
                "fold_id": int(fold_idx),
                "subset": subset_name,
                "model_name": model_name,
                "n_samples": int(subset_true.shape[0]),
                "accuracy": float(accuracy_score(subset_true, subset_pred)),
                "macro_f1": float(f1_score(subset_true, subset_pred, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(subset_true, subset_pred)),
            }
        )


def _save_prosody_wrong_analysis_rows(
    rows: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    path = output_dir / "prosody_wrong_analysis.csv"
    columns = [
        "fold_id",
        "subset",
        "model_name",
        "n_samples",
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
    ]
    if rows:
        frame = pd.DataFrame(rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = np.nan
        frame[columns].to_csv(path, index=False)
    else:
        pd.DataFrame(columns=columns).to_csv(path, index=False)
    logger.info("Saved prosody-wrong analysis to %s", path)


def run_emotion_baseline(
    events_path: Path,
    eeg_root: Path,
    output_dir: Path,
    n_splits: int = 5,
    seed: int = 7,
    label_scheme: str = "fine",
    use_prosody: bool = False,
    prosody_only: bool = False,
    va_mapping: Optional[Dict[str, str]] = None,
    model: str = "logreg",
    split_strategy: str = "groupkfold",
    max_epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    val_fraction: float = 0.2,
    use_dann: bool = False,
    dann_lambda: float = 0.1,
    dann_hidden: int = 128,
    cv_group_by: str = "stim_id",
    eeg_feature_set: str = "bandpower",
    channel_names_path: Optional[Path] = None,
    faa_pairs: Optional[str] = None,
    roi_map_path: Optional[Path] = None,
    riemann_classifier: str = "tslogreg",
    riemann_cov_estimator: str = "oas",
    riemann_pre_bandpass_low_hz: float = 1.0,
    riemann_pre_bandpass_high_hz: float = 40.0,
    riemann_notch_hz: float = 0.0,
    riemann_notch_q: float = 30.0,
    riemann_train_channel_zscore: bool = True,
    class_weight: str = "none",
    target: str = "quadrant",
    label_column: Optional[str] = "quadrant",
    drop_empty_labels: bool = True,
    task_type: str = "auto",
    train_level: str = "row",
    optimize_threshold: bool = False,
    threshold_metric: str = "balanced_accuracy",
    threshold_grid: Optional[str] = None,
    fixed_threshold: float = 0.5,
    stim_pooling: str = "mean",
    trim_ratio: float = 0.2,
    stim_classifier: str = "linear",
    fbcsp_head: str = "linear",
    fbcsp_bottleneck_dim: int = 32,
    fbcsp_dropout: float = 0.2,
    loss_type: str = "ce",
    focal_gamma: float = 2.0,
    class_balance: str = "none",
    stim_enhancer: str = "none",
    enhancer_hidden_dim: int = 32,
    enhancer_dropout: float = 0.1,
    mlp_hidden_dim: int = 64,
    mlp_dropout: float = 0.2,
    mlp_epochs: int = 60,
    mlp_lr: float = 1e-3,
    mlp_weight_decay: float = 1e-4,
    mlp_patience: int = 10,
    eeg_dl_model: str = "none",
    eegnet_input: str = "raw",
    eegnet_epochs: int = 80,
    eegnet_lr: float = 1e-3,
    eegnet_weight_decay: float = 1e-4,
    eegnet_dropout: float = 0.25,
    eegnet_patience: int = 12,
    dl_hidden_dim: int = 64,
    dl_dropout: float = 0.25,
    dl_epochs: int = 80,
    dl_lr: float = 1e-3,
    dl_weight_decay: float = 1e-4,
    dl_patience: int = 12,
    tcn_hidden_dim: int = 64,
    tcn_dropout: float = 0.25,
    tcn_epochs: int = 80,
    tcn_lr: float = 1e-3,
    tcn_weight_decay: float = 1e-4,
    tcn_patience: int = 12,
    fusion_model: str = "none",
    gate_hidden_dim: int = 16,
    gate_dropout: float = 0.1,
    gate_zero_init: bool = True,
    transformer_hidden_dim: int = 32,
    transformer_heads: int = 2,
    transformer_layers: int = 1,
    transformer_dropout: float = 0.1,
    crnn_hidden_dim: int = 64,
    crnn_dropout: float = 0.25,
    crnn_epochs: int = 80,
    crnn_lr: float = 1e-3,
    crnn_weight_decay: float = 1e-4,
    crnn_patience: int = 12,
    two_stage_mode: str = "residual",
    wrong_detector_hidden_dim: int = 16,
    wrong_detector_threshold: float = 0.5,
    set_pooling: str = "mean",
    attn_hidden_dim: int = 32,
    attn_dropout: float = 0.1,
    attn_epochs: int = 50,
    attn_lr: float = 1e-3,
    attn_weight_decay: float = 1e-4,
    attn_patience: int = 8,
    diagnostics: bool = False,
    uncertainty_metric: str = "maxprob",
    uncertainty_threshold: float = 0.6,
    eval_protocol: str = "cross_stim",
    adapt: str = "none",
    adapt_k: int = 5,
    eeg_model: str = "riemannfbts",
    stacking_eeg_expert: Optional[str] = None,
    stacking_eeg_experts: Optional[str] = None,
    fbcsp_n_components: int = 4,
    fbcsp_oversample: Optional[str] = None,
    calibration: str = "temperature",
    calibration_min_samples: int = 100,
    eeg_bands: Optional[str] = None,
    time_window: str = "full",
    tmin: float = 0.0,
    tmax: float = 4.0,
) -> pd.DataFrame:
    _set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    if prosody_only and model not in {"logreg", "svm"}:
        raise ValueError("--prosody-only only applies to traditional models: logreg/svm")
    if model in {"correction", "moe_gating"} and prosody_only:
        raise ValueError("--prosody-only is invalid for model=correction/moe_gating.")
    if cv_group_by not in {"stim_id", "audio_file", "subject_id"}:
        raise ValueError("cv_group_by must be one of: stim_id, audio_file, subject_id")
    if model in {"stacking", "correction", "moe_gating"} and cv_group_by != "stim_id":
        raise ValueError("Leakage-safe stacking/correction/moe_gating requires --cv-group-by stim_id.")
    target_name = _parse_target(target)
    task_type_name = _parse_task_type(task_type)
    train_level_name = _parse_train_level(train_level)
    stim_pooling_name = _parse_stim_pooling(stim_pooling)
    stim_classifier_name = _parse_stim_classifier(stim_classifier)
    fbcsp_head_name = _parse_fbcsp_head(fbcsp_head)
    loss_type_name = _parse_loss_type(loss_type)
    class_balance_name = _parse_class_balance(class_balance)
    stim_enhancer_name = _parse_stim_enhancer(stim_enhancer)
    trim_ratio_value = _parse_trim_ratio(trim_ratio)
    eeg_dl_model_name = _parse_eeg_dl_model(eeg_dl_model)
    fusion_model_name = _parse_fusion_model(fusion_model)
    two_stage_mode_name = _parse_two_stage_mode(two_stage_mode)
    eegnet_input_name = _parse_eegnet_input(eegnet_input)
    set_pooling_name = _parse_set_pooling(set_pooling)
    threshold_metric_name = _parse_threshold_metric(threshold_metric)
    threshold_grid_values = _parse_threshold_grid(threshold_grid)
    if float(fixed_threshold) <= 0.0 or float(fixed_threshold) >= 1.0:
        raise ValueError("--fixed-threshold must satisfy 0 < threshold < 1")
    if int(attn_hidden_dim) <= 0:
        raise ValueError("--attn-hidden-dim must be > 0")
    if float(attn_dropout) < 0.0 or float(attn_dropout) >= 1.0:
        raise ValueError("--attn-dropout must satisfy 0 <= dropout < 1")
    if int(attn_epochs) <= 0:
        raise ValueError("--attn-epochs must be > 0")
    if float(attn_lr) <= 0.0:
        raise ValueError("--attn-lr must be > 0")
    if float(attn_weight_decay) < 0.0:
        raise ValueError("--attn-weight-decay must be >= 0")
    if int(attn_patience) <= 0:
        raise ValueError("--attn-patience must be > 0")
    if int(mlp_hidden_dim) <= 0:
        raise ValueError("--mlp-hidden-dim must be > 0")
    if int(fbcsp_bottleneck_dim) <= 0:
        raise ValueError("--fbcsp-bottleneck-dim must be > 0")
    if float(fbcsp_dropout) < 0.0 or float(fbcsp_dropout) >= 1.0:
        raise ValueError("--fbcsp-dropout must satisfy 0 <= dropout < 1")
    if float(focal_gamma) < 0.0:
        raise ValueError("--focal-gamma must be >= 0")
    if float(mlp_dropout) < 0.0 or float(mlp_dropout) >= 1.0:
        raise ValueError("--mlp-dropout must satisfy 0 <= dropout < 1")
    if int(mlp_epochs) <= 0:
        raise ValueError("--mlp-epochs must be > 0")
    if float(mlp_lr) <= 0.0:
        raise ValueError("--mlp-lr must be > 0")
    if float(mlp_weight_decay) < 0.0:
        raise ValueError("--mlp-weight-decay must be >= 0")
    if int(mlp_patience) <= 0:
        raise ValueError("--mlp-patience must be > 0")
    if int(enhancer_hidden_dim) <= 0:
        raise ValueError("--enhancer-hidden-dim must be > 0")
    if float(enhancer_dropout) < 0.0 or float(enhancer_dropout) >= 1.0:
        raise ValueError("--enhancer-dropout must satisfy 0 <= dropout < 1")
    if int(eegnet_epochs) <= 0:
        raise ValueError("--eegnet-epochs must be > 0")
    if float(eegnet_lr) <= 0.0:
        raise ValueError("--eegnet-lr must be > 0")
    if float(eegnet_weight_decay) < 0.0:
        raise ValueError("--eegnet-weight-decay must be >= 0")
    if float(eegnet_dropout) < 0.0 or float(eegnet_dropout) >= 1.0:
        raise ValueError("--eegnet-dropout must satisfy 0 <= dropout < 1")
    if int(eegnet_patience) <= 0:
        raise ValueError("--eegnet-patience must be > 0")
    if int(dl_hidden_dim) <= 0:
        raise ValueError("--dl-hidden-dim must be > 0")
    if float(dl_dropout) < 0.0 or float(dl_dropout) >= 1.0:
        raise ValueError("--dl-dropout must satisfy 0 <= dropout < 1")
    if int(dl_epochs) <= 0:
        raise ValueError("--dl-epochs must be > 0")
    if float(dl_lr) <= 0.0:
        raise ValueError("--dl-lr must be > 0")
    if float(dl_weight_decay) < 0.0:
        raise ValueError("--dl-weight-decay must be >= 0")
    if int(dl_patience) <= 0:
        raise ValueError("--dl-patience must be > 0")
    if int(tcn_hidden_dim) <= 0:
        raise ValueError("--tcn-hidden-dim must be > 0")
    if float(tcn_dropout) < 0.0 or float(tcn_dropout) >= 1.0:
        raise ValueError("--tcn-dropout must satisfy 0 <= dropout < 1")
    if int(tcn_epochs) <= 0:
        raise ValueError("--tcn-epochs must be > 0")
    if float(tcn_lr) <= 0.0:
        raise ValueError("--tcn-lr must be > 0")
    if float(tcn_weight_decay) < 0.0:
        raise ValueError("--tcn-weight-decay must be >= 0")
    if int(tcn_patience) <= 0:
        raise ValueError("--tcn-patience must be > 0")
    if int(gate_hidden_dim) <= 0:
        raise ValueError("--gate-hidden-dim must be > 0")
    if float(gate_dropout) < 0.0 or float(gate_dropout) >= 1.0:
        raise ValueError("--gate-dropout must satisfy 0 <= dropout < 1")
    if int(transformer_hidden_dim) <= 0:
        raise ValueError("--transformer-hidden-dim must be > 0")
    if int(transformer_heads) <= 0:
        raise ValueError("--transformer-heads must be > 0")
    if int(transformer_layers) <= 0:
        raise ValueError("--transformer-layers must be > 0")
    if float(transformer_dropout) < 0.0 or float(transformer_dropout) >= 1.0:
        raise ValueError("--transformer-dropout must satisfy 0 <= dropout < 1")
    if int(crnn_hidden_dim) <= 0:
        raise ValueError("--crnn-hidden-dim must be > 0")
    if float(crnn_dropout) < 0.0 or float(crnn_dropout) >= 1.0:
        raise ValueError("--crnn-dropout must satisfy 0 <= dropout < 1")
    if int(crnn_epochs) <= 0:
        raise ValueError("--crnn-epochs must be > 0")
    if float(crnn_lr) <= 0.0:
        raise ValueError("--crnn-lr must be > 0")
    if float(crnn_weight_decay) < 0.0:
        raise ValueError("--crnn-weight-decay must be >= 0")
    if int(crnn_patience) <= 0:
        raise ValueError("--crnn-patience must be > 0")
    if int(wrong_detector_hidden_dim) <= 0:
        raise ValueError("--wrong-detector-hidden-dim must be > 0")
    if float(wrong_detector_threshold) <= 0.0 or float(wrong_detector_threshold) >= 1.0:
        raise ValueError("--wrong-detector-threshold must satisfy 0 < threshold < 1")

    # Backward compatibility: if caller only customizes --dl-* for cnn_tcn,
    # keep honoring those values unless explicit --tcn-* overrides from defaults.
    effective_tcn_hidden_dim = int(tcn_hidden_dim)
    effective_tcn_dropout = float(tcn_dropout)
    effective_tcn_epochs = int(tcn_epochs)
    effective_tcn_lr = float(tcn_lr)
    effective_tcn_weight_decay = float(tcn_weight_decay)
    effective_tcn_patience = int(tcn_patience)
    if int(tcn_hidden_dim) == 64 and int(dl_hidden_dim) != 64:
        effective_tcn_hidden_dim = int(dl_hidden_dim)
    if abs(float(tcn_dropout) - 0.25) < 1e-12 and abs(float(dl_dropout) - 0.25) > 1e-12:
        effective_tcn_dropout = float(dl_dropout)
    if int(tcn_epochs) == 80 and int(dl_epochs) != 80:
        effective_tcn_epochs = int(dl_epochs)
    if abs(float(tcn_lr) - 1e-3) < 1e-12 and abs(float(dl_lr) - 1e-3) > 1e-12:
        effective_tcn_lr = float(dl_lr)
    if abs(float(tcn_weight_decay) - 1e-4) < 1e-12 and abs(float(dl_weight_decay) - 1e-4) > 1e-12:
        effective_tcn_weight_decay = float(dl_weight_decay)
    if int(tcn_patience) == 12 and int(dl_patience) != 12:
        effective_tcn_patience = int(dl_patience)

    if eeg_dl_model_name != "none" and model != "riemann":
        raise ValueError("--eeg-dl-model is currently supported only with --model riemann.")
    if fusion_model_name != "none" and model != "riemann":
        raise ValueError("--fusion-model is currently supported only with --model riemann.")
    if fusion_model_name != "none" and cv_group_by != "stim_id":
        raise ValueError("--fusion-model requires --cv-group-by stim_id for strict leakage-safe grouping.")
    if fusion_model_name != "none" and eeg_dl_model_name != "none":
        raise ValueError("--fusion-model and --eeg-dl-model are mutually exclusive.")
    if eeg_dl_model_name == "deepsets" and train_level_name != "stimulus":
        raise ValueError("--eeg-dl-model deepsets requires --train-level stimulus.")
    if eeg_dl_model_name in {"eegnet", "cnn_gru", "cnn_tcn"} and train_level_name == "stimulus":
        logger.info(
            "%s is trained row-level and evaluated under strict stim_id grouping; "
            "stimulus-level metrics are still reported when available.",
            eeg_dl_model_name,
        )
    if train_level_name == "stimulus":
        if model != "riemann":
            raise ValueError("--train-level stimulus is currently supported only for model=riemann")
        if cv_group_by != "stim_id":
            raise ValueError("--train-level stimulus requires --cv-group-by stim_id")
    elif stim_pooling_name != "mean":
        logger.warning(
            "--stim-pooling=%s applies only with --train-level stimulus; using row-level pipeline unchanged.",
            stim_pooling_name,
        )
    if stim_enhancer_name != "none":
        if train_level_name != "stimulus":
            logger.warning(
                "--stim-enhancer=%s applies only with --train-level stimulus; it will be ignored.",
                stim_enhancer_name,
            )
        elif stim_classifier_name != "linear":
            logger.warning(
                "--stim-enhancer=%s currently applies only with --stim-classifier linear; it will be ignored.",
                stim_enhancer_name,
            )
        elif stim_pooling_name != "mean":
            logger.warning(
                "--stim-enhancer=%s is tuned for --stim-pooling mean; current pooling=%s.",
                stim_enhancer_name,
                stim_pooling_name,
            )
    label_column_name = None if label_column is None else str(label_column).strip()
    if not label_column_name:
        label_column_name = None
    direct_label_mode = _is_direct_label_mode(label_column_name)
    if target_name != "quadrant" and label_column_name is None and label_scheme != "quadrant":
        raise ValueError(
            "--target valence/arousal requires quadrant labels. "
            "Please set --label-scheme quadrant."
        )
    if direct_label_mode and target_name != "quadrant":
        logger.warning(
            "Direct label mode is active for label_column='%s'; ignoring --target=%s remapping.",
            label_column_name,
            target_name,
        )
    class_weight_value = _resolve_class_weight(class_weight)
    uncertainty_metric_name = _parse_uncertainty_metric(uncertainty_metric)
    calibration_name = _parse_calibration_method(calibration)
    if int(calibration_min_samples) <= 0:
        raise ValueError("--calibration-min-samples must be > 0")
    diagnostics_enabled = True
    if not bool(diagnostics):
        logger.info("diagnostics.csv is always enabled; ignoring --diagnostics=0.")
    eeg_model_name = _parse_eeg_model(eeg_model)
    if fusion_model_name != "none" and eeg_model_name != "riemannfbts":
        raise ValueError("--fusion-model currently uses EEG branch --eeg-model riemannfbts only.")
    fbcsp_oversample_name = _parse_fbcsp_oversample(fbcsp_oversample)
    stacking_eeg_model_names = _parse_stacking_eeg_models(
        default_eeg_model=eeg_model_name,
        stacking_eeg_expert=stacking_eeg_expert,
        stacking_eeg_experts=stacking_eeg_experts,
    )
    if int(fbcsp_n_components) <= 0:
        raise ValueError("--fbcsp-n-components must be > 0")
    riemann_filterbank_bands = _parse_filterbank_bands(eeg_bands)
    tmin_resolved, tmax_resolved = _resolve_time_window(
        time_window=time_window,
        tmin=tmin,
        tmax=tmax,
    )
    logger.info(
        "EEG time window preset=%s resolved to [%.3f, %.3f] seconds",
        str(time_window),
        tmin_resolved,
        tmax_resolved,
    )

    eval_protocol_name = str(eval_protocol).strip().lower()
    if eval_protocol_name not in {"cross_stim", "within_subject_stim"}:
        raise ValueError("--eval-protocol must be one of: cross_stim, within_subject_stim")
    if eeg_dl_model_name != "none" and eval_protocol_name != "cross_stim":
        raise ValueError("--eeg-dl-model is currently supported only with --eval-protocol cross_stim.")
    if fusion_model_name != "none" and eval_protocol_name != "cross_stim":
        raise ValueError("--fusion-model is currently supported only with --eval-protocol cross_stim.")
    adapt_name = str(adapt).strip().lower()
    if adapt_name not in {"none", "kshot"}:
        raise ValueError("--adapt must be one of: none, kshot")
    if adapt_k <= 0:
        raise ValueError("--adapt-k must be > 0")
    if eval_protocol_name == "cross_stim" and adapt_name != "none":
        raise ValueError("--adapt is only supported in --eval-protocol within_subject_stim")
    if eval_protocol_name == "within_subject_stim":
        if split_strategy != "groupkfold":
            raise ValueError("within_subject_stim currently requires --split-strategy groupkfold")
        if model not in {"logreg", "svm", "riemann"}:
            raise ValueError(
                "within_subject_stim currently supports models: logreg, svm, riemann"
            )
        if adapt_name != "none" and model != "riemann":
            raise ValueError("--adapt kshot is currently supported only for model=riemann")
        if model == "riemann" and eeg_model_name != "riemannfbts":
            raise ValueError(
                "within_subject_stim currently supports --eeg-model riemannfbts only for model=riemann."
            )
        if adapt_name == "kshot" and eeg_model_name != "riemannfbts":
            raise ValueError("--adapt kshot currently supports --eeg-model riemannfbts only.")

    riemann_classifier_name = _parse_riemann_classifier(riemann_classifier)
    riemann_cov_estimator_name = _parse_riemann_cov_estimator(riemann_cov_estimator)
    if train_level_name == "stimulus" and eeg_model_name == "riemannfbts" and riemann_classifier_name != "tslogreg":
        raise ValueError(
            "--train-level stimulus with --eeg-model riemannfbts currently supports "
            "--riemann-classifier tslogreg only."
        )
    if model == "riemann" and eeg_model_name == "riemannfbts":
        logger.info(
            "Riemann configuration: classifier=%s cov_estimator=%s bands=%s pre_bandpass=[%.1f, %.1f] "
            "notch_hz=%.2f notch_q=%.2f train_channel_zscore=%s",
            riemann_classifier_name,
            riemann_cov_estimator_name,
            [name for name, _, _ in riemann_filterbank_bands],
            riemann_pre_bandpass_low_hz,
            riemann_pre_bandpass_high_hz,
            riemann_notch_hz,
            riemann_notch_q,
            riemann_train_channel_zscore,
        )
        if riemann_classifier_name in {"mdm", "fgmdm"}:
            logger.info("Riemann %s fusion strategy: band_majority_vote", riemann_classifier_name)
    elif model == "riemann":
        resolved_mode = _resolve_fbcsp_oversample_for_backend(
            backend=eeg_model_name,
            requested=fbcsp_oversample_name,
        )
        logger.info(
            "EEG-only configuration: eeg_model=%s bands=%s fbcsp_n_components=%d fbcsp_oversample=%s",
            eeg_model_name,
            [name for name, _, _ in riemann_filterbank_bands],
            int(fbcsp_n_components),
            resolved_mode,
        )

    if model == "stacking":
        logger.info(
            "Stacking configuration: base_prosody=LogReg, eeg_experts=%s, class_weight=%s calibration=%s",
            stacking_eeg_model_names,
            class_weight_value,
            calibration_name,
        )
    if model == "correction":
        logger.info(
            "Correction configuration: fallback_to_EEG_when_uncertain eeg_model=%s metric=%s threshold=%.3f",
            eeg_model_name,
            uncertainty_metric_name,
            float(uncertainty_threshold),
        )
    if model == "moe_gating":
        logger.info(
            "MoE configuration: experts=(prosody_logreg,%s) uncertainty_metric=%s threshold=%.3f calibration=%s",
            eeg_model_name,
            uncertainty_metric_name,
            float(uncertainty_threshold),
            calibration_name,
        )
    logger.info(
        "Training/eval level=%s stim_pooling=%s stim_classifier=%s fbcsp_head=%s stim_enhancer=%s "
        "loss_type=%s class_balance=%s trim_ratio=%.3f eeg_dl_model=%s fusion_model=%s two_stage_mode=%s | "
        "binary-threshold optimize=%s metric=%s fixed=%.3f grid=%s",
        train_level_name,
        stim_pooling_name,
        stim_classifier_name,
        fbcsp_head_name,
        stim_enhancer_name,
        loss_type_name,
        class_balance_name,
        float(trim_ratio_value),
        eeg_dl_model_name,
        fusion_model_name,
        two_stage_mode_name,
        bool(optimize_threshold),
        threshold_metric_name,
        float(fixed_threshold),
        threshold_grid_values.tolist(),
    )
    if eeg_dl_model_name == "cnn_tcn":
        logger.info(
            "cnn_tcn hyperparameters hidden_dim=%d dropout=%.3f epochs=%d lr=%.6f weight_decay=%.6f patience=%d",
            int(effective_tcn_hidden_dim),
            float(effective_tcn_dropout),
            int(effective_tcn_epochs),
            float(effective_tcn_lr),
            float(effective_tcn_weight_decay),
            int(effective_tcn_patience),
        )

    effective_eeg_feature_set = eeg_feature_set
    if model not in {"logreg", "svm"} and eeg_feature_set != "bandpower":
        logger.warning(
            "--eeg-feature-set is only applied to logreg/svm. Ignoring '%s' for model=%s.",
            eeg_feature_set,
            model,
        )
        effective_eeg_feature_set = "bandpower"

    include_bandpower, include_roi, include_faa = _parse_eeg_feature_set(effective_eeg_feature_set)
    if not include_bandpower:
        raise ValueError("--eeg-feature-set must include bandpower")
    faa_pair_list = _parse_faa_pairs(faa_pairs)
    roi_pooling_mode = "log_then_average"
    roi_map: Dict[str, List[str]] = {roi: list(channels) for roi, channels in DEFAULT_ROI_MAP.items()}
    if roi_map_path is not None:
        roi_map = _load_roi_map_file(roi_map_path)

    logger.info(
        "EEG feature configuration: set=%s (bandpower=%s, roi=%s, faa=%s)",
        effective_eeg_feature_set,
        include_bandpower,
        include_roi,
        include_faa,
    )
    if include_faa:
        logger.info("FAA enabled with pairs=%s", faa_pair_list)
    if include_roi:
        logger.info(
            "ROI enabled with pooling_mode=%s and ROIs=%s",
            roi_pooling_mode,
            sorted(roi_map),
        )

    events_df_raw, filtered_events_df, filter_info = _prepare_events_frame(
        events_path,
        label_column_name,
        drop_empty_labels=bool(drop_empty_labels),
    )
    logger.info(
        "Loaded events CSV '%s': total_rows=%d, rows_after_label_filter=%d",
        events_path,
        int(events_df_raw.shape[0]),
        int(filtered_events_df.shape[0]),
    )
    dataset_label_column = (
        None if label_column_name in {None, "quadrant"} else label_column_name
    )
    records, skipped_df = build_epoch_dataset(
        events_path,
        eeg_root,
        events_df=filtered_events_df,
        label_column=dataset_label_column,
    )
    if channel_names_path is not None:
        names_from_file = _load_channel_names_file(channel_names_path)
        records = _override_record_channel_names(records, names_from_file)
    records = _slice_records_by_time_window(
        records,
        tmin=tmin_resolved,
        tmax=tmax_resolved,
    )
    _validate_required_channel_names(
        records,
        need_channel_names=bool(model in {"logreg", "svm"} and (include_roi or include_faa)),
    )
    _log_channel_matching_preview(
        records,
        include_roi=include_roi,
        include_faa=include_faa,
        faa_pairs=faa_pair_list,
        roi_map=roi_map,
    )

    if not skipped_df.empty:
        skipped_path = output_dir / "skipped_events.csv"
        skipped_df.to_csv(skipped_path, index=False)
        logger.info("Wrote skipped events to %s", skipped_path)
    logger.info(
        "Retained EEG rows after loading/time-window filtering: %d",
        int(len(records)),
    )

    resolved_labels_raw = np.asarray(
        [
            _resolve_record_label(
                record=record,
                label_scheme=label_scheme,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            for record in records
        ],
        dtype=object,
    )
    resolved_labels = _resolve_target_labels(
        resolved_labels_raw,
        target=target_name,
        direct_label_mode=direct_label_mode,
    )
    resolved_task_type, resolved_classes = _resolve_task_type_from_labels(
        resolved_labels,
        task_type=task_type_name,
    )
    label_counts = (
        pd.Series(resolved_labels, dtype=object)
        .value_counts(dropna=False)
        .sort_index()
        .to_dict()
    )
    logger.info(
        "Label counts after filtering (label_column=%s, rows_before=%s, rows_after=%s, task_type=%s, n_classes=%d): %s",
        label_column_name,
        filter_info.get("rows_before_filter"),
        filter_info.get("rows_after_filter"),
        resolved_task_type,
        len(resolved_classes),
        label_counts,
    )
    if bool(optimize_threshold) and resolved_task_type != "binary":
        logger.warning(
            "--optimize-threshold=1 requested but resolved task_type=%s; threshold optimization will be ignored.",
            resolved_task_type,
        )
    stim_ids_retained = np.array([str(record.stim_id) for record in records], dtype=object)
    logger.info("Total unique stim_id retained after filtering: %d", int(np.unique(stim_ids_retained).shape[0]))
    if direct_label_mode:
        stim_label_frame = pd.DataFrame(
            {
                "stim_id": stim_ids_retained.astype(object),
                "label": resolved_labels.astype(object),
            }
        )
        stim_conflicts = stim_label_frame.groupby("stim_id")["label"].nunique()
        conflicting_ids = sorted(stim_conflicts[stim_conflicts > 1].index.tolist())
        if conflicting_ids:
            preview = conflicting_ids[:10]
            raise ValueError(
                f"Label column '{label_column_name}' is not stimulus-consistent: "
                f"{len(conflicting_ids)} stim_id values map to multiple labels. "
                f"Examples: {preview}"
            )
        stim_level_counts = (
            stim_label_frame.drop_duplicates(subset=["stim_id"])
            .groupby("label")
            .size()
            .sort_index()
            .to_dict()
        )
        logger.info(
            "Stimulus-level class counts for '%s': %s",
            label_column_name,
            {str(k): int(v) for k, v in stim_level_counts.items()},
        )
        if train_level_name == "stimulus":
            bag_sizes = (
                stim_label_frame.groupby("stim_id")
                .size()
                .to_numpy(dtype=np.int64)
            )
            if bag_sizes.size > 0:
                logger.info(
                    "Stimulus bag rows (global) min/mean/max=%d/%.2f/%d",
                    int(bag_sizes.min()),
                    float(bag_sizes.mean()),
                    int(bag_sizes.max()),
                )

    cv_groups_preview = np.array([_cv_group_value(record, cv_group_by) for record in records], dtype=object)
    if split_strategy == "groupkfold":
        unique_groups = np.unique(cv_groups_preview)
        if unique_groups.shape[0] < int(n_splits):
            raise ValueError(
                f"GroupKFold requires at least n_splits={int(n_splits)} unique groups, "
                f"but found {int(unique_groups.shape[0])} for cv_group_by='{cv_group_by}'."
            )
        class_count_series = pd.Series(resolved_labels.astype(object), dtype=object).value_counts()
        class_group_series = (
            pd.DataFrame(
                {
                    "label": resolved_labels.astype(object),
                    "group": cv_groups_preview.astype(object),
                }
            )
            .groupby("label")["group"]
            .nunique()
        )
        for class_value, class_count_value in class_count_series.items():
            class_name = str(class_value)
            class_count = int(class_count_value)
            class_groups = int(class_group_series.get(class_value, 0))
            if class_count < int(n_splits) or class_groups < int(n_splits):
                logger.warning(
                    "Class '%s' is sparse for n_splits=%d: samples=%d unique_groups=%d. "
                    "Training may be unstable and some folds may miss this class.",
                    class_name,
                    int(n_splits),
                    class_count,
                    class_groups,
                )

    collect_stimulus_metrics_enabled = bool(
        eval_protocol_name == "cross_stim" and direct_label_mode and train_level_name == "row"
    )
    require_all_classes_in_test_fold = bool(
        eval_protocol_name == "cross_stim"
        and direct_label_mode
        and resolved_task_type == "binary"
    )
    if require_all_classes_in_test_fold:
        logger.info(
            "Strict fold-class coverage is enabled: every test fold must include all classes %s",
            sorted(resolved_classes),
        )

    overlap_path = output_dir / "cv_stim_overlap.csv"
    overlap_summary_path = output_dir / "cv_stim_overlap_summary.csv"
    if eval_protocol_name == "cross_stim":
        stim_ids = np.array([record.stim_id for record in records], dtype=object)
        cv_groups_all = np.array([_cv_group_value(record, cv_group_by) for record in records], dtype=object)
        try:
            overlap_df = _summarize_stim_overlap(
                cv_groups=cv_groups_all,
                stim_ids=stim_ids,
                split_strategy=split_strategy,
                n_splits=n_splits,
            )
        except ValueError as exc:
            raise ValueError(
                "Failed to build GroupKFold stimulus-overlap report. "
                f"n_splits={n_splits}, unique_groups={int(np.unique(cv_groups_all).shape[0])}, "
                f"cv_group_by={cv_group_by}. Original error: {exc}"
            ) from exc
        overlap_df.to_csv(overlap_path, index=False)
        if not overlap_df.empty:
            max_overlap = float(overlap_df["stim_overlap_ratio"].max())
            logger.info(
                "Saved CV stimulus overlap report to %s (cv_group_by=%s, max_overlap=%.4f)",
                overlap_path,
                cv_group_by,
                max_overlap,
            )
            if cv_group_by == "stim_id" and max_overlap > 0.0:
                raise RuntimeError(
                    "Stimulus overlap detected with cv_group_by=stim_id; check events or grouping keys."
                )
    else:
        overlap_rows: List[pd.DataFrame] = []
        overlap_summary_rows: List[Dict[str, object]] = []
        for subject_id in sorted({str(record.subject_id) for record in records}):
            subject_records = [record for record in records if str(record.subject_id) == subject_id]
            stim_ids_subject = np.array([record.stim_id for record in subject_records], dtype=object)
            unique_stim = np.unique(stim_ids_subject)
            if unique_stim.shape[0] < n_splits:
                logger.info(
                    "Skipping overlap report for subject=%s: unique_stim=%d < n_splits=%d",
                    subject_id,
                    unique_stim.shape[0],
                    n_splits,
                )
                continue
            subject_overlap = _summarize_stim_overlap(
                cv_groups=stim_ids_subject,
                stim_ids=stim_ids_subject,
                split_strategy="groupkfold",
                n_splits=n_splits,
            )
            subject_overlap.insert(0, "subject_id", subject_id)
            overlap_rows.append(subject_overlap)
            overlap_summary_rows.append(
                {
                    "subject_id": subject_id,
                    "n_rows": int(stim_ids_subject.shape[0]),
                    "n_unique_stimuli": int(unique_stim.shape[0]),
                    "max_overlap": float(subject_overlap["stim_overlap_ratio"].max()),
                    "mean_overlap": float(subject_overlap["stim_overlap_ratio"].mean()),
                }
            )

        if overlap_rows:
            overlap_df = pd.concat(overlap_rows, ignore_index=True)
        else:
            overlap_df = pd.DataFrame(
                columns=[
                    "subject_id",
                    "fold",
                    "train_stimuli",
                    "test_stimuli",
                    "overlap_stimuli",
                    "stim_overlap_ratio",
                ]
            )
        overlap_df.to_csv(overlap_path, index=False)
        summary_df = pd.DataFrame(overlap_summary_rows)
        summary_df.to_csv(overlap_summary_path, index=False)
        if not summary_df.empty:
            max_overlap = float(summary_df["max_overlap"].max())
            logger.info(
                "Saved within-subject overlap reports to %s / %s (max_overlap=%.4f)",
                overlap_path,
                overlap_summary_path,
                max_overlap,
            )
            if max_overlap > 0.0:
                raise RuntimeError(
                    "Stimulus overlap detected in within_subject_stim protocol."
                )

    config = {
        "model": model,
        "seed": seed,
        "label_scheme": label_scheme,
        "use_prosody": use_prosody,
        "prosody_only": prosody_only,
        "n_splits": n_splits,
        "split_strategy": split_strategy,
        "max_epochs": max_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "patience": patience,
        "val_fraction": val_fraction,
        "use_dann": use_dann,
        "dann_lambda": dann_lambda,
        "dann_hidden": dann_hidden,
        "cv_group_by": cv_group_by,
        "eeg_feature_set": eeg_feature_set,
        "effective_eeg_feature_set": effective_eeg_feature_set,
        "channel_names_path": str(channel_names_path) if channel_names_path is not None else None,
        "faa_pairs": [f"{left}:{right}" for left, right in faa_pair_list],
        "roi_map_path": str(roi_map_path) if roi_map_path is not None else None,
        "roi_map": roi_map,
        "roi_pooling_mode": roi_pooling_mode,
        "riemann_classifier": riemann_classifier_name,
        "riemann_cov_estimator": riemann_cov_estimator_name,
        "riemann_filterbank_bands": [
            {"name": name, "low_hz": low_hz, "high_hz": high_hz}
            for name, low_hz, high_hz in riemann_filterbank_bands
        ],
        "riemann_pre_bandpass_low_hz": riemann_pre_bandpass_low_hz,
        "riemann_pre_bandpass_high_hz": riemann_pre_bandpass_high_hz,
        "riemann_notch_hz": riemann_notch_hz,
        "riemann_notch_q": riemann_notch_q,
        "riemann_train_channel_zscore": bool(riemann_train_channel_zscore),
        "riemann_filterbank_fusion_for_mdm_fgmdm": "band_majority_vote",
        "eeg_model": eeg_model_name,
        "stacking_eeg_models": stacking_eeg_model_names,
        "fbcsp_n_components": int(fbcsp_n_components),
        "fbcsp_oversample": fbcsp_oversample_name,
        "calibration": calibration_name,
        "calibration_min_samples": int(calibration_min_samples),
        "time_window": str(time_window),
        "tmin": float(tmin_resolved),
        "tmax": float(tmax_resolved),
        "class_weight": class_weight,
        "target": target_name,
        "label_column": label_column_name,
        "drop_empty_labels": bool(drop_empty_labels),
        "task_type": task_type_name,
        "train_level": train_level_name,
        "optimize_threshold": bool(optimize_threshold),
        "threshold_metric": threshold_metric_name,
        "threshold_grid": threshold_grid_values.tolist(),
        "fixed_threshold": float(fixed_threshold),
        "stim_pooling": stim_pooling_name,
        "trim_ratio": float(trim_ratio_value),
        "stim_classifier": stim_classifier_name,
        "fbcsp_head": fbcsp_head_name,
        "fbcsp_bottleneck_dim": int(fbcsp_bottleneck_dim),
        "fbcsp_dropout": float(fbcsp_dropout),
        "loss_type": loss_type_name,
        "focal_gamma": float(focal_gamma),
        "class_balance": class_balance_name,
        "stim_enhancer": stim_enhancer_name,
        "enhancer_hidden_dim": int(enhancer_hidden_dim),
        "enhancer_dropout": float(enhancer_dropout),
        "mlp_hidden_dim": int(mlp_hidden_dim),
        "mlp_dropout": float(mlp_dropout),
        "mlp_epochs": int(mlp_epochs),
        "mlp_lr": float(mlp_lr),
        "mlp_weight_decay": float(mlp_weight_decay),
        "mlp_patience": int(mlp_patience),
        "eeg_dl_model": eeg_dl_model_name,
        "eegnet_input": eegnet_input_name,
        "eegnet_epochs": int(eegnet_epochs),
        "eegnet_lr": float(eegnet_lr),
        "eegnet_weight_decay": float(eegnet_weight_decay),
        "eegnet_dropout": float(eegnet_dropout),
        "eegnet_patience": int(eegnet_patience),
        "dl_hidden_dim": int(dl_hidden_dim),
        "dl_dropout": float(dl_dropout),
        "dl_epochs": int(dl_epochs),
        "dl_lr": float(dl_lr),
        "dl_weight_decay": float(dl_weight_decay),
        "dl_patience": int(dl_patience),
        "tcn_hidden_dim": int(tcn_hidden_dim),
        "tcn_dropout": float(tcn_dropout),
        "tcn_epochs": int(tcn_epochs),
        "tcn_lr": float(tcn_lr),
        "tcn_weight_decay": float(tcn_weight_decay),
        "tcn_patience": int(tcn_patience),
        "effective_tcn_hidden_dim": int(effective_tcn_hidden_dim),
        "effective_tcn_dropout": float(effective_tcn_dropout),
        "effective_tcn_epochs": int(effective_tcn_epochs),
        "effective_tcn_lr": float(effective_tcn_lr),
        "effective_tcn_weight_decay": float(effective_tcn_weight_decay),
        "effective_tcn_patience": int(effective_tcn_patience),
        "fusion_model": fusion_model_name,
        "gate_hidden_dim": int(gate_hidden_dim),
        "gate_dropout": float(gate_dropout),
        "gate_zero_init": bool(gate_zero_init),
        "transformer_hidden_dim": int(transformer_hidden_dim),
        "transformer_heads": int(transformer_heads),
        "transformer_layers": int(transformer_layers),
        "transformer_dropout": float(transformer_dropout),
        "crnn_hidden_dim": int(crnn_hidden_dim),
        "crnn_dropout": float(crnn_dropout),
        "crnn_epochs": int(crnn_epochs),
        "crnn_lr": float(crnn_lr),
        "crnn_weight_decay": float(crnn_weight_decay),
        "crnn_patience": int(crnn_patience),
        "two_stage_mode": two_stage_mode_name,
        "wrong_detector_hidden_dim": int(wrong_detector_hidden_dim),
        "wrong_detector_threshold": float(wrong_detector_threshold),
        "set_pooling": set_pooling_name,
        "attn_hidden_dim": int(attn_hidden_dim),
        "attn_dropout": float(attn_dropout),
        "attn_epochs": int(attn_epochs),
        "attn_lr": float(attn_lr),
        "attn_weight_decay": float(attn_weight_decay),
        "attn_patience": int(attn_patience),
        "resolved_task_type": resolved_task_type,
        "resolved_classes": resolved_classes,
        "direct_label_mode": bool(direct_label_mode),
        "diagnostics": bool(diagnostics_enabled),
        "diagnostics_requested": bool(diagnostics),
        "uncertainty_metric": uncertainty_metric_name,
        "uncertainty_threshold": float(uncertainty_threshold),
        "eval_protocol": eval_protocol_name,
        "adapt": adapt_name,
        "adapt_k": int(adapt_k),
        "events_filter": filter_info,
    }
    if label_column_name == "quadrant_proxy":
        config["label_generation_note"] = (
            "Pseudo labels are generated once from full-dataset prosody features prior to CV; "
            "k and thresholds are fixed constants and not tuned on test folds."
        )
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2))
    logger.info("Saved config to %s", config_path)

    all_results: List[EvaluationResult] = []
    diagnostics_rows: List[Dict[str, object]] = []
    calibration_rows: List[Dict[str, object]] = []
    threshold_rows: List[Dict[str, object]] = []
    prosody_wrong_rows: List[Dict[str, object]] = []
    fusion_gate_usage_rows: List[Dict[str, object]] = []
    fusion_wrong_detector_rows: List[Dict[str, object]] = []
    fusion_conditional_rows: List[Dict[str, object]] = []

    if eval_protocol_name == "cross_stim":
        if fusion_model_name != "none":
            X_pro, labels_pro, groups_pro, _ = _build_prosody_arrays(
                records=records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            epochs_eeg, labels_eeg, groups_eeg, fs_hz = _build_riemann_arrays(
                records=records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            labels_pro = _resolve_target_labels(
                labels_pro,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            labels_eeg = _resolve_target_labels(
                labels_eeg,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            if not np.array_equal(labels_pro, labels_eeg):
                raise ValueError("Fusion label alignment failed between prosody and EEG branches.")
            if not np.array_equal(groups_pro, groups_eeg):
                raise ValueError("Fusion group alignment failed between prosody and EEG branches.")
            fusion_name_map = {
                "residual_gate": "ResidualGateFusion",
                "residual_gate_crnn": "ResidualGateCRNNFusion",
                "token_transformer_crnn": "TokenTransformerCRNNFusion",
                "token_transformer": "TokenTransformerFusion",
                "crnn_residual": "CRNNResidualFusion",
                "two_stage_gate": "TwoStageGateFusion",
            }
            fusion_results, gate_rows_fold, wrong_detector_fold, conditional_fold = _evaluate_refined_fusion_classifier(
                name=fusion_name_map[fusion_model_name],
                fusion_model=fusion_model_name,
                X_prosody=X_pro,
                X_eeg_epochs=epochs_eeg,
                labels=labels_pro,
                groups=groups_pro,
                stim_ids=stim_ids_retained,
                fs_hz=fs_hz,
                n_splits=n_splits,
                split_strategy=split_strategy,
                output_dir=output_dir,
                seed=seed,
                class_weight=class_weight_value,
                cov_estimator=riemann_cov_estimator_name,
                metric="riemann",
                filterbank_bands=riemann_filterbank_bands,
                pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                notch_hz=riemann_notch_hz,
                notch_q=riemann_notch_q,
                train_channel_zscore=bool(riemann_train_channel_zscore),
                optimize_threshold=bool(optimize_threshold and resolved_task_type == "binary"),
                threshold_metric=threshold_metric_name,
                threshold_grid=threshold_grid_values,
                fixed_threshold=float(fixed_threshold),
                threshold_rows=threshold_rows,
                diagnostics=diagnostics_enabled,
                diagnostics_rows=diagnostics_rows,
                prosody_wrong_rows=(
                    prosody_wrong_rows
                    if resolved_task_type == "binary"
                    else None
                ),
                gate_hidden_dim=int(gate_hidden_dim),
                gate_dropout=float(gate_dropout),
                gate_zero_init=bool(gate_zero_init),
                transformer_hidden_dim=int(transformer_hidden_dim),
                transformer_heads=int(transformer_heads),
                transformer_layers=int(transformer_layers),
                transformer_dropout=float(transformer_dropout),
                crnn_hidden_dim=int(crnn_hidden_dim),
                crnn_dropout=float(crnn_dropout),
                crnn_epochs=int(crnn_epochs),
                crnn_lr=float(crnn_lr),
                crnn_weight_decay=float(crnn_weight_decay),
                crnn_patience=int(crnn_patience),
                two_stage_mode=two_stage_mode_name,
                wrong_detector_hidden_dim=int(wrong_detector_hidden_dim),
                wrong_detector_threshold=float(wrong_detector_threshold),
                max_epochs=int(max_epochs),
                lr=float(lr),
                weight_decay=float(weight_decay),
                patience=int(patience),
                uncertainty_metric=uncertainty_metric_name,
                uncertainty_threshold=float(uncertainty_threshold),
            )
            all_results.extend(fusion_results)
            fusion_gate_usage_rows.extend(gate_rows_fold)
            fusion_wrong_detector_rows.extend(wrong_detector_fold)
            fusion_conditional_rows.extend(conditional_fold)
        elif model in {"logreg", "svm"}:
            if prosody_only:
                features, labels, groups, _ = _build_prosody_arrays(
                    records=records,
                    label_scheme=label_scheme,
                    cv_group_by=cv_group_by,
                    va_mapping=va_mapping,
                    label_column=label_column_name,
                )
            else:
                features, labels, groups, _ = _build_arrays(
                    records,
                    label_scheme=label_scheme,
                    use_prosody=use_prosody,
                    cv_group_by=cv_group_by,
                    eeg_feature_set=effective_eeg_feature_set,
                    faa_pairs=faa_pair_list,
                    roi_map=roi_map,
                    roi_pooling_mode=roi_pooling_mode,
                    va_mapping=va_mapping,
                    label_column=label_column_name,
                )
            labels = _resolve_target_labels(
                labels,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            prosody_diag = None
            if diagnostics_enabled:
                prosody_diag, labels_diag, groups_diag, _ = _build_prosody_arrays(
                    records=records,
                    label_scheme=label_scheme,
                    cv_group_by=cv_group_by,
                    va_mapping=va_mapping,
                    label_column=label_column_name,
                )
                labels_diag = _resolve_target_labels(
                    labels_diag,
                    target=target_name,
                    direct_label_mode=direct_label_mode,
                )
                if not np.array_equal(labels, labels_diag) or not np.array_equal(groups, groups_diag):
                    raise ValueError("Diagnostics branch alignment failed for prosody arrays.")

            estimator = (
                LogisticRegression(
                    max_iter=1000,
                    multi_class="auto",
                    random_state=seed,
                    class_weight=class_weight_value,
                )
                if model == "logreg"
                else LinearSVC(random_state=seed, class_weight=class_weight_value)
            )
            name = "LogisticRegression" if model == "logreg" else "LinearSVM"
            all_results.extend(
                _evaluate_estimator(
                    name,
                    estimator,
                    features,
                    labels,
                    groups,
                    n_splits=n_splits,
                    split_strategy=split_strategy,
                    output_dir=output_dir,
                    diagnostics=diagnostics_enabled,
                    diagnostics_rows=diagnostics_rows,
                    prosody_features=prosody_diag,
                    seed=seed,
                    class_weight=class_weight_value,
                    uncertainty_metric=uncertainty_metric_name,
                    uncertainty_threshold=float(uncertainty_threshold),
                    stim_ids=stim_ids_retained,
                    collect_stimulus_metrics=collect_stimulus_metrics_enabled,
                    require_all_classes_in_test_fold=require_all_classes_in_test_fold,
                    optimize_threshold=bool(optimize_threshold and resolved_task_type == "binary"),
                    threshold_metric=threshold_metric_name,
                    threshold_grid=threshold_grid_values,
                    fixed_threshold=float(fixed_threshold),
                    threshold_rows=threshold_rows,
                )
            )
        elif model == "riemann":
            epochs_eeg, labels, groups, fs_hz = _build_riemann_arrays(
                records=records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            labels = _resolve_target_labels(
                labels,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            prosody_diag = None
            if diagnostics_enabled:
                prosody_diag, labels_diag, groups_diag, _ = _build_prosody_arrays(
                    records=records,
                    label_scheme=label_scheme,
                    cv_group_by=cv_group_by,
                    va_mapping=va_mapping,
                    label_column=label_column_name,
                )
                labels_diag = _resolve_target_labels(
                    labels_diag,
                    target=target_name,
                    direct_label_mode=direct_label_mode,
                )
                if not np.array_equal(labels, labels_diag) or not np.array_equal(groups, groups_diag):
                    raise ValueError("Diagnostics branch alignment failed for Riemann arrays.")
            if eeg_dl_model_name == "eegnet":
                eegnet_name = f"EEGNet_{eegnet_input_name}"
                all_results.extend(
                    _evaluate_eegnet_classifier(
                        name=eegnet_name,
                        epochs=epochs_eeg,
                        labels=labels,
                        groups=groups,
                        stim_ids=stim_ids_retained,
                        fs_hz=fs_hz,
                        n_splits=n_splits,
                        split_strategy=split_strategy,
                        output_dir=output_dir,
                        seed=seed,
                        class_weight=class_weight_value,
                        eegnet_input=eegnet_input_name,
                        eegnet_epochs=int(eegnet_epochs),
                        eegnet_lr=float(eegnet_lr),
                        eegnet_weight_decay=float(eegnet_weight_decay),
                        eegnet_dropout=float(eegnet_dropout),
                        eegnet_patience=int(eegnet_patience),
                        batch_size=int(batch_size),
                        optimize_threshold=bool(optimize_threshold and resolved_task_type == "binary"),
                        threshold_metric=threshold_metric_name,
                        threshold_grid=threshold_grid_values,
                        fixed_threshold=float(fixed_threshold),
                        threshold_rows=threshold_rows,
                        collect_stimulus_metrics=collect_stimulus_metrics_enabled,
                        require_all_classes_in_test_fold=require_all_classes_in_test_fold,
                    )
                )
            elif eeg_dl_model_name in {"cnn_gru", "cnn_tcn"}:
                temporal_name = (
                    "CNN_GRU_raw"
                    if eeg_dl_model_name == "cnn_gru"
                    else "CNN_TCN_raw"
                )
                temporal_hidden_dim = int(dl_hidden_dim)
                temporal_dropout = float(dl_dropout)
                temporal_epochs = int(dl_epochs)
                temporal_lr = float(dl_lr)
                temporal_weight_decay = float(dl_weight_decay)
                temporal_patience = int(dl_patience)
                if eeg_dl_model_name == "cnn_tcn":
                    temporal_hidden_dim = int(effective_tcn_hidden_dim)
                    temporal_dropout = float(effective_tcn_dropout)
                    temporal_epochs = int(effective_tcn_epochs)
                    temporal_lr = float(effective_tcn_lr)
                    temporal_weight_decay = float(effective_tcn_weight_decay)
                    temporal_patience = int(effective_tcn_patience)
                all_results.extend(
                    _evaluate_temporal_dl_classifier(
                        name=temporal_name,
                        dl_model=eeg_dl_model_name,
                        epochs=epochs_eeg,
                        labels=labels,
                        groups=groups,
                        stim_ids=stim_ids_retained,
                        n_splits=n_splits,
                        split_strategy=split_strategy,
                        output_dir=output_dir,
                        seed=seed,
                        class_weight=class_weight_value,
                        dl_hidden_dim=temporal_hidden_dim,
                        dl_dropout=temporal_dropout,
                        dl_epochs=temporal_epochs,
                        dl_lr=temporal_lr,
                        dl_weight_decay=temporal_weight_decay,
                        dl_patience=temporal_patience,
                        batch_size=int(batch_size),
                        optimize_threshold=bool(optimize_threshold and resolved_task_type == "binary"),
                        threshold_metric=threshold_metric_name,
                        threshold_grid=threshold_grid_values,
                        fixed_threshold=float(fixed_threshold),
                        threshold_rows=threshold_rows,
                        collect_stimulus_metrics=collect_stimulus_metrics_enabled,
                        require_all_classes_in_test_fold=require_all_classes_in_test_fold,
                    )
                )
            elif eeg_dl_model_name == "deepsets":
                if train_level_name != "stimulus":
                    raise ValueError("--eeg-dl-model deepsets requires --train-level stimulus.")
                deepsets_name = (
                    "stim_deepsets_riemann"
                    if eeg_model_name == "riemannfbts"
                    else "stim_deepsets_fbcsp"
                    if eeg_model_name == "fbcsp_lda"
                    else "stim_deepsets_fbcsp_logreg"
                )
                all_results.extend(
                    _evaluate_stimulus_level_deepsets_classifier(
                        name=deepsets_name,
                        eeg_model=eeg_model_name,
                        epochs=epochs_eeg,
                        labels=labels,
                        groups=groups,
                        stim_ids=stim_ids_retained,
                        fs_hz=fs_hz,
                        n_splits=n_splits,
                        split_strategy=split_strategy,
                        output_dir=output_dir,
                        seed=seed,
                        class_weight=class_weight_value,
                        cov_estimator=riemann_cov_estimator_name,
                        metric="riemann",
                        filterbank_bands=riemann_filterbank_bands,
                        pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                        pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                        notch_hz=riemann_notch_hz,
                        notch_q=riemann_notch_q,
                        train_channel_zscore=bool(riemann_train_channel_zscore),
                        fbcsp_n_components=int(fbcsp_n_components),
                        fbcsp_oversample=fbcsp_oversample_name,
                        set_pooling=set_pooling_name,
                        mlp_hidden_dim=int(mlp_hidden_dim),
                        mlp_dropout=float(mlp_dropout),
                        mlp_epochs=int(mlp_epochs),
                        mlp_lr=float(mlp_lr),
                        mlp_weight_decay=float(mlp_weight_decay),
                        mlp_patience=int(mlp_patience),
                        optimize_threshold=bool(optimize_threshold and resolved_task_type == "binary"),
                        threshold_metric=threshold_metric_name,
                        threshold_grid=threshold_grid_values,
                        fixed_threshold=float(fixed_threshold),
                        threshold_rows=threshold_rows,
                        require_all_classes_in_test_fold=require_all_classes_in_test_fold,
                    )
                )
            elif train_level_name == "stimulus":
                stim_model_name = (
                    "stim_eeg_riemann"
                    if eeg_model_name == "riemannfbts"
                    else "stim_eeg_fbcsp"
                    if eeg_model_name == "fbcsp_lda"
                    else "stim_eeg_fbcsp_logreg"
                )
                all_results.extend(
                    _evaluate_stimulus_level_eeg_classifier(
                        name=stim_model_name,
                        eeg_model=eeg_model_name,
                        epochs=epochs_eeg,
                        labels=labels,
                        groups=groups,
                        stim_ids=stim_ids_retained,
                        fs_hz=fs_hz,
                        n_splits=n_splits,
                        split_strategy=split_strategy,
                        output_dir=output_dir,
                        seed=seed,
                        class_weight=class_weight_value,
                        cov_estimator=riemann_cov_estimator_name,
                        metric="riemann",
                        filterbank_bands=riemann_filterbank_bands,
                        pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                        pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                        notch_hz=riemann_notch_hz,
                        notch_q=riemann_notch_q,
                        train_channel_zscore=bool(riemann_train_channel_zscore),
                        fbcsp_n_components=int(fbcsp_n_components),
                        fbcsp_oversample=fbcsp_oversample_name,
                        optimize_threshold=bool(optimize_threshold and resolved_task_type == "binary"),
                        threshold_metric=threshold_metric_name,
                        threshold_grid=threshold_grid_values,
                        fixed_threshold=float(fixed_threshold),
                        threshold_rows=threshold_rows,
                        require_all_classes_in_test_fold=require_all_classes_in_test_fold,
                        diagnostics=diagnostics_enabled,
                        diagnostics_rows=diagnostics_rows,
                        prosody_features=prosody_diag,
                        uncertainty_metric=uncertainty_metric_name,
                        uncertainty_threshold=float(uncertainty_threshold),
                        prosody_wrong_rows=(
                            prosody_wrong_rows
                            if resolved_task_type == "binary"
                            else None
                        ),
                        stim_pooling=stim_pooling_name,
                        trim_ratio=float(trim_ratio_value),
                        stim_classifier=stim_classifier_name,
                        fbcsp_head=fbcsp_head_name,
                        fbcsp_bottleneck_dim=int(fbcsp_bottleneck_dim),
                        fbcsp_dropout=float(fbcsp_dropout),
                        loss_type=loss_type_name,
                        class_balance=class_balance_name,
                        focal_gamma=float(focal_gamma),
                        stim_enhancer=stim_enhancer_name,
                        enhancer_hidden_dim=int(enhancer_hidden_dim),
                        enhancer_dropout=float(enhancer_dropout),
                        mlp_hidden_dim=int(mlp_hidden_dim),
                        mlp_dropout=float(mlp_dropout),
                        mlp_epochs=int(mlp_epochs),
                        mlp_lr=float(mlp_lr),
                        mlp_weight_decay=float(mlp_weight_decay),
                        mlp_patience=int(mlp_patience),
                        attn_hidden_dim=int(attn_hidden_dim),
                        attn_dropout=float(attn_dropout),
                        attn_epochs=int(attn_epochs),
                        attn_lr=float(attn_lr),
                        attn_weight_decay=float(attn_weight_decay),
                        attn_patience=int(attn_patience),
                    )
                )
            elif eeg_model_name == "riemannfbts":
                model_name_map = {
                    "tslogreg": "RiemannFBTSLogReg",
                    "mdm": "RiemannFBMDM",
                    "fgmdm": "RiemannFBFgMDM",
                }
                all_results.extend(
                    _evaluate_filterbank_riemann_classifier(
                        name=model_name_map[riemann_classifier_name],
                        backend=riemann_classifier_name,
                        epochs=epochs_eeg,
                        labels=labels,
                        groups=groups,
                        fs_hz=fs_hz,
                        n_splits=n_splits,
                        split_strategy=split_strategy,
                        output_dir=output_dir,
                        seed=seed,
                        cov_estimator=riemann_cov_estimator_name,
                        metric="riemann",
                        filterbank_bands=riemann_filterbank_bands,
                        pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                        pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                        notch_hz=riemann_notch_hz,
                        notch_q=riemann_notch_q,
                        train_channel_zscore=bool(riemann_train_channel_zscore),
                        class_weight=class_weight_value,
                        diagnostics=diagnostics_enabled,
                        diagnostics_rows=diagnostics_rows,
                        prosody_features=prosody_diag,
                        uncertainty_metric=uncertainty_metric_name,
                        uncertainty_threshold=float(uncertainty_threshold),
                        stim_ids=stim_ids_retained,
                        collect_stimulus_metrics=collect_stimulus_metrics_enabled,
                        require_all_classes_in_test_fold=require_all_classes_in_test_fold,
                        optimize_threshold=bool(optimize_threshold and resolved_task_type == "binary"),
                        threshold_metric=threshold_metric_name,
                        threshold_grid=threshold_grid_values,
                        fixed_threshold=float(fixed_threshold),
                        threshold_rows=threshold_rows,
                        prosody_wrong_rows=(
                            prosody_wrong_rows
                            if resolved_task_type == "binary"
                            else None
                        ),
                    )
                )
            else:
                fbcsp_name = "FBCSP-LDA" if eeg_model_name == "fbcsp_lda" else "FBCSP-LogReg"
                all_results.extend(
                    _evaluate_fbcsp_classifier(
                        name=fbcsp_name,
                        backend=eeg_model_name,
                        epochs=epochs_eeg,
                        labels=labels,
                        groups=groups,
                        fs_hz=fs_hz,
                        n_splits=n_splits,
                        split_strategy=split_strategy,
                        output_dir=output_dir,
                        seed=seed,
                        class_weight=class_weight_value,
                        filterbank_bands=riemann_filterbank_bands,
                        fbcsp_n_components=int(fbcsp_n_components),
                        fbcsp_oversample=fbcsp_oversample_name,
                        diagnostics=diagnostics_enabled,
                        diagnostics_rows=diagnostics_rows,
                        prosody_features=prosody_diag,
                        uncertainty_metric=uncertainty_metric_name,
                        uncertainty_threshold=float(uncertainty_threshold),
                        stim_ids=stim_ids_retained,
                        collect_stimulus_metrics=collect_stimulus_metrics_enabled,
                        require_all_classes_in_test_fold=require_all_classes_in_test_fold,
                        optimize_threshold=bool(optimize_threshold and resolved_task_type == "binary"),
                        threshold_metric=threshold_metric_name,
                        threshold_grid=threshold_grid_values,
                        fixed_threshold=float(fixed_threshold),
                        threshold_rows=threshold_rows,
                        prosody_wrong_rows=(
                            prosody_wrong_rows
                            if resolved_task_type == "binary"
                            else None
                        ),
                    )
                )
        elif model == "stacking":
            X_pro, labels_pro, groups_pro, _ = _build_prosody_arrays(
                records=records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            epochs_eeg, labels_eeg, groups_eeg, fs_hz = _build_riemann_arrays(
                records=records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            labels_pro = _resolve_target_labels(
                labels_pro,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            labels_eeg = _resolve_target_labels(
                labels_eeg,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            if not np.array_equal(labels_pro, labels_eeg):
                raise ValueError("Stacking label alignment failed between prosody and EEG branches.")
            if not np.array_equal(groups_pro, groups_eeg):
                raise ValueError("Stacking group alignment failed between prosody and EEG branches.")
            all_results.extend(
                _evaluate_stacking_classifier(
                    name="Stacking",
                    X_prosody=X_pro,
                    X_eeg_epochs=epochs_eeg,
                    labels=labels_pro,
                    groups=groups_pro,
                    fs_hz=fs_hz,
                    n_splits=n_splits,
                    split_strategy=split_strategy,
                    output_dir=output_dir,
                    seed=seed,
                    class_weight=class_weight_value,
                    eeg_models=stacking_eeg_model_names,
                    cov_estimator=riemann_cov_estimator_name,
                    metric="riemann",
                    filterbank_bands=riemann_filterbank_bands,
                    pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                    pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                    notch_hz=riemann_notch_hz,
                    notch_q=riemann_notch_q,
                    train_channel_zscore=bool(riemann_train_channel_zscore),
                    fbcsp_n_components=int(fbcsp_n_components),
                    fbcsp_oversample=fbcsp_oversample_name,
                    calibration=calibration_name,
                    calibration_min_samples=int(calibration_min_samples),
                    diagnostics=diagnostics_enabled,
                    diagnostics_rows=diagnostics_rows,
                    calibration_rows=calibration_rows,
                    uncertainty_metric=uncertainty_metric_name,
                    uncertainty_threshold=float(uncertainty_threshold),
                    stim_ids=stim_ids_retained,
                    collect_stimulus_metrics=collect_stimulus_metrics_enabled,
                    require_all_classes_in_test_fold=require_all_classes_in_test_fold,
                    optimize_threshold=bool(optimize_threshold and resolved_task_type == "binary"),
                    threshold_metric=threshold_metric_name,
                    threshold_grid=threshold_grid_values,
                    fixed_threshold=float(fixed_threshold),
                    threshold_rows=threshold_rows,
                    prosody_wrong_rows=(
                        prosody_wrong_rows
                        if resolved_task_type == "binary"
                        else None
                    ),
                )
            )
        elif model == "correction":
            X_pro, labels_pro, groups_pro, _ = _build_prosody_arrays(
                records=records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            epochs_eeg, labels_eeg, groups_eeg, fs_hz = _build_riemann_arrays(
                records=records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            labels_pro = _resolve_target_labels(
                labels_pro,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            labels_eeg = _resolve_target_labels(
                labels_eeg,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            if not np.array_equal(labels_pro, labels_eeg):
                raise ValueError("Correction label alignment failed between prosody and EEG branches.")
            if not np.array_equal(groups_pro, groups_eeg):
                raise ValueError("Correction group alignment failed between prosody and EEG branches.")
            all_results.extend(
                _evaluate_correction_classifier(
                    name="Correction",
                    X_prosody=X_pro,
                    X_eeg_epochs=epochs_eeg,
                    labels=labels_pro,
                    groups=groups_pro,
                    fs_hz=fs_hz,
                    n_splits=n_splits,
                    split_strategy=split_strategy,
                    output_dir=output_dir,
                    seed=seed,
                    class_weight=class_weight_value,
                    eeg_model=eeg_model_name,
                    cov_estimator=riemann_cov_estimator_name,
                    metric="riemann",
                    filterbank_bands=riemann_filterbank_bands,
                    pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                    pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                    notch_hz=riemann_notch_hz,
                    notch_q=riemann_notch_q,
                    train_channel_zscore=bool(riemann_train_channel_zscore),
                    fbcsp_n_components=int(fbcsp_n_components),
                    fbcsp_oversample=fbcsp_oversample_name,
                    uncertainty_metric=uncertainty_metric_name,
                    uncertainty_threshold=float(uncertainty_threshold),
                    diagnostics=diagnostics_enabled,
                    diagnostics_rows=diagnostics_rows,
                )
            )
        elif model == "moe_gating":
            X_pro, labels_pro, groups_pro, _ = _build_prosody_arrays(
                records=records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            epochs_eeg, labels_eeg, groups_eeg, fs_hz = _build_riemann_arrays(
                records=records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            labels_pro = _resolve_target_labels(
                labels_pro,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            labels_eeg = _resolve_target_labels(
                labels_eeg,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            if not np.array_equal(labels_pro, labels_eeg):
                raise ValueError("MoE label alignment failed between prosody and EEG branches.")
            if not np.array_equal(groups_pro, groups_eeg):
                raise ValueError("MoE group alignment failed between prosody and EEG branches.")
            speaker_gender = np.array(
                [
                    0.0 if str(record.label.gender).lower() == "men" else 1.0
                    if str(record.label.gender).lower() == "women"
                    else np.nan
                    for record in records
                ],
                dtype=np.float32,
            )
            all_results.extend(
                _evaluate_moe_gating_classifier(
                    name="MoEGating",
                    X_prosody=X_pro,
                    X_eeg_epochs=epochs_eeg,
                    labels=labels_pro,
                    groups=groups_pro,
                    fs_hz=fs_hz,
                    n_splits=n_splits,
                    split_strategy=split_strategy,
                    output_dir=output_dir,
                    seed=seed,
                    class_weight=class_weight_value,
                    eeg_model=eeg_model_name,
                    cov_estimator=riemann_cov_estimator_name,
                    metric="riemann",
                    filterbank_bands=riemann_filterbank_bands,
                    pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                    pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                    notch_hz=riemann_notch_hz,
                    notch_q=riemann_notch_q,
                    train_channel_zscore=bool(riemann_train_channel_zscore),
                    fbcsp_n_components=int(fbcsp_n_components),
                    fbcsp_oversample=fbcsp_oversample_name,
                    calibration=calibration_name,
                    calibration_min_samples=int(calibration_min_samples),
                    uncertainty_metric=uncertainty_metric_name,
                    uncertainty_threshold=float(uncertainty_threshold),
                    diagnostics=diagnostics_enabled,
                    diagnostics_rows=diagnostics_rows,
                    calibration_rows=calibration_rows,
                    speaker_gender=speaker_gender,
                )
            )
        elif model in {"latefusion", "gating", "crossattn"}:
            if prosody_only:
                raise ValueError("--prosody-only is invalid for fusion models.")
            if diagnostics_enabled:
                logger.warning("diagnostics=1 is currently ignored for fusion models.")
            X_eeg, X_pro, labels, groups, _, _ = _build_modal_arrays(
                records=records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                eeg_feature_set="bandpower",
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            labels = _resolve_target_labels(
                labels,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            all_results.extend(
                _evaluate_fusion_classifier(
                    model_name=model,
                    X_eeg=X_eeg,
                    X_pro=X_pro,
                    labels=labels,
                    groups=groups,
                    n_splits=n_splits,
                    split_strategy=split_strategy,
                    output_dir=output_dir,
                    seed=seed,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    lr=lr,
                    weight_decay=weight_decay,
                    patience=patience,
                    val_fraction=val_fraction,
                )
            )
        elif model in {"eegnet", "deepconv"}:
            if diagnostics_enabled:
                logger.warning("diagnostics=1 is currently ignored for deep models.")
            subject_groups = np.array([record.subject_id for record in records])
            epochs, labels, cv_groups, _ = _build_raw_arrays(
                records,
                label_scheme=label_scheme,
                cv_group_by=cv_group_by,
                va_mapping=va_mapping,
                label_column=label_column_name,
            )
            labels = _resolve_target_labels(
                labels,
                target=target_name,
                direct_label_mode=direct_label_mode,
            )
            all_results.extend(
                _evaluate_deep_classifier(
                    model_name=model,
                    epochs=epochs,
                    labels=labels,
                    cv_groups=cv_groups,
                    subject_groups=subject_groups,
                    n_splits=n_splits,
                    split_strategy=split_strategy,
                    output_dir=output_dir,
                    seed=seed,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    lr=lr,
                    weight_decay=weight_decay,
                    patience=patience,
                    val_fraction=val_fraction,
                    use_dann=use_dann,
                    dann_lambda=dann_lambda,
                    dann_hidden=dann_hidden,
                )
            )
        else:
            raise ValueError(f"Unknown model selection: {model}")

        metrics = pd.DataFrame([
            {
                "classifier": res.classifier,
                "fold": res.fold,
                "accuracy": res.accuracy,
                "macro_f1": res.macro_f1,
                "balanced_accuracy": res.balanced_accuracy,
            }
            for res in all_results
        ])

        metrics_path = output_dir / "metrics.csv"
        metrics.to_csv(metrics_path, index=False)
        logger.info("Saved metrics to %s", metrics_path)

        summary = (
            metrics.groupby("classifier")[["accuracy", "macro_f1", "balanced_accuracy"]]
            .agg(["mean", "std"])
            .reset_index()
        )

        for _, row in summary.iterrows():
            name = row["classifier"]
            acc_mean = row[("accuracy", "mean")]
            acc_std = row[("accuracy", "std")]
            f1_mean = row[("macro_f1", "mean")]
            f1_std = row[("macro_f1", "std")]
            bal_mean = row[("balanced_accuracy", "mean")]
            bal_std = row[("balanced_accuracy", "std")]
            print(
                f"{name}: Accuracy {acc_mean:.4f}±{acc_std:.4f} | "
                f"Macro-F1 {f1_mean:.4f}±{f1_std:.4f} | "
                f"Balanced-Acc {bal_mean:.4f}±{bal_std:.4f}"
            )

        stimulus_metrics_path = output_dir / "stimulus_metrics.csv"
        if stimulus_metrics_path.exists():
            stimulus_metrics = pd.read_csv(stimulus_metrics_path)
            if not stimulus_metrics.empty:
                stim_summary = (
                    stimulus_metrics.groupby("classifier")[["accuracy", "macro_f1", "balanced_accuracy"]]
                    .agg(["mean", "std"])
                    .reset_index()
                )
                for _, row in stim_summary.iterrows():
                    name = row["classifier"]
                    acc_mean = row[("accuracy", "mean")]
                    acc_std = row[("accuracy", "std")]
                    f1_mean = row[("macro_f1", "mean")]
                    f1_std = row[("macro_f1", "std")]
                    bal_mean = row[("balanced_accuracy", "mean")]
                    bal_std = row[("balanced_accuracy", "std")]
                    print(
                        f"{name} [Stimulus]: Accuracy {acc_mean:.4f}±{acc_std:.4f} | "
                        f"Macro-F1 {f1_mean:.4f}±{f1_std:.4f} | "
                        f"Balanced-Acc {bal_mean:.4f}±{bal_std:.4f}"
                    )
    else:
        subject_rows: List[Dict[str, object]] = []
        skipped_subjects: List[Dict[str, object]] = []
        model_name_map = {
            "logreg": "LogisticRegression",
            "svm": "LinearSVM",
            "riemann": {
                "tslogreg": "RiemannFBTSLogReg",
                "mdm": "RiemannFBMDM",
                "fgmdm": "RiemannFBFgMDM",
            }[riemann_classifier_name],
        }
        run_name = model_name_map[model]
        if model == "riemann" and adapt_name == "kshot":
            run_name = f"{run_name}_kshot{int(adapt_k)}"

        for subject_id in sorted({str(record.subject_id) for record in records}):
            subject_records = [record for record in records if str(record.subject_id) == subject_id]
            if len(subject_records) < n_splits:
                skipped_subjects.append(
                    {
                        "subject_id": subject_id,
                        "reason": "insufficient_rows",
                        "n_rows": len(subject_records),
                    }
                )
                logger.info(
                    "Skipping subject=%s: insufficient rows (%d) for n_splits=%d",
                    subject_id,
                    len(subject_records),
                    n_splits,
                )
                continue

            if model in {"logreg", "svm"}:
                if prosody_only:
                    X_sub, y_sub, groups_sub, _ = _build_prosody_arrays(
                        records=subject_records,
                        label_scheme=label_scheme,
                        cv_group_by="stim_id",
                        va_mapping=va_mapping,
                        label_column=label_column_name,
                    )
                else:
                    X_sub, y_sub, groups_sub, _ = _build_arrays(
                        subject_records,
                        label_scheme=label_scheme,
                        use_prosody=use_prosody,
                        cv_group_by="stim_id",
                        eeg_feature_set=effective_eeg_feature_set,
                        faa_pairs=faa_pair_list,
                        roi_map=roi_map,
                        roi_pooling_mode=roi_pooling_mode,
                        va_mapping=va_mapping,
                        label_column=label_column_name,
                    )
                y_sub = _resolve_target_labels(
                    y_sub,
                    target=target_name,
                    direct_label_mode=direct_label_mode,
                )
                if np.unique(groups_sub).shape[0] < n_splits:
                    skipped_subjects.append(
                        {
                            "subject_id": subject_id,
                            "reason": "insufficient_stim_groups",
                            "n_unique_stimuli": int(np.unique(groups_sub).shape[0]),
                        }
                    )
                    logger.info(
                        "Skipping subject=%s: unique stim groups=%d < n_splits=%d",
                        subject_id,
                        np.unique(groups_sub).shape[0],
                        n_splits,
                    )
                    continue

                X_pro_diag = None
                if diagnostics_enabled:
                    X_pro_diag, y_pro_diag, groups_pro_diag, _ = _build_prosody_arrays(
                        records=subject_records,
                        label_scheme=label_scheme,
                        cv_group_by="stim_id",
                        va_mapping=va_mapping,
                        label_column=label_column_name,
                    )
                    y_pro_diag = _resolve_target_labels(
                        y_pro_diag,
                        target=target_name,
                        direct_label_mode=direct_label_mode,
                    )
                    if not np.array_equal(y_sub, y_pro_diag) or not np.array_equal(groups_sub, groups_pro_diag):
                        raise ValueError(
                            f"within_subject diagnostics alignment failed for subject={subject_id}"
                        )

                splitter = GroupKFold(n_splits=n_splits)
                for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X_sub, y_sub, groups_sub)):
                    estimator = (
                        LogisticRegression(
                            max_iter=1000,
                            multi_class="auto",
                            random_state=seed,
                            class_weight=class_weight_value,
                        )
                        if model == "logreg"
                        else LinearSVC(random_state=seed, class_weight=class_weight_value)
                    )
                    clf = make_pipeline(StandardScaler(), estimator)
                    clf.fit(X_sub[train_idx], y_sub[train_idx])
                    preds = clf.predict(X_sub[test_idx]).astype(object)
                    acc = float(accuracy_score(y_sub[test_idx], preds))
                    macro = float(f1_score(y_sub[test_idx], preds, average="macro", zero_division=0))
                    balanced = float(balanced_accuracy_score(y_sub[test_idx], preds))
                    subject_rows.append(
                        {
                            "subject_id": subject_id,
                            "classifier": run_name,
                            "fold": fold_idx,
                            "accuracy": acc,
                            "macro_f1": macro,
                            "balanced_accuracy": balanced,
                            "n_test": int(test_idx.shape[0]),
                        }
                    )
                    all_results.append(
                        EvaluationResult(
                            classifier=run_name,
                            fold=fold_idx,
                            accuracy=acc,
                            macro_f1=macro,
                            balanced_accuracy=balanced,
                        )
                    )
                    if diagnostics_enabled and X_pro_diag is not None:
                        classes = sorted(set(y_sub.tolist()))
                        prosody_estimator = make_pipeline(
                            StandardScaler(),
                            LogisticRegression(
                                max_iter=1000,
                                multi_class="auto",
                                random_state=seed,
                                class_weight=class_weight_value,
                            ),
                        )
                        prosody_estimator.fit(X_pro_diag[train_idx], y_sub[train_idx])
                        prosody_proba = _predict_proba_aligned(
                            prosody_estimator,
                            X_pro_diag[test_idx],
                            classes=classes,
                        )
                        prosody_pred = np.asarray(
                            [str(classes[int(i)]) for i in np.argmax(prosody_proba, axis=1)],
                            dtype=object,
                        )
                        diagnostics_rows.extend(
                            _build_diagnostics_rows(
                                classifier=run_name,
                                fold=fold_idx,
                                y_true=y_sub[test_idx].astype(object),
                                y_pred_model=preds.astype(object),
                                y_pred_prosody=prosody_pred,
                                prosody_proba=prosody_proba,
                                classes=classes,
                                uncertainty_metric=uncertainty_metric_name,
                                uncertainty_threshold=float(uncertainty_threshold),
                            )
                        )
            elif model == "riemann":
                epochs_sub, y_sub, groups_sub, fs_hz_sub = _build_riemann_arrays(
                    records=subject_records,
                    label_scheme=label_scheme,
                    cv_group_by="stim_id",
                    va_mapping=va_mapping,
                    label_column=label_column_name,
                )
                y_sub = _resolve_target_labels(
                    y_sub,
                    target=target_name,
                    direct_label_mode=direct_label_mode,
                )
                if np.unique(groups_sub).shape[0] < n_splits:
                    skipped_subjects.append(
                        {
                            "subject_id": subject_id,
                            "reason": "insufficient_stim_groups",
                            "n_unique_stimuli": int(np.unique(groups_sub).shape[0]),
                        }
                    )
                    logger.info(
                        "Skipping subject=%s: unique stim groups=%d < n_splits=%d",
                        subject_id,
                        np.unique(groups_sub).shape[0],
                        n_splits,
                    )
                    continue

                X_pro_diag = None
                if diagnostics_enabled:
                    X_pro_diag, y_pro_diag, groups_pro_diag, _ = _build_prosody_arrays(
                        records=subject_records,
                        label_scheme=label_scheme,
                        cv_group_by="stim_id",
                        va_mapping=va_mapping,
                        label_column=label_column_name,
                    )
                    y_pro_diag = _resolve_target_labels(
                        y_pro_diag,
                        target=target_name,
                        direct_label_mode=direct_label_mode,
                    )
                    if not np.array_equal(y_sub, y_pro_diag) or not np.array_equal(groups_sub, groups_pro_diag):
                        raise ValueError(
                            f"within_subject diagnostics alignment failed for subject={subject_id}"
                        )

                classes = sorted(set(y_sub.tolist()))
                splitter = GroupKFold(n_splits=n_splits)
                for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(epochs_sub, y_sub, groups_sub)):
                    if adapt_name == "kshot":
                        train_groups = groups_sub[train_idx]
                        unique_train_groups = np.unique(train_groups)
                        k_groups = min(int(adapt_k), max(int(unique_train_groups.shape[0]) - 1, 0))
                        if k_groups > 0:
                            adapt_groups = unique_train_groups[:k_groups]
                            adapt_rel_mask = np.isin(train_groups, adapt_groups)
                            base_rel_mask = ~adapt_rel_mask
                            if (
                                bool(np.any(base_rel_mask))
                                and bool(np.any(adapt_rel_mask))
                                and np.unique(y_sub[train_idx][base_rel_mask]).shape[0] > 1
                            ):
                                _, preds = _fit_predict_riemann_fbts_proba_kshot(
                                    train_epochs=epochs_sub[train_idx][base_rel_mask],
                                    train_labels=y_sub[train_idx][base_rel_mask],
                                    adapt_epochs=epochs_sub[train_idx][adapt_rel_mask],
                                    adapt_labels=y_sub[train_idx][adapt_rel_mask],
                                    test_epochs=epochs_sub[test_idx],
                                    fs_hz=fs_hz_sub,
                                    classes=classes,
                                    seed=seed,
                                    class_weight=class_weight_value,
                                    cov_estimator=riemann_cov_estimator_name,
                                    metric="riemann",
                                    filterbank_bands=riemann_filterbank_bands,
                                    pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                                    pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                                    notch_hz=riemann_notch_hz,
                                    notch_q=riemann_notch_q,
                                    train_channel_zscore=bool(riemann_train_channel_zscore),
                                )
                            else:
                                logger.info(
                                    "Subject=%s fold=%d: kshot fallback to base training due to insufficient base/adapt partition.",
                                    subject_id,
                                    fold_idx,
                                )
                                _, preds = _fit_predict_riemann_fbts_proba(
                                    train_epochs=epochs_sub[train_idx],
                                    train_labels=y_sub[train_idx],
                                    test_epochs=epochs_sub[test_idx],
                                    fs_hz=fs_hz_sub,
                                    classes=classes,
                                    seed=seed,
                                    class_weight=class_weight_value,
                                    cov_estimator=riemann_cov_estimator_name,
                                    metric="riemann",
                                    filterbank_bands=riemann_filterbank_bands,
                                    pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                                    pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                                    notch_hz=riemann_notch_hz,
                                    notch_q=riemann_notch_q,
                                    train_channel_zscore=bool(riemann_train_channel_zscore),
                                )
                        else:
                            _, preds = _fit_predict_riemann_fbts_proba(
                                train_epochs=epochs_sub[train_idx],
                                train_labels=y_sub[train_idx],
                                test_epochs=epochs_sub[test_idx],
                                fs_hz=fs_hz_sub,
                                classes=classes,
                                seed=seed,
                                class_weight=class_weight_value,
                                cov_estimator=riemann_cov_estimator_name,
                                metric="riemann",
                                filterbank_bands=riemann_filterbank_bands,
                                pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                                pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                                notch_hz=riemann_notch_hz,
                                notch_q=riemann_notch_q,
                                train_channel_zscore=bool(riemann_train_channel_zscore),
                            )
                    else:
                        _, preds = _fit_predict_riemann_fbts_proba(
                            train_epochs=epochs_sub[train_idx],
                            train_labels=y_sub[train_idx],
                            test_epochs=epochs_sub[test_idx],
                            fs_hz=fs_hz_sub,
                            classes=classes,
                            seed=seed,
                            class_weight=class_weight_value,
                            cov_estimator=riemann_cov_estimator_name,
                            metric="riemann",
                            filterbank_bands=riemann_filterbank_bands,
                            pre_bandpass_low_hz=riemann_pre_bandpass_low_hz,
                            pre_bandpass_high_hz=riemann_pre_bandpass_high_hz,
                            notch_hz=riemann_notch_hz,
                            notch_q=riemann_notch_q,
                            train_channel_zscore=bool(riemann_train_channel_zscore),
                        )

                    acc = float(accuracy_score(y_sub[test_idx], preds))
                    macro = float(f1_score(y_sub[test_idx], preds, average="macro", zero_division=0))
                    balanced = float(balanced_accuracy_score(y_sub[test_idx], preds))
                    subject_rows.append(
                        {
                            "subject_id": subject_id,
                            "classifier": run_name,
                            "fold": fold_idx,
                            "accuracy": acc,
                            "macro_f1": macro,
                            "balanced_accuracy": balanced,
                            "n_test": int(test_idx.shape[0]),
                        }
                    )
                    all_results.append(
                        EvaluationResult(
                            classifier=run_name,
                            fold=fold_idx,
                            accuracy=acc,
                            macro_f1=macro,
                            balanced_accuracy=balanced,
                        )
                    )
                    if diagnostics_enabled and X_pro_diag is not None:
                        prosody_estimator = make_pipeline(
                            StandardScaler(),
                            LogisticRegression(
                                max_iter=1000,
                                multi_class="auto",
                                random_state=seed,
                                class_weight=class_weight_value,
                            ),
                        )
                        prosody_estimator.fit(X_pro_diag[train_idx], y_sub[train_idx])
                        prosody_proba = _predict_proba_aligned(
                            prosody_estimator,
                            X_pro_diag[test_idx],
                            classes=classes,
                        )
                        prosody_pred = np.asarray(
                            [str(classes[int(i)]) for i in np.argmax(prosody_proba, axis=1)],
                            dtype=object,
                        )
                        diagnostics_rows.extend(
                            _build_diagnostics_rows(
                                classifier=run_name,
                                fold=fold_idx,
                                y_true=y_sub[test_idx].astype(object),
                                y_pred_model=preds.astype(object),
                                y_pred_prosody=prosody_pred,
                                prosody_proba=prosody_proba,
                                classes=classes,
                                uncertainty_metric=uncertainty_metric_name,
                                uncertainty_threshold=float(uncertainty_threshold),
                            )
                        )

        if not subject_rows:
            raise RuntimeError("within_subject_stim produced no evaluable subject folds.")

        per_subject_df = pd.DataFrame(subject_rows)
        per_subject_path = output_dir / "per_subject_metrics.csv"
        per_subject_df.to_csv(per_subject_path, index=False)
        logger.info("Saved per-subject metrics to %s", per_subject_path)
        if skipped_subjects:
            skipped_subjects_path = output_dir / "skipped_subjects.csv"
            pd.DataFrame(skipped_subjects).to_csv(skipped_subjects_path, index=False)
            logger.info("Saved skipped subject report to %s", skipped_subjects_path)

        summary = (
            per_subject_df.groupby("classifier")[["accuracy", "macro_f1", "balanced_accuracy"]]
            .agg(["mean", "std"])
            .reset_index()
        )
        metrics = pd.DataFrame(
            {
                "classifier": summary["classifier"],
                "accuracy_mean": summary[("accuracy", "mean")],
                "accuracy_std": summary[("accuracy", "std")],
                "macro_f1_mean": summary[("macro_f1", "mean")],
                "macro_f1_std": summary[("macro_f1", "std")],
                "balanced_accuracy_mean": summary[("balanced_accuracy", "mean")],
                "balanced_accuracy_std": summary[("balanced_accuracy", "std")],
            }
        )
        metrics_path = output_dir / "metrics.csv"
        metrics.to_csv(metrics_path, index=False)
        logger.info("Saved summary metrics to %s", metrics_path)
        for _, row in metrics.iterrows():
            print(
                f"{row['classifier']}: Accuracy {row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f} | "
                f"Macro-F1 {row['macro_f1_mean']:.4f}±{row['macro_f1_std']:.4f} | "
                f"Balanced-Acc {row['balanced_accuracy_mean']:.4f}±{row['balanced_accuracy_std']:.4f}"
            )

    if diagnostics_enabled:
        _save_diagnostics_rows(diagnostics_rows, output_dir=output_dir)
    _save_calibration_rows(calibration_rows, output_dir=output_dir)
    _save_threshold_rows(threshold_rows, output_dir=output_dir)
    if resolved_task_type == "binary" and eval_protocol_name == "cross_stim":
        _save_prosody_wrong_analysis_rows(prosody_wrong_rows, output_dir=output_dir)
    if fusion_model_name != "none":
        _save_gate_usage_rows(fusion_gate_usage_rows, output_dir=output_dir)
        if fusion_model_name == "two_stage_gate":
            _save_wrong_detector_rows(fusion_wrong_detector_rows, output_dir=output_dir)
            _save_conditional_fusion_rows(fusion_conditional_rows, output_dir=output_dir)

    return metrics
