"""Model training/evaluation for emotion classification baselines."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.io import wavfile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .data import EpochRecord, build_epoch_dataset
from .features import DEFAULT_BANDS, compute_log_bandpower, compute_prosody_features
from .labels import StimulusLabel, map_emotion_label, parse_stimulus_label

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationResult:
    classifier: str
    fold: int
    accuracy: float
    macro_f1: float


def run_label_parsing_checks() -> None:
    examples = {
        "WomenGrief2": StimulusLabel(gender="Women", emotion="Grief"),
        "MenConfidence4": StimulusLabel(gender="Men", emotion="Confidence"),
    }
    for stim_id, expected in examples.items():
        parsed = parse_stimulus_label(stim_id)
        if parsed != expected:
            raise AssertionError(f"Label parsing failed for {stim_id}: {parsed} != {expected}")


def _load_audio_segment(path: Path, onset_sec: float, offset_sec: float) -> Optional[Tuple[np.ndarray, int]]:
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

    start = max(int(onset_sec * sr), 0)
    end = min(int(offset_sec * sr), audio.shape[0])
    if end <= start:
        return None
    return audio[start:end], int(sr)


def _build_arrays(
    records: Iterable[EpochRecord],
    label_scheme: str,
    use_prosody: bool,
    va_mapping: Optional[Dict[str, str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    features: List[np.ndarray] = []
    labels: List[str] = []
    groups: List[str] = []
    feature_names: Optional[List[str]] = None

    for record in records:
        eeg_feat = compute_log_bandpower(record.eeg, record.fs_hz, bands=DEFAULT_BANDS)
        if use_prosody:
            audio_segment = _load_audio_segment(record.audio_path, record.onset_sec, record.offset_sec)
            if audio_segment is None:
                prosody_feat, prosody_names = compute_prosody_features(np.array([]), sr=1)
            else:
                audio_samples, sr = audio_segment
                prosody_feat, prosody_names = compute_prosody_features(audio_samples, sr=sr)
            feat = np.concatenate([eeg_feat, prosody_feat], axis=0)
            if feature_names is None:
                eeg_names = [f"eeg_band_{idx}" for idx in range(eeg_feat.shape[0])]
                feature_names = eeg_names + [f"prosody_{name}" for name in prosody_names]
        else:
            feat = eeg_feat
            if feature_names is None:
                feature_names = [f"eeg_band_{idx}" for idx in range(eeg_feat.shape[0])]
        features.append(feat)
        labels.append(map_emotion_label(record.label, scheme=label_scheme, va_mapping=va_mapping))
        groups.append(record.subject_id)

    if not features:
        raise ValueError("No valid epochs were found for feature extraction")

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


def _evaluate_classifier(
    name: str,
    estimator,
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    output_dir: Path,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    gkf = GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels))
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(features, labels, groups)):
        model = make_pipeline(StandardScaler(), estimator)
        model.fit(features[train_idx], labels[train_idx])
        preds = model.predict(features[test_idx])
        acc = accuracy_score(labels[test_idx], preds)
        macro = f1_score(labels[test_idx], preds, average="macro")
        results.append(
            EvaluationResult(classifier=name, fold=fold_idx, accuracy=acc, macro_f1=macro)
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

    per_class_path = output_dir / f"per_class_report_{name}.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    mean_cm_path = output_dir / f"confusion_matrix_{name}_mean.png"
    _save_confusion_matrix(aggregate_cm, classes, mean_cm_path, title=f"{name} Mean")
    return results


def run_emotion_baseline(
    events_path: Path,
    eeg_root: Path,
    output_dir: Path,
    n_splits: int = 5,
    seed: int = 7,
    label_scheme: str = "fine",
    use_prosody: bool = False,
    va_mapping: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    np.random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    records, skipped_df = build_epoch_dataset(events_path, eeg_root)
    if not skipped_df.empty:
        skipped_path = output_dir / "skipped_events.csv"
        skipped_df.to_csv(skipped_path, index=False)
        logger.info("Wrote skipped events to %s", skipped_path)

    features, labels, groups, _ = _build_arrays(
        records,
        label_scheme=label_scheme,
        use_prosody=use_prosody,
        va_mapping=va_mapping,
    )

    estimators = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            multi_class="auto",
            random_state=seed,
        ),
        "LinearSVM": LinearSVC(random_state=seed),
    }

    all_results: List[EvaluationResult] = []
    for name, estimator in estimators.items():
        all_results.extend(
            _evaluate_classifier(
                name,
                estimator,
                features,
                labels,
                groups,
                n_splits=n_splits,
                output_dir=output_dir,
            )
        )

    metrics = pd.DataFrame([
        {
            "classifier": res.classifier,
            "fold": res.fold,
            "accuracy": res.accuracy,
            "macro_f1": res.macro_f1,
        }
        for res in all_results
    ])

    metrics_path = output_dir / "metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    logger.info("Saved metrics to %s", metrics_path)

    summary = (
        metrics.groupby("classifier")[["accuracy", "macro_f1"]]
        .agg(["mean", "std"])
        .reset_index()
    )

    for _, row in summary.iterrows():
        name = row["classifier"]
        acc_mean = row[("accuracy", "mean")]
        acc_std = row[("accuracy", "std")]
        f1_mean = row[("macro_f1", "mean")]
        f1_std = row[("macro_f1", "std")]
        print(
            f"{name}: Accuracy {acc_mean:.4f}±{acc_std:.4f} | Macro-F1 {f1_mean:.4f}±{f1_std:.4f}"
        )

    return metrics
