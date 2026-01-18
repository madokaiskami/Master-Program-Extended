"""Model training/evaluation for emotion classification baselines."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .data import EpochRecord, build_epoch_dataset
from .features import DEFAULT_BANDS, compute_log_bandpower
from .labels import StimulusLabel, parse_stimulus_label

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


def _build_arrays(records: Iterable[EpochRecord]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    features: List[np.ndarray] = []
    labels: List[str] = []
    groups: List[str] = []

    for record in records:
        feat = compute_log_bandpower(record.eeg, record.fs_hz, bands=DEFAULT_BANDS)
        features.append(feat)
        labels.append(record.label.emotion)
        groups.append(record.subject_id)

    if not features:
        raise ValueError("No valid epochs were found for feature extraction")

    return np.vstack(features), np.array(labels), np.array(groups)


def _evaluate_classifier(
    name: str,
    estimator,
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    gkf = GroupKFold(n_splits=n_splits)

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(features, labels, groups)):
        model = make_pipeline(StandardScaler(), estimator)
        model.fit(features[train_idx], labels[train_idx])
        preds = model.predict(features[test_idx])
        acc = accuracy_score(labels[test_idx], preds)
        macro = f1_score(labels[test_idx], preds, average="macro")
        results.append(
            EvaluationResult(classifier=name, fold=fold_idx, accuracy=acc, macro_f1=macro)
        )

    return results


def run_emotion_baseline(
    events_path: Path,
    eeg_root: Path,
    output_dir: Path,
    n_splits: int = 5,
    seed: int = 7,
) -> pd.DataFrame:
    np.random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    records, skipped_df = build_epoch_dataset(events_path, eeg_root)
    if not skipped_df.empty:
        skipped_path = output_dir / "skipped_events.csv"
        skipped_df.to_csv(skipped_path, index=False)
        logger.info("Wrote skipped events to %s", skipped_path)

    features, labels, groups = _build_arrays(records)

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
            _evaluate_classifier(name, estimator, features, labels, groups, n_splits=n_splits)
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
