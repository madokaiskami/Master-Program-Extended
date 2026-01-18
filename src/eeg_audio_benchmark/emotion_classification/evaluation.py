"""Model training/evaluation for emotion classification baselines."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.io import wavfile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .data import EpochRecord, build_epoch_dataset
from .deep_models import build_deep_model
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
    va_mapping: Optional[Dict[str, str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    epochs: List[np.ndarray] = []
    labels: List[str] = []
    groups: List[str] = []
    lengths: List[int] = []

    for record in records:
        epoch = np.asarray(record.eeg, dtype=np.float32).T
        lengths.append(epoch.shape[1])
        epochs.append(epoch)
        labels.append(map_emotion_label(record.label, scheme=label_scheme, va_mapping=va_mapping))
        groups.append(record.subject_id)

    if not epochs:
        raise ValueError("No valid epochs were found for deep learning input")

    target_len = int(np.median(lengths))
    epochs = [_pad_or_crop(epoch, target_len) for epoch in epochs]
    X = np.stack(epochs, axis=0)
    return X, np.array(labels), np.array(groups), target_len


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


def _evaluate_classifier(
    name: str,
    estimator,
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    split_strategy: str,
    output_dir: Path,
) -> List[EvaluationResult]:
    results: List[EvaluationResult] = []
    splitter = LeaveOneGroupOut() if split_strategy == "loso" else GroupKFold(n_splits=n_splits)
    classes = sorted(set(labels))
    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    per_class_rows: List[Dict[str, object]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(features, labels, groups)):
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


def _evaluate_deep_classifier(
    model_name: str,
    epochs: np.ndarray,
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
    use_dann: bool,
    dann_lambda: float,
    dann_hidden: int,
) -> List[EvaluationResult]:
    encoded_labels, _ = _encode_labels(labels)
    domain_mapping = {subject: idx for idx, subject in enumerate(sorted(set(groups.tolist())))}
    domain_labels = np.array([domain_mapping[subj] for subj in groups], dtype=np.int64)
    results: List[EvaluationResult] = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        _splitter(split_strategy, n_splits, encoded_labels, groups)
    ):
        train_idx, val_idx = _train_val_split(train_idx, groups, seed=seed, val_fraction=val_fraction)
        train_X = epochs[train_idx]
        train_y = encoded_labels[train_idx]
        train_domains = domain_labels[train_idx]

        val_X = epochs[val_idx] if val_idx.size else epochs[:0]
        val_y = encoded_labels[val_idx] if val_idx.size else encoded_labels[:0]
        val_domains = domain_labels[val_idx] if val_idx.size else domain_labels[:0]

        test_X = epochs[test_idx]
        test_y = encoded_labels[test_idx]
        test_domains = domain_labels[test_idx]

        stats, global_stats = _compute_subject_stats(train_X, groups[train_idx])
        train_X = _apply_subject_normalization(train_X, groups[train_idx], stats, global_stats)
        val_X = _apply_subject_normalization(val_X, groups[val_idx], stats, global_stats) if val_idx.size else val_X
        test_X = _apply_subject_normalization(test_X, groups[test_idx], stats, global_stats)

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


def run_emotion_baseline(
    events_path: Path,
    eeg_root: Path,
    output_dir: Path,
    n_splits: int = 5,
    seed: int = 7,
    label_scheme: str = "fine",
    use_prosody: bool = False,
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
) -> pd.DataFrame:
    _set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    records, skipped_df = build_epoch_dataset(events_path, eeg_root)
    if not skipped_df.empty:
        skipped_path = output_dir / "skipped_events.csv"
        skipped_df.to_csv(skipped_path, index=False)
        logger.info("Wrote skipped events to %s", skipped_path)

    config = {
        "model": model,
        "seed": seed,
        "label_scheme": label_scheme,
        "use_prosody": use_prosody,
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
    }
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2))
    logger.info("Saved config to %s", config_path)

    all_results: List[EvaluationResult] = []
    if model in {"logreg", "svm"}:
        features, labels, groups, _ = _build_arrays(
            records,
            label_scheme=label_scheme,
            use_prosody=use_prosody,
            va_mapping=va_mapping,
        )
        estimator = (
            LogisticRegression(
                max_iter=1000,
                multi_class="auto",
                random_state=seed,
            )
            if model == "logreg"
            else LinearSVC(random_state=seed)
        )
        name = "LogisticRegression" if model == "logreg" else "LinearSVM"
        all_results.extend(
            _evaluate_classifier(
                name,
                estimator,
                features,
                labels,
                groups,
                n_splits=n_splits,
                split_strategy=split_strategy,
                output_dir=output_dir,
            )
        )
    elif model in {"eegnet", "deepconv"}:
        epochs, labels, groups, _ = _build_raw_arrays(
            records,
            label_scheme=label_scheme,
            va_mapping=va_mapping,
        )
        all_results.extend(
            _evaluate_deep_classifier(
                model_name=model,
                epochs=epochs,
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
