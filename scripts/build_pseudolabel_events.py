#!/usr/bin/env python
"""Build pseudo-labeled events from prosody features."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-csv", type=Path, required=True, help="Input events CSV")
    parser.add_argument(
        "--prosody-cache",
        type=Path,
        default=Path("cache/prosody_egemaps.parquet"),
        help="Prosody feature cache (parquet/csv) keyed by stim_id",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Output events CSV path (default: sibling events_pseudolabel.csv)",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.7,
        help="Keep mask threshold on pseudo_confidence",
    )
    parser.add_argument(
        "--k-candidates",
        type=str,
        default="4,6,8",
        help="Comma separated GMM k candidates",
    )
    parser.add_argument(
        "--bootstrap-runs",
        type=int,
        default=10,
        help="Bootstrap runs for stability score",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    return parser.parse_args()


def _normalize_emotion(value: object) -> Optional[str]:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    text = re.sub(r"[^A-Za-z]", "", text)
    if not text:
        return None
    return text[:1].upper() + text[1:].lower()


def _parse_emotion_word(stim_id: object) -> Optional[str]:
    text = str(stim_id).strip()
    if not text:
        return None
    text = re.sub(r"^(men|women)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\d+$", "", text)
    return _normalize_emotion(text)


def _infer_gender(stim_id: object) -> str:
    text = str(stim_id).strip().lower()
    if text.startswith("men"):
        return "Men"
    if text.startswith("women"):
        return "Women"
    return "Unknown"


def _load_prosody(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError("--prosody-cache must be parquet or csv")


def _bootstrap_stability(
    X: np.ndarray,
    k: int,
    n_runs: int,
    seed: int,
) -> float:
    if X.shape[0] <= k or n_runs < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    preds: List[np.ndarray] = []
    for run in range(n_runs):
        idx = rng.integers(low=0, high=X.shape[0], size=X.shape[0], endpoint=False)
        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=seed + run,
        )
        model.fit(X[idx])
        preds.append(model.predict(X))
    aris: List[float] = []
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            aris.append(float(adjusted_rand_score(preds[i], preds[j])))
    if not aris:
        return float("nan")
    return float(np.mean(aris))


def _silhouette_for_k(X: np.ndarray, k: int, seed: int) -> float:
    if X.shape[0] <= k:
        return float("nan")
    model = GaussianMixture(n_components=k, covariance_type="full", random_state=seed)
    labels = model.fit_predict(X)
    if np.unique(labels).shape[0] < 2:
        return float("nan")
    return float(silhouette_score(X, labels))


def _select_k(
    X_norm: np.ndarray,
    genders: np.ndarray,
    candidates: Sequence[int],
    bootstrap_runs: int,
    seed: int,
) -> Tuple[int, pd.DataFrame]:
    rows: List[Dict[str, object]] = []
    present_genders = [g for g in sorted(set(genders.tolist())) if g != "Unknown"]
    if not present_genders:
        present_genders = sorted(set(genders.tolist()))

    for k in candidates:
        stability_by_gender: List[float] = []
        silhouette_by_gender: List[float] = []
        for gender in present_genders:
            idx = np.where(genders == gender)[0]
            Xg = X_norm[idx]
            stability = _bootstrap_stability(
                Xg,
                k=k,
                n_runs=bootstrap_runs,
                seed=seed + k * 101 + len(rows),
            )
            sil = _silhouette_for_k(Xg, k=k, seed=seed + k * 1009)
            stability_by_gender.append(stability)
            silhouette_by_gender.append(sil)
            rows.append(
                {
                    "k": int(k),
                    "gender": gender,
                    "stability_ari": stability,
                    "silhouette": sil,
                }
            )
        rows.append(
            {
                "k": int(k),
                "gender": "ALL",
                "stability_ari": float(np.nanmean(stability_by_gender)),
                "silhouette": float(np.nanmean(silhouette_by_gender)),
            }
        )

    summary = pd.DataFrame(rows)
    overall = summary.loc[summary["gender"] == "ALL"].copy()
    overall = overall.sort_values(
        by=["stability_ari", "silhouette"],
        ascending=[False, False],
        na_position="last",
    )
    if overall.empty:
        raise RuntimeError("Unable to select k from candidates.")
    best_k = int(overall.iloc[0]["k"])
    return best_k, summary


def _align_clusters(
    labels: np.ndarray,
    X_norm: np.ndarray,
    genders: np.ndarray,
    k: int,
) -> np.ndarray:
    aligned = labels.copy()
    if "Men" not in set(genders.tolist()) or "Women" not in set(genders.tolist()):
        return aligned

    men_idx = np.where(genders == "Men")[0]
    women_idx = np.where(genders == "Women")[0]
    men_centroids = np.zeros((k, X_norm.shape[1]), dtype=np.float64)
    women_centroids = np.zeros((k, X_norm.shape[1]), dtype=np.float64)
    for cluster_id in range(k):
        men_members = men_idx[labels[men_idx] == cluster_id]
        women_members = women_idx[labels[women_idx] == cluster_id]
        if men_members.size > 0:
            men_centroids[cluster_id] = X_norm[men_members].mean(axis=0)
        if women_members.size > 0:
            women_centroids[cluster_id] = X_norm[women_members].mean(axis=0)

    cost = np.linalg.norm(
        men_centroids[:, None, :] - women_centroids[None, :, :],
        axis=2,
    )
    row_ind, col_ind = linear_sum_assignment(cost)
    women_to_men = {int(w): int(m) for m, w in zip(row_ind, col_ind)}

    for idx in women_idx:
        aligned[idx] = women_to_men.get(int(labels[idx]), int(labels[idx]))
    return aligned


def _build_axes(
    X_norm: np.ndarray,
    feature_names: Sequence[str],
    emotions: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    tokens = ("f0", "pitch", "loud", "intensity", "energy", "rms", "zcr")
    arousal_cols = [
        idx
        for idx, name in enumerate(feature_names)
        if any(token in str(name).lower() for token in tokens)
    ]
    if arousal_cols:
        arousal_index = X_norm[:, arousal_cols].mean(axis=1)
    else:
        arousal_index = X_norm[:, 0]

    n_comp = int(max(1, min(4, X_norm.shape[1], X_norm.shape[0] - 1)))
    if n_comp <= 0:
        raise RuntimeError("Unable to compute PCA axes on empty feature matrix.")
    pca = PCA(n_components=n_comp, random_state=seed)
    pcs = pca.fit_transform(X_norm)

    corrs = []
    for idx in range(n_comp):
        corr = np.corrcoef(pcs[:, idx], arousal_index)[0, 1]
        if np.isnan(corr):
            corr = 0.0
        corrs.append(float(corr))
    arousal_axis_idx = int(np.argmax(np.abs(corrs)))
    arousal_proxy = pcs[:, arousal_axis_idx].astype(np.float64)
    if corrs[arousal_axis_idx] < 0:
        arousal_proxy *= -1.0

    candidates = [idx for idx in range(n_comp) if idx != arousal_axis_idx]
    if not candidates:
        if X_norm.shape[1] > 1:
            valence_proxy = X_norm[:, 1].astype(np.float64)
        else:
            valence_proxy = (-arousal_proxy).astype(np.float64)
        return arousal_proxy, valence_proxy

    pos_mask = np.isin(emotions, ["Joy", "Love"])
    neg_mask = np.isin(emotions, ["Hate", "Fury"])
    best_idx = candidates[0]
    best_score = -np.inf
    for idx in candidates:
        axis = pcs[:, idx]
        if pos_mask.any() and neg_mask.any():
            score = abs(float(axis[pos_mask].mean() - axis[neg_mask].mean()))
        else:
            score = float(np.std(axis))
        if score > best_score:
            best_score = score
            best_idx = idx
    valence_proxy = pcs[:, best_idx].astype(np.float64)
    if pos_mask.any() and neg_mask.any():
        pos_mean = float(valence_proxy[pos_mask].mean())
        neg_mean = float(valence_proxy[neg_mask].mean())
        if pos_mean < neg_mean:
            valence_proxy *= -1.0
    return arousal_proxy, valence_proxy


def _to_quadrant(valence: np.ndarray, arousal: np.ndarray) -> np.ndarray:
    v_thr = float(np.median(valence))
    a_thr = float(np.median(arousal))
    rows: List[str] = []
    for v, a in zip(valence, arousal):
        if v >= v_thr and a >= a_thr:
            rows.append("HVHA")
        elif v >= v_thr and a < a_thr:
            rows.append("HVLA")
        elif v < v_thr and a >= a_thr:
            rows.append("LVHA")
        else:
            rows.append("LVLA")
    return np.asarray(rows, dtype=object)


def main() -> None:
    args = _parse_args()
    events_csv = args.events_csv
    output_csv = args.output_csv or (events_csv.parent / "events_pseudolabel.csv")

    events = pd.read_csv(events_csv)
    prosody = _load_prosody(args.prosody_cache)
    if "stim_id" not in events.columns:
        raise ValueError("events CSV must include stim_id")
    if "stim_id" not in prosody.columns:
        raise ValueError("prosody cache must include stim_id")

    by_stim = events[["stim_id"]].drop_duplicates().copy()
    by_stim["gender"] = by_stim["stim_id"].map(_infer_gender)
    by_stim["emotion_word"] = by_stim["stim_id"].map(_parse_emotion_word)

    prosody_unique = prosody.drop_duplicates(subset=["stim_id"]).copy()
    merged = by_stim.merge(prosody_unique, on="stim_id", how="inner")
    if merged.empty:
        raise RuntimeError("No overlap between events stim_id and prosody cache stim_id.")

    feature_cols = [
        col
        for col in merged.columns
        if col
        not in {
            "stim_id",
            "audio_file",
            "audio_path",
            "extractor",
            "gender",
            "emotion_word",
        }
    ]
    if not feature_cols:
        raise RuntimeError("No numeric feature columns found in prosody cache.")
    X = merged[feature_cols].to_numpy(dtype=np.float64)
    genders = merged["gender"].astype(str).to_numpy(dtype=object)

    # Per-gender z-score normalization to reduce speaker confounds.
    X_norm = np.zeros_like(X, dtype=np.float64)
    for gender in sorted(set(genders.tolist())):
        idx = np.where(genders == gender)[0]
        scaler = StandardScaler()
        X_norm[idx] = scaler.fit_transform(X[idx])

    k_candidates = [int(token.strip()) for token in str(args.k_candidates).split(",") if token.strip()]
    if not k_candidates:
        raise ValueError("--k-candidates cannot be empty")
    best_k, stability_df = _select_k(
        X_norm=X_norm,
        genders=genders,
        candidates=k_candidates,
        bootstrap_runs=int(args.bootstrap_runs),
        seed=int(args.seed),
    )
    print(f"Selected k: {best_k}")
    print("Cluster stability (ARI) and silhouette:")
    for row in stability_df.itertuples(index=False):
        print(
            f"  k={row.k} gender={row.gender} "
            f"stability_ari={row.stability_ari:.4f} silhouette={row.silhouette:.4f}"
        )

    labels = np.zeros(X_norm.shape[0], dtype=np.int64)
    confidence = np.zeros(X_norm.shape[0], dtype=np.float64)
    for gender in sorted(set(genders.tolist())):
        idx = np.where(genders == gender)[0]
        gender_offset = {"Men": 17, "Women": 31}.get(gender, 53)
        model = GaussianMixture(
            n_components=best_k,
            covariance_type="full",
            random_state=int(args.seed) + gender_offset,
        )
        model.fit(X_norm[idx])
        labels[idx] = model.predict(X_norm[idx])
        confidence[idx] = model.predict_proba(X_norm[idx]).max(axis=1)

    aligned_labels = _align_clusters(
        labels=labels,
        X_norm=X_norm,
        genders=genders,
        k=best_k,
    )
    arousal_proxy, valence_proxy = _build_axes(
        X_norm=X_norm,
        feature_names=feature_cols,
        emotions=merged["emotion_word"].astype(object).to_numpy(),
        seed=int(args.seed),
    )
    quadrant_proxy = _to_quadrant(valence=valence_proxy, arousal=arousal_proxy)
    keep_mask = confidence >= float(args.confidence_threshold)

    cluster_gender_ari = float(
        adjusted_rand_score(
            aligned_labels.astype(int),
            pd.factorize(genders)[0].astype(int),
        )
    )
    cluster_gender_ct = pd.crosstab(
        pd.Series(aligned_labels, name="pseudo_cluster"),
        pd.Series(genders, name="gender"),
    )
    weighted_purity = float(cluster_gender_ct.max(axis=1).sum() / max(cluster_gender_ct.to_numpy().sum(), 1))
    print("Cluster/gender check:")
    print(f"  adjusted_rand(cluster, gender) = {cluster_gender_ari:.4f}")
    print(f"  weighted_cluster_gender_purity = {weighted_purity:.4f}")

    stim_payload = merged[["stim_id"]].copy()
    stim_payload["gender"] = genders
    stim_payload["emotion_word"] = merged["emotion_word"]
    stim_payload["pseudo_cluster"] = aligned_labels.astype(int)
    stim_payload["pseudo_confidence"] = confidence.astype(float)
    stim_payload["arousal_proxy"] = arousal_proxy.astype(float)
    stim_payload["valence_proxy"] = valence_proxy.astype(float)
    stim_payload["quadrant_proxy"] = quadrant_proxy.astype(object)
    stim_payload["keep_mask"] = keep_mask.astype(bool)

    out = events.merge(stim_payload, on="stim_id", how="left")
    out.to_csv(output_csv, index=False)

    stability_path = output_csv.with_name("cluster_stability.csv")
    stability_df.to_csv(stability_path, index=False)
    cluster_gender_path = output_csv.with_name("cluster_gender_check.csv")
    cluster_gender_ct.reset_index().to_csv(cluster_gender_path, index=False)

    retained = out.loc[out["keep_mask"] == True]  # noqa: E712
    print(f"Retained samples (keep_mask=1): {len(retained)} / {len(out)}")
    if not retained.empty:
        print("Quadrant distribution (retained):")
        for key, value in retained["quadrant_proxy"].value_counts().sort_index().items():
            print(f"  {key}: {int(value)}")
    print(f"Wrote: {output_csv}")
    print(f"Wrote stability: {stability_path}")
    print(f"Wrote gender check: {cluster_gender_path}")

    metadata = {
        "selected_k": int(best_k),
        "confidence_threshold": float(args.confidence_threshold),
        "cluster_gender_ari": cluster_gender_ari,
        "weighted_cluster_gender_purity": weighted_purity,
        "note": (
            "Pseudo labels are computed once from full-dataset prosody features; "
            "this preprocessing step is outside CV and uses fixed constants."
        ),
    }
    meta_path = output_csv.with_name("pseudolabel_metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote metadata: {meta_path}")


if __name__ == "__main__":
    main()
