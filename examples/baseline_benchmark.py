#!/usr/bin/env python3
"""Train simple interview-level detectors on a Survey Forge sample.

Run from the repository root after generating a sample:

    python examples/generate_sample.py
    python examples/baseline_benchmark.py

The script compares a threshold rule with logistic regression. If scikit-learn
is installed, a decision tree is also reported. Metrics are precision, recall,
F1, and PR-AUC for each issue type and for "any issue".
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from survey_forge import GenerationConfig, SurveyForge

SAMPLE_DIR = Path(__file__).resolve().parent / "output"
ISSUE_TARGETS = [
    "has_speeding",
    "has_straightlining",
    "has_fabricated_timing",
    "has_navigation_anomaly",
    "has_gps_clustering",
    "any_issue",
]


def _load_or_generate(sample_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    interviews_path = sample_dir / "interviews.parquet"
    questions_path = sample_dir / "questions.parquet"
    if not (interviews_path.exists() and questions_path.exists()):
        print(f"Sample not found in {sample_dir}; generating the default dataset.")
        SurveyForge(GenerationConfig()).generate_and_save(sample_dir)
    return pd.read_parquet(interviews_path), pd.read_parquet(questions_path)


def _parse_timestamp(value) -> datetime:
    text = str(value)
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized timestamp: {value}")


def build_interview_features(interviews: pd.DataFrame, questions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate question paradata into interview-level detector features."""
    asked = questions[questions["asked"]].copy()
    asked["response_pattern"] = asked["response_pattern"].astype(str)

    timing = asked.groupby("interview_id")["time_spent_sec"].agg(
        min_item_time="min",
        mean_item_time="mean",
        std_item_time="std",
        sum_item_time="sum",
    )
    timing["std_item_time"] = timing["std_item_time"].fillna(0.0)
    short_share = (
        asked.assign(is_short=asked["time_spent_sec"] < 2.5)
        .groupby("interview_id")["is_short"]
        .mean()
        .rename("short_item_share")
    )
    nav = asked.groupby("interview_id")[["n_backs", "n_skips", "n_changes"]].max()
    nav.columns = ["max_backs", "max_skips", "max_changes"]

    battery = asked[asked["battery_id"].astype(str) != ""]
    battery_nunique = (
        battery.groupby(["interview_id", "battery_id"])["response_pattern"]
        .nunique()
        .groupby("interview_id")
        .min()
        .rename("min_battery_nunique")
    )

    features = interviews.merge(timing, on="interview_id", how="left")
    features = features.merge(short_share, on="interview_id", how="left")
    features = features.merge(nav, on="interview_id", how="left")
    features = features.merge(battery_nunique, on="interview_id", how="left")
    features["min_battery_nunique"] = features["min_battery_nunique"].fillna(5)

    start = features["start_timestamp"].map(_parse_timestamp)
    end = features["end_timestamp"].map(_parse_timestamp)
    clock_duration = (end - start).dt.total_seconds()
    features["duration_gap"] = (features["total_duration_sec"] - features["sum_item_time"]).abs()
    features["clock_gap"] = (clock_duration - features["total_duration_sec"]).abs()
    features["any_issue"] = ~features["is_clean"]
    return features


FEATURE_COLUMNS = [
    "total_duration_sec",
    "min_item_time",
    "mean_item_time",
    "std_item_time",
    "short_item_share",
    "max_backs",
    "max_skips",
    "max_changes",
    "min_battery_nunique",
    "duration_gap",
    "clock_gap",
    "gps_cluster_distance",
]


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def classification_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    tp = float(((y_pred == 1) & (y_true == 1)).sum())
    fp = float(((y_pred == 1) & (y_true == 0)).sum())
    fn = float(((y_pred == 0) & (y_true == 1)).sum())
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": average_precision(y_true, y_score),
    }


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """PR-AUC via the stepwise average-precision formula."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if y_true.sum() == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_true = y_true[order]
    tp = np.cumsum(y_true)
    fp = np.cumsum(1 - y_true)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / y_true.sum()
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def threshold_scores(frame: pd.DataFrame, target: str) -> np.ndarray:
    """Issue-specific rules that use duration, item times, navigation, or GPS."""
    fabricated_rule = (
        (frame["total_duration_sec"] < frame["sum_item_time"] + 15.0)
        | (frame["duration_gap"] > 95.0)
        | (frame["clock_gap"] > 30.0)
        | (frame["std_item_time"] < 1.0)
    )
    nav_rule = (
        (frame["max_backs"] >= 3)
        | (frame["max_skips"] >= 2)
        | (frame["max_changes"] >= 3)
    )
    if target == "has_speeding":
        score = (frame["min_item_time"] < 2.2).astype(float) + frame["short_item_share"]
    elif target == "has_straightlining":
        score = (frame["min_battery_nunique"] <= 1).astype(float)
    elif target == "has_fabricated_timing":
        score = fabricated_rule.astype(float)
    elif target == "has_navigation_anomaly":
        score = nav_rule.astype(float)
    elif target == "has_gps_clustering":
        score = (frame["gps_cluster_distance"] > 0.010).astype(float)
    else:
        score = (
            (frame["min_item_time"] < 2.2)
            | (frame["min_battery_nunique"] <= 1)
            | fabricated_rule
            | nav_rule
            | (frame["gps_cluster_distance"] > 0.010)
        ).astype(float)
    return score.to_numpy(dtype=float)


def _standardize(train: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < 1e-8] = 1.0
    return (train - mean) / std, (test - mean) / std


def fit_numpy_logistic(x_train: np.ndarray, y_train: np.ndarray, steps: int = 400, lr: float = 0.2) -> np.ndarray:
    """Tiny L2-regularized logistic regression used when scikit-learn is absent."""
    n, p = x_train.shape
    weights = np.zeros(p + 1)
    design = np.column_stack([np.ones(n), x_train])
    y = y_train.astype(float)
    for _ in range(steps):
        logits = design @ weights
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        grad = design.T @ (probs - y) / n
        grad[1:] += 0.01 * weights[1:]
        weights -= lr * grad
    return weights


def predict_numpy_logistic(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(x)), x])
    logits = design @ weights
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))


def _split(features: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    mask = rng.random(len(features)) < 0.70
    # Keep both splits non-empty on small samples.
    if mask.all() or (~mask).all():
        mask[: max(1, len(features) // 3)] = False
        mask[0] = True
    return features.loc[mask].copy(), features.loc[~mask].copy()


def _sklearn_models():
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        return None
    return LogisticRegression, DecisionTreeClassifier


def _add_gps_cluster_distance(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Compute distance to training-set cluster medians to avoid split leakage."""
    cluster_medians = train.groupby("cluster_id")[["gps_lat", "gps_lon"]].median()
    fallback_lat = float(train["gps_lat"].median())
    fallback_lon = float(train["gps_lon"].median())
    for split in (train, test):
        ref_lat = split["cluster_id"].map(cluster_medians["gps_lat"]).fillna(fallback_lat)
        ref_lon = split["cluster_id"].map(cluster_medians["gps_lon"]).fillna(fallback_lon)
        split["gps_cluster_distance"] = np.hypot(split["gps_lat"] - ref_lat, split["gps_lon"] - ref_lon)


def evaluate(features: pd.DataFrame) -> List[dict]:
    train, test = _split(features)
    _add_gps_cluster_distance(train, test)
    x_train = train[FEATURE_COLUMNS].to_numpy(dtype=float)
    x_test = test[FEATURE_COLUMNS].to_numpy(dtype=float)
    x_train_s, x_test_s = _standardize(x_train, x_test)
    sklearn_models = _sklearn_models()

    rows: List[dict] = []
    for target in ISSUE_TARGETS:
        y_train = train[target].astype(int).to_numpy()
        y_test = test[target].astype(int).to_numpy()

        rule_scores = threshold_scores(test, target)
        rows.append({"detector": "threshold_rule", "target": target, **classification_metrics(y_test, rule_scores)})

        if sklearn_models is not None:
            LogisticRegression, DecisionTreeClassifier = sklearn_models
            logit = LogisticRegression(max_iter=500, solver="lbfgs")
            logit.fit(x_train_s, y_train)
            logit_scores = logit.predict_proba(x_test_s)[:, 1]
            tree = DecisionTreeClassifier(max_depth=4, random_state=42)
            tree.fit(x_train, y_train)
            tree_scores = tree.predict_proba(x_test)[:, 1]
            rows.append({"detector": "logistic_regression", "target": target, **classification_metrics(y_test, logit_scores)})
            rows.append({"detector": "decision_tree", "target": target, **classification_metrics(y_test, tree_scores)})
        else:
            weights = fit_numpy_logistic(x_train_s, y_train)
            logit_scores = predict_numpy_logistic(weights, x_test_s)
            rows.append({"detector": "logistic_regression", "target": target, **classification_metrics(y_test, logit_scores)})
    return rows


def print_results(rows: List[dict]) -> None:
    print(f"{'detector':<22} {'target':<26} {'precision':>9} {'recall':>8} {'f1':>8} {'pr_auc':>8}")
    for row in rows:
        print(
            f"{row['detector']:<22} {row['target']:<26} "
            f"{row['precision']:9.3f} {row['recall']:8.3f} {row['f1']:8.3f} {row['pr_auc']:8.3f}"
        )


def main() -> int:
    interviews, questions = _load_or_generate(SAMPLE_DIR)
    features = build_interview_features(interviews, questions)
    print("Survey Forge baseline benchmark")
    print(f"Interviews: {len(features)}  Train/test split: 70/30")
    if _sklearn_models() is None:
        print("scikit-learn not installed; using a NumPy logistic regression fallback.")
        print('Install the extra with: python3 -m pip install -e ".[benchmark]"')
    print()
    rows = evaluate(features)
    print_results(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
