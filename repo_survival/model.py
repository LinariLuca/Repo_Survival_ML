"""Train and compare models, judge them on projects born AFTER the ones they learned from, and explain what matters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DATE = "2019-09-01"  # train on repositories created before this date, test on the ones created after
TOP_LANGUAGES = 8


def load_dataset(path) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Returns the numeric table X, the label y (1 = still alive) and the creation dates."""
    data = pd.read_csv(path)
    top = data["language"].value_counts().head(TOP_LANGUAGES).index
    language = pd.get_dummies(data["language"].where(data["language"].isin(top), "other"), prefix="lang").astype(int)
    X = pd.concat([data[FEATURE_NAMES], (data["owner_type"] == "Organization").astype(int).rename("is_organization"), language], axis=1)
    return X, data["alive"], pd.to_datetime(data["created_at"]).dt.tz_localize(None)


def models(seed: int = 0) -> Dict[str, object]:
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")  # counts are very skewed: log makes them gentler
    return {
        "Always the most common answer": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(log, StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Random forest": RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=-1),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=seed),
    }


def bootstrap_auc(y, scores, rounds: int = 1000, seed: int = 0) -> Tuple[float, float]:
    """95% interval of the AUC: re-draw the test set with replacement many times and see how much the AUC moves."""
    rng, y, scores, values = np.random.default_rng(seed), np.asarray(y), np.asarray(scores), []
    for _ in range(rounds):
        pick = rng.integers(0, len(y), len(y))
        if len(set(y[pick])) == 2:
            values.append(roc_auc_score(y[pick], scores[pick]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def run(data_path: Optional[Path] = None, out_dir: Optional[Path] = None, seed: int = 0) -> dict:
    data_path, out_dir = Path(data_path or ROOT / "data" / "repos.csv"), Path(out_dir or ROOT / "docs")
    out_dir.mkdir(exist_ok=True)
    X, y, created = load_dataset(data_path)
    train = (created < SPLIT_DATE).to_numpy()
    X_train, y_train, X_test, y_test = X[train], y[train], X[~train], y[~train]
    results = {"repositories": len(y), "train": int(train.sum()), "test": int((~train).sum()),
               "alive_rate_train": float(y_train.mean()), "alive_rate_test": float(y_test.mean()), "models": {}}

    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    figure_roc, axis_roc = plt.subplots(figsize=(5.5, 5))
    fitted = {}
    for name, model in models(seed).items():
        cv = cross_val_score(model, X_train, y_train, cv=folds, scoring="roc_auc")
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_test)[:, 1]
        low, high = bootstrap_auc(y_test, scores, seed=seed)
        results["models"][name] = {"cv_auc_train": float(cv.mean()), "test_auc": float(roc_auc_score(y_test, scores)),
                                   "test_auc_95ci": [low, high], "test_average_precision": float(average_precision_score(y_test, scores))}
        fpr, tpr, _ = roc_curve(y_test, scores)
        axis_roc.plot(fpr, tpr, label=f"{name} ({results['models'][name]['test_auc']:.2f})")
        fitted[name] = model
    axis_roc.plot([0, 1], [0, 1], "k:", alpha=0.5)
    axis_roc.set(xlabel="false alarms", ylabel="alive projects recognised", title="ROC curve on newer repositories")
    axis_roc.legend(fontsize=8, loc="lower right")
    figure_roc.tight_layout()
    figure_roc.savefig(out_dir / "roc.png", dpi=130)
    plt.close(figure_roc)

    # What matters? Shuffle one feature at a time on the test set: the more the AUC drops, the more the model needed it.
    contenders = {k: v for k, v in results["models"].items() if k != "Always the most common answer"}
    best = max(contenders, key=lambda k: contenders[k]["cv_auc_train"])  # chosen with training data only, never with the test set
    results["best_model_by_cross_validation"] = best
    importance = permutation_importance(fitted[best], X_test, y_test, scoring="roc_auc", n_repeats=30, random_state=seed)
    order = np.argsort(importance.importances_mean)[::-1][:10]
    results["importance"] = {X.columns[i]: float(importance.importances_mean[i]) for i in order}
    figure, axis = plt.subplots(figsize=(6.5, 4))
    axis.barh([X.columns[i] for i in order][::-1], importance.importances_mean[order][::-1], xerr=importance.importances_std[order][::-1], color="#3949ab")
    axis.set(xlabel="AUC lost when the feature is shuffled", title=f"What matters most ({best})")
    figure.tight_layout()
    figure.savefig(out_dir / "importance.png", dpi=130)
    plt.close(figure)

    # The simplest picture of the data: how many commits in 90 days vs. share of projects still alive.
    buckets = pd.cut(X["n_commits"], [0, 2, 5, 10, 25, 1000], labels=["1-2", "3-5", "6-10", "11-25", "26+"])
    rate = y.groupby(buckets, observed=True).agg(["mean", "size"])
    results["alive_rate_by_commits"] = {str(k): [float(m), int(n)] for k, (m, n) in rate.iterrows()}
    figure, axis = plt.subplots(figsize=(5.5, 4))
    axis.bar([f"{k}\n(n={int(n)})" for k, n in zip(rate.index, rate["size"])], 100 * rate["mean"], color="#2e7d32")
    axis.set(xlabel="commits in the first 90 days", ylabel="% still alive a year later", title="More early activity, more survivors")
    figure.tight_layout()
    figure.savefig(out_dir / "survival_by_commits.png", dpi=130)
    plt.close(figure)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    return results


def print_results(results: dict) -> None:
    print(f"{results['repositories']} repositories: train {results['train']} (alive {results['alive_rate_train']:.0%}), "
          f"test {results['test']} (alive {results['alive_rate_test']:.0%})")
    for name, r in results["models"].items():
        print(f"{name:32} CV AUC {r['cv_auc_train']:.3f} | test AUC {r['test_auc']:.3f} "
              f"[{r['test_auc_95ci'][0]:.3f}, {r['test_auc_95ci'][1]:.3f}] | test AP {r['test_average_precision']:.3f}")
    print("Best by cross-validation:", results["best_model_by_cross_validation"])
    print("Top features:", {k: round(v, 3) for k, v in list(results["importance"].items())[:5]})
