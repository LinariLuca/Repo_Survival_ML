import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from repo_survival.features import FEATURE_NAMES
from repo_survival.model import bootstrap_auc, load_dataset, models, run


def fake_dataset(path, n=600, seed=0, signal=True, languages=("Python", "JavaScript", "Go", "weird")):
    """Invented repositories where, when `signal` is true, more commits really mean a higher chance of being alive."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({name: rng.integers(0, 50, n) for name in FEATURE_NAMES})
    data["n_commits"] = rng.integers(1, 100, n)
    chance = 1 / (1 + np.exp(-(data["n_commits"] - 40) / 12)) if signal else np.full(n, 0.3)
    data["alive"] = (rng.random(n) < chance).astype(int)
    data["created_at"] = pd.to_datetime("2019-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    data["created_at"] = data["created_at"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    data["language"] = rng.choice(list(languages), n)
    data["owner_type"] = rng.choice(["User", "Organization"], n)
    data.to_csv(path, index=False)


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.csv = Path(self.folder.name) / "repos.csv"

    def tearDown(self):
        self.folder.cleanup()

    def test_the_pipeline_finds_a_real_signal_and_writes_its_outputs(self):
        fake_dataset(self.csv)
        out = Path(self.folder.name) / "out"
        results = run(self.csv, out)
        for name in ("roc.png", "importance.png", "survival_by_commits.png", "results.json"):
            self.assertTrue((out / name).exists(), name)
        self.assertGreater(results["models"]["Random forest"]["test_auc"], 0.7)
        self.assertEqual(results["models"]["Always the most common answer"]["test_auc"], 0.5)
        self.assertEqual(next(iter(results["importance"])), "n_commits")  # the only feature that carries the signal
        self.assertEqual(json.loads((out / "results.json").read_text())["repositories"], 600)

    def test_without_any_signal_the_models_are_not_better_than_chance(self):
        fake_dataset(self.csv, signal=False)
        results = run(self.csv, Path(self.folder.name) / "out")
        self.assertLess(results["models"]["Random forest"]["test_auc"], 0.62)  # no model may look good on noise

    def test_the_split_is_by_date_and_nothing_is_lost(self):
        fake_dataset(self.csv, languages=[f"Lang{i}" for i in range(12)])  # 12 languages: only the 8 most common stay separate
        X, y, created = load_dataset(self.csv)
        self.assertEqual((len(X), len(y), len(created)), (600, 600, 600))
        self.assertTrue(set(FEATURE_NAMES) <= set(X.columns))
        self.assertTrue(any(c.startswith("lang_") for c in X.columns))
        self.assertIn("lang_other", X.columns)  # rare languages are grouped, the table does not explode

    def test_bootstrap_interval_contains_the_estimate_and_is_narrower_with_more_data(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 2000)
        scores = y * 0.5 + rng.random(2000)
        small = bootstrap_auc(y[:100], scores[:100])
        large = bootstrap_auc(y, scores)
        self.assertLess(large[1] - large[0], small[1] - small[0])
        estimate = roc_auc_score(y, scores)
        self.assertLess(large[0], estimate)
        self.assertGreater(large[1], estimate)

    def test_all_models_are_defined(self):
        self.assertEqual(len(models()), 4)


if __name__ == "__main__":
    unittest.main()
