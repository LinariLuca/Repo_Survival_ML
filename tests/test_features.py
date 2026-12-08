import unittest

from repo_survival.features import FEATURE_NAMES, extract_features


def commit(when, message="Add feature", parents=1, login="ann"):
    return {"commit": {"author": {"date": when, "email": "x@y.z"}, "message": message}, "parents": [{}] * parents, "author": {"login": login}}


CREATED = "2019-03-01T10:00:00Z"


class FeaturesTest(unittest.TestCase):
    def test_numbers_on_a_small_history(self):
        commits = [commit("2019-03-02T10:00:00Z"),                          # Saturday
                   commit("2019-03-02T12:00:00Z", login="bob"),             # same day, other person
                   commit("2019-03-10T10:00:00Z", "Merge branch\nlong text", parents=2),
                   commit("2019-05-20T10:00:00Z")]                          # day 80: last 30 days of the window
        f = extract_features(commits, CREATED)
        self.assertEqual((f["n_commits"], f["active_days"], f["n_authors"]), (4, 3, 2))
        self.assertAlmostEqual(f["first_commit_delay_days"], 1.0)
        self.assertAlmostEqual(f["span_days"], 79.0)
        self.assertAlmostEqual(f["median_gap_days"], 7.9167, places=3)  # gaps: 2 hours, 7.92 days, 71 days
        self.assertAlmostEqual(f["max_gap_days"], 71.0)
        self.assertEqual(f["top_day_share"], 0.5)
        self.assertEqual(f["weekend_share"], 0.75)   # the two on Saturday 2nd and the one on Sunday 10th
        self.assertEqual(f["merge_share"], 0.25)
        self.assertEqual(f["late_share"], 0.25)
        self.assertAlmostEqual(f["avg_message_length"], (11 + 11 + 12 + 11) / 4)

    def test_all_the_declared_features_are_produced_and_numeric(self):
        f = extract_features([commit("2019-03-02T10:00:00Z")], CREATED)
        self.assertEqual(set(f), set(FEATURE_NAMES))
        self.assertTrue(all(isinstance(v, (int, float)) for v in f.values()))

    def test_a_single_commit_has_no_gaps(self):
        f = extract_features([commit("2019-03-02T10:00:00Z")], CREATED)
        self.assertEqual((f["median_gap_days"], f["max_gap_days"], f["top_day_share"]), (0.0, 0.0, 1.0))

    def test_no_commits_is_an_error(self):
        with self.assertRaises(ValueError):
            extract_features([], CREATED)

    def test_authors_without_a_login_are_counted_by_email_and_no_personal_data_is_returned(self):
        c = commit("2019-03-02T10:00:00Z")
        c["author"] = None
        self.assertEqual(extract_features([c], CREATED)["n_authors"], 1)
        self.assertNotIn("x@y.z", str(extract_features([c], CREATED)))


if __name__ == "__main__":
    unittest.main()
