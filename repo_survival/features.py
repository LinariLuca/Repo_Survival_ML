"""Turn the list of commits of the first 90 days into numbers a model can use. No internet needed: easy to test."""

from __future__ import annotations

import statistics
from datetime import datetime
from typing import Dict, List

FEATURE_WINDOW_DAYS = 90
API_PAGE_SIZE = 100  # one API page: a repository with 100 commits or more in 90 days is simply marked "100+"
FEATURE_NAMES = ["n_commits", "active_days", "n_authors", "first_commit_delay_days", "span_days", "median_gap_days",
                 "max_gap_days", "top_day_share", "weekend_share", "avg_message_length", "merge_share", "late_share"]


def parse_time(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")


def extract_features(commits: List[dict], created_at: str) -> Dict[str, float]:
    """`commits`: commits as returned by the GitHub API for the first 90 days. Raises ValueError if there are none.

    Only AGGREGATE numbers are kept: names and e-mails of the authors are used to count the people and then forgotten.
    """
    if not commits:
        raise ValueError("no commits")
    start = parse_time(created_at)
    times = sorted(parse_time(c["commit"]["author"]["date"]) for c in commits)
    days = [t.date() for t in times]
    authors = {(c.get("author") or {}).get("login") or c["commit"]["author"].get("email", "").lower() for c in commits}
    # Gaps between two consecutive commits, in days (several commits on the same day give 0).
    gaps = [(b - a).total_seconds() / 86400 for a, b in zip(times, times[1:])] or [0.0]
    messages = [c["commit"]["message"].split("\n", 1)[0] for c in commits]
    per_day = {d: days.count(d) for d in set(days)}
    n = len(commits)
    return {
        "n_commits": n,
        "active_days": len(per_day),
        "n_authors": len(authors),
        "first_commit_delay_days": max(0.0, (times[0] - start).total_seconds() / 86400),
        "span_days": (times[-1] - times[0]).total_seconds() / 86400,
        "median_gap_days": statistics.median(gaps),
        "max_gap_days": max(gaps),
        "top_day_share": max(per_day.values()) / n,                               # 1.0 = everything in a single day
        "weekend_share": sum(d.weekday() >= 5 for d in days) / n,
        "avg_message_length": sum(len(m) for m in messages) / n,
        "merge_share": sum(len(c.get("parents", [])) > 1 for c in commits) / n,
        "late_share": sum((t - start).days >= 2 * FEATURE_WINDOW_DAYS // 3 for t in times) / n,  # share in the last 30 days: is it speeding up or fading?
    }
