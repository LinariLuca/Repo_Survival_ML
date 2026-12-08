"""
Build the dataset: random public repositories created in 2019, with the features of their first 90 days
and the label "was it still alive between month 6 and month 18?".

Sampling: a random 1-hour window of 2019, all repositories created in that hour with 3 to 30 stars,
and 4 of them picked at random. No sorting by activity, otherwise the sample would only contain survivors.
Resumable: every repository is appended to data/collected.jsonl as soon as it is done.
"""

import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import github
from .features import API_PAGE_SIZE, FEATURE_WINDOW_DAYS, extract_features

DATA = Path(__file__).resolve().parent.parent / "data"
LABEL_FROM_DAY, LABEL_TO_DAY = 180, 545  # alive = at least 1 commit between day 180 and day 545 of its life
ISO = "%Y-%m-%dT%H:%M:%SZ"


def label_repo(full_name: str, created: datetime) -> int:
    commits = github.get(f"/repos/{full_name}/commits", {
        "since": (created + timedelta(days=LABEL_FROM_DAY)).strftime(ISO),
        "until": (created + timedelta(days=LABEL_TO_DAY)).strftime(ISO), "per_page": 1})
    return int(bool(commits))


def process(item: dict):
    """Features + label of one repository, or None if it has no commit in its first 90 days."""
    created = datetime.strptime(item["created_at"], ISO)
    first = github.get(f"/repos/{item['full_name']}/commits", {
        "since": item["created_at"], "until": (created + timedelta(days=FEATURE_WINDOW_DAYS)).strftime(ISO), "per_page": API_PAGE_SIZE})
    if not first:
        return None
    return {"repo": item["full_name"], "created_at": item["created_at"], "language": item.get("language") or "none",
            "owner_type": item["owner"]["type"], **extract_features(first, item["created_at"]),
            "alive": label_repo(item["full_name"], created)}


def collect(target: int, seed: int = 0) -> None:
    DATA.mkdir(exist_ok=True)
    out = DATA / "collected.jsonl"
    done = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    seen = {r["repo"] for r in done} | {r["repo"] for r in (json.loads(l) for l in (DATA / "skipped.jsonl").read_text().splitlines())} \
        if (DATA / "skipped.jsonl").exists() else {r["repo"] for r in done}
    rng = random.Random(seed + len(seen))  # a different draw each time we resume
    year_start = datetime(2019, 1, 1)
    while len(done) < target:
        hour = year_start + timedelta(hours=rng.randrange(365 * 24))
        found = github.get("/search/repositories", {
            "q": f"created:{hour.strftime(ISO)}..{(hour + timedelta(minutes=59, seconds=59)).strftime(ISO)} stars:3..30 fork:false",
            "per_page": 100})
        time.sleep(2.2)  # the search API allows 30 requests per minute
        items = [i for i in found["items"] if i["full_name"] not in seen]
        for item in rng.sample(items, min(4, len(items))):
            seen.add(item["full_name"])
            record = process(item)
            if record is None:
                with open(DATA / "skipped.jsonl", "a") as f:
                    f.write(json.dumps({"repo": item["full_name"]}) + "\n")
                continue
            done.append(record)
            with open(out, "a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"{len(done)}/{target} {record['repo']} alive={record['alive']}", flush=True)


def export_csv() -> Path:
    import pandas as pd
    rows = [json.loads(line) for line in (DATA / "collected.jsonl").read_text().splitlines()]
    path = DATA / "repos.csv"
    pd.DataFrame(rows).drop_duplicates("repo").to_csv(path, index=False)
    return path
