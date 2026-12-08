"""A tiny GitHub API client: only public, read-only data. Set GITHUB_TOKEN to get 5,000 requests/hour instead of 60."""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

API = "https://api.github.com"


def get(path: str, params: Optional[dict] = None, retries: int = 4):
    """GET a JSON endpoint. Waits when the rate limit is reached. Returns None for an empty repository (HTTP 409)."""
    url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "repo-survival-ml"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code == 409:  # "Git Repository is empty"
                return None
            if error.code in (403, 429) and error.headers.get("x-ratelimit-remaining") == "0":
                time.sleep(max(1, int(error.headers.get("x-ratelimit-reset", 0)) - time.time()) + 1)  # wait for the limit to reset
            elif error.code >= 500 or error.code in (403, 429):
                time.sleep(2 ** attempt)
            else:
                raise
        except OSError:  # network errors and timeouts (socket.timeout is not a TimeoutError before Python 3.10)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GitHub did not answer for {url}")
