#!/usr/bin/env python3
"""Parse rating issues into data/ratings.jsonl (design §2.5). Stdlib only.

The write path back into the repo is prefilled GitHub issue links in the
digest: clicking 👍/👎 opens a new-issue form titled `rate: <arxiv_id> = up`
(or `= down`). This script turns those open issues into rating rows. The
TITLE is the load-bearing field; the `rating` label is decorative (GitHub
applies the labels URL parameter only for users with triage permission).

Input modes:
  --from-file issues.json   PRIMARY PATH IN CLOUD SESSIONS. Raw api.github.com
                            calls are intercepted by the session proxy, so the
                            routine (Claude) lists open issues with its GitHub
                            tools, dumps them to a JSON file, and runs this.
  --fetch                   Direct REST fetch (works locally / anywhere with
                            open network; honors GITHUB_TOKEN if set).

Accepted JSON shapes for --from-file: a list of issue objects, or a dict with
an "issues" key, or a single issue object. Issue objects need number, title;
body/created_at/state/labels are used when present. Items that look like pull
requests are ignored.

Rows appended to data/ratings.jsonl:
  {"arxiv_id": "2508.01234", "rating": 1 | -1, "ts": "<issue created_at>",
   "issue": 17, "note": "<issue body, trimmed>"}

Idempotent: an issue number already present in ratings.jsonl is never
re-ingested. Re-rating a paper via a new issue appends a new row; consumers
take the latest row per arxiv_id by ts (documented in CLAUDE.md).

Output (stdout, JSON): {"ingested": [...], "already_recorded": [...],
"not_rating_format": [{"number", "title"}], "ignored": N}. The caller closes
the "ingested" issues with a confirmation comment and asks for a fixed title
on "not_rating_format" ones; "ignored" counts ordinary non-rating issues,
which are left alone.
"""

import argparse
import json
import os
import re
import ssl
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_REPO = "damanikjosh/physical-ai-daily"
TITLE_RE = re.compile(r"^\s*rate:\s*(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?\s*=\s*(up|down)\s*$", re.I)
LOOKS_LIKE_RATING = re.compile(r"^\s*rate:", re.I)
NOTE_MAX = 2000


def fetch_open_issues(repo):
    url = f"https://api.github.com/repos/{repo}/issues?state=open&per_page=100"
    headers = {"User-Agent": "physical-ai-daily/0.1", "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30, context=ssl.create_default_context()) as resp:
        return json.loads(resp.read())


def normalize(data):
    if isinstance(data, dict):
        data = data.get("issues", [data])
    if not isinstance(data, list):
        raise ValueError("expected a list of issues, a dict with 'issues', or a single issue object")
    return [i for i in data if isinstance(i, dict) and "pull_request" not in i]


def has_rating_label(issue):
    labels = issue.get("labels") or []
    for lab in labels:
        name = lab.get("name") if isinstance(lab, dict) else lab
        if isinstance(name, str) and name.lower() == "rating":
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-file", type=Path, help="JSON dump of open issues (primary path in cloud sessions)")
    src.add_argument("--fetch", action="store_true", help="fetch open issues via GitHub REST directly")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"owner/name for --fetch (default {DEFAULT_REPO})")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    issues = normalize(json.loads(args.from_file.read_text()) if args.from_file else fetch_open_issues(args.repo))

    ratings_path = args.repo_root / "data" / "ratings.jsonl"
    ratings_path.parent.mkdir(parents=True, exist_ok=True)
    recorded_issues = set()
    if ratings_path.exists():
        with ratings_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    recorded_issues.add(json.loads(line).get("issue"))

    ingested, already, malformed, ignored = [], [], [], 0
    with ratings_path.open("a") as out:
        for issue in issues:
            number, title = issue.get("number"), issue.get("title") or ""
            state = (issue.get("state") or "open").lower()
            if state != "open":
                continue
            m = TITLE_RE.match(title)
            if not m:
                if LOOKS_LIKE_RATING.match(title) or has_rating_label(issue):
                    malformed.append({"number": number, "title": title})
                else:
                    ignored += 1  # ordinary issue; none of our business
                continue
            if number in recorded_issues:
                already.append(number)
                continue
            ts = issue.get("created_at") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            out.write(json.dumps({
                "arxiv_id": m.group(1),
                "rating": 1 if m.group(2).lower() == "up" else -1,
                "ts": ts,
                "issue": number,
                "note": (issue.get("body") or "").strip()[:NOTE_MAX],
            }, ensure_ascii=False) + "\n")
            recorded_issues.add(number)
            ingested.append(number)

    print(json.dumps({
        "ingested": ingested,
        "already_recorded": already,
        "not_rating_format": malformed,
        "ignored": ignored,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
