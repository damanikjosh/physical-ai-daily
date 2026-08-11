#!/usr/bin/env python3
"""Generate docs/onboarding.md — the one-off cold-start rating batch (design §6).

Scholar Inbox onboards users by prompting them to rate a stratified batch of
papers; ten minutes of thumbing banks roughly half of their users' lifetime
average of positives. This is the batched analog for a repo: ~40 unrated
papers sampled from the stored candidate stream, stratified across subtopic
buckets (keyword heuristics now; model-boundary stratification once scores
exist), each with the same 👍/👎 issue links as the digest. Ratings flow
through the normal pipeline/ratings.py path on the next routine run.

Run it after a backfill ingest widens the stream, e.g.:
    python3 pipeline/ingest.py --days 90 --no-hf
    python3 pipeline/onboarding.py
A 1-day stream works too — the batch is just narrower.

With --scores (a rank.py output file), papers closest to the model's decision
boundary (p ~ 0.5) are preferred inside each bucket — uncertainty sampling,
the elicitation strategy of §5.2, applied to onboarding rounds after the
first model exists.

Deterministic: same stored stream -> same page. Never edits data files.
"""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

# pipeline/select.py can't be imported by name — the stdlib's builtin `select`
# module wins the name — so load it explicitly by path.
_spec = importlib.util.spec_from_file_location(
    "pipeline_select", Path(__file__).resolve().parent / "select.py")
_select = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_select)
author_line, rating_link, rebuild_index = _select.author_line, _select.rating_link, _select.rebuild_index

BUCKETS = [
    ("VLA & manipulation", ["vision-language-action", "vla", "manipulation", "dexterous", "grasp"]),
    ("Locomotion & humanoids", ["locomotion", "humanoid", "whole-body", "quadruped", "biped"]),
    ("Sim-to-real & world models", ["sim-to-real", "world model", "simulation"]),
    ("Teleoperation & imitation", ["teleoperation", "imitation", "demonstration"]),
    ("Embodied agents & navigation", ["embodied", "navigation", "agent", "driving"]),
    ("Everything else in the stream", []),
]


def bucket_of(p):
    text = f"{p.get('title', '')} {p.get('abstract', '')}".lower()
    for i, (_, kws) in enumerate(BUCKETS):
        if any(k in text for k in kws):
            return i
    return len(BUCKETS) - 1


def load_stream(repo_root):
    papers = []
    for shard in sorted((repo_root / "data" / "papers").glob("*.jsonl")):
        with shard.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    p = json.loads(line)
                    if p.get("source") != "seed":
                        papers.append(p)
    return papers


def rated_ids(repo_root):
    ids = set()
    path = repo_root / "data" / "ratings.jsonl"
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.strip():
                    ids.add(json.loads(line)["arxiv_id"])
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--scores", type=Path, help="optional rank.py output; prefers decision-boundary papers")
    args = ap.parse_args()

    scores = {}
    if args.scores and args.scores.exists():
        scores = json.loads(args.scores.read_text()).get("scores", {})

    already = rated_ids(args.repo_root)
    stream = [p for p in load_stream(args.repo_root) if p["arxiv_id"] not in already]
    if not stream:
        print(json.dumps({"status": "empty_stream"}))
        return 0

    by_bucket = {i: [] for i in range(len(BUCKETS))}
    for p in stream:
        by_bucket[bucket_of(p)].append(p)
    for i, papers in by_bucket.items():
        if scores:
            papers.sort(key=lambda p: (abs(scores.get(p["arxiv_id"], 0.5) - 0.5), p["arxiv_id"]))
        else:
            papers.sort(key=lambda p: (p.get("published", ""), p["arxiv_id"]), reverse=True)

    per_bucket = math.ceil(args.count / len(BUCKETS))
    picked = {i: papers[:per_bucket] for i, papers in by_bucket.items()}
    total = sum(len(v) for v in picked.values())
    while total > args.count:  # trim the largest buckets back to the target
        i = max(picked, key=lambda k: len(picked[k]))
        picked[i] = picked[i][:-1]
        total -= 1

    lines = [
        "# Onboarding batch — teach the ranker in ten minutes",
        "",
        f"{total} unrated papers stratified across the candidate stream. Rate as many as you can "
        "stomach — 👍 for \"I'd want this in my digest\", 👎 for \"not for me\". Each click opens a "
        "prefilled GitHub issue; press Submit and keep going. Tomorrow's run folds them all into the "
        "training data. Skipping a paper is fine; wrong-gut-feeling ratings are fine too — the model "
        "retrains from scratch daily and no single label can dominate.",
        "",
        "[Back to digests](index.md)",
        "",
    ]
    for i, (name, _) in enumerate(BUCKETS):
        papers = picked.get(i) or []
        if not papers:
            continue
        lines += [f"## {name}", ""]
        for p in papers:
            pid = p["arxiv_id"]
            lines += [
                f"- **[{p['title']}](https://arxiv.org/abs/{pid})** — {author_line(p.get('authors'))} "
                f"(`{p.get('primary_category', '?')}`, {p.get('first_seen', '?')}) · "
                f"[👍]({rating_link(pid, 'up')}) / [👎]({rating_link(pid, 'down')})",
            ]
        lines += [""]

    out = args.repo_root / "docs" / "onboarding.md"
    out.write_text("\n".join(lines))
    rebuild_index(args.repo_root)
    print(json.dumps({"status": "ok", "papers": total,
                      "buckets": {BUCKETS[i][0]: len(v) for i, v in picked.items() if v},
                      "page": str(out.relative_to(args.repo_root))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
