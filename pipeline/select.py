#!/usr/bin/env python3
"""Assemble the daily slate and write the digest page skeleton. Stdlib only.

Phase 0 policy (design §9, §3.3) — NO personalization yet:
  order by  (1) Hugging Face community signal (upvotes, papers with any HF
                listing above papers with none),
            (2) source: cs.RO primary → cs.RO cross-list → keyword-net,
            (3) submission time, newest first,
            (4) arxiv_id (deterministic tiebreak).
The top --slate-size papers form the slate; everything else goes into the
collapsed "everything else today" tail (design §4.3 — never silently hide
the stream). From Phase 1, rank.py's scores replace this ordering; the
digest structure and logging stay identical.

Outputs:
  - data/shown.jsonl        one row per SLATE paper: {date, arxiv_id, slot,
                            rank, score}. Phase 0 slot is "chrono", score
                            null. Append is deduped on (date, arxiv_id), so
                            re-runs are idempotent. This log is load-bearing
                            (design §2.6): it is what makes offline
                            evaluation possible later.
  - docs/daily/<date>.md    digest skeleton. Every paper block contains a
                            `<!-- tldr:<id> -->` placeholder that the daily
                            routine (Claude) fills with 1–3 sentences from
                            the FETCHED ABSTRACT ONLY. The routine must not
                            reorder, add, or remove papers (CLAUDE.md).
  - docs/index.md           regenerated: latest digest + archive.

Zero candidates for the date → a short "no announcement" page is written
(--note to explain why), and nothing is logged to shown.jsonl.

`--rebuild-index` regenerates docs/index.md only and exits.
"""

import argparse
import json
import sys
import urllib.parse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_SLUG = "damanikjosh/physical-ai-daily"
TZ = ZoneInfo("Asia/Seoul")
DEFAULT_SLATE_SIZE = 10
MAX_AUTHORS = 3

PENDING = "_TL;DR pending — filled by the daily routine from the paper's abstract._"


def rating_link(arxiv_id, direction):
    qs = urllib.parse.urlencode({"labels": "rating", "title": f"rate: {arxiv_id} = {direction}"})
    return f"https://github.com/{REPO_SLUG}/issues/new?{qs}"


def load_candidates(repo_root, date):
    papers = []
    for shard in sorted((repo_root / "data" / "papers").glob("*.jsonl")):
        with shard.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    p = json.loads(line)
                    if p.get("first_seen") == date and p.get("source") != "seed":
                        papers.append(p)
    return papers


def sort_key(p):
    hf = p.get("hf") or {}
    hf_signal = hf.get("upvotes") if hf.get("upvotes") is not None else (0 if p.get("hf") else -1)
    source_rank = 2
    if p.get("source") == "cs.RO":
        source_rank = 1 if p.get("cross_listed") else 0
    try:
        submitted = datetime.fromisoformat(p["published"].replace("Z", "+00:00")).timestamp()
    except (KeyError, ValueError):
        submitted = 0.0
    return (-hf_signal, source_rank, -submitted, p["arxiv_id"])


def author_line(authors):
    if not authors:
        return "—"
    shown = ", ".join(authors[:MAX_AUTHORS])
    return f"{shown}, et al." if len(authors) > MAX_AUTHORS else shown


def paper_block(p, rank, score=None):
    pid = p["arxiv_id"]
    cats = f"`{p.get('primary_category', '?')}`" + (" (cross-listed to `cs.RO`)" if p.get("cross_listed") else "")
    hf = p.get("hf") or {}
    hf_badge = f" · 🤗 {hf['upvotes']} upvotes" if hf.get("upvotes") is not None else ""
    score_badge = f" · **score {score:.2f}**" if score is not None else ""
    lines = [
        f"## {rank}. {p['title']}",
        "",
        f"{author_line(p.get('authors'))} · [arXiv:{pid}](https://arxiv.org/abs/{pid}) · {cats}{hf_badge}{score_badge}",
        "",
        f"<!-- tldr:{pid} -->",
        PENDING,
        f"<!-- /tldr:{pid} -->",
        "",
        f"**Rate:** [👍]({rating_link(pid, 'up')}) · [👎]({rating_link(pid, 'down')})",
        "",
    ]
    return "\n".join(lines)


def tail_item(p, score=None):
    pid = p["arxiv_id"]
    score_txt = f"score {score:.2f} · " if score is not None else ""
    return (f"- [{p['title']}](https://arxiv.org/abs/{pid}) — `{p.get('primary_category', '?')}` · {score_txt}"
            f"[👍]({rating_link(pid, 'up')}) / [👎]({rating_link(pid, 'down')})")


def digest_page(date, slate, tail, counts, scores=None):
    weekday = datetime.strptime(date, "%Y-%m-%d").strftime("%A")
    if scores is None:
        ordering_note = "Ordering is Phase 0 (community signal + chronology) — personal ranking activates in Phase 1."
    else:
        ordering_note = ("Ordered by the personal ranker (Phase 1) — the score is the model's probability "
                         "you'd 👍 the paper, trained on your ratings to date.")
    head = [
        f"# Physical AI Daily — {date} ({weekday})",
        "",
        f"*{counts['total']} new candidates: {counts.get('cs.RO', 0)} from `cs.RO`, "
        f"{counts.get('cs.RO-cross', 0)} cross-listed, {counts.get('keyword-net', 0)} via the keyword net. "
        f"{ordering_note}*",
        "",
    ]
    sc = (scores or {}).get
    body = [paper_block(p, i + 1, sc(p["arxiv_id"]) if scores else None) for i, p in enumerate(slate)]
    parts = head + body
    if tail:
        noun = "paper" if len(tail) == 1 else "papers"
        parts += [
            # markdown="1" makes kramdown (GitHub Pages) render the list inside the HTML block
            '<details markdown="1">',
            f"<summary>Everything else today ({len(tail)} {noun})</summary>",
            "",
            *[tail_item(p, sc(p["arxiv_id"]) if scores else None) for p in tail],
            "",
            "</details>",
            "",
        ]
    parts += [
        "---",
        "",
        "*👍/👎 open a prefilled GitHub issue — press Submit and you're done; it becomes training data "
        "tomorrow morning. Add nuance as free text in the issue body. "
        f"[How this works](../design.md) · [repo](https://github.com/{REPO_SLUG})*",
        "",
    ]
    return "\n".join(parts)


def no_update_page(date, note):
    weekday = datetime.strptime(date, "%Y-%m-%d").strftime("%A")
    return "\n".join([
        f"# Physical AI Daily — {date} ({weekday})",
        "",
        "No digest today.",
        "",
        f"> {note}",
        "",
        f"[Archive](../index.md) · [repo](https://github.com/{REPO_SLUG})",
        "",
    ])


def rebuild_index(repo_root):
    daily_dir = repo_root / "docs" / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    dates = sorted((p.stem for p in daily_dir.glob("????-??-??.md")), reverse=True)
    lines = [
        "# Physical AI Daily",
        "",
        "A personal daily digest of physical-AI papers — robotics, embodied AI, manipulation, "
        "locomotion, sim-to-real, world models, VLA — ranked by one reader's ratings and written "
        "by a scheduled autonomous Claude session. "
        "[Design & architecture](design.md) · [stats](stats.md) · "
        f"[repo](https://github.com/{REPO_SLUG})",
        "",
    ]
    if dates:
        lines += [f"**Latest digest → [{dates[0]}](daily/{dates[0]}.md)**", "", "## Archive", ""]
        lines += [f"- [{d}](daily/{d}.md)" for d in dates]
    else:
        lines += ["*No digests yet — the first one lands on the first weekday routine run.*"]
    lines += [
        "",
        "## Rating",
        "",
        "Each paper carries 👍/👎 links that open a prefilled GitHub issue titled "
        "`rate: <arxiv_id> = up|down`. Press Submit — two taps, works from the GitHub phone app. "
        "The next morning's run folds open rating issues into the training data and closes them.",
        "",
    ]
    if (repo_root / "docs" / "onboarding.md").exists():
        lines += [
            "Want a useful model sooner? Rate the **[onboarding batch](onboarding.md)** — "
            "~40 papers stratified across the stream, ten minutes of thumbing for months of head start.",
            "",
        ]
    (repo_root / "docs" / "index.md").write_text("\n".join(lines))


def append_shown(repo_root, date, slate, scores=None):
    shown_path = repo_root / "data" / "shown.jsonl"
    shown_path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if shown_path.exists():
        with shown_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    existing.add((row.get("date"), row.get("arxiv_id")))
    added = 0
    slot = "exploit" if scores else "chrono"
    with shown_path.open("a") as f:
        for i, p in enumerate(slate):
            key = (date, p["arxiv_id"])
            if key in existing:
                continue
            f.write(json.dumps({"date": date, "arxiv_id": p["arxiv_id"], "slot": slot,
                                "rank": i + 1,
                                "score": scores.get(p["arxiv_id"]) if scores else None}) + "\n")
            added += 1
    return added


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="digest date YYYY-MM-DD (default: today in Asia/Seoul)")
    ap.add_argument("--slate-size", type=int, default=DEFAULT_SLATE_SIZE)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--note", help="explanation used on the no-digest page when there are zero candidates")
    ap.add_argument("--rebuild-index", action="store_true", help="only regenerate docs/index.md and exit")
    ap.add_argument("--scores", type=Path,
                    help="scores file written by rank.py (data/scores_today.json); when given, the slate "
                         "is ordered by model score (slot \"exploit\") instead of the Phase 0 policy")
    args = ap.parse_args()

    if args.rebuild_index:
        rebuild_index(args.repo_root)
        print(json.dumps({"status": "index_rebuilt"}))
        return 0

    date = args.date or datetime.now(TZ).strftime("%Y-%m-%d")
    daily_dir = args.repo_root / "docs" / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    page_path = daily_dir / f"{date}.md"

    scores = None
    if args.scores:
        payload = json.loads(args.scores.read_text())
        if payload.get("date") != date or payload.get("status") != "scored":
            print(json.dumps({"status": "error",
                              "reason": f"scores file is for {payload.get('date')!r} "
                                        f"(status {payload.get('status')!r}), digest date is {date}"}))
            return 3
        scores = payload["scores"]

    candidates = load_candidates(args.repo_root, date)
    if scores is not None:
        candidates.sort(key=lambda p: (-scores.get(p["arxiv_id"], -1.0), p["arxiv_id"]))
    else:
        candidates.sort(key=sort_key)
    if not candidates:
        note = args.note or ("arXiv had no new candidates in the window (weekend/holiday, or an upstream gap — "
                             "see data/runlog.jsonl).")
        page_path.write_text(no_update_page(date, note))
        rebuild_index(args.repo_root)
        print(json.dumps({"status": "no_candidates", "date": date, "page": str(page_path.relative_to(args.repo_root))}))
        return 0

    slate, tail = candidates[:args.slate_size], candidates[args.slate_size:]
    counts = {"total": len(candidates)}
    for p in candidates:
        key = "cs.RO-cross" if p.get("cross_listed") else p.get("source", "?")
        counts[key] = counts.get(key, 0) + 1

    page_path.write_text(digest_page(date, slate, tail, counts, scores))
    logged = append_shown(args.repo_root, date, slate, scores)
    rebuild_index(args.repo_root)

    print(json.dumps({
        "status": "ok",
        "date": date,
        "ordering": "ranker" if scores is not None else "chrono",
        "slate": [p["arxiv_id"] for p in slate],
        "tail_count": len(tail),
        "shown_logged": logged,
        "page": str(page_path.relative_to(args.repo_root)),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
