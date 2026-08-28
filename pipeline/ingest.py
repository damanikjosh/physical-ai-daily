#!/usr/bin/env python3
"""Ingest new physical-AI candidate papers from the arXiv query API.

Phase 0 pipeline (docs/design.md §3). Stdlib only — no third-party deps.

Candidate stream = union of (design §3.2):
  1. All of cs.RO, primary + cross-lists.
  2. Keyword nets over cs.LG / cs.CV / cs.AI / eess.SY for physical-AI work
     that did not cross-list to cs.RO. Recall over precision: precision is
     the ranker's job, not the ingest filter's.

Dedupe is against every arXiv id already present in data/papers/*.jsonl, so
holiday gaps and failed runs heal on the next run without date arithmetic.
New papers are appended to the monthly shard data/papers/YYYY-MM.jsonl with
first_seen = --date (the digest date, Asia/Seoul).

Hugging Face daily-papers enrichment (upvotes / comment counts) is
best-effort and never gates candidacy (design §3.3): the endpoint is
unversioned, so any failure or schema surprise degrades to no enrichment.

arXiv operating rules (design §3.1): at most 1 request per 3 seconds (we
sleep between pages), and metadata is CC0 — storing titles/abstracts in this
repo is explicitly fine. Full texts are never fetched.

Exit codes: 0 ok (including zero new papers), 2 arXiv unreachable/unusable.
"""

import argparse
import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ARXIV_API = "https://export.arxiv.org/api/query"
HF_DAILY = "https://huggingface.co/api/daily_papers"
USER_AGENT = "physical-ai-daily/0.1 (+https://github.com/damanikjosh/physical-ai-daily)"
PAGE_SIZE = 200
REQUEST_GAP_S = 3.0  # arXiv terms of use: <= 1 request / 3 s
TZ = ZoneInfo("Asia/Seoul")

NET_CATEGORIES = ["cs.LG", "cs.CV", "cs.AI", "eess.SY"]
# The keyword net (design §3.2). Expected to evolve; keep phrases lowercase.
KEYWORDS = [
    "vision-language-action",
    "VLA",
    "manipulation",
    "locomotion",
    "embodied",
    "sim-to-real",
    "world model",
    "humanoid",
    "dexterous",
    "teleoperation",
    "whole-body",
    "imitation learning",
]

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

_WS = re.compile(r"\s+")


def clean(text):
    return _WS.sub(" ", (text or "").strip())


RATE_LIMIT_BACKOFF_S = [15, 30, 60, 120]  # escalating waits for HTTP 429, longest last
RATE_LIMIT_MAX_WAIT_S = 300  # cap for a server-supplied Retry-After


def http_get(url, timeout=30, retries=5):
    ctx = ssl.create_default_context()  # honors SSL_CERT_FILE for proxied environments
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if attempt < retries - 1:
                if e.code == 429:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    try:
                        wait = min(float(retry_after), RATE_LIMIT_MAX_WAIT_S)
                    except (TypeError, ValueError):
                        wait = RATE_LIMIT_BACKOFF_S[min(attempt, len(RATE_LIMIT_BACKOFF_S) - 1)]
                    time.sleep(wait)
                else:
                    time.sleep(5 * (attempt + 1))
        except Exception as e:  # noqa: BLE001 — retry any transport failure
            last_err = e
            if attempt < retries - 1:
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} tries: {url}: {last_err}")


def parse_atom(data):
    """Parse an arXiv Atom feed into paper dicts (without first_seen/source)."""
    root = ET.fromstring(data)
    papers = []
    for entry in root.iter(f"{ATOM}entry"):
        raw_id = entry.findtext(f"{ATOM}id") or ""
        m = re.search(r"/abs/(?:([a-z\-]+(?:\.[A-Z]{2})?/)?)(\d{4}\.\d{4,5}|\d{7})(v\d+)?", raw_id)
        if not m:
            continue
        arxiv_id = (m.group(1) or "") + m.group(2)
        version = int(m.group(3)[1:]) if m.group(3) else 1
        cats = [c.get("term") for c in entry.findall(f"{ATOM}category") if c.get("term")]
        primary = entry.find(f"{ARXIV_NS}primary_category")
        papers.append(
            {
                "arxiv_id": arxiv_id,
                "version": version,
                "title": clean(entry.findtext(f"{ATOM}title")),
                "abstract": clean(entry.findtext(f"{ATOM}summary")),
                "authors": [
                    clean(a.findtext(f"{ATOM}name"))
                    for a in entry.findall(f"{ATOM}author")
                    if clean(a.findtext(f"{ATOM}name"))
                ],
                "categories": cats,
                "primary_category": primary.get("term") if primary is not None else (cats[0] if cats else ""),
                "published": clean(entry.findtext(f"{ATOM}published")),
                "updated": clean(entry.findtext(f"{ATOM}updated")),
            }
        )
    return papers


def published_dt(paper):
    try:
        return datetime.fromisoformat(paper["published"].replace("Z", "+00:00"))
    except ValueError:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)


def fetch_query(search_query, cutoff, max_pages):
    """Page through one arXiv query (newest first) until entries predate cutoff."""
    collected = []
    for page in range(max_pages):
        params = urllib.parse.urlencode(
            {
                "search_query": search_query,
                "start": page * PAGE_SIZE,
                "max_results": PAGE_SIZE,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        if page > 0:
            time.sleep(REQUEST_GAP_S)
        data = http_get(f"{ARXIV_API}?{params}")
        papers = parse_atom(data)
        if not papers and page == 0:
            # Known arXiv flake: occasional empty first page. One retry.
            time.sleep(5)
            papers = parse_atom(http_get(f"{ARXIV_API}?{params}"))
        if not papers:
            break
        fresh = [p for p in papers if published_dt(p) >= cutoff]
        collected.extend(fresh)
        if len(fresh) < len(papers):
            break  # crossed the cutoff; older pages are all older still
    return collected


def keyword_net_query():
    cat_clause = " OR ".join(f"cat:{c}" for c in NET_CATEGORIES)
    kw_clause = " OR ".join(f'ti:"{k}" OR abs:"{k}"' for k in KEYWORDS)
    return f"({cat_clause}) AND ({kw_clause})"


def fetch_hf_enrichment(date):
    """Best-effort map of arxiv_id -> {upvotes, comments}. Never raises."""
    try:
        data = json.loads(http_get(f"{HF_DAILY}?date={date}", timeout=15, retries=2))
        out = {}
        for item in data if isinstance(data, list) else []:
            paper = item.get("paper") or {}
            pid = paper.get("id")
            if not pid:
                continue
            out[pid] = {
                "upvotes": paper.get("upvotes"),
                "comments": item.get("numComments"),
            }
        return out
    except Exception as e:  # noqa: BLE001 — unversioned endpoint, degrade silently
        print(f"[ingest] HF enrichment unavailable ({e.__class__.__name__}); continuing without it", file=sys.stderr)
        return {}


def load_seen_ids(papers_dir):
    seen = set()
    for shard in sorted(papers_dir.glob("*.jsonl")):
        with shard.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    seen.add(json.loads(line)["arxiv_id"])
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="digest date YYYY-MM-DD (default: today in Asia/Seoul)")
    ap.add_argument("--days", type=int, default=4, help="submission-window lookback in days (default 4)")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--offline-atom", action="append", type=Path, default=[],
                    help="parse these Atom files instead of querying arXiv (tests); skips the date cutoff")
    ap.add_argument("--no-hf", action="store_true", help="skip Hugging Face enrichment")
    ap.add_argument("--max-pages", type=int, default=6, help="safety cap on result pages per query")
    ap.add_argument("--ids-file", type=Path,
                    help="ingest these specific arXiv ids (one per line, # comments ok) as source=\"seed\" "
                         "instead of querying the candidate stream — used to fetch seed-positive texts "
                         "for the ranker; seed papers never appear as digest candidates")
    args = ap.parse_args()

    date = args.date or datetime.now(TZ).strftime("%Y-%m-%d")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        ap.error(f"--date must be YYYY-MM-DD, got {date!r}")

    papers_dir = args.repo_root / "data" / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)
    seen = load_seen_ids(papers_dir)

    if args.ids_file:
        wanted = [re.sub(r"v\d+$", "", ln.strip()) for ln in args.ids_file.read_text().splitlines()
                  if ln.strip() and not ln.strip().startswith("#")]
        todo = [pid for pid in wanted if pid not in seen]
        fetched = []
        try:
            for i in range(0, len(todo), 100):
                if i:
                    time.sleep(REQUEST_GAP_S)
                batch = todo[i:i + 100]
                fetched.extend(parse_atom(http_get(
                    f"{ARXIV_API}?id_list={','.join(batch)}&max_results={len(batch)}")))
        except RuntimeError as e:
            print(f"[ingest] arXiv unreachable: {e}", file=sys.stderr)
            print(json.dumps({"date": date, "status": "arxiv_unreachable", "new": 0}))
            return 2
        shard = papers_dir / f"{date[:7]}.jsonl"
        with shard.open("a") as f:
            for p in fetched:
                if p["arxiv_id"] in seen:
                    continue
                p.update({"source": "seed", "cross_listed": False, "first_seen": date, "hf": None})
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
                seen.add(p["arxiv_id"])
        print(json.dumps({"date": date, "status": "ok", "mode": "seed",
                          "requested": len(wanted), "new": len(fetched),
                          "not_found": len(todo) - len(fetched)}))
        return 0

    if args.offline_atom:
        fetched = []
        for path in args.offline_atom:
            fetched.extend(parse_atom(path.read_bytes()))
    else:
        day_start = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=TZ)
        cutoff = (day_start - timedelta(days=args.days)).astimezone(timezone.utc)
        try:
            fetched = fetch_query("cat:cs.RO", cutoff, args.max_pages)
            time.sleep(REQUEST_GAP_S)
            fetched += fetch_query(keyword_net_query(), cutoff, args.max_pages)
        except RuntimeError as e:
            print(f"[ingest] arXiv unreachable: {e}", file=sys.stderr)
            print(json.dumps({"date": date, "status": "arxiv_unreachable", "new": 0}))
            return 2

    hf = {} if (args.no_hf or args.offline_atom) else fetch_hf_enrichment(date)

    by_id = {}
    for p in fetched:  # union of both queries; cs.RO membership wins the source tag
        if p["arxiv_id"] not in by_id:
            by_id[p["arxiv_id"]] = p

    new_papers = []
    for pid, p in sorted(by_id.items()):
        if pid in seen:
            continue
        in_ro = "cs.RO" in p["categories"]
        p["source"] = "cs.RO" if in_ro else "keyword-net"
        p["cross_listed"] = bool(in_ro and p["primary_category"] != "cs.RO")
        p["first_seen"] = date
        p["hf"] = hf.get(pid)
        new_papers.append(p)

    shard = papers_dir / f"{date[:7]}.jsonl"
    with shard.open("a") as f:
        for p in new_papers:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    by_source = {}
    for p in new_papers:
        key = "cs.RO-cross" if p["cross_listed"] else p["source"]
        by_source[key] = by_source.get(key, 0) + 1

    print(json.dumps({
        "date": date,
        "status": "ok",
        "new": len(new_papers),
        "by_source": by_source,
        "hf_enriched": sum(1 for p in new_papers if p["hf"]),
        "stream_total": len(seen) + len(new_papers),
        "shard": str(shard.relative_to(args.repo_root)),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
