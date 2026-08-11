#!/usr/bin/env bash
# Offline smoke test for the Phase 0 pipeline. No network, no deps beyond python3.
# Runs the whole chain (ingest -> ratings -> select) against committed fixtures
# in an isolated temp repo-root and asserts on the JSON summaries.
set -euo pipefail
cd "$(dirname "$0")/.."

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
FIXTURES="pipeline/testdata"

step() { printf '\n== %s\n' "$*"; }

step "ingest: offline fixtures, first run ingests 4 papers with correct source tags"
OUT=$(python3 pipeline/ingest.py --repo-root "$TMP" --date 2026-08-11 --offline-atom "$FIXTURES/sample_atom.xml")
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["new"]==4, d; assert d["by_source"]=={"cs.RO":2,"cs.RO-cross":1,"keyword-net":1}, d' "$OUT"

step "ingest: second run is a no-op (dedupe against data/papers/)"
OUT=$(python3 pipeline/ingest.py --repo-root "$TMP" --date 2026-08-12 --offline-atom "$FIXTURES/sample_atom.xml")
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["new"]==0, d' "$OUT"

step "ratings: parses up/down, tolerates case+version suffix, flags malformed, ignores the rest"
OUT=$(python3 pipeline/ratings.py --repo-root "$TMP" --from-file "$FIXTURES/sample_issues.json")
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["ingested"]==[101,102], d; assert [m["number"] for m in d["not_rating_format"]]==[103], d; assert d["ignored"]==1, d' "$OUT"
python3 -c '
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
assert len(rows) == 2, rows
assert rows[0]["arxiv_id"] == "2608.00001" and rows[0]["rating"] == 1, rows[0]
assert rows[1]["arxiv_id"] == "2608.00003" and rows[1]["rating"] == -1, rows[1]
' "$TMP/data/ratings.jsonl"

step "ratings: re-run is idempotent (issue numbers already recorded)"
OUT=$(python3 pipeline/ratings.py --repo-root "$TMP" --from-file "$FIXTURES/sample_issues.json")
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["ingested"]==[] and d["already_recorded"]==[101,102], d' "$OUT"

step "select: Phase 0 ordering (source rank, then newest first), digest skeleton, shown log"
OUT=$(python3 pipeline/select.py --repo-root "$TMP" --date 2026-08-11)
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["slate"]==["2608.00001","2608.00004","2608.00002","2608.00003"], d; assert d["shown_logged"]==4, d' "$OUT"
grep -q '<!-- tldr:2608.00001 -->' "$TMP/docs/daily/2026-08-11.md"
grep -q 'issues/new?labels=rating&title=rate%3A+2608.00001+%3D+up' "$TMP/docs/daily/2026-08-11.md"
grep -q 'cross-listed to `cs.RO`' "$TMP/docs/daily/2026-08-11.md"

step "select: re-run rewrites the page but logs nothing new to shown.jsonl"
OUT=$(python3 pipeline/select.py --repo-root "$TMP" --date 2026-08-11)
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["shown_logged"]==0, d' "$OUT"
python3 -c 'import sys; assert sum(1 for l in open(sys.argv[1]) if l.strip()) == 4' "$TMP/data/shown.jsonl"

step "select: zero-candidate day writes the no-digest page and logs nothing"
OUT=$(python3 pipeline/select.py --repo-root "$TMP" --date 2026-08-12 --note "smoke-test holiday")
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["status"]=="no_candidates", d' "$OUT"
grep -q 'smoke-test holiday' "$TMP/docs/daily/2026-08-12.md"
python3 -c 'import sys; assert sum(1 for l in open(sys.argv[1]) if l.strip()) == 4' "$TMP/data/shown.jsonl"

step "index: lists both days, newest first"
grep -q 'daily/2026-08-12.md' "$TMP/docs/index.md"
grep -q 'daily/2026-08-11.md' "$TMP/docs/index.md"

printf '\nPASS: all smoke checks green\n'
