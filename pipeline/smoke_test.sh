#!/usr/bin/env bash
# Offline smoke test for the Phase 0 pipeline. No network, no deps beyond python3.
# Runs the whole chain (ingest -> ratings -> select) against committed fixtures
# in an isolated temp repo-root and asserts on the JSON summaries.
set -euo pipefail
cd "$(dirname "$0")/.."

TMP="$(mktemp -d)"
TMP2="$(mktemp -d)"
trap 'rm -rf "$TMP" "$TMP2"' EXIT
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
grep -q '· 🏷 Manipulation & grasping, Locomotion & humanoids' "$TMP/docs/daily/2026-08-11.md"

step "select: field tags, docs/categories.md and docs/search.json hold every paper"
python3 - "$TMP" <<'PYEOF'
import json, sys
tmp = sys.argv[1]
db = json.load(open(f"{tmp}/docs/search.json"))
primary = {p["arxiv_id"]: p["primary"] for p in db["papers"]}
assert primary == {"2608.00001": "manipulation", "2608.00002": "locomotion", "2608.00003": "vla",
                   "2608.00004": "hri"}, primary
for p in db["papers"]:
    assert p["categories"][0] == p["primary"] and set(p["categories"]) <= set(db["fields"]), p
    assert p["digest"] == "2026-08-11" and p["tldr"] is None, p  # TL;DRs still pending
page = open(f"{tmp}/docs/categories.md").read()
assert all(f"https://arxiv.org/abs/{i}" in page for i in primary), page
PYEOF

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
grep -q '<form action="search.html">' "$TMP/docs/index.md"

step "rebuild-index: a written TL;DR reaches docs/search.json and docs/categories.md"
python3 - "$TMP/docs/daily/2026-08-11.md" <<'PYEOF'
import sys
path = sys.argv[1]
text = open(path).read()
start = text.index("<!-- tldr:2608.00001 -->\n") + len("<!-- tldr:2608.00001 -->\n")
end = text.index("\n<!-- /tldr:2608.00001 -->")
open(path, "w").write(text[:start] + "Smoke-test summary line." + text[end:])
PYEOF
python3 pipeline/select.py --repo-root "$TMP" --rebuild-index
python3 -c '
import json, sys
db = json.load(open(sys.argv[1]))
tldr = {p["arxiv_id"]: p["tldr"] for p in db["papers"]}
assert tldr["2608.00001"] == "Smoke-test summary line." and tldr["2608.00002"] is None, tldr
' "$TMP/docs/search.json"
grep -q 'Smoke-test summary line' "$TMP/docs/categories.md"

step "pages: no Liquid braces in the search page, no /-rooted links (the site lives under /physical-ai-daily/)"
if grep -n '{{\|{%' docs/search.md; then exit 1; fi
if grep -nE '(href|src|action)="/|\]\(/|fetch\("/' docs/search.md "$TMP/docs/index.md" "$TMP/docs/categories.md"; then exit 1; fi

step "rank: production config is activated but dormant below min_positives (cold start)"
OUT=$(python3 pipeline/rank.py --repo-root "$TMP" --date 2026-08-11 --config pipeline/ranker_config.json)
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["status"]=="inactive" and "cold start" in d["reason"] and d["min_positives"]==40, d' "$OUT"

step "rank: trains and scores with an activated test config (fresh repo, 2 ratings + 1 seed)"
python3 pipeline/ingest.py --repo-root "$TMP2" --date 2026-08-11 --offline-atom "$FIXTURES/sample_atom.xml" >/dev/null
python3 pipeline/ratings.py --repo-root "$TMP2" --from-file "$FIXTURES/sample_issues.json" >/dev/null
printf '# seed positives for smoke test (version suffix must be normalized away)\n2608.00004v9\n' > "$TMP2/data/seed_positives.txt"
OUT=$(python3 pipeline/rank.py --repo-root "$TMP2" --date 2026-08-11 --config "$FIXTURES/test_ranker_config.json")
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["status"]=="scored" and d["n_pos"]==2 and d["n_explicit_neg"]==1 and d["candidates"]==4, d' "$OUT"

step "select: consumes scores — score ordering, exploit slots, score badges"
OUT=$(python3 pipeline/select.py --repo-root "$TMP2" --date 2026-08-11 --scores "$TMP2/data/scores_today.json")
echo "$OUT"
python3 - "$OUT" "$TMP2" <<'PYEOF'
import json, sys
d = json.loads(sys.argv[1]); tmp = sys.argv[2]
assert d["ordering"] == "ranker", d
scores = json.load(open(f"{tmp}/data/scores_today.json"))["scores"]
expected = sorted(scores, key=lambda i: (-scores[i], i))
assert d["slate"] == expected, (d["slate"], expected)
rows = [json.loads(l) for l in open(f"{tmp}/data/shown.jsonl") if l.strip()]
assert all(r["slot"] == "exploit" and r["score"] is not None for r in rows), rows
PYEOF
grep -q '\*\*score 0\.' "$TMP2/docs/daily/2026-08-11.md"

step "select: refuses a scores file for the wrong date"
OUT=$(python3 pipeline/select.py --repo-root "$TMP2" --date 2026-08-12 --scores "$TMP2/data/scores_today.json" || true)
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["status"]=="error", d' "$OUT"

step "onboarding: stratified page over unrated papers, linked from the index"
OUT=$(python3 pipeline/onboarding.py --repo-root "$TMP2" --count 10)
echo "$OUT"
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["status"]=="ok" and d["papers"]==2, d' "$OUT"
grep -q 'onboarding.md' "$TMP2/docs/index.md"
grep -q '2608.00002' "$TMP2/docs/onboarding.md"

step "eval: protocol mechanics on a synthetic mini-dataset (no network)"
python3 - "$TMP2" <<'PYEOF'
import csv, json, os, sys
tmp = sys.argv[1]
ds = f"{tmp}/data/eval/scholar_inbox_datasets/data"
os.makedirs(ds, exist_ok=True)
robot = "robot manipulation grasping policy gripper arm learning control dexterous"
nlp = "language translation parsing grammar corpus token syntax semantics discourse"
ids = [f"3001.{i:05d}" for i in range(1, 41)]
with open(f"{tmp}/data/eval/abstracts.jsonl", "w") as f:
    for i, pid in enumerate(ids):
        pool = robot if i % 2 == 0 else nlp
        f.write(json.dumps({"arxiv_id": pid, "title": f"paper {i} {pool.split()[i % 5]}",
                            "abstract": f"{pool} study number {i}"}) + "\n")
with open(f"{ds}/rated_papers.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["arxiv_id", "user_id", "rating", "time"])
    for u in range(4):
        day = 1
        for i, pid in enumerate(ids):
            if (i + u) % 3 == 0:
                rating = 1 if i % 2 == 0 else -1
                w.writerow([pid, f"u{u}", rating, f"2023-01-{day:02d} 00:00:00"]); day += 1
PYEOF
OUT=$(python3 pipeline/eval.py reproduce --repo-root "$TMP2" --skip-harvest --users 4 --min-pos 3 --min-neg 2 --loo-per-user 2 --random-negatives 5 --negative-pool 40 --variants tfidf --negatives-source rated --config "$FIXTURES/test_ranker_config.json")
echo "$OUT" | tail -12
python3 - "$OUT" "$TMP2" <<'PYEOF'
import json, sys
d = json.loads(sys.argv[1])
# AUC is the meaningful check at toy scale: the two vocab pools must separate
# perfectly. nDCG/F1 are pool- and threshold-dependent here (half the random
# negatives share the positive vocabulary), so only sanity-check them.
r = d["reproduce/tfidf"]
assert r["n_loo"] > 0 and r["AUC"] > 90 and r["hit@10"] > 0, r
rows = [json.loads(l) for l in open(f"{sys.argv[2]}/data/metrics.jsonl") if l.strip()]
assert any(x["kind"] == "offline-eval" for x in rows), rows
PYEOF

printf '\nPASS: all smoke checks green\n'
