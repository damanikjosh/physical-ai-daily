# Physical AI Daily

A personal daily digest of physical-AI papers — robotics, embodied AI, manipulation, locomotion, sim-to-real, world models, VLA — that learns one reader's taste from 👍/👎 ratings.

**Site:** https://damanikjosh.github.io/physical-ai-daily/ *(after Pages is enabled — see setup below)*

The whole loop, with zero servers:

1. A **Claude Routine** fires weekdays at 11:00 KST and follows the runbook in [CLAUDE.md](CLAUDE.md).
2. `pipeline/ingest.py` pulls new `cs.RO` + keyword-net papers from the arXiv API (metadata is CC0).
3. `pipeline/select.py` orders them — Phase 0: community signal + chronology; Phase 1+: a per-user logistic-regression ranker — and writes the digest skeleton. **Scripts rank; Claude explains.**
4. Claude fills in each TL;DR from the paper's abstract (never reordering the slate) and pushes to `main`.
5. GitHub Pages serves `docs/`. Every paper carries 👍/👎 links that open a prefilled GitHub issue (`rate: <arxiv_id> = up`), two taps from a phone.
6. The next morning's run folds open rating issues into `data/ratings.jsonl`, closes them, and retrains. A rating clicked today is training data tomorrow.

Design rationale, literature review, and every algorithmic decision (with citations): **[docs/design.md](docs/design.md)**.

## Status — Phase 0 (scaffold)

- [x] Pipeline: `ingest.py` / `ratings.py` / `select.py`, stdlib-only, offline-tested (`bash pipeline/smoke_test.sh`)
- [x] Digest skeleton + rating capture, live from the first run
- [ ] One-time setup (below)
- [ ] Phase 1: personal ranker (`rank.py` + `eval.py`), validated on the public Scholar Inbox dataset before going live

## One-time setup (repo owner)

1. **Merge the Phase 0 PR**, then enable Pages: *Settings → Pages → Deploy from a branch → `main`, folder `/docs`*.
2. **Create the cloud environment** (claude.ai/code → Environments) — the default network policy blocks arXiv:
   - Name: `physical-ai-daily`
   - Network access: **Custom**, keep the default allowlist, and add `export.arxiv.org`, `arxiv.org`, `rss.arxiv.org`, `api.semanticscholar.org`, `huggingface.co`, `*.huggingface.co`, `*.hf.co`
   - Setup script: `pip install -r requirements.txt || true`
3. **Create the routine** (claude.ai/code → Routines):
   - Repository `damanikjosh/physical-ai-daily`, environment `physical-ai-daily`, model Sonnet
   - Schedule: weekdays 11:00 KST — cron `0 2 * * 1-5` (UTC)
   - Prompt:
     > Run the Physical AI Daily update per CLAUDE.md. In order: (0) ingest rating issues, (1) ingest new arXiv papers, (2–4) run the ranking pipeline scripts and treat their output as final — do not reorder papers, (5) write the daily digest page, (6) commit and push to main. Success = a new docs/daily/ page is live on main and all rating issues are closed. If arXiv has no new announcement or is unreachable, publish a short no-update note instead of failing, and record the reason in data/runlog.jsonl. Never fabricate paper content: every summary must come from the fetched abstract.
4. **Seed positives:** paste 15–30 arXiv IDs of papers you love (plus your own) into `data/seed_positives.txt` — the Phase 1 ranker's warm start.
5. *Optional:* create a `rating` issue label. The prefilled links reference it, but everything works without it — the issue title is the load-bearing field.

Keep `main` unprotected, and squash-merge interactive-session PRs, so the routine's direct pushes to `main` stay permitted (design §2.3).

## Layout

```
CLAUDE.md            the routine's runbook (versioned, diffable)
docs/                GitHub Pages root — index, daily/, stats, design
data/                append-only JSONL: papers/, ratings, shown, metrics, runlog
pipeline/            deterministic scripts: ingest, ratings, select (+ Phase 1: rank, eval)
```
