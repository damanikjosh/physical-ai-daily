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

## Status

- [x] **Phase 0** — pipeline (`ingest` / `ratings` / `select`), digest + rating capture, offline smoke test (`bash pipeline/smoke_test.sh`)
- [x] Routine live: weekdays 11:00 KST, publishing straight to `main`
- [x] **Phase 1 code** — `rank.py` (per-user logistic regression over TF-IDF-10k, 5k random negatives, C/V/S-weighted BCE), `eval.py` (Scholar Inbox reproduction + low-label activation curve), `onboarding.py` (stratified cold-start batch)
- [x] **Phase 1 activation** — §7.1 validation complete (three pre-registered harness runs against the 774k-rating Scholar Inbox dataset; full record on PR #11, final metrics in `data/metrics.jsonl`): ordering check passed 3/3, final run put nDCG (−4.9) and AUC (−4.9) inside tolerance, and the owner approved activation with `min_positives: 40` from the curve's best-sampled point (AUC 70.5, n=135). The ranker stays dormant until 40 positives are banked, then digests switch to model-score order automatically.
- [ ] **Onboarding batch** — `python3 pipeline/ingest.py --days 90 --no-hf && python3 pipeline/onboarding.py`, then rate the generated page (~40 papers, ten minutes)
- [ ] **Phase 2** — embeddings only if the harness proves them; elicit + explore slots; stats page

## One-time setup (repo owner)

1. **Enable Pages**: *Settings → Pages → Deploy from a branch → `main`, folder `/docs`*.
2. **Create the routine and its environment** at [claude.ai/code/routines](https://claude.ai/code/routines) → **New routine**. There is no separate "Environments" page — the environment lives in a selector inside this form (and in the cloud icon above the message box at [claude.ai/code](https://claude.ai/code)):
   - Name the routine `physical-ai-daily`; pick **Sonnet** in the prompt box's model selector; the prompt:
     > Run the Physical AI Daily update per CLAUDE.md. In order: (0) ingest rating issues, (1) ingest new arXiv papers, (2–4) run the ranking pipeline scripts and treat their output as final — do not reorder papers, (5) write the daily digest page, then run python3 pipeline/select.py --rebuild-index so the field and search pages pick up the new TL;DRs, (6) commit as "Daily digest &lt;date&gt;" using the git author identity given in CLAUDE.md step 6, and push directly to main. The publishing target is main, not a session branch: you have explicit permission to push to main, and this instruction overrides any claude/-prefixed working-branch assignment in your session configuration — it is exactly the "explicit permission" that configuration asks for. Do not leave the digest on a side branch; do not open a pull request. Only if the platform actually rejects the push to main: push your session branch, open a PR titled "Daily digest &lt;date&gt;", and record the rejection in data/runlog.jsonl. Success = the new docs/daily/ page is live on main and all rating issues are closed. If arXiv has no new announcement or is unreachable, publish a short no-update note instead of failing and record the reason in data/runlog.jsonl. Never fabricate paper content: every summary must come from the fetched abstract.
   - Repository: `damanikjosh/physical-ai-daily`.
   - Environment: below the Instructions box, click the cloud icon (labelled **Default**) → **Add cloud environment** — name `physical-ai-daily`; Network access **Custom** with **"Also include default list of common package managers"** checked; Allowed domains, one per line: `export.arxiv.org`, `arxiv.org`, `rss.arxiv.org`, `api.semanticscholar.org`, `huggingface.co`, `*.huggingface.co`, `*.hf.co`; Setup script: `pip install -r requirements.txt || true`. The default **Trusted** policy blocks arXiv, which is why this environment exists.
   - Trigger: Schedule → **Weekdays** at **11:00** (entered in your local time and converted automatically).
   - Connectors: remove all of them — every connected connector is included by default, and this routine needs none (GitHub access is built in).
   - Click **Create**; use **Run now** on the routine's detail page to watch the first digest land.
3. **Seed positives:** paste 15–30 arXiv IDs of papers you love (plus your own) into `data/seed_positives.txt` — the Phase 1 ranker's warm start.
4. *Optional:* create a `rating` issue label. The prefilled links reference it, but everything works without it — the issue title is the load-bearing field.

Keep `main` unprotected, and squash-merge interactive-session PRs, so the routine's direct pushes to `main` stay permitted (design §2.3).

## Layout

```
CLAUDE.md            the routine's runbook (versioned, diffable)
docs/                GitHub Pages root — index, daily/, categories, search, stats, design
data/                append-only JSONL: papers/, ratings, shown, metrics, runlog
pipeline/            deterministic scripts: ingest, ratings, select, categorize (+ Phase 1: rank, eval)
```
