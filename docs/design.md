# Physical AI Daily — Architecture & Algorithm Design

*Research report, 2026-08-11. Status: design baseline for an empty repo; every algorithmic choice below is traced to a published, evaluated source, and engineering choices that are NOT backed by publications are explicitly labeled as such.*

---

## 1. What this system is

A personal daily digest of physical-AI papers (robotics, embodied AI, manipulation, locomotion, sim-to-real, world models, VLA models) that:

1. **Ingests** new arXiv papers every announcement day.
2. **Ranks** them with a personal relevance model trained on your explicit ratings (~1/day).
3. **Writes** a daily digest page (TL;DR + why-it-matters per paper) published on GitHub Pages.
4. **Collects** your ratings through GitHub Issues — no server, no database, no login page.
5. **Retrains** daily from the accumulated ratings.
6. **Is orchestrated by a Claude Routine** — a scheduled autonomous Claude Code cloud session is the "cron daemon," the script runner, and the digest author.

Design constraints, in priority order:

- **Proven methods only.** The ranking pipeline follows a deployed, published system (Scholar Inbox, ACL 2025) rather than a novel assembly of components. Where the literature has no validated answer (exploration/diversity), this document says so instead of inventing one.
- **Zero servers.** GitHub repo + GitHub Pages + Claude Routines. Nothing to keep alive.
- **Deterministic ranking, LLM prose.** Scores come from a reproducible Python pipeline committed to this repo. Claude orchestrates and writes the digest text; it never decides the ranking. This keeps the recommender measurable and debuggable.
- **Data from day one.** Rating capture ships in Phase 0, before any ranker exists, because the ranker is only as good as the labels you've banked.

<!-- FILL:LIT-SUMMARY -->

## 2. System architecture

```mermaid
flowchart TB
    subgraph routine["Claude Routine (scheduled, weekdays ~11:00 KST)"]
        direction TB
        R0["0· Ingest ratings:\nread open 'rating' issues,\nappend data/ratings.jsonl, close issues"]
        R1["1· Ingest papers:\narXiv API (cs.RO + keyword nets)\n→ data/papers/YYYY-MM.jsonl"]
        R2["2· Featurize:\npipeline/embed.py\n(TF-IDF v0 → GTE+PCA-256 v1)"]
        R3["3· Train + score:\npipeline/rank.py\nlogistic regression, retrained from scratch"]
        R4["4· Assemble slate:\npipeline/select.py\ntop-K + active-learning slot + explore slot"]
        R5["5· Write digest:\nClaude reads slate + abstracts,\nwrites docs/daily/YYYY-MM-DD.md"]
        R6["6· Commit + push to main"]
        R0 --> R1 --> R2 --> R3 --> R4 --> R5 --> R6
    end
    R6 --> Pages["GitHub Pages\n(Jekyll from main:/docs)"]
    Pages --> You["You, reading the digest"]
    You -->|"click ★1–★5 link"| Issue["Prefilled GitHub Issue\n'rate: 2508.01234 = 5'"]
    Issue -->|next morning| R0
```

The loop closes with a ~24h latency: a rating you click today is training data tomorrow morning. Every component is a file in this repo; the only external state is open GitHub issues, which exist for less than a day before being folded into `data/ratings.jsonl`.

### 2.1 Why a Claude Routine instead of GitHub Actions cron

Routines (docs: [code.claude.com/docs/en/routines](https://code.claude.com/docs/en/routines)) run a saved prompt as a full autonomous Claude Code session on Anthropic-managed infrastructure, on a schedule (minimum interval 1 hour, cron expressions supported), with the repo cloned fresh each run. What that buys over a plain Actions cron:

1. **The digest is LLM work.** Half the daily job is reading eight abstracts and writing a good TL;DR and a "why it matters for physical AI" line. In an Actions cron that means wiring an LLM API call with a key in secrets and a prompt in a YAML-adjacent script; in a Routine, the author *is* the runtime.
2. **Agentic failure handling.** arXiv returns malformed Atom occasionally, is down for maintenance monthly, and announces nothing on weekends/holidays. A script cron goes red and stays red; a Claude session diagnoses, degrades (publish a "no announcement today" page or yesterday's leftovers), and leaves a note in the run log.
3. **The feedback loop needs authenticated GitHub calls.** Cloud sessions get repo-scoped GitHub access through Anthropic's proxy with no personal-access-token to mint, store, or rotate. Reading and closing rating issues is built in.
4. **The deterministic core stays deterministic.** The routine's instructions (§2.4) order Claude to run the pipeline scripts and treat their output as ground truth. Claude writes prose *around* the scores; it does not reorder the slate. This division — scripts rank, Claude explains — is the keystone of the design.

Costs to be aware of, from the Routines docs: routines draw down your subscription usage like interactive sessions, there is a daily cap on routine runs per account (one run/day is far under it), runs may start a few minutes late due to per-routine stagger, and each run is a fresh session — state must live in the repo, which is exactly how this design stores it.

### 2.2 The environment (one-time setup)

The default **Trusted** network policy only allows package registries, GitHub, and cloud-SDK domains — **`arxiv.org` and `api.semanticscholar.org` are not on the default allowlist**, so the routine gets its own cloud environment:

| Setting | Value |
|---|---|
| Name | `physical-ai-daily` |
| Network access | **Custom**, with "also include default list" checked, plus: `export.arxiv.org`, `arxiv.org`, `rss.arxiv.org`, `api.semanticscholar.org`, `huggingface.co`, `*.hf.co` |
| Env vars | `S2_API_KEY` (optional Semantic Scholar key; note env vars are visible to anyone using the environment — on a personal account that is you alone) |
| Setup script | `pip install -r requirements.txt \|\| true` — plus, in Phase 2, a one-line model prefetch (§4.2) |

Setup-script results are snapshotted and cached (~7-day expiry, rebuilt when the script or allowlist changes), so daily runs skip dependency installation. The script must exit zero and finish within ~5 minutes — which constrains embedding-model size (§4.2) and is one of the reasons Phase 1 starts with TF-IDF.

### 2.3 The routine (one-time setup)

| Setting | Value |
|---|---|
| Name | `physical-ai-daily` |
| Schedule | Weekdays 11:00 KST → cron `0 2 * * 1-5` (UTC). arXiv announces Sun–Thu at 20:00 ET, which lands 09:00–10:00 KST Mon–Fri; 11:00 gives an hour of slack against announcement delays and routine stagger. No announcements Fri/Sat ET, hence no weekend runs. |
| Repository | `damanikjosh/physical-ai-daily` (cloned fresh from `main` each run) |
| Environment | `physical-ai-daily` (§2.2) |
| Model | Sonnet — the run is script execution plus one page of prose; reserve bigger models for design work in interactive sessions |
| Connectors | None (GitHub comes built-in via the proxy) |

Two push-permission facts from the docs that this design depends on: routines may push to non-`claude/` branches only if the branch is unprotected, has no open PR from someone else, and carries no commits authored by another person. For a personal repo where every commit is yours (routine commits are authored as your GitHub identity), a direct push to `main` passes. Keep `main` unprotected, and if you merge work from interactive Claude sessions, squash-merge so `main` history stays authored by you.

### 2.4 The routine prompt

The prompt stays short and points at a versioned runbook, because cloud sessions automatically load the cloned repo's `CLAUDE.md`. The fat instructions live in the repo where they're diffable; the prompt carries the directive and the success criteria:

> Run the Physical AI Daily update per CLAUDE.md. In order: (0) ingest rating issues, (1) ingest new arXiv papers, (2–4) run the ranking pipeline scripts and treat their output as final — do not reorder papers, (5) write the daily digest page, (6) commit and push to main. Success = a new `docs/daily/` page is live on main and all rating issues are closed. If arXiv has no new announcement or is unreachable, publish a short no-update note instead of failing, and record the reason in `data/runlog.jsonl`. Never fabricate paper content: every summary must come from the fetched abstract.

`CLAUDE.md` (Phase 0 deliverable) expands each step: exact script invocations, JSONL schemas, digest page template, edge-case policy (arXiv maintenance windows, empty days, malformed rating issues), and the rule that pipeline scripts are the sole ranking authority.

### 2.5 Ratings without a server: GitHub Issues as the write path

GitHub Pages is static; the write path back into the repo is prefilled issue links. Each paper block in the digest renders five links:

```
Rate: [1](…/issues/new?labels=rating&title=rate:+2508.01234+=+1) · [2](…=+2) · [3](…=+3) · [4](…=+4) · [5](…=+5)
```

Clicking `4` opens GitHub's new-issue form with the title `rate: 2508.01234 = 4` already filled; you press Submit and you're done — two clicks per rating, works from a phone via the GitHub app. The next morning's routine lists open `rating`-labeled issues, parses titles, appends to `data/ratings.jsonl`, and closes each issue with a confirmation comment. Free-text notes typed into the issue body get stored alongside the rating.

Why this beats the alternatives: a comment widget (giscus/utterances) stores data in Discussions where it's awkward to parse reliably; a hosted form needs a server; a checked-in file needs you to open an editor. The issue link is one tap, authenticated by your GitHub login, rate-limited by GitHub, and arrives exactly where the pipeline already has read/write access. The only cost is 24h ingestion latency, which matches the daily retrain cadence anyway (an instant-retrain upgrade path exists: routines can also expose an HTTP trigger endpoint that a 5-line Actions workflow on `issues:` events could POST to — deferred to Phase 3, if ever, since same-day retraining buys little at 1 rating/day).

### 2.6 Repository layout

```
physical-ai-daily/
├── CLAUDE.md                     # the routine's runbook (versioned, diffable)
├── requirements.txt
├── docs/                         # GitHub Pages root (Jekyll, build-from-branch)
│   ├── index.md                  # latest digest + archive navigation
│   ├── daily/2026-08-11.md       # one page per announcement day
│   ├── stats.md                  # §7: eval metrics, topic-entropy tracking
│   └── design.md                 # this document
├── data/
│   ├── papers/2026-08.jsonl      # candidate metadata, monthly shards, append-only
│   ├── embeddings/2026-08.npz    # Phase 2: fp16 vectors, pruned to rolling window + all rated papers
│   ├── ratings.jsonl             # {arxiv_id, rating, ts, issue, note}
│   ├── shown.jsonl               # every slate: {date, arxiv_id, slot, score} — the offline-eval log
│   ├── metrics.jsonl             # daily eval output
│   └── runlog.jsonl              # what each run did, and why, when it degraded
└── pipeline/
    ├── ingest.py                 # arXiv fetch + dedupe + category/keyword filter
    ├── embed.py                  # TF-IDF (v0) / GTE+PCA (v1)
    ├── rank.py                   # train LR on ratings + negatives; score candidates
    ├── select.py                 # slate assembly: top-K, active slot, explore slot, re-rank
    ├── ratings.py                # parse rating issues → ratings.jsonl
    └── eval.py                   # time-split replay, nDCG/AUC, topic entropy
```

`shown.jsonl` is easy to overlook and load-bearing: logging *what was shown, in which slot, at what score* is what makes every offline question answerable later ("what fraction of my 5★ came from explore slots?", "is my shown-topic entropy collapsing?"). Deployed recommenders live and die by this log.

## 3. The candidate stream

### 3.1 Source: arXiv query API, deduplicated

Primary source is the arXiv query API (`https://export.arxiv.org/api/query`, [docs](https://info.arxiv.org/help/api/basics.html)). Each run queries the last ~4 days of submissions per category (`cat:cs.RO`, plus the keyword nets below), sorted by `submittedDate`, and drops every ID already present in `data/papers/`. Dedupe-against-the-repo replaces precise date arithmetic: whatever yesterday's run missed, today's picks up, and holiday gaps (arXiv skips ~9 announcement days in 2026) heal themselves.

Why not the cleaner-looking RSS feeds: `rss.arxiv.org/rss/cs.RO` carries exactly one announcement day with a `new`/`cross`/`replace` marker per item, but updates at **midnight EST = 14:00 KST** — too late for a morning digest. The API index is populated with the 20:00 ET announcement (09:00–10:00 KST), which the 11:00 KST run trails comfortably. Cross-list detection survives the switch: a paper whose primary category isn't `cs.RO` but whose category list contains it is a cross-list.

Operating rules from arXiv's [terms of use](https://info.arxiv.org/help/api/tou.html): at most 1 request per 3 seconds on a single connection (the daily run needs ~5–10 requests; trivially compliant), and metadata is **CC0** — storing titles/abstracts in this repo and republishing them in digests is explicitly fine. Full texts are *not* CC0; the digest links to arXiv rather than mirroring PDFs.

### 3.2 Scope: what "physical AI" means as a query

There is no "embodied AI" arXiv category, so the candidate stream is a union of:

1. **All of `cs.RO`** (primary + cross-lists) — the home category for manipulation, locomotion, sim-to-real, and VLA work. Volume: ~25–55 submissions/day in 2025 (505–1,206/month, with sharp conference-deadline spikes), roughly 40–80/day including cross-lists.
2. **Keyword nets over `cs.LG` / `cs.CV` / `cs.AI` / `eess.SY`** for physical-AI work that didn't cross-list: title/abstract matches on terms like *vision-language-action, VLA, manipulation, locomotion, embodied, sim-to-real, world model, humanoid, dexterous, teleoperation, whole-body, imitation learning* (the list lives in `pipeline/ingest.py` and is expected to evolve). These categories run 95–215 submissions/day each, so the keyword net keeps the union pool at roughly **60–120 candidates/day** — small enough that every candidate gets scored, so recall (a generous net) matters more than precision. Precision is the ranker's job (§4), not the ingest filter's.

### 3.3 Enrichment: Hugging Face community signal

`GET https://huggingface.co/api/daily_papers` (undocumented but officially wrapped by `HfApi.list_daily_papers()`) returns upvotes, comment counts, linked GitHub repos and star counts for the papers the HF community surfaced that day. Two uses: a social-proof line in the digest ("41 upvotes, code released"), and the Phase-0 fallback ordering before any personal ranker exists. It is treated as **enrichment, never as a candidate gate** — HF daily papers skew heavily toward LLM/generative work, and filtering physical-AI candidates by HF presence would reintroduce exactly the popularity bias a personal ranker is meant to escape. Flagged risk: the endpoint is unversioned and its schema has changed before; `ingest.py` treats it as optional and degrades silently.

Semantic Scholar enrichment (citation counts, and the recommendations endpoint used by the explore slot in §5) runs with a free API key at 1 request/second. New arXiv papers take days to appear in S2, so it is never used for day-0 papers — only for the explore slot and for backfilling citation counts on already-shown papers. S2 data is ODC-BY: the site's footer credits Semantic Scholar with a link, per their license terms.

## 4. The ranker

<!-- FILL:RANKER -->

## 5. Slate assembly: exploitation, elicitation, exploration

The daily digest is a slate of ~8–10 papers assembled from three channels with fixed, logged slot types (`exploit`, `elicit`, `explore` in `shown.jsonl`). The channel structure itself is the one place this design goes beyond any single published system — so each slot is justified separately, and the slot logging exists precisely so the allocation can be audited and changed with evidence.

### 5.1 Exploit slots (~6–7 papers): ranker score, redundancy-pruned

Top-scoring candidates from §4, re-ranked for within-slate redundancy with **Maximal Marginal Relevance** (Carbonell & Goldstein 1998): greedily pick the next paper maximizing `λ·score(d) − (1−λ)·max_similarity(d, already_selected)`. MMR is a 27-year-old two-page SIGIR poster validated originally on small IR and summarization experiments — it earns its place not by benchmark wins but by being the minimal published mechanism that stops five same-lab VLA papers from filling the slate on a deadline-spike day. λ is a config value (start 0.7), and that number is an **engineering choice, not literature** — the original paper offers no guidance for this setting.

The published alternative with stronger machinery, **calibrated recommendations** (Steck 2018, RecSys): greedily build the slate maximizing `(1−λ)·Σscore − λ·KL(p ‖ q)`, where `p` is the topic distribution of your positively-rated history and `q` of the slate — with a (1−1/e) submodular greedy guarantee. It directly targets the "top topic monotonically eats all slots" failure. Deferred to Phase 3 rather than adopted at the start, for a reason Steck's paper doesn't have to deal with: with ~1 rating/day, the history distribution `p` is high-variance noise for the first several months, and calibrating against noise is worse than not calibrating. Revisit when the ratings file has a few hundred rows.

**DPP re-ranking** (Chen et al., NeurIPS 2018) is rejected outright — see §8.

### 5.2 The elicitation slot (1 paper): spend the daily label where it teaches the most

One slot is chosen to maximize training value rather than expected enjoyment. The lineage is uncertainty sampling — Lewis & Gale (SIGIR 1994) showed that querying labels where a binary text classifier is least certain cut labeling needs by up to 500× versus random sampling, and Settles' survey (2009) catalogs the variants (margin, entropy, density-weighted). This is also what the one directly comparable deployed system does in production: Scholar Inbox elicits ratings by stratified sampling around the decision boundary and retrains immediately (§4, §6).

The honest caveat, straight from the literature check: active-learning results are label-efficiency curves from batch text classification with hundreds of labels — **no published work evaluates the cost of interleaving elicitation queries into a recommendation feed** (the ambiguous paper you're asked to rate is, by construction, not the paper you'd most enjoy). One slot in ten is the budget this design accepts for it; the slot is visually labeled in the digest ("rating this one helps most") so the ask is transparent.

### 5.3 The explore slot (1 paper): structured, not random

Random exploration at one rating/day mostly buys confident 1★ ratings on irrelevant papers — information the model already had. The explore slot instead pulls from the **Semantic Scholar Recommendations API** (`POST /recommendations/v1/papers/` with recent 4–5★ papers as `positivePaperIds`, low-rated as negatives, `from=recent` pool ≈ last 60 days): a deployed recommender doing citation-and-embedding-graph expansion from your own positives, surfacing adjacent work your category/keyword net or personal ranker would miss. S2's indexing lag (days for new arXiv papers) is irrelevant here — exploration has no day-0 requirement.

What the production-exploration literature actually licenses: Spotify's bandit home-shelf (McInerney et al., RecSys 2018, >20% stream-rate lift in A/B) and Yahoo's random bucket (the substrate of Li et al. 2010 and the WSDM 2011 replay methodology) validate *dedicated exploration slices* — at millions of users. The transferable lessons are structural, not quantitative: keep the explore slice separate and labeled, because that's what makes off-policy evaluation of the rest possible, and log it, because that's how you later measure whether exploration finds anything (§7). The 1-slot budget itself is an **engineering choice**; nothing published calibrates an exploration budget for a single user.

One more finding worth internalizing from the filter-bubble literature: Nguyen et al. (WWW 2014), measuring longitudinal content-diversity drift on MovieLens, found consumption narrows over time *with or without* the recommender — and users who took recommendations narrowed *less*. The bubble risk in a personal digest is real but the recommender is not automatically the villain; the response is measurement (§7), not paranoia.

### 5.4 Rating capture and scale drift

The UI stays 1–5 (two clicks, §2.5); training binarizes it (§4). For drift — the "a 5 in month one isn't a 5 in month eight" problem — the psychometrics and IR literature is unambiguous that pairwise comparisons are the more reliable instrument: Thurstone (1927) on comparative judgment, Bradley & Terry (1952) for the model, Carterette et al. (ECIR 2008) showing preference judgments beat absolute relevance judgments on inter-assessor agreement and speed, and Amatriain et al. (UMAP 2009) showing test–retest inconsistency in users' own star ratings. The design consequence now is modest: don't over-interpret absolute values (binarization already discards most of the scale), and keep timestamps so time-local comparisons stay possible. A Phase-3 option — a weekly "which of these two would you read first?" issue link fit with Bradley–Terry — is sketched but not scheduled; at 1 label/day, splitting the budget between scales is not obviously worth it, and that judgment is engineering, not literature.

## 6. Cold start

<!-- FILL:COLDSTART -->

## 7. Evaluation: prove it offline before trusting it

<!-- FILL:EVAL -->

## 8. What this design deliberately rejects

Each rejection is a claim about the literature, so each comes with its evidence.

**Bandit algorithms over papers (Thompson sampling, LinUCB, UCB variants).** The validated bandit settings all have *repeating arms*: LinUCB's canonical result (Li et al., WWW 2010 — 12.5% CTR lift) comes from Yahoo's front page, where each news article was served to thousands-to-millions of users and per-arm statistics accumulate; Chapelle & Li's Thompson-sampling validation (NIPS 2011) is the same shape. A paper in a daily digest is shown once and never again — per-arm posteriors are meaningless when no arm is ever pulled twice. The literature's closest relatives (mortal bandits, Chakrabarti et al. NIPS 2008; infinitely-many-armed bandits, Wang et al. NIPS 2008) are theory and simulation, not validated recommenders. Strip the per-arm machinery from a contextual bandit and what remains is a shared reward model over item features queried by an acquisition rule — which is *exactly* the supervised ranker plus active-learning slot this design already has, under its validated names.

**Exponential forgetting / discounted posteriors for preference drift.** Discounted and sliding-window UCB (Garivier & Moulines, ALT 2011) and discounted Thompson sampling (Raj & Kalyani 2017 — an unreviewed preprint) were validated on synthetic switching bandits; the applied non-stationary work (dLinUCB, SIGIR 2018; Zeng et al., KDD 2016) tracks *population-level* CTR drift over millions of events. Nothing published validates decay rates for one user's taste at one label/day, and a wrong decay rate silently destroys your only scarce resource — accumulated labels. Drift is handled instead by things with published support: retraining from scratch daily, time-split evaluation that would surface degradation (§7), and the pairwise-elicitation option (§5.4).

**DPP-based slate diversification.** Fast greedy DPP MAP inference (Chen et al., NeurIPS 2018) is real and production-validated — but its demonstrated advantage over pairwise penalties is at industrial scale (Hulu's A/B, millions of impressions); at 8–10 papers/day from ~100 candidates, MMR and DPP are both computationally trivial and no published result separates them. MMR wins on being debuggable by eye.

<!-- FILL:REJECTS-SI -->

**A GitHub-Actions-only pipeline.** Not an algorithms rejection but an architecture one — argued in §2.1: the daily writeup is inherently LLM work, failure handling on a flaky upstream is agentic work, and Routines carry the GitHub auth that the feedback loop needs with zero secrets management. Actions keeps exactly one job (the Phase-3 dead-man switch), because that job must fire precisely when the routine infrastructure didn't.

## 9. Phased roadmap

**Phase 0 — scaffold (one session).** Repo layout above; `ingest.py` + digest generation with *no* personalization (chronological within category, HF-community signal if available); Pages enabled (`main:/docs`); rating links live; environment + routine armed. Ratings accumulate from day one — the most valuable thing Phase 0 ships is the label stream.

**Phase 1 — ranker on (after ~2–4 weeks / ≥20–30 positive ratings).** `rank.py` with TF-IDF features + logistic regression + random-negative sampling, exactly per §4; digest ordered by score; `eval.py` harness validated against the public Scholar Inbox dataset *before* the personal model goes live (§7).

**Phase 2 — the full loop.** Embeddings (§4.2) if and only if the offline harness shows a gain over TF-IDF; active-learning slot; explore slot + re-rank (§5); `stats.md` dashboard.

**Phase 3 — hardening.** Topic-entropy monitoring with alerts in the digest itself; rating-drift handling (§5); dead-man switch (a trivial Actions workflow that opens an issue if no commit landed by 13:00 KST — the one job Actions keeps, because it must fire exactly when the routine *didn't*); optional instant-retrain HTTP trigger.

## 10. Bibliography

<!-- FILL:BIB -->
