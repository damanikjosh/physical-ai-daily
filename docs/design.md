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

### 1.1 What the literature actually says (the report in five claims)

Everything below is expanded with citations in §4–§8; this is the argument in miniature.

1. **The validated recipe for this exact problem is a linear classifier over text features of title+abstract, trained per-user on explicit ratings against a mass of random negatives.** It is deployed twice, independently: Scholar Inbox (logistic regression over GTE embeddings, 5k random negatives, weighted BCE — ACL 2025, evaluated on 774k released real ratings + a 1,233-participant study) and Karpathy's arxiv-sanity-lite (LinearSVC over 20k-dim TF-IDF, every unlabeled paper as a negative — live for years, serving ~30k papers from a $5/month instance). Two production systems converging on the same shape is the strongest signal available in this small literature.
2. **Content-based is the only viable family for a personal paper feed.** The surveys are unanimous on why: collaborative filtering needs many users and needs interactions on an item *before* it can recommend it — but a new arXiv paper needs recommending precisely when nobody has interacted with it (Bai et al. 2019; Beel et al. 2016 — where 55% of surveyed research-paper recommenders are content-based vs 18% CF).
3. **Sparse lexical features are not embarrassing — they win some of the published head-to-heads.** Scholar Inbox's own ablation: TF-IDF-10k takes the best nDCG; GTE-large wins on hard-negative separation. BM25 is "still very competitive" with SPECTER-class encoders under realistic candidate pools (Medić & Šnajder 2022), and on SciDocs' user-click recommendation subtask the neural-over-lexical margin is small. Hence: TF-IDF first, embeddings only after the offline harness proves them out.
4. **Rating elicitation is the one place active learning is both published and deployed:** uncertainty sampling (Lewis & Gale 1994, up to 500× label efficiency in text classification) is what Scholar Inbox ships as stratified sampling near the decision boundary. At ~1 rating/day, where each label lands matters more than anything else tunable.
5. **Exploration/diversity for keeping a researcher broadly informed is an open problem — no system has validated an end-to-end answer.** Scholar Inbox names it a limitation (citing Kreutz & Schenkel 2022; Ali et al. 2021; Bai et al. 2019; Nguyen et al. 2014); Bridger (CHI 2022) is a promising lab study, not a deployed validation; production exploration results (Spotify, Yahoo) exist only at millions-of-users scale. What honestly transfers: published *components* (MMR, calibrated re-ranking), structured exploration through a deployed engine (Semantic Scholar's recommendations API), and above all *measurement* (Nguyen et al.'s drift methodology). This design ships those and instruments the outcome, and does not pretend the composition is validated.

## 2. System architecture

```mermaid
flowchart TB
    subgraph routine["Claude Routine (scheduled, weekdays ~11:00 KST)"]
        direction TB
        R0["0· Ingest ratings:\nread open 'rating' issues,\nappend data/ratings.jsonl, close issues"]
        R1["1· Ingest papers:\narXiv API (cs.RO + keyword nets)\n→ data/papers/YYYY-MM.jsonl"]
        R2["2· Featurize:\npipeline/embed.py\n(Phase 1 TF-IDF → Phase 2 GTE+PCA-256)"]
        R3["3· Train + score:\npipeline/rank.py\nlogistic regression, retrained from scratch"]
        R4["4· Assemble slate:\npipeline/select.py\ntop-K + active-learning slot + explore slot\n+ field tags, search index"]
        R5["5· Write digest:\nClaude reads slate + abstracts,\nwrites docs/daily/YYYY-MM-DD.md"]
        R6["6· Commit + push to main"]
        R0 --> R1 --> R2 --> R3 --> R4 --> R5 --> R6
    end
    R6 --> Pages["GitHub Pages\n(Jekyll from main:/docs)"]
    Pages --> You["You, reading the digest"]
    You -->|"click 👍/👎 link"| Issue["Prefilled GitHub Issue\n'rate: 2508.01234 = up'"]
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
| Network access | **Custom**, with "also include default list" checked, plus: `export.arxiv.org`, `arxiv.org`, `rss.arxiv.org`, `api.semanticscholar.org`, `huggingface.co`, `*.huggingface.co`, `*.hf.co` (the wildcards cover HF's CDN hosts for Phase-2 model downloads) |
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

> Run the Physical AI Daily update per CLAUDE.md. In order: (0) ingest rating issues, (1) ingest new arXiv papers, (2–4) run the ranking pipeline scripts and treat their output as final — do not reorder papers, (5) write the daily digest page, then run `python3 pipeline/select.py --rebuild-index` so the field and search pages pick up the new TL;DRs, (6) commit as "Daily digest &lt;date&gt;" using the git author identity given in CLAUDE.md step 6, and push directly to main. The publishing target is main, not a session branch: you have explicit permission to push to main, and this instruction overrides any claude/-prefixed working-branch assignment in your session configuration — it is exactly the "explicit permission" that configuration asks for. Do not leave the digest on a side branch; do not open a pull request. Only if the platform actually rejects the push to main: push your session branch, open a PR titled "Daily digest &lt;date&gt;", and record the rejection in data/runlog.jsonl. Success = the new docs/daily/ page is live on main and all rating issues are closed. If arXiv has no new announcement or is unreachable, publish a short no-update note instead of failing and record the reason in data/runlog.jsonl. Never fabricate paper content: every summary must come from the fetched abstract.

`CLAUDE.md` (Phase 0 deliverable) expands each step: exact script invocations, JSONL schemas, digest page template, edge-case policy (arXiv maintenance windows, empty days, malformed rating issues), and the rule that pipeline scripts are the sole ranking authority.

### 2.5 Ratings without a server: GitHub Issues as the write path

GitHub Pages is static; the write path back into the repo is prefilled issue links. Each paper block in the digest renders two links:

```
[👍](…/issues/new?labels=rating&title=rate:+2508.01234+=+up) · [👎](…?…title=rate:+2508.01234+=+down)
```

Clicking 👍 opens GitHub's new-issue form with the title `rate: 2508.01234 = up` already filled; you press Submit and you're done — two clicks per rating, works from a phone via the GitHub app. **Binary thumbs, not stars, is a deliberate spec:** it is exactly the scale the validated system trains on (Scholar Inbox's released 774k-rating dataset is `{1, −1}`), a star scale would be binarized by the training pipeline anyway, and the rating-noise literature (§5.4) says fine-grained absolute scales are the least reliable instrument a single drifting rater can use. Nuance goes in the issue body as free text, which is worth more than a middle star ever was.

The next morning's routine lists open rating issues, parses the `rate:` titles, appends to `data/ratings.jsonl`, and closes each issue with a confirmation comment. Parsing keys off the title format, not the label — GitHub applies the `labels` URL parameter only for users with triage permission, which you have as owner, but the title is the load-bearing field. Free-text notes in the body get stored alongside the rating.

Why this beats the alternatives: a comment widget (giscus/utterances) stores data in Discussions where it's awkward to parse reliably; a hosted form needs a server; a checked-in file needs you to open an editor. The issue link is one tap, authenticated by your GitHub login, rate-limited by GitHub, and arrives exactly where the pipeline already has read/write access. The only cost is 24h ingestion latency, which matches the daily retrain cadence anyway (an instant-retrain upgrade path exists: routines can also expose an HTTP trigger endpoint that a 5-line Actions workflow on `issues:` events could POST to — deferred to Phase 3, if ever, since same-day retraining buys little at 1 rating/day).

### 2.6 Repository layout

```
physical-ai-daily/
├── CLAUDE.md                     # the routine's runbook (versioned, diffable)
├── requirements.txt
├── docs/                         # GitHub Pages root (Jekyll, build-from-branch)
│   ├── index.md                  # search box, latest digest + archive navigation
│   ├── daily/2026-08-11.md       # one page per announcement day
│   ├── categories.md             # §2.7: every paper, one section per field (generated)
│   ├── search.md                 # §2.7: client-side search page (plain HTML + script)
│   ├── search.json               # §2.7: what search.md searches (generated)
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
    ├── embed.py                  # TF-IDF (Phase 1) / GTE+PCA (Phase 2)
    ├── rank.py                   # train LR on ratings + negatives; score candidates
    ├── select.py                 # slate assembly: top-K, active slot, explore slot, re-rank
    ├── categorize.py             # §2.7: field tags from keyword rules
    ├── ratings.py                # parse rating issues → ratings.jsonl
    └── eval.py                   # time-split replay, nDCG/AUC, topic entropy
```

`shown.jsonl` is easy to overlook and load-bearing: logging *what was shown, in which slot, at what score* is what makes every offline question answerable later ("what fraction of my 👍 came from explore slots?", "is my shown-topic entropy collapsing?"). Deployed recommenders live and die by this log.

### 2.7 Fields and search, still with no server

Every paper carries one or more **field tags** from a fixed list of common physical-AI research fields; the first tag is its main field. `pipeline/categorize.py` holds the rules in one table and applies them to title + abstract + arXiv categories. Scripts tag, Claude never does — the same split as ranking, and it costs the routine nothing. Per field: 3 points for each rule pattern in the title, 1 for each in the abstract, 1 for a matching arXiv category; 2 points make a tag, so one passing mention in the abstract does not. The highest score is the main field (ties go to the earlier row); a paper with no tag gets *Other*. The tags are a pure function of stored text and the table, so nothing is stored: `select.py` tags every paper again on each run, a rule change re-tags the whole database on the next run, and `data/` is never touched.

| key | field |
|---|---|
| `manipulation` | Manipulation & grasping |
| `locomotion` | Locomotion & humanoids |
| `navigation` | Navigation & mobile robots |
| `vla` | VLA & foundation policies |
| `learning` | Imitation & reinforcement learning |
| `world-models` | World models & video prediction |
| `perception` | Perception & 3D scenes |
| `sim` | Simulation, sim-to-real & data |
| `hardware` | Hardware, tactile & sensing |
| `planning` | Planning, control & safety |
| `hri` | HRI & teleoperation |
| `datasets` | Datasets & benchmarks |
| `other` | Other: driving, aerial, field, medical (and papers no rule matches) |

The rules are an **engineering heuristic**, not a published method; they were checked by hand on 2026-10-28. The Claude session that wrote them judged 60 random papers against their abstracts, tuned the rules once, then judged 60 fresh papers blind: on the fresh ones 83% of the tags given were right, 72% of the tags a paper clearly needs were found, and the main field was right for 46 of 60. Weakest: *Perception* over-tags vision papers, and *Other* misses domain papers that also hit a core field.

Pages, all static files on GitHub Pages:

- `docs/categories.md` — every paper ever ingested (seed rows excluded), one collapsed section per field, newest first, with a link to the digest page it appeared on and its TL;DR when it was in a slate. TL;DRs are read back from the digest pages, never written anew.
- `docs/search.md` — a plain HTML input and a short inline script; no framework, no CDN, no build step beyond Jekyll. It fetches `search.json` by a relative path (the site lives under `/physical-ai-daily/`) and keeps the papers whose title, authors, abstract, TL;DR or field name contain every typed word; title matches first, then newest. The query lives in the URL (`?q=…&field=…`), so the index page's search box is a plain GET form. The script must never contain double curly braces: Pages runs the page through Liquid.
- `docs/search.json` — one row per paper: id, title, authors, dates, tags, digest date, TL;DR, and the first 400 characters of the abstract. Full abstracts made it 3.4 MB gzipped at 5.6k papers; cut, it is 1.4 MB.

`select.py` writes both generated files on every run; the routine runs `select.py --rebuild-index` once more after writing the TL;DRs (CLAUDE.md step 5), so today's summaries are searchable the same day.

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

The ranking pipeline is a reimplementation of the recommender inside **Scholar Inbox** (Flicke et al., *ACL 2025 System Demonstrations*, [arXiv:2504.08385](https://arxiv.org/abs/2504.08385)) — the one published system that matches this problem in every dimension: personalized scientific-paper recommendation from *explicit* ratings, per-user model, daily digests, deployed in production, and evaluated both on a released dataset of **774,092 real ratings from 13,352 users** and a 1,233-participant user study. Where this design deviates from their published configuration, the deviation is marked.

### 4.1 Model: per-user logistic regression over paper embeddings

- **Features.** Title and abstract concatenated with a `[SEP]` token, encoded to a vector (§4.2).
- **Labels.** Binary. Thumbs-up papers are positives; thumbs-down papers are explicit negatives. This matches their deployed scale exactly — the released dataset is `rating ∈ {1, −1}` (58.4% positive).
- **Random negatives.** In addition to explicit ratings, sample **5,000 random papers the user never interacted with** as weak negatives, "to better regularize the decision boundary" (their phrasing). This is the single most important trick in the whole recipe for the low-label regime: their users average ~78 positive ratings, and a linear classifier with ~10²-scale positives only works because 5k random negatives pin down where the boundary *isn't*.
- **Loss.** Weighted binary cross-entropy with three weight groups — positives, explicit negatives, random negatives — governed by three hyperparameters, standard configuration **C = 0.1, V = 0.8, S = 5.0**: `C` is the (sklearn-style, inverse) regularization strength; `V ∈ [0,1]` trades explicit-negative weight against random-negative weight (raising V from 0→0.9 lifted specificity on explicit negatives from 68%→78% in their sensitivity study); `S` scales overall negative-weight magnitude (at S=1 the model over-favors recall, 94% recall / 55% specificity; S=5 balances all metrics).
- **Retraining.** From scratch, every run. Their production system retrains daily (per the Scholar Inbox blog; the paper itself describes per-rating retraining during onboarding) — which is precisely the routine's cadence. At this data scale, training is seconds of CPU.

*Reimplementation honesty note:* the paper's exact closed-form sample-weight formula for C/V/S was not retrievable from any accessible version of the text. `rank.py` therefore exposes the three weight groups directly via scikit-learn `sample_weight` and tunes them to reproduce the paper's reported sensitivity behavior on the public dataset (§7). That is a faithful-behavior port, not a line-by-line one, and it is validated rather than assumed.

### 4.2 Features: start sparse, upgrade only on evidence

Scholar Inbox's own embedding ablation (their Table 2; F1/nDCG computed leave-one-out against 100 random negatives, balanced accuracy/AUC against explicit hard negatives):

| Features | Dim | F1 | nDCG | Bal. acc. | AUC |
|---|---|---|---|---|---|
| TF-IDF | 10k sparse | 83.60 | **88.67** | 75.74 | 84.41 |
| TF-IDF + PCA | 256 | 81.03 | 83.37 | 74.52 | 82.28 |
| SPECTER2 | 256 | 83.22 | 84.21 | 78.16 | 86.36 |
| GTE-base | 256 | 84.16 | 85.42 | 77.92 | 86.24 |
| GTE-large | 256 | **84.51** | 85.83 | **78.31** | **86.75** |

Read carefully, this table says something useful and slightly embarrassing for embedding enthusiasm: **plain sparse TF-IDF wins the ranking metric (nDCG) outright**; GTE-large wins on separating positives from *hard* explicit negatives (balanced accuracy, AUC), which the authors weight more because random-negative nDCG doesn't test the decisions that actually hurt. Also note TF-IDF collapses under PCA — the compression that's nearly free for dense embeddings (their PCA study: quality degrades "only marginally" down to 256, then falls off a cliff) destroys sparse features, so TF-IDF stays 10k-dimensional.

The phasing follows directly:

- **Phase 1: TF-IDF (10k, sparse) + logistic regression.** Pure scikit-learn, no model download, no GPU, deterministic, and — per the deployed system's own ablation — the best-nDCG configuration they tested. The daily triage task ("rank this morning's ~100 candidates, most of which are irrelevant") is closer to the random-negative nDCG regime than to the hard-negative regime.
- **Phase 2: GTE embeddings + PCA→256**, adopted **only if** the §7 harness shows a gain on our replayed metrics. GTE-large is their final choice; §4.3 covers running it inside a routine. PCA to 256 is kept for parity with the validated configuration (and because logistic regression with ~10² labels prefers 256 dims over 1024).
- SPECTER2 (citation-informed scientific-document embeddings) is the natural third candidate; in their ablation it sits between TF-IDF and GTE-large. Worth one harness run, not worth default status.

Adjacent supporting evidence for lexical-first from the closest neighboring task — systematic-review screening, which is likewise binary relevance over abstracts from scarce explicit labels: in ASReview's large simulation study (Ferdinands et al. 2023), naive Bayes + TF-IDF beat the fancier feature/classifier combinations overall. The label-efficient regime keeps rediscovering the same answer.

**Running GTE inside a routine (Phase 2 feasibility).** `gte-large` is BERT-large class (~335M parameters, 1024-dim output, 512-token window — abstracts fit), shipping fp16 weights at ~0.64 GB; the download goes in the environment setup script, so the ~7-day-cached snapshot means daily runs load it from disk. Measured CPU throughput for this model class is ~56 short queries/sec (gte-large-en-v1.5, i7-13700K, HF static-embeddings benchmark); abstracts run ~300 tokens, so expect several-fold less — for 60–120 papers/day that is minutes of CPU, comfortably inside a routine. If it ever matters, ONNX dynamic int8 gives ~3× CPU speedup at ~0.4% measured accuracy cost (sentence-transformers efficiency docs). One flag for the record: the GTE paper itself (Li et al. 2023) is an arXiv preprint with no peer-reviewed venue found — its standing in this design comes from Scholar Inbox's deployed ablation, not from publication pedigree.

### 4.3 What the score is used for

Candidates are ranked by the model's probability; the digest shows the score next to each paper exactly as Scholar Inbox displays its relevance score — an honest number you can watch improve (or not) as ratings accumulate. The slate structure on top of the ranking is §5. Papers below the slate cutoff are still listed in a collapsed "everything else today" section with scores, because a personal system should never silently hide the stream (and because scanning that tail and finding a paper the ranker buried is itself a rating opportunity that teaches the model the most).

## 5. Slate assembly: exploitation, elicitation, exploration

The daily digest is a slate of ~8–10 papers assembled from three channels with fixed, logged slot types (`exploit`, `elicit`, `explore` in `shown.jsonl`). The channel structure itself is the one place this design goes beyond any single published system — so each slot is justified separately, and the slot logging exists precisely so the allocation can be audited and changed with evidence.

### 5.1 Exploit slots (~6–7 papers): ranker score, redundancy-pruned

Top-scoring candidates from §4, re-ranked for within-slate redundancy with **Maximal Marginal Relevance** (Carbonell & Goldstein 1998): greedily pick the next paper maximizing `λ·score(d) − (1−λ)·max_similarity(d, already_selected)`. MMR is a 27-year-old two-page SIGIR poster validated originally on small IR and summarization experiments — it earns its place not by benchmark wins but by being the minimal published mechanism that stops five same-lab VLA papers from filling the slate on a deadline-spike day. λ is a config value (start 0.7), and that number is an **engineering choice, not literature** — the original paper offers no guidance for this setting.

The published alternative with stronger machinery, **calibrated recommendations** (Steck 2018, RecSys): greedily build the slate maximizing `(1−λ)·Σscore − λ·KL(p ‖ q)`, where `p` is the topic distribution of your positively-rated history and `q` of the slate — with a (1−1/e) submodular greedy guarantee. It directly targets the "top topic monotonically eats all slots" failure. Deferred to Phase 3 rather than adopted at the start, for a reason Steck's paper doesn't have to deal with: with ~1 rating/day, the history distribution `p` is high-variance noise for the first several months, and calibrating against noise is worse than not calibrating. Revisit when the ratings file has a few hundred rows.

**DPP re-ranking** (Chen et al., NeurIPS 2018) is rejected outright — see §8.

### 5.2 The elicitation slot (1 paper): spend the daily label where it teaches the most

One slot is chosen to maximize training value rather than expected enjoyment. The lineage is uncertainty sampling — Lewis & Gale (SIGIR 1994) showed that querying labels where a binary text classifier is least certain cut labeling needs by up to 500× versus random sampling, and Settles' survey (2009) catalogs the variants (margin, entropy, density-weighted). This is also what the one directly comparable deployed system does in production: Scholar Inbox elicits ratings by stratified sampling "prioritizing papers near and above the recommender's decision boundary" (verbatim from the paper), retraining as the ratings arrive (§4, §6).

The honest caveat, straight from the literature check: active-learning results are label-efficiency curves from batch text classification with hundreds of labels — **no published work evaluates the cost of interleaving elicitation queries into a recommendation feed** (the ambiguous paper you're asked to rate is, by construction, not the paper you'd most enjoy). One slot in ten is the budget this design accepts for it; the slot is visually labeled in the digest ("rating this one helps most") so the ask is transparent.

### 5.3 The explore slot (1 paper): structured, not random

Random exploration at one rating/day mostly buys confident 👎 ratings on irrelevant papers — information the model already had. The explore slot instead pulls from the **Semantic Scholar Recommendations API** (`POST /recommendations/v1/papers/` with recent thumbs-up papers as `positivePaperIds`, thumbs-down as `negativePaperIds`, up to 500 results from the "recent" pool ≈ last 60 days): a deployed recommender doing citation-and-embedding-graph expansion from your own positives, surfacing adjacent work your category/keyword net or personal ranker would miss. S2's indexing lag (days for new arXiv papers) is irrelevant here — exploration has no day-0 requirement.

What the production-exploration literature actually licenses: Spotify's bandit home-shelf (McInerney et al., RecSys 2018, >20% stream-rate lift in A/B) and Yahoo's random bucket (the substrate of Li et al. 2010 and the WSDM 2011 replay methodology) validate *dedicated exploration slices* — at millions of users. The transferable lessons are structural, not quantitative: keep the explore slice separate and labeled, because that's what makes off-policy evaluation of the rest possible, and log it, because that's how you later measure whether exploration finds anything (§7). The 1-slot budget itself is an **engineering choice**; nothing published calibrates an exploration budget for a single user.

One more finding worth internalizing from the filter-bubble literature: Nguyen et al. (WWW 2014), measuring longitudinal content-diversity drift on MovieLens, found consumption narrows over time *with or without* the recommender — and users who took recommendations narrowed *less*. The bubble risk in a personal digest is real but the recommender is not automatically the villain; the response is measurement (§7), not paranoia.

### 5.4 Rating capture and scale drift

The UI is binary thumbs (§2.5), matching the validated system's scale exactly. That choice is also what the measurement literature recommends: absolute fine-grained ratings are the least stable instrument a single rater can use — Amatriain et al. (UMAP 2009) showed users are measurably inconsistent with their *own* star ratings in test–retest experiments, and Carterette et al. (ECIR 2008) showed pairwise preference judgments beat absolute judgments on agreement and speed, on the psychometric foundations of Thurstone (1927) and the Bradley–Terry model (1952). Binary judgments sit between: coarser than stars, so less scale to drift on.

Drift still exists — what earned a 👍 in month one may not in month eight — and is handled by mechanisms with published support rather than invented decay constants: full retraining every run (old labels never dominate a converged model; they're just rows), timestamps on every rating, and the temporal-split monitoring of §7.2 that would surface degradation. A Phase-3 option — a weekly "which of these two would you read first?" pairwise issue fit with Bradley–Terry — is sketched but not scheduled; at ~1 label/day, splitting the budget between elicitation formats is not obviously worth it, and that judgment is engineering, not literature.

## 6. Cold start

Scholar Inbox publishes two cold-start mechanisms, and both have direct analogs here:

1. **Seed positives via author search.** New users add their own publications (or related authors') as instant positives. Analog: `data/seed_positives.txt` — the arXiv IDs of your own papers plus 15–30 papers you already know you love. One arXiv author query plus ten minutes of pasting IDs, and the ranker has a warm positive set before its first day.
2. **Iterative onboarding with active learning.** Their abstract: the map plus "an active learning strategy that iteratively prompts users to rate a selection of papers, allowing the system to learn user preferences quickly," stratified "near and above the recommender's decision boundary," retraining after each rating. Their 2D Scholar Maps (a t-SNE over 3M paper embeddings) is out of scope for a personal repo; the batched analog: a one-off `docs/onboarding.md` page of ~40 papers stratified across the last 90 days of the candidate stream (by subtopic bucket, and by model score once a first model exists), each with the same 👍/👎 links as the digest. Ten minutes of thumbing produces ~40 labels on day one — half of their users' lifetime average of ~78 positives.

The Phase-0 digest also collects ratings from day one with no ranker at all, so cold start is a matter of days, not the month the one-rating-a-day arithmetic would suggest. When the ranker is trustworthy enough to order the digest is not guessed: §7's low-label replay curve answers it empirically.

## 7. Evaluation: prove it offline before trusting it

### 7.1 Validate the implementation on 774k real ratings

Before the personal model orders a single digest, `rank.py` + `eval.py` get run against the released Scholar Inbox dataset ([github.com/avg-dev/scholar_inbox_datasets](https://github.com/avg-dev/scholar_inbox_datasets)): **774,092 binary ratings, 13,352 users, 303,413 arXiv papers, timestamps 2022-07 → 2025-02**, plus a 556k implicit-interaction file. Two runs:

1. **Reproduction check.** Under their protocol (F1/nDCG leave-one-out against 100 random negatives; balanced accuracy/AUC against explicit downvotes), our TF-IDF and embedding configurations should land in the neighborhood of their Table 2 and preserve its *ordering*. If our TF-IDF beats our GTE everywhere, the GTE port is buggy — this is the harness that catches it.
2. **Low-label curve.** Truncate each user's history to their first N ratings, sweep N ∈ {10, 20, 40, 80}, and plot metric-vs-N. This curve — not intuition — sets the label count at which Phase 1 activates, and predicts what recommendation quality is achievable in month one versus month six.

Practicalities: the dataset ships arXiv IDs only, so abstracts come from arXiv itself (metadata is CC0; a batched OAI-PMH harvest of ~300k abstracts is a few hundred requests — note Semantic Scholar cannot supply abstracts by API due to their Springer agreement). The dataset license is **CC BY-NC-ND 4.0**: downloaded at eval time, never committed to this repo, used for private non-commercial validation, no redistribution of derivatives.

### 7.2 Personal online monitoring (metrics.jsonl, rendered at stats.md)

- **Yesterday's answer sheet.** Each run, before ingesting today's ratings: score yesterday's newly-rated papers with the model that recommended them (reconstructable exactly, because `shown.jsonl` logs every slate with scores) and log AUC/hit-rate. This is a true temporal split — the model is always graded on ratings it hadn't seen.
- **Slot accounting.** Positives per slot type. If explore-slot positives go to zero, exploration is wasted; if exploit-slot positives dominate *and* topic entropy is collapsing, the exploit channel is too narrow. This is the instrumentation the earlier design conversation asked for, and it costs three lines of logging.
- **Topic-entropy trend.** Monthly Shannon entropy of the topic distribution (keyword buckets now, embedding clusters in Phase 2) of shown papers and of positively-rated papers. The methodology precedent is Nguyen et al. (WWW 2014), who measured longitudinal content-diversity drift in tag-genome space on MovieLens. The "healthy = drop-then-plateau, alarming = monotonic decline" reading is an **engineering heuristic**, not a published threshold — the published lesson is merely that this drift is real and measurable.
- **Coverage.** Fraction of the candidate stream ever shown; a digest that silently never surfaces a subtopic should at least know it.

The honest frame for all of §7.2: n=1 online metrics are monitoring, not science. The statistical weight lives in §7.1; the personal metrics exist to catch degradation and collapse, not to prove superiority.

## 8. What this design deliberately rejects

Each rejection is a claim about the literature, so each comes with its evidence.

**Bandit algorithms over papers (Thompson sampling, LinUCB, UCB variants).** The validated bandit settings all have *repeating arms*: LinUCB's canonical result (Li et al., WWW 2010 — 12.5% CTR lift) comes from Yahoo's front page, where each news article was served to thousands-to-millions of users and per-arm statistics accumulate; Chapelle & Li's Thompson-sampling validation (NIPS 2011) is the same shape. A paper in a daily digest is shown once and never again — per-arm posteriors are meaningless when no arm is ever pulled twice. The literature's closest relatives (mortal bandits, Chakrabarti et al. NIPS 2008; infinitely-many-armed bandits, Wang et al. NIPS 2008) are theory and simulation, not validated recommenders. Strip the per-arm machinery from a contextual bandit and what remains is a shared reward model over item features queried by an acquisition rule — which is *exactly* the supervised ranker plus active-learning slot this design already has, under its validated names.

**Exponential forgetting / discounted posteriors for preference drift.** Discounted and sliding-window UCB (Garivier & Moulines, ALT 2011) and discounted Thompson sampling (Raj & Kalyani 2017 — an unreviewed preprint) were validated on synthetic switching bandits; the applied non-stationary work (dLinUCB, SIGIR 2018; Zeng et al., KDD 2016) tracks *population-level* CTR drift over millions of events. Nothing published validates decay rates for one user's taste at one label/day, and a wrong decay rate silently destroys your only scarce resource — accumulated labels. Drift is handled instead by things with published support: retraining from scratch daily, time-split evaluation that would surface degradation (§7), and the pairwise-elicitation option (§5.4).

**DPP-based slate diversification.** Fast greedy DPP MAP inference (Chen et al., NeurIPS 2018) is real and production-validated — but its demonstrated advantage over pairwise penalties is at industrial scale (Hulu's A/B, millions of impressions); at 8–10 papers/day from ~100 candidates, MMR and DPP are both computationally trivial and no published result separates them. MMR wins on being debuggable by eye.

**Multi-interest user models (multiple preference centroids).** The worry is real for centroid scoring — the mean of "sim-to-real transfer" and "formal verification" points at a region where nothing exists, and cosine-against-the-mean retrieves mediocre matches for both. But the adopted model is not a centroid: it is a regularized hyperplane over an embedding space with the boundary pinned by 5,000 random negatives, and that is what Scholar Inbox deploys as a *single per-user model* across 13k users' full interest spread. Transparency note: an earlier reading of their paper suggested the user study explicitly discusses single-model multi-interest handling; this design's verification pass could not retrieve any such statement, so no claim is made either way. The operational position: run the validated single-model recipe, watch the slot logs for systematic misses on a secondary interest, and revisit only with that evidence in hand.

**The LLM as ranker.** The most tempting shortcut in this architecture, since Claude is already in the loop every morning: "just have the model read the abstracts and pick." Rejected because it has no published validation for personalized paper recommendation from explicit ratings, no calibrated score to log, no offline replay (you cannot re-run last month's slate decisions against a prompt that has since changed), and at n=1 its quality could never be measured against the alternative. The LLM's role is authorial and orchestral — summarize, explain, handle failure — on top of scores that a versioned script produced. If LLM ranking is ever worth testing, it enters as a logged, labeled slate slot with the same accounting as every other channel (§5), not as a replacement for the measurable core.

**A GitHub-Actions-only pipeline.** Not an algorithms rejection but an architecture one — argued in §2.1: the daily writeup is inherently LLM work, failure handling on a flaky upstream is agentic work, and Routines carry the GitHub auth that the feedback loop needs with zero secrets management. Actions keeps exactly one job (the Phase-3 dead-man switch), because that job must fire precisely when the routine infrastructure didn't.

## 9. Phased roadmap

**Phase 0 — scaffold (one session).** Repo layout above; `ingest.py` + digest generation with *no* personalization (chronological within category, HF-community signal if available); Pages enabled (`main:/docs`); rating links live; environment + routine armed. Ratings accumulate from day one — the most valuable thing Phase 0 ships is the label stream.

**Phase 1 — ranker on (days after the §6 onboarding batch, not weeks).** `rank.py` with TF-IDF features + logistic regression + random-negative sampling, exactly per §4; digest ordered by score; `eval.py` harness validated against the public Scholar Inbox dataset *before* the personal model goes live, with the low-label replay curve (§7.1) setting the activation threshold instead of intuition.

**Phase 2 — the full loop.** Embeddings (§4.2) if and only if the offline harness shows a gain over TF-IDF; active-learning slot; explore slot + re-rank (§5); `stats.md` dashboard.

**Phase 3 — hardening.** Topic-entropy monitoring with alerts in the digest itself; rating-drift handling (§5); dead-man switch (a trivial Actions workflow that opens an issue if no commit landed by 13:00 KST — the one job Actions keeps, because it must fire exactly when the routine *didn't*); optional instant-retrain HTTP trigger.

## 10. Bibliography

Every entry was re-verified against primary or publisher sources during this research pass (2026-08-11); ⚠ marks items that are preprints or partially unverifiable.

**Deployed systems (the backbone):**
- Flicke, M., Angrabeit, G., Iyengar, M., Protsenko, V., Shakun, I., Cicvaric, J., Kargi, B., He, H., Schuler, L., Scholz, L., Agnihotri, K., Cao, Y., Geiger, A. (2025). *Scholar Inbox: Personalized Paper Recommendations for Scientists.* ACL 2025 System Demonstrations, pp. 307–317. DOI 10.18653/v1/2025.acl-demo.30. [arXiv:2504.08385](https://arxiv.org/abs/2504.08385) · [dataset (CC BY-NC-ND 4.0)](https://github.com/avg-dev/scholar_inbox_datasets)
- Karpathy, A. *arxiv-sanity-lite.* [github.com/karpathy/arxiv-sanity-lite](https://github.com/karpathy/arxiv-sanity-lite) (MIT; TF-IDF 20k bigram features, `LinearSVC(class_weight='balanced', C=0.01)`, unlabeled-as-negatives); SVM-vs-kNN rationale: [knn_vs_svm.ipynb](https://github.com/karpathy/randomfun/blob/master/knn_vs_svm.ipynb)
- Kinney, R., et al. (2023). *The Semantic Scholar Open Data Platform.* [arXiv:2301.10140](https://arxiv.org/abs/2301.10140) ⚠ preprint · [Recommendations API](https://api.semanticscholar.org/api-docs/recommendations)

**Embeddings:**
- Cohan, A., Feldman, S., Beltagy, I., Downey, D., Weld, D. (2020). *SPECTER: Document-level Representation Learning using Citation-informed Transformers.* ACL 2020, pp. 2270–2282. [aclanthology.org/2020.acl-main.207](https://aclanthology.org/2020.acl-main.207/)
- Singh, A., D'Arcy, M., Cohan, A., Downey, D., Feldman, S. (2023). *SciRepEval: A Multi-Format Benchmark for Scientific Document Representations.* EMNLP 2023. [aclanthology.org/2023.emnlp-main.338](https://aclanthology.org/2023.emnlp-main.338/) (SPECTER2)
- Ostendorff, M., Rethmeier, N., Augenstein, I., Gipp, B., Rehm, G. (2022). *Neighborhood Contrastive Learning for Scientific Document Representations with Citation Embeddings.* EMNLP 2022, pp. 11670–11688. [aclanthology.org/2022.emnlp-main.802](https://aclanthology.org/2022.emnlp-main.802/) (SciNCL)
- Li, Z., Zhang, X., Zhang, Y., Long, D., Xie, P., Zhang, M. (2023). *Towards General Text Embeddings with Multi-stage Contrastive Learning.* [arXiv:2308.03281](https://arxiv.org/abs/2308.03281) ⚠ preprint, no peer-reviewed venue found (GTE)
- Medić, Z., Šnajder, J. (2022). *Large-scale Evaluation of Transformer-based Article Encoders on the Task of Citation Recommendation.* SDP @ COLING 2022. [aclanthology.org/2022.sdp-1.3](https://aclanthology.org/2022.sdp-1.3/) (BM25 "still very competitive")
- Ferdinands, G., et al. (2023). *Performance of active learning models for screening prioritization in systematic reviews.* Systematic Reviews 12, 100. DOI 10.1186/s13643-023-02257-7 (NB+TF-IDF best overall in the label-scarce regime)

**Surveys (why content-based):**
- Beel, J., Gipp, B., Langer, S., Breitinger, C. (2016). *Research-paper recommender systems: a literature survey.* Int. J. on Digital Libraries 17(4), 305–338. DOI 10.1007/s00799-015-0156-0
- Bai, X., Wang, M., Lee, I., Yang, Z., Kong, X., Xia, F. (2019). *Scientific Paper Recommendation: A Survey.* IEEE Access 7, 9324–9339. DOI 10.1109/ACCESS.2018.2890388
- Kreutz, C.K., Schenkel, R. (2022). *Scientific paper recommendation systems: a literature review of recent publications.* Int. J. on Digital Libraries 23, 335–369. DOI 10.1007/s00799-022-00339-w
- Ali, Z., et al. (2021). *An overview and evaluation of citation recommendation models.* Scientometrics 126, 4083–4119. DOI 10.1007/s11192-021-03909-y

**Slate construction:**
- Carbonell, J., Goldstein, J. (1998). *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries.* SIGIR '98, pp. 335–336
- Steck, H. (2018). *Calibrated Recommendations.* RecSys '18, pp. 154–162. DOI 10.1145/3240323.3240372
- Chen, L., Zhang, G., Zhou, H. (2018). *Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity.* NeurIPS 2018. [proceedings](https://proceedings.neurips.cc/paper/2018/hash/dbbf603ff0e99629dda5d75b6f75f966-Abstract.html) (rejected here; see §8)

**Active learning:**
- Lewis, D.D., Gale, W.A. (1994). *A Sequential Algorithm for Training Text Classifiers.* SIGIR '94, pp. 3–12
- Settles, B. (2009). *Active Learning Literature Survey.* UW–Madison CS TR 1648. [PDF](http://burrsettles.com/pub/settles.activelearning.pdf)

**Bandits & exploration (mostly rejected; see §8):**
- Li, L., Chu, W., Langford, J., Schapire, R.E. (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation.* WWW 2010, pp. 661–670. DOI 10.1145/1772690.1772758
- Chapelle, O., Li, L. (2011). *An Empirical Evaluation of Thompson Sampling.* NIPS 2011, pp. 2249–2257
- Garivier, A., Moulines, E. (2011). *On Upper-Confidence Bound Policies for Switching Bandit Problems.* ALT 2011, LNCS 6925, pp. 174–188. DOI 10.1007/978-3-642-24412-4_16
- Chakrabarti, D., Kumar, R., Radlinski, F., Upfal, E. (2008). *Mortal Multi-Armed Bandits.* NIPS 2008, pp. 273–280
- Wang, Y., Audibert, J.-Y., Munos, R. (2008). *Algorithms for Infinitely Many-Armed Bandits.* NIPS 2008, pp. 1729–1736
- Raj, V., Kalyani, S. (2017). *Taming Non-stationary Bandits: A Bayesian Approach.* [arXiv:1707.09727](https://arxiv.org/abs/1707.09727) ⚠ preprint, not peer-reviewed
- Wu, Q., Iyer, N., Wang, H. (2018). *Learning Contextual Bandits in a Non-stationary Environment.* SIGIR 2018, pp. 495–504 (dLinUCB)
- Zeng, C., Wang, Q., Mokhtari, S., Li, T. (2016). *Online Context-Aware Recommendation with Time Varying Multi-Armed Bandit.* KDD 2016. DOI 10.1145/2939672.2939878
- McInerney, J., et al. (2018). *Explore, Exploit, and Explain: Personalizing Explainable Recommendations with Bandits.* RecSys '18, pp. 31–39 (Spotify)
- Li, L., Chu, W., Langford, J., Wang, X. (2011). *Unbiased Offline Evaluation of Contextual-bandit-based News Article Recommendation Algorithms.* WSDM 2011. [arXiv:1003.5956](https://arxiv.org/abs/1003.5956)

**Preference measurement:**
- Thurstone, L.L. (1927). *A Law of Comparative Judgment.* Psychological Review 34, 273–286
- Bradley, R.A., Terry, M.E. (1952). *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons.* Biometrika 39(3/4), 324–345
- Carterette, B., Bennett, P.N., Chickering, D.M., Dumais, S.T. (2008). *Here or There: Preference Judgments for Relevance.* ECIR 2008, LNCS 4956
- Amatriain, X., Pujol, J.M., Oliver, N. (2009). *I Like It... I Like It Not: Evaluating User Ratings Noise in Recommender Systems.* UMAP 2009, LNCS 5535

**Filter bubbles & diversity:**
- Nguyen, T.T., Hui, P.-M., Harper, F.M., Terveen, L., Konstan, J.A. (2014). *Exploring the Filter Bubble: The Effect of Using Recommender Systems on Content Diversity.* WWW 2014, pp. 677–686. DOI 10.1145/2566486.2568012
- Portenoy, J., Radensky, M., West, J.D., Horvitz, E., Weld, D.S., Hope, T. (2022). *Bursting Scientific Filter Bubbles: Boosting Innovation via Novel Author Discovery.* CHI '22. DOI 10.1145/3491102.3501905 (Bridger; lab study, not deployed validation)
- Kotkov, D., Wang, S., Veijalainen, J. (2016). *A Survey of Serendipity in Recommender Systems.* Knowledge-Based Systems 111, 180–192. DOI 10.1016/j.knosys.2016.08.014
- Kaminskas, M., Bridge, D. (2016). *Diversity, Serendipity, Novelty, and Coverage: A Survey and Empirical Analysis of Beyond-Accuracy Objectives in Recommender Systems.* ACM TiiS 7(1). DOI 10.1145/2926720

**Platform documentation (all fetched/verified 2026-08-11):**
- Claude Code Routines: [code.claude.com/docs/en/routines](https://code.claude.com/docs/en/routines) · Cloud environments & default network allowlist: [code.claude.com/docs/en/cloud-environments](https://code.claude.com/docs/en/cloud-environments)
- arXiv API & terms: [info.arxiv.org/help/api](https://info.arxiv.org/help/api/basics.html) · announcement schedule: [availability.html](https://info.arxiv.org/help/availability.html) · category volumes: [submission stats](https://info.arxiv.org/about/reports/submission_category_by_year.html)
- Semantic Scholar API: [api.semanticscholar.org/api-docs](https://api.semanticscholar.org/api-docs/) · release notes: [allenai/s2-folks](https://github.com/allenai/s2-folks/blob/main/API_RELEASE_NOTES.md)
- GitHub issue-URL parameters: [docs.github.com — creating an issue from a URL query](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/creating-an-issue#creating-an-issue-from-a-url-query) · Pages limits: [docs.github.com — Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)
- Hugging Face daily papers (semi-stable): `GET https://huggingface.co/api/daily_papers`, wrapped by `HfApi.list_daily_papers()` ⚠ undocumented endpoint
