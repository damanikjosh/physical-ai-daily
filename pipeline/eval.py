#!/usr/bin/env python3
"""Offline validation harness for the ranker (design §7.1). Network required
for `fetch-dataset` (git) and `harvest` (arXiv API) — run inside the
physical-ai-daily cloud environment, or anywhere arXiv is reachable.

Validates pipeline/rank.py's port of the Scholar Inbox recommender against
their released dataset (774,092 binary ratings, CC BY-NC-ND — downloaded to
data/eval/, which is gitignored; never commit or redistribute it) before the
personal model is allowed to order a digest. Two protocols:

  reproduce  Sampled reimplementation of their evaluation: per-user models,
             (a) leave-one-out positives ranked against 100 random negatives
             (nDCG = 1/log2(1+rank), hit@10, hit@1), and
             (b) random 80/20 holdout scored against the user's explicit
             downvotes (AUC, balanced accuracy at a train-tuned threshold);
             a stricter temporal split is reported alongside as
             AUC_temporal/bal_acc_temporal (drift included — informative,
             not the gate). Published reference row for TF-IDF-10k:
             F1 83.60, nDCG 88.67, bal-acc 75.74, AUC 84.41 (their Table 2);
             hit@1 is our best-effort analog of their F1 (top-1-as-positive
             F1 equals hit@1 on a 1-positive pool), and F1_raw_0.5 shows the
             literal 0.5-threshold reading, which collapses by construction
             on a 1:100 pool. Negative pools default to uniform-random arXiv
             ids (`--negatives-source arxiv`) — sampling negatives from the
             *rated* papers instead (`rated`) makes them systematically hard
             (every one was interesting enough for someone to rate) and
             depresses all metrics; protocol-v1 did that, and its FAIL led
             to this correction. The check is *neighborhood and ordering*,
             not exact equality: the protocol reconstructs details (LOO
             count, pools, thresholds) their paper does not specify.
             `--variants tfidf,svd256` also runs TF-IDF compressed to 256
             dims (TruncatedSVD) — their table says sparse TF-IDF must beat
             its own PCA-256 variant; if ours doesn't, the port is buggy.

  curve      The low-label activation curve: truncate each user's history to
             the first N ratings (N in {10,20,40,80}), train, score the next
             30 ratings temporally. Reports AUC and precision@5 per N and a
             recommended min_positives (smallest N with mean AUC >= 0.70 — an
             engineering heuristic, stated as such). This number, not
             intuition, is what goes into ranker_config.json.

The dataset ships arXiv IDs only; abstracts come from the arXiv API
(metadata is CC0) in id_list batches of 100 at <=1 request/3s, cached and
resumable in data/eval/abstracts.jsonl. A sampled protocol (default 300
users) needs ~30-40k abstracts: ~20-25 minutes of polite harvesting.

Results are appended to data/metrics.jsonl ({"kind": "offline-eval", ...})
and printed as a table. Subcommands: fetch-dataset, harvest, reproduce,
curve, all.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import time as time_mod
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import ARXIV_API, REQUEST_GAP_S, http_get, parse_atom  # noqa: E402
from rank import group_weights, load_config, paper_text  # noqa: E402

DATASET_URL = "https://github.com/avg-dev/scholar_inbox_datasets"
REFERENCE = {"tfidf": {"F1": 83.60, "nDCG": 88.67, "bal_acc": 75.74, "AUC": 84.41},
             "svd256": {"F1": 81.03, "nDCG": 83.37, "bal_acc": 74.52, "AUC": 82.28}}


def eval_dir(repo_root):
    return repo_root / "data" / "eval"


def dataset_csv(repo_root):
    return eval_dir(repo_root) / "scholar_inbox_datasets" / "data" / "rated_papers.csv"


def cmd_fetch_dataset(repo_root):
    target = eval_dir(repo_root) / "scholar_inbox_datasets"
    if dataset_csv(repo_root).exists():
        return {"status": "already_present", "path": str(target)}
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", DATASET_URL, str(target)],
                   check=True, env={"GIT_LFS_SKIP_SMUDGE": "1", "PATH": "/usr/bin:/bin:/usr/local/bin"})
    return {"status": "cloned", "path": str(target)}


def load_ratings(repo_root):
    """user_id -> time-sorted list of (arxiv_id, rating:int, time:str)."""
    users = {}
    with dataset_csv(repo_root).open() as f:
        for r in csv.DictReader(f):
            users.setdefault(r["user_id"], []).append((r["arxiv_id"], int(r["rating"]), r["time"]))
    for hist in users.values():
        hist.sort(key=lambda t: t[2])
    return users


def random_arxiv_ids(n, rng):
    """Uniform-ish sample of plausible new-style arXiv ids (2015-01 .. 2026-06).

    Sequence numbers are drawn under a conservative per-era cap; ids that
    don't resolve are simply dropped at harvest time, so callers oversample.
    This approximates 'random papers from the whole of arXiv' — the soft
    negatives the published system trains and evaluates against — rather
    than random *rated* papers, which are systematically hard.
    """
    ids = []
    for _ in range(n):
        y = int(rng.integers(15, 27))
        m = int(rng.integers(1, 13))
        if (y, m) > (26, 6):
            continue
        cap = 9000 if y < 17 else (15000 if y < 21 else 22000)
        ids.append(f"{y:02d}{m:02d}.{int(rng.integers(1, cap)):05d}")
    return sorted(set(ids))


def tuned_threshold(y_true, s):
    """Balanced-accuracy-maximizing threshold chosen on TRAIN scores only."""
    import numpy as np
    y_true = np.asarray(y_true)
    ths = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 49)))
    best, best_t = -1.0, 0.5
    for t in ths:
        pred = s >= t
        pos_mask, neg_mask = y_true == 1, y_true == 0
        tpr = float(pred[pos_mask].mean()) if pos_mask.any() else 0.0
        tnr = float((~pred[neg_mask]).mean()) if neg_mask.any() else 0.0
        ba = (tpr + tnr) / 2
        if ba > best:
            best, best_t = ba, float(t)
    return best_t


def sample_users(users, n_users, min_pos, min_neg, rng):
    """Deterministic stratified sample: qualifying users sorted by history
    size, evenly spaced picks across that ordering (covers the spectrum)."""
    qual = [(uid, len(h)) for uid, h in users.items()
            if sum(1 for _, r, _ in h if r == 1) >= min_pos
            and sum(1 for _, r, _ in h if r == -1) >= min_neg]
    qual.sort(key=lambda t: (t[1], t[0]))
    if len(qual) <= n_users:
        return [uid for uid, _ in qual]
    idx = [round(i * (len(qual) - 1) / (n_users - 1)) for i in range(n_users)]
    return [qual[i][0] for i in sorted(set(idx))]


def needed_ids(users, sampled, pool_size, rng, source="arxiv"):
    """Returns (all ids to harvest, the negative-pool ids)."""
    user_ids = set()
    for uid in sampled:
        user_ids.update(pid for pid, _, _ in users[uid])
    if source == "arxiv":
        pool = random_arxiv_ids(int(pool_size * 1.6), rng)  # oversample for unresolvable ids
    else:
        all_ids = sorted({pid for h in users.values() for pid, _, _ in h})
        picks = rng.choice(len(all_ids), size=min(pool_size, len(all_ids)), replace=False)
        pool = [all_ids[i] for i in picks]
    return sorted(user_ids | set(pool)), pool


def cmd_harvest(repo_root, ids, cache_path):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if cache_path.exists():
        with cache_path.open() as f:
            for line in f:
                if line.strip():
                    have.add(json.loads(line)["arxiv_id"])
    todo = [pid for pid in ids if pid not in have]
    print(f"[harvest] {len(have)} cached, {len(todo)} to fetch "
          f"(~{len(todo) // 100 * REQUEST_GAP_S / 60:.0f} min)", file=sys.stderr)
    with cache_path.open("a") as out:
        for i in range(0, len(todo), 100):
            batch = todo[i:i + 100]
            if i:
                time_mod.sleep(REQUEST_GAP_S)
            data = http_get(f"{ARXIV_API}?id_list={','.join(batch)}&max_results=100")
            got = {p["arxiv_id"]: p for p in parse_atom(data)}
            for pid in batch:
                p = got.get(pid)
                out.write(json.dumps({"arxiv_id": pid,
                                      "title": p["title"] if p else None,
                                      "abstract": p["abstract"] if p else None},
                                     ensure_ascii=False) + "\n")
            if (i // 100) % 10 == 0:
                print(f"[harvest] {i + len(batch)}/{len(todo)}", file=sys.stderr)
    return {"status": "ok", "cached_total": len(have) + len(todo)}


def load_texts(cache_path):
    texts = {}
    with cache_path.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("abstract"):
                    texts[r["arxiv_id"]] = paper_text(r)
    return texts


def fit_lr(X, y, w, C):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
    clf.fit(X, y, sample_weight=w)
    return clf


def train_user(Xrows, pos_rows, neg_rows, rand_rows, cfg):
    import numpy as np
    rows = pos_rows + neg_rows + rand_rows
    y = np.array([1] * len(pos_rows) + [0] * (len(neg_rows) + len(rand_rows)))
    w = group_weights(len(pos_rows), len(neg_rows), len(rand_rows), cfg["V"], cfg["S"])
    return fit_lr(Xrows[rows], y, w, cfg["C"])


def run_protocols(repo_root, args, protocols):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    cfg = load_config(args.config or repo_root / "pipeline" / "ranker_config.json")
    rng = np.random.default_rng(0)
    users = load_ratings(repo_root)
    sampled = sample_users(users, args.users, args.min_pos, args.min_neg, rng)
    cache = eval_dir(repo_root) / "abstracts.jsonl"
    ids, pool_ids = needed_ids(users, sampled, args.negative_pool, rng, args.negatives_source)
    if not args.skip_harvest:
        cmd_harvest(repo_root, ids, cache)
    texts = load_texts(cache)
    print(f"[eval] {len(sampled)} users sampled, {len(texts)} abstracts available", file=sys.stderr)

    from sklearn.feature_extraction.text import TfidfVectorizer
    corpus_ids = sorted(texts)
    vec = TfidfVectorizer(max_features=cfg["max_features"], ngram_range=(1, cfg["ngram_max"]),
                          min_df=cfg["min_df"], sublinear_tf=cfg["sublinear_tf"], stop_words="english")
    X = vec.fit_transform(texts[pid] for pid in corpus_ids)
    row = {pid: i for i, pid in enumerate(corpus_ids)}
    variants = {"tfidf": X}
    if "svd256" in args.variants:
        from sklearn.decomposition import TruncatedSVD
        variants["svd256"] = TruncatedSVD(n_components=256, random_state=0).fit_transform(X)

    pool_rows = np.array(sorted(row[pid] for pid in pool_ids if pid in row))
    if len(pool_rows) < 500:
        print(f"[eval] WARNING: negative pool resolved to only {len(pool_rows)} papers", file=sys.stderr)
    print(f"[eval] negative pool: {len(pool_rows)} papers ({args.negatives_source})", file=sys.stderr)
    results = {}

    def user_hist(uid):
        hist = [(pid, r) for pid, r, _ in users[uid] if pid in row]
        pos = [row[pid] for pid, r in hist if r == 1]
        neg = [row[pid] for pid, r in hist if r == -1]
        return hist, pos, neg

    def split_metrics(Xv, hist, outside, order):
        """Train on 80% of a user's explicit ratings (given order), score the
        rest against their explicit negatives. Returns (AUC, tuned bal-acc,
        bal-acc at raw 0.5) or None."""
        cut = max(1, int(0.8 * len(hist)))
        tr = [hist[i] for i in order[:cut]]; te = [hist[i] for i in order[cut:]]
        tr_pos = [row[p] for p, r in tr if r == 1]; tr_neg = [row[p] for p, r in tr if r == -1]
        te_pos = [row[p] for p, r in te if r == 1]; te_neg = [row[p] for p, r in te if r == -1]
        if not (tr_pos and te_pos and te_neg):
            return None
        rand = list(rng.choice(outside, size=min(args.random_negatives, len(outside)), replace=False))
        clf = train_user(Xv, tr_pos, tr_neg, rand, cfg)
        s_tr = clf.predict_proba(Xv[tr_pos + tr_neg])[:, 1]
        th = tuned_threshold([1] * len(tr_pos) + [0] * len(tr_neg), s_tr)
        y_true = [1] * len(te_pos) + [0] * len(te_neg)
        s = clf.predict_proba(Xv[te_pos + te_neg])[:, 1]
        return (roc_auc_score(y_true, s),
                balanced_accuracy_score(y_true, s >= th),
                balanced_accuracy_score(y_true, s >= 0.5))

    if "reproduce" in protocols:
        for name, Xv in variants.items():
            ndcg, hit10, hit1 = [], [], []
            aucs, baccs, baccs_raw, aucs_t, baccs_t = [], [], [], [], []
            tp = fp = fn = 0
            for uid in sampled:
                hist, pos, neg = user_hist(uid)
                if len(pos) < args.min_pos or len(neg) < args.min_neg:
                    continue
                mine = set(pos) | set(neg)
                outside = pool_rows[~np.isin(pool_rows, list(mine))]
                if len(outside) < 20:
                    continue
                # (a) LOO vs 100 random negatives
                holdouts = list(rng.choice(pos, size=min(args.loo_per_user, len(pos)), replace=False))
                for h in holdouts:
                    tr_pos = [p for p in pos if p != h]
                    rand = list(rng.choice(outside, size=min(args.random_negatives, len(outside)), replace=False))
                    clf = train_user(Xv, tr_pos, neg, rand, cfg)
                    negs100 = rng.choice(outside, size=min(100, len(outside)), replace=False)
                    cand = np.concatenate([[h], negs100])
                    scores = clf.predict_proba(Xv[cand])[:, 1]
                    rank = 1 + int((scores > scores[0]).sum())
                    ndcg.append(1.0 / math.log2(1 + rank))
                    hit10.append(1.0 if rank <= 10 else 0.0)
                    hit1.append(1.0 if rank == 1 else 0.0)
                    pred = scores >= 0.5
                    tp += int(pred[0]); fn += int(not pred[0]); fp += int(pred[1:].sum())
                # (b) random 80/20 holdout vs explicit negatives (gate metric),
                #     plus the stricter temporal split for the record
                m = split_metrics(Xv, hist, outside, list(rng.permutation(len(hist))))
                if m:
                    aucs.append(m[0]); baccs.append(m[1]); baccs_raw.append(m[2])
                mt = split_metrics(Xv, hist, outside, list(range(len(hist))))
                if mt:
                    aucs_t.append(mt[0]); baccs_t.append(mt[1])
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            results[f"reproduce/{name}"] = {
                "nDCG": round(100 * float(np.mean(ndcg)), 2), "hit@10": round(100 * float(np.mean(hit10)), 2),
                "hit@1": round(100 * float(np.mean(hit1)), 2),
                "F1_raw_0.5": round(100 * (2 * prec * rec / (prec + rec) if prec + rec else 0.0), 2),
                "AUC": round(100 * float(np.mean(aucs)), 2), "bal_acc": round(100 * float(np.mean(baccs)), 2),
                "bal_acc_0.5": round(100 * float(np.mean(baccs_raw)), 2),
                "AUC_temporal": round(100 * float(np.mean(aucs_t)), 2),
                "bal_acc_temporal": round(100 * float(np.mean(baccs_t)), 2),
                "n_loo": len(ndcg), "n_users_split": len(aucs), "reference": REFERENCE.get(name),
            }

    if "curve" in protocols:
        Xv = variants["tfidf"]
        curve = {}
        for N in (10, 20, 40, 80):
            aucs, p5s = [], []
            for uid in sampled:
                hist, _, _ = user_hist(uid)
                if len(hist) < N + 10:
                    continue
                tr, te = hist[:N], hist[N:N + 30]
                tr_pos = [row[p] for p, r in tr if r == 1]; tr_neg = [row[p] for p, r in tr if r == -1]
                te_pos = [row[p] for p, r in te if r == 1]; te_neg = [row[p] for p, r in te if r == -1]
                if not tr_pos or not te_pos or not te_neg:
                    continue
                mine = set(row[p] for p, _ in hist)
                outside = pool_rows[~np.isin(pool_rows, list(mine))]
                rand = list(rng.choice(outside, size=min(args.random_negatives, len(outside)), replace=False))
                clf = train_user(Xv, tr_pos, tr_neg, rand, cfg)
                cand = te_pos + te_neg
                y_true = np.array([1] * len(te_pos) + [0] * len(te_neg))
                s = clf.predict_proba(Xv[cand])[:, 1]
                aucs.append(roc_auc_score(y_true, s))
                top5 = np.argsort(-s)[:5]
                p5s.append(float(y_true[top5].mean()))
            if aucs:
                curve[N] = {"AUC": round(100 * float(np.mean(aucs)), 2),
                            "prec@5": round(100 * float(np.mean(p5s)), 2), "n_users": len(aucs)}
        rec_n = next((N for N in sorted(curve) if curve[N]["AUC"] >= 70.0), None)
        results["curve"] = {"by_n": curve, "recommended_min_positives": rec_n,
                            "heuristic": "smallest N with mean AUC >= 0.70"}
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fetch-dataset", "harvest", "reproduce", "curve", "all"])
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--config", type=Path, help="ranker config (default: pipeline/ranker_config.json)")
    ap.add_argument("--users", type=int, default=300, help="sampled users (default 300)")
    ap.add_argument("--min-pos", type=int, default=10)
    ap.add_argument("--min-neg", type=int, default=5)
    ap.add_argument("--loo-per-user", type=int, default=10)
    ap.add_argument("--random-negatives", type=int, default=2000,
                    help="random negatives per training fit during eval (rank.py uses 5000; reduced for fit count)")
    ap.add_argument("--negative-pool", type=int, default=15000, help="global negative pool to harvest")
    ap.add_argument("--variants", default="tfidf,svd256", help="comma list: tfidf,svd256")
    ap.add_argument("--negatives-source", choices=["arxiv", "rated"], default="arxiv",
                    help="negative pool: uniform-random arXiv ids (default; matches the published "
                         "system's soft negatives) or random rated papers (systematically hard)")
    ap.add_argument("--skip-harvest", action="store_true", help="use only the existing abstracts cache")
    ap.add_argument("--metrics-out", type=Path, help="default: data/metrics.jsonl")
    args = ap.parse_args()
    args.variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    repo_root = args.repo_root

    if args.command == "fetch-dataset":
        print(json.dumps(cmd_fetch_dataset(repo_root)))
        return 0
    if not dataset_csv(repo_root).exists():
        if args.command == "all":
            cmd_fetch_dataset(repo_root)
        else:
            print(json.dumps({"status": "error", "reason": "dataset missing — run fetch-dataset first"}))
            return 2

    if args.command == "harvest":
        import numpy as np
        rng = np.random.default_rng(0)
        users = load_ratings(repo_root)
        sampled = sample_users(users, args.users, args.min_pos, args.min_neg, rng)
        ids, _ = needed_ids(users, sampled, args.negative_pool, rng, args.negatives_source)
        print(json.dumps(cmd_harvest(repo_root, ids, eval_dir(repo_root) / "abstracts.jsonl")))
        return 0

    protocols = ["reproduce", "curve"] if args.command == "all" else [args.command]
    results = run_protocols(repo_root, args, protocols)

    metrics_path = args.metrics_out or repo_root / "data" / "metrics.jsonl"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with metrics_path.open("a") as f:
        for key, val in results.items():
            f.write(json.dumps({"ts": ts, "kind": "offline-eval", "protocol": key,
                                "users": args.users, **({"result": val})}) + "\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
