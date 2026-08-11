#!/usr/bin/env python3
"""Train the personal ranker and score today's candidates (design §4).

The model is a faithful-behavior port of Scholar Inbox's recommender
(Flicke et al., ACL 2025): per-user logistic regression over sparse TF-IDF
(10k features, title + " [SEP] " + abstract), trained on explicit 👍/👎
ratings plus seed positives, with 5,000 random unrated papers as weak
negatives "to better regularize the decision boundary". Retrained from
scratch on every run — at this scale that is seconds of CPU.

Weighted-BCE port (documented deviation, validated by eval.py §7.1):
the paper's exact closed-form C/V/S sample-weight formula was not
retrievable, so the three weight groups are exposed directly as sklearn
sample weights —
    positives:          1.0 each
    explicit negatives: V * S each
    random negatives:   (1 - V) * S * n_pos / n_random each
so V trades explicit-negative mass against random-negative mass and S
scales total negative mass, reproducing the sensitivity directions their
paper reports (V up -> explicit-negative specificity up; S up -> recall
traded for specificity). C is sklearn's inverse regularization strength.

Activation gate: pipeline/ranker_config.json. Until "activated" is true
AND the labeled positives reach "min_positives", this script reports
status "inactive" and writes no scores; select.py then falls back to the
Phase 0 ordering. The gate is flipped only by the §7.1 validation
workflow, never by a routine run.

Determinism: random-negative sampling is seeded from (config seed, date),
so a run is exactly reconstructable from the repo state — which is what
makes §7.2's "yesterday's answer sheet" metric possible.

Output: data/scores_today.json (gitignored) —
  {"date", "status": "scored", "diagnostics": {...}, "scores": {arxiv_id: p}}
plus a JSON summary on stdout. Exit 0 for both "scored" and "inactive".
"""

import argparse
import json
import re
import sys
import zlib
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Seoul")


def load_config(path):
    cfg = json.loads(path.read_text())
    cfg.pop("_comment", None)
    return cfg


def load_papers(repo_root):
    papers = {}
    for shard in sorted((repo_root / "data" / "papers").glob("*.jsonl")):
        with shard.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    p = json.loads(line)
                    papers[p["arxiv_id"]] = p
    return papers


def load_labels(repo_root):
    """Latest explicit rating per arxiv_id (by ts), plus seed positives.

    Explicit ratings take precedence over seed membership.
    Returns (positives, explicit_negatives) as sets of arxiv_ids.
    """
    latest = {}
    ratings_path = repo_root / "data" / "ratings.jsonl"
    if ratings_path.exists():
        with ratings_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                prev = latest.get(r["arxiv_id"])
                if prev is None or r.get("ts", "") >= prev.get("ts", ""):
                    latest[r["arxiv_id"]] = r
    pos = {pid for pid, r in latest.items() if r["rating"] == 1}
    neg = {pid for pid, r in latest.items() if r["rating"] == -1}

    seeds_path = repo_root / "data" / "seed_positives.txt"
    if seeds_path.exists():
        for line in seeds_path.read_text().splitlines():
            line = re.sub(r"v\d+$", "", line.strip())  # store keys are versionless
            if line and not line.startswith("#") and line not in neg:
                pos.add(line)
    return pos, neg


def paper_text(p):
    return f"{p.get('title', '')} [SEP] {p.get('abstract', '')}"


def group_weights(n_pos, n_neg, n_rand, V, S):
    """The C/V/S port's sample-weight mapping (see module docstring).

    Shared with eval.py — the harness must train exactly like production:
    positives 1.0 each; explicit negatives V*S each; random negatives
    (1-V)*S*n_pos/n_rand each (total random mass scales with n_pos).
    """
    import numpy as np
    parts = [np.full(n_pos, 1.0), np.full(n_neg, V * S)]
    if n_rand:
        parts.append(np.full(n_rand, (1 - V) * S * max(n_pos, 1) / n_rand))
    return np.concatenate(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="digest date YYYY-MM-DD (default: today in Asia/Seoul)")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--config", type=Path, help="ranker config (default: pipeline/ranker_config.json)")
    ap.add_argument("--out", type=Path, help="scores output (default: data/scores_today.json)")
    args = ap.parse_args()

    date = args.date or datetime.now(TZ).strftime("%Y-%m-%d")
    cfg_path = args.config or (args.repo_root / "pipeline" / "ranker_config.json")
    out_path = args.out or (args.repo_root / "data" / "scores_today.json")

    def inactive(reason, **extra):
        print(json.dumps({"date": date, "status": "inactive", "reason": reason, **extra}))
        return 0

    if not cfg_path.exists():
        return inactive("no ranker config")
    cfg = load_config(cfg_path)
    if not cfg.get("activated"):
        return inactive("ranker not activated: run the design §7.1 validation before flipping ranker_config.json")

    papers = load_papers(args.repo_root)
    pos_ids, neg_ids = load_labels(args.repo_root)
    pos_ids_known = sorted(pid for pid in pos_ids if pid in papers)
    neg_ids_known = sorted(pid for pid in neg_ids if pid in papers)
    missing = (len(pos_ids) - len(pos_ids_known)) + (len(neg_ids) - len(neg_ids_known))
    if missing:
        print(f"[rank] {missing} labeled ids lack stored text — ingest them first "
              f"(python3 pipeline/ingest.py --ids-file data/seed_positives.txt)", file=sys.stderr)

    if len(pos_ids_known) < cfg["min_positives"]:
        return inactive("cold start: not enough positives",
                        positives=len(pos_ids_known), min_positives=cfg["min_positives"])

    candidates = sorted(pid for pid, p in papers.items()
                        if p.get("first_seen") == date and p.get("source") != "seed")
    if not candidates:
        return inactive("no candidates for date", positives=len(pos_ids_known))

    # Heavy imports only on the active path, so the inactive path needs no ML stack.
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    all_ids = sorted(papers)
    vec = TfidfVectorizer(max_features=cfg["max_features"], ngram_range=(1, cfg["ngram_max"]),
                          min_df=cfg["min_df"], sublinear_tf=cfg["sublinear_tf"], stop_words="english")
    X = vec.fit_transform(paper_text(papers[pid]) for pid in all_ids)
    row = {pid: i for i, pid in enumerate(all_ids)}

    labeled = set(pos_ids_known) | set(neg_ids_known)
    unlabeled = [pid for pid in all_ids if pid not in labeled]
    rng = np.random.default_rng(zlib.crc32(f"{cfg['seed']}:{date}".encode()))
    n_rand = min(cfg["random_negatives"], len(unlabeled))
    rand_ids = [unlabeled[i] for i in rng.choice(len(unlabeled), size=n_rand, replace=False)] if n_rand else []

    n_pos, n_neg = len(pos_ids_known), len(neg_ids_known)
    train_ids = pos_ids_known + neg_ids_known + rand_ids
    y = np.array([1] * n_pos + [0] * (n_neg + n_rand))
    w = group_weights(n_pos, n_neg, n_rand, cfg["V"], cfg["S"])
    Xtr = X[[row[pid] for pid in train_ids]]

    clf = LogisticRegression(C=cfg["C"], max_iter=2000, solver="liblinear")
    clf.fit(Xtr, y, sample_weight=w)

    Xc = X[[row[pid] for pid in candidates]]
    probs = clf.predict_proba(Xc)[:, 1]
    scores = {pid: round(float(p), 4) for pid, p in zip(candidates, probs)}

    names = vec.get_feature_names_out()
    coef = clf.coef_[0]
    order = np.argsort(coef)
    diagnostics = {
        "n_pos": n_pos, "n_explicit_neg": n_neg, "n_random_neg": n_rand,
        "n_features": int(X.shape[1]), "n_corpus": len(all_ids),
        "top_positive_terms": [names[i] for i in order[-10:][::-1]],
        "top_negative_terms": [names[i] for i in order[:10]],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"date": date, "status": "scored",
                                    "diagnostics": diagnostics, "scores": scores}, indent=1))
    print(json.dumps({"date": date, "status": "scored", "candidates": len(candidates),
                      "out": str(out_path.relative_to(args.repo_root)) if out_path.is_relative_to(args.repo_root) else str(out_path),
                      **{k: diagnostics[k] for k in ("n_pos", "n_explicit_neg", "n_random_neg")}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
