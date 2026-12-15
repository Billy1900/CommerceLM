"""Zero-shot ESCI evaluation of a chat model served behind an OpenAI-compatible endpoint.

Tasks (US locale, official test split, fixed random sample of whole queries):
  Task 1  ranking            nDCG with gains E=1.0, S=0.1, C=0.01, I=0.0 (paper section 3.1),
                             sampled from small_version test queries
  Task 2  4-class E/S/C/I    micro-F1 (= accuracy) and macro-F1, sampled from large_version test
  Task 3  substitute or not  micro-F1 and macro-F1, derived from the same predictions as Task 2

The model labels each (query, product) pair; ranking sorts a query's products by predicted label.
Products with the same predicted label are ordered by product_id (a fixed, label-blind rule), so
the nDCG here is a floor for what a scoring model could reach. `--dry-run` skips the model and
predicts "E" for everything, which gives the majority-class reference on the same sample.

Differences from the official baselines: those are fine-tuned on the training split and scored
on the full test set with trec_eval/Terrier; this is zero-shot on a sample. Not comparable as
a leaderboard number; it measures the raw model.
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

LABELS = ["E", "S", "C", "I"]
GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
SYSTEM = (
    "You judge how well a product matches a shopping search query. Answer with one letter only.\n"
    "E (Exact): the product is relevant and satisfies every specification in the query.\n"
    "S (Substitute): the product is somewhat relevant; it fails some aspect of the query but can be "
    "used as a functional substitute.\n"
    "C (Complement): the product does not fulfil the query but could be used together with an exact match.\n"
    "I (Irrelevant): the product is irrelevant, or fails a central aspect of the query.")


def user_prompt(r) -> str:
    def clip(x, n):
        return "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)[:n]
    return (f"Query: {r.query}\nProduct title: {clip(r.product_title, 400)}\n"
            f"Brand: {clip(r.product_brand, 80)}\nColor: {clip(r.product_color, 80)}\n"
            f"Bullet points: {clip(r.product_bullet_point, 600)}\nAnswer (E, S, C or I):")


def parse_label(text: str) -> str | None:
    text = (text or "").split("</think>")[-1].strip().upper()
    for ch in text:
        if ch in LABELS:
            return ch
        if ch.isalpha():
            return None
    return None


def f1_scores(gold: list[str], pred: list[str], classes: list[str]) -> dict:
    per = {}
    for c in classes:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        per[c] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    micro = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    return {"micro_f1": round(micro, 4), "macro_f1": round(sum(per.values()) / len(classes), 4),
            "per_class_f1": {c: round(v, 4) for c, v in per.items()}}


def ndcg(gains_in_ranked_order: list[float]) -> float:
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains_in_ranked_order))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(gains_in_ranked_order, reverse=True)))
    return dcg / idcg if idcg > 0 else 0.0


def mean_ndcg(df: pd.DataFrame, pred_col: str) -> float:
    vals = []
    for _, g in df.groupby("query_id"):
        g = g.assign(_s=g[pred_col].map(lambda x: GAIN.get(x, 0.0))).sort_values(
            ["_s", "product_id"], ascending=[False, True])
        vals.append(ndcg([GAIN[x] for x in g.esci_label]))
    return round(sum(vals) / len(vals), 4)


def sample_queries(ex: pd.DataFrame, version: str, n: int, seed: int) -> pd.DataFrame:
    pool = ex[(ex[version] == 1) & (ex.split == "test") & (ex.product_locale == "us")]
    qids = pd.Series(sorted(pool.query_id.unique())).sample(n=n, random_state=seed)
    return pool[pool.query_id.isin(set(qids))]


def predict(df: pd.DataFrame, cfg: dict) -> tuple[list, Counter]:
    usage = Counter()

    def one(r):
        payload = {**cfg["generation"], "messages": [{"role": "system", "content": SYSTEM},
                                                     {"role": "user", "content": user_prompt(r)}]}
        req = urllib.request.Request(cfg["base_url"].rstrip("/") + "/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {cfg.get('api_key', 'none')}"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            out = json.loads(resp.read())
        for k in ("prompt_tokens", "completion_tokens"):
            usage[k] += (out.get("usage") or {}).get(k, 0) or 0
        return parse_label(out["choices"][0]["message"].get("content"))

    with ThreadPoolExecutor(cfg.get("concurrency", 32)) as ex:
        return list(ex.map(one, df.itertuples(index=False))), usage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="no model: predict E for every pair")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    d = Path(cfg["data_dir"])
    ex = pd.read_parquet(d / "shopping_queries_dataset_examples.parquet")
    prod = pd.read_parquet(d / "shopping_queries_dataset_products.parquet")
    prod = prod[prod.product_locale == "us"]
    report = {"config": cfg, "dry_run": a.dry_run}
    rows_out = []
    for name, version in (("task1_sample", "small_version"), ("task23_sample", "large_version")):
        df = sample_queries(ex, version, cfg["n_queries"], cfg["seed"]).merge(
            prod, how="left", on=["product_locale", "product_id"])
        if a.dry_run:
            preds, usage = ["E"] * len(df), Counter()
        else:
            preds, usage = predict(df, cfg)
        df = df.assign(pred=[p or "I" for p in preds], parsed=[p is not None for p in preds])
        gold, pred = list(df.esci_label), list(df.pred)
        block = {"n_queries": int(df.query_id.nunique()), "n_pairs": len(df),
                 "gold_distribution": {k: round(v, 4) for k, v in df.esci_label.value_counts(normalize=True).items()},
                 "pred_distribution": {k: round(v, 4) for k, v in df.pred.value_counts(normalize=True).items()},
                 "unparsed_rate": round(1 - df.parsed.mean(), 4), "usage": dict(usage)}
        if version == "small_version":
            block["task1_ndcg"] = mean_ndcg(df, "pred")
            block["task1_ndcg_product_id_order"] = mean_ndcg(df.assign(c="E"), "c")
        else:
            block["task2"] = f1_scores(gold, pred, LABELS)
            block["task3"] = f1_scores(["S" if g == "S" else "N" for g in gold],
                                       ["S" if p == "S" else "N" for p in pred], ["S", "N"])
            block["confusion_gold_to_pred"] = {g: dict(Counter(p for gg, p in zip(gold, pred) if gg == g))
                                               for g in LABELS}
        report[name] = block
        rows_out.append(df[["example_id", "query_id", "product_id", "esci_label", "pred", "parsed"]].assign(sample=name))
    out = Path(cfg["out"] + ("_dryrun" if a.dry_run else ""))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows_out).to_json(out.with_suffix(".predictions.jsonl"), orient="records", lines=True)
    out.with_suffix(".summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
