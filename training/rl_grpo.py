"""GRPO-style policy gradient on MPF with the verifier reward (commerce_gym/rewards.py).

One iteration:
  1. pick tasks (half uniform, half from tasks with a long answer), sample G rollouts each from the
     current adapter through vLLM (training/rollout.py keeps the exact sampled text of every turn);
  2. reward every rollout, normalise within the task's group: A = (r - mean) / (std + eps), clipped;
     groups with no reward spread give no gradient and are skipped;
  3. minimise sum_tokens A * (-log p(token)) / n_tokens over the sampled turns, a few optimiser steps;
  4. save the adapter and hot-load it into vLLM under a new name.
Every `eval_every` iterations the adapter is scored greedily on held-out validation tasks.

  python -m training.rl_grpo --config configs/rl/grpo_v1.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from commerce_gym.rewards import REWARD_ID, rl_reward
from training.rollout import Pool, Renderer, completions, group_stats, sample
from training.sft_lora import batches, collate


def post(base_url: str, path: str, payload: dict):
    req = urllib.request.Request(base_url.rstrip("/") + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def advantages(records: list[dict], binary: bool, eps: float, clip: float) -> tuple[list[tuple[dict, float]], dict]:
    groups: dict[str, list[dict]] = {}
    for r in records:
        if r["metrics"] is not None:
            groups.setdefault(r["task_id"], []).append(r)
    out, used = [], 0
    for rs in groups.values():
        rew = [rl_reward(r["metrics"], binary) for r in rs]
        mean = sum(rew) / len(rew)
        std = (sum((x - mean) ** 2 for x in rew) / len(rew)) ** 0.5
        if std < 1e-6:
            continue
        used += 1
        for r, x in zip(rs, rew):
            out.append((r, max(-clip, min(clip, (x - mean) / (std + eps)))))
    return out, {"groups": len(groups), "groups_used": used}


def weighted_loss(model, x, att, y, w):
    """sum over target tokens of w_row * (-log p) / number of target tokens."""
    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = base.model(input_ids=x, attention_mask=att).last_hidden_state
        pos = y[:, 1:] != -100
        logits = base.lm_head(h[:, :-1][pos])
    nll = torch.nn.functional.cross_entropy(logits.float(), y[:, 1:][pos], reduction="none")
    row = torch.arange(x.shape[0], device=x.device)[:, None].expand_as(pos)[pos]
    return (nll * w[row]).sum() / nll.numel(), float(nll.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "rl_log.jsonl", "a")

    def emit(rec):
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))
    render = Renderer(tok, json.loads(Path(cfg["tools"]).read_text()))
    pool = Pool(cfg["train_tasks"] + cfg["val_tasks"], cfg["snapshots"])
    by_file = {}
    for key in ("train_tasks", "val_tasks"):
        ids = []
        for f in cfg[key]:
            for line in open(f):
                d = json.loads(line)
                if key == "train_tasks" or d["split"] in cfg.get("val_splits", ["val"]):
                    ids.append(d["task_id"])
        by_file[key] = sorted(ids)
    train_ids, val_ids = by_file["train_tasks"], by_file["val_tasks"][: cfg.get("val_limit") or None]
    hard = [t for t in train_ids if len(pool.tasks[t].expected_product_ids) >= cfg.get("hard_min_answer", 3)]
    complete = completions(cfg["base_url"])

    device = "cuda"
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg.get("revision"),
                                                 torch_dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, cfg["init_adapter"], is_trainable=True)
    model.train()                       # gradient checkpointing is only active in training mode
    for mod in model.modules():         # no dropout: the update should score the policy that sampled
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    name = cfg["init_adapter_name"]                       # already loaded in the server

    def evaluate(it):
        gen = {"model": name, "temperature": 0, "max_tokens": cfg["max_tokens"]}
        recs = sample(pool, [(t, 0) for t in val_ids], render, complete, gen, cfg["concurrency"])
        s = group_stats(recs)
        emit({"iter": it, "val": {k: s[k] for k in ("tasks", "pass_at_1", "mean_reward", "mean_gen_tokens",
                                                      "mean_evidence_per_product", "final_turn_has_working",
                                                      "endpoint_errors", "outcomes_of_failures")}})
        return s["pass_at_1"]

    best = (evaluate(0), 0)
    for it in range(1, cfg["iterations"] + 1):
        t0 = time.time()
        n = cfg["tasks_per_iter"]
        picked = rng.sample(train_ids, n - n // 2) + rng.sample(hard, n // 2)
        gen = {"model": name, "temperature": cfg["temperature"], "top_p": 1.0, "max_tokens": cfg["max_tokens"],
               "seed": cfg["seed"] * 100000 + it}
        recs = sample(pool, [(t, k) for t in dict.fromkeys(picked) for k in range(cfg["group_size"])],
                      render, complete, gen, cfg["concurrency"])
        stats = group_stats(recs)
        adv, ginfo = advantages(recs, cfg.get("binary_reward", False), cfg.get("adv_eps", 0.05),
                                cfg.get("adv_clip", 3.0))
        t_sample = time.time() - t0

        examples, weights = [], []
        for r, a_ in adv:
            for turn in r["turns"]:
                p = tok(turn["prompt"], add_special_tokens=False)["input_ids"]
                t = tok(turn["target"], add_special_tokens=False)["input_ids"]
                if t and len(p) + len(t) <= cfg["max_len"]:
                    examples.append((p, t))
                    weights.append(a_)
        bs = batches(examples, cfg["max_batch_tokens"], True, rng)
        accum = max(1, -(-len(bs) // cfg["steps_per_iter"]))
        losses, nlls, steps = [], [], 0
        opt.zero_grad(set_to_none=True)
        for j, ids in enumerate(bs):
            x, att, y = collate(examples, ids, pad, device)
            w = torch.tensor([weights[i] for i in ids], device=device)
            loss, nll = weighted_loss(model, x, att, y, w)
            (loss / accum).backward()
            losses.append(float(loss))
            nlls.append(nll)
            if (j + 1) % accum == 0 or j + 1 == len(bs):
                torch.nn.utils.clip_grad_norm_(params, cfg.get("grad_clip", 1.0))
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps += 1
        if steps:
            ck = out / f"iter{it:03d}"
            model.save_pretrained(ck)
            new = f"{cfg['adapter_prefix']}-it{it:03d}"
            post(cfg["base_url"], "/load_lora_adapter", {"lora_name": new, "lora_path": str(ck.resolve())})
            if name != cfg["init_adapter_name"]:
                post(cfg["base_url"], "/unload_lora_adapter", {"lora_name": name})
            name = new
        emit({"iter": it, "reward_id": REWARD_ID, "adapter": name,
              "sample": {k: stats[k] for k in ("tasks", "episodes", "pass_at_1", "pass_at_G", "mean_reward",
                                                "groups_with_reward_variance", "mean_gen_tokens",
                                                "mean_evidence_per_product", "final_turn_has_working",
                                                "endpoint_errors")},
              **ginfo, "examples": len(examples), "minibatches": len(bs), "optimizer_steps": steps,
              "mean_weighted_loss": round(sum(losses) / max(len(losses), 1), 5),
              "mean_nll": round(sum(nlls) / max(len(nlls), 1), 5),
              "seconds_sampling": round(t_sample), "seconds_total": round(time.time() - t0)})
        if it % cfg["eval_every"] == 0 or it == cfg["iterations"]:
            score = evaluate(it)
            if score > best[0]:
                best = (score, it)
            emit({"iter": it, "best_val": best[0], "best_iter": best[1]})
        # keep disk use bounded: drop adapters that are neither evaluated nor current
        for old in sorted(out.glob("iter*")):
            k = int(old.name[4:])
            if k != it and k % cfg["eval_every"] != 0:
                for f in old.iterdir():
                    f.unlink()
                old.rmdir()
    (out / "done.json").write_text(json.dumps({"best_val": best[0], "best_iter": best[1], "config": cfg}, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
