"""LoRA SFT on tool-call conversations (output of commerce_data/build_sft.py).

One training example per assistant turn: the prompt is the chat template applied to the conversation
so far with the generation prompt in non-thinking mode (exactly what the student sees at inference),
the target is that turn's tool call followed by <|im_end|>. Loss is on the target tokens only.

  python training/sft_lora.py --config configs/sft/qwen3-4b_mpf_sft_v1.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ASSISTANT_HEAD = "<|im_start|>assistant\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def turn_examples(tok, messages, tools):
    """Yield (prompt_text, target_text) for every assistant turn."""
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prompt = tok.apply_chat_template(messages[:i], tools=tools, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        full = tok.apply_chat_template(messages[:i + 1], tools=tools, tokenize=False,
                                       add_generation_prompt=False, enable_thinking=False)
        tail = full[full.rindex(ASSISTANT_HEAD) + len(ASSISTANT_HEAD):]
        if tail.startswith(EMPTY_THINK):
            tail = tail[len(EMPTY_THINK):]
        yield prompt, tail.rstrip("\n"), m.get("no_loss") or []     # target ends with <|im_end|>


def encode(tok, rows, tools, max_len):
    out, skipped = [], 0
    for r in rows:
        for prompt, target, no_loss in turn_examples(tok, r["messages"], tools):
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            pieces = [(target, True)]                    # split the target around spans excluded from the loss
            for span in no_loss:
                pieces = [q for text, learn in pieces for q in (
                    [(text, learn)] if not learn or span not in text else
                    [(text[:text.index(span)], True), (span, False), (text[text.index(span) + len(span):], True)])]
            t, lab = [], []
            for text, learn in pieces:
                ids = tok(text, add_special_tokens=False)["input_ids"] if text else []
                t += ids
                lab += ids if learn else [-100] * len(ids)
            if len(p) + len(t) > max_len:
                skipped += 1
                continue
            out.append((p, t, lab))
    return out, skipped


def batches(examples, max_tokens, shuffle, rng):
    """Length-bucketed batches bounded by padded token count."""
    idx = sorted(range(len(examples)), key=lambda i: len(examples[i][0]) + len(examples[i][1]))
    bs, cur, longest = [], [], 0
    for i in idx:
        n = len(examples[i][0]) + len(examples[i][1])
        if cur and max(longest, n) * (len(cur) + 1) > max_tokens:
            bs.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        bs.append(cur)
    if shuffle:
        rng.shuffle(bs)
    return bs


def collate(examples, ids, pad_id, device):
    n = max(len(examples[i][0]) + len(examples[i][1]) for i in ids)
    x = torch.full((len(ids), n), pad_id, dtype=torch.long)
    y = torch.full((len(ids), n), -100, dtype=torch.long)
    att = torch.zeros((len(ids), n), dtype=torch.long)
    for k, i in enumerate(ids):
        p, t = examples[i][0], examples[i][1]
        lab = examples[i][2] if len(examples[i]) > 2 else t          # labels; -100 where not learned
        x[k, :len(p) + len(t)] = torch.tensor(p + t)
        y[k, len(p):len(p) + len(t)] = torch.tensor(lab)
        att[k, :len(p) + len(t)] = 1
    return x.to(device), att.to(device), y.to(device)


def target_loss(model, x, att, y):
    """Cross-entropy on target positions only. The vocabulary projection is applied to those positions
    alone, so memory does not scale with prompt length x vocabulary size."""
    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = base.model(input_ids=x, attention_mask=att).last_hidden_state
        pos = y[:, 1:] != -100                       # position t predicts token t+1
        logits = base.lm_head(h[:, :-1][pos])
    return torch.nn.functional.cross_entropy(logits.float(), y[:, 1:][pos])


@torch.no_grad()
def evaluate(model, examples, bs, pad_id, device):
    model.eval()
    loss_sum, tok_sum = 0.0, 0
    for ids in bs:
        x, att, y = collate(examples, ids, pad_id, device)
        loss = target_loss(model, x, att, y)
        n = int((y != -100).sum())
        loss_sum += float(loss) * n
        tok_sum += n
    model.train()
    return loss_sum / max(tok_sum, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if cfg.get("disable_cudnn_sdp"):          # one run failed twice at the same step inside the cuDNN attention kernel
        torch.backends.cuda.enable_cudnn_sdp(False)
    rng = random.Random(cfg["seed"])
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "w")

    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))
    tools = json.loads(Path(cfg["tools"]).read_text())
    load = lambda p: [json.loads(l) for l in open(p)]
    train, sk1 = encode(tok, load(cfg["train"]), tools, cfg["max_len"])
    val, sk2 = encode(tok, load(cfg["val"]), tools, cfg["max_len"])
    lens = sorted(len(e[0]) + len(e[1]) for e in train)
    print(f"train token lengths: median {lens[len(lens) // 2]}, max {lens[-1]}, "
          f"target tokens {sum(len(e[1]) for e in train)}, of which learned {sum(sum(v != -100 for v in e[2]) for e in train)}", flush=True)
    print(f"train examples {len(train)} (skipped {sk1}), val examples {len(val)} (skipped {sk2})", flush=True)

    device = "cuda"
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg.get("revision"),
                                                 torch_dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))

    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    val_bs = batches(val, cfg["max_batch_tokens"], False, rng)
    steps_per_epoch = len(batches(train, cfg["max_batch_tokens"], False, rng))
    total = steps_per_epoch * cfg["epochs"]
    warmup = max(1, int(cfg.get("warmup_ratio", 0.05) * total))
    sched = lambda s: min(1.0, (s + 1) / warmup) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    step, t0 = 0, time.time()
    rec = {"step": 0, "val_loss": round(evaluate(model, val, val_bs, pad, device), 4)}
    print(rec, flush=True)
    log.write(json.dumps(rec) + "\n")
    for epoch in range(cfg["epochs"]):
        for ids in batches(train, cfg["max_batch_tokens"], True, rng):
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * sched(step)
            x, att, y = collate(train, ids, pad, device)
            loss = target_loss(model, x, att, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % cfg.get("log_every", 20) == 0:
                rec = {"step": step, "epoch": epoch, "loss": round(float(loss), 4),
                       "lr": opt.param_groups[0]["lr"], "minutes": round((time.time() - t0) / 60, 1)}
                print(rec, flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
        rec = {"step": step, "epoch": epoch, "val_loss": round(evaluate(model, val, val_bs, pad, device), 4)}
        print(rec, flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        model.save_pretrained(out / f"epoch{epoch + 1}")
    model.save_pretrained(out / "final")
    tok.save_pretrained(out / "final")
    (out / "config.json.used").write_text(json.dumps(cfg, indent=2) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
