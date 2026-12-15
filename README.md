# CommerceLM

Verifier-guided post-training of a small open model (Qwen3-4B) into a merchant-side business agent.
Specification: `Agents_e_commercial.md`. Every number below, with its configuration, is in
`reports/stage1_report.md` (section numbers are given in brackets).

The first task is the **Merchant Product Finder (MPF)**: given a merchant's request ("up to 5 yoga mats
under $30 with material TPE, best sellers first"), the agent calls four tools (product search, product
details, sales metrics, creator metrics) and submits an ordered list of product ids with the
observations that support each one. A deterministic verifier scores it; **strict success** means the
exact ordered list plus valid evidence.

## Trained model

| | |
|---|---|
| Hugging Face | https://huggingface.co/HenryLa/CommerceLM-MPF-Qwen3-4B-LoRA (public) |
| What it is | LoRA adapter for `Qwen/Qwen3-4B`: the "control + plan before the first tool call" row of the table below (format v7, `configs/sft/qwen3-4b_mpf_control_v2.json`) |
| Scores | 96.8% / 95.5% / 96.4% strict success on eval_v1 / smoke / eval_v2 |
| In the model repository | adapter weights, tokenizer and chat template, the tool schema `mpf_tools_v1.json`, a model card with the system prompt, the vLLM command and the request settings used in evaluation |

It needs the MPF tools to run: build a snapshot and use `evaluation/run_mpf_agent.py` from this
repository (see Reproduce). The other adapters of the report (earlier formats, seeds, hold-outs, RL
checkpoints) are not published.

## Result in one figure and one table

![Strict success on eval_v1 after each step, and the gap to the teacher](docs/progress.svg)

The figure shows eval_v1 only (`python scripts/make_progress_figure.py` redraws it); the table adds the
other two evaluation sets.

Strict success, greedy decoding. `eval_v1` and `eval_v2` are 500-task held-out sets on snapshots never
used in training (half of the instructions paraphrased); `smoke` is the first 200-task set.

| Model | eval_v1 | smoke | eval_v2 |
|---|---|---|---|
| Qwen3-4B, no thinking | - | 0.5% | - |
| Qwen3-4B, thinking | 21.6% | 26.0% | - |
| SFT v1: teacher tool calls only | 42.0% | 48.0% | - |
| SFT v4: + written filter-and-rank working | 81.2% | 81.0% | 78.8% |
| SFT v6: + pairwise check and named fix of the ranking | 89.4% | 87.5% | 84.2% |
| v6 + 3x training tasks on 3 snapshots (self-distilled, seed 0) | 94.2% | 96.5% | 93.0% |
| same, teacher rollouts instead of self-samples (control) | 97.6% | 94.5% | 93.2% |
| control + plan before the first tool call | 96.8% | 95.5% | 96.4% |
| control + paraphrased training instructions | 96.8% | 94.0% | 97.0% |
| Codex gpt-6-astra (teacher and reference) | 99.8% | 99.5% | 99.8% |

Scope of these numbers: task types present in the training data, with new products, new wording and one
new category. A capability removed from training is not acquired (see step 12). One training seed per
row; three seeds of the self-distilled model span 94.2% to 96.2% on eval_v1.

## What we did, in order, and why

1. **Review of public benchmarks and baselines** [1-3]. ESCI and ShoppingBench were reviewed and
   reproduced with Qwen3-4B to learn what an open 4B model can do before any training and whether the
   published numbers can be trusted as a yardstick. ShoppingBench product and voucher intents
   reproduced; shop did not. *Decision:* stop external reproduction and work on our own task, because
   it has a deterministic oracle and theirs does not.

2. **A minimal CommerceGym for MPF** [5-6]. Synthetic point-in-time snapshot, answer-first task
   generator, SQL oracle, tools, verifier. *Why:* post-training guided by a verifier needs a verifier
   that cannot be wrong, so the answer is computed first and the instruction is written from it.

3. **Baselines and a frontier reference** [3.1, 4]. Qwen3-4B: 0.5% without thinking, about 26% with.
   A prompt that spells out the procedure raised correct lists to 51% but not strict success. Codex
   gpt-6-astra: 99.5%. *Why:* to separate "does not know the procedure" from "cannot execute it", and to
   confirm the tasks are solvable and a teacher exists.

4. **SFT on teacher rollouts** [8a]. 1,043 Codex rollouts, LoRA, loss on the assistant turns: 48%.
   *Why:* the cheapest way to transfer the procedure. The model learned the tool sequence but not the
   filtering and ranking, which the teacher does silently.

5. **Write the working down** [8b-8d]. The final turn now contains the conditions, one check line per
   candidate, the kept list and the ranking, generated from the teacher's observations (formats v2 to
   v4): 81%. *Why:* a 4B model cannot filter and sort 30 products in one forward pass; explicit
   intermediate text turns it into many small steps. Error localisation after each version chose the
   next format (v3, ranking only the top-k, was worse and was dropped).

6. **RL with the verifier reward, then voting** [8e-8f]. GRPO from v4 gave no gain (81.8%, p = 0.79).
   Majority voting over 8 samples equals greedy, while at least one of 8 is correct on 90% of tasks.
   *Why:* RL was the planned second stage. *What we learned:* the remaining errors are systematic (the
   most frequent answer is the wrong one), so more sampling of the same policy does not help; the
   format of the working had to change.

7. **A ranking that checks and repairs itself** [8g-8h]. Most v4 errors were swaps of neighbours with
   close values in long lists. v5 adds a line that compares every adjacent pair; v6 adds a "Fix: swap A
   and B" line after a failed check. Deliberately flawed first rankings are in the training text but
   excluded from the loss. 89%. *Why:* the model compares two numbers reliably, and adjacent pairs in
   order imply the whole list is in order.

8. **Verifier-filtered self-distillation** [8i-8j]. Sample the model 8 times on 1,724 new training
   tasks, keep one rollout per task that the verifier accepts, retrain: 94%. *Why:* voting cannot use a
   correct answer that is in the minority; a verifier can.

9. **Checks on our own conclusions** [8k]. A control with teacher rollouts on the same tasks does as
   well or better, so the gain of step 8 comes from more tasks on more snapshots, not from the verifier
   filter. A second evaluation set, built after all formats were designed, confirms the ordering of
   the models (each 1 to 5 points lower). Three training seeds: 94.2% to 96.2%. *Why:* step 8 changed
   three things at once, the first evaluation set had been used to design the formats, and every
   result had one seed.

10. **The paraphrase failure** [8l]. On reworded instructions the model sometimes never looked up
    attributes and wrote "ok" for values it had not seen (MPF-01: 86% paraphrased against 98%
    templated). Two fixes, each removing it: a plan in the first turn (conditions, ranking rule, tools
    to use), or paraphrasing half of the training instructions. About 96% to 97% on eval_v2.

11. **Grounding of the working** [8m]. `evaluation/faithfulness.py` checks every cited value against
    the tool results of the episode. *Why:* the verifier checks the answer and the evidence ids, not
    the working. Strict success does not imply a grounded working; self-distilled models are less
    grounded (93%) than teacher-trained ones (97% to 99%); the plan-first format is the most grounded.

12. **Does it transfer to task types absent from training?** [8n] Train without one capability, test
    on it. A tool never used in training is not used at test time (1% and 18% against 96% and 98%;
    below the untuned model). A new condition on a known tool: 78%. Tool errors never seen: 81%.
    *Why:* formats v2 to v7 are written from the task specification, so the model may have learned four
    procedures rather than a method.

13. **Two attempts to raise the partial transfer, both negative** [8o]. Format v8 (explicit
    comparisons, source observations on every line) did not help the unseen condition and halved the
    unseen-error case; renumbering observation ids in training did not help either. The model
    attributes data by call order, which is indistinguishable from the right rule in error-free data.
    *Decision (2026-12-14):* stop here. Post-training is effective for the task types it is trained on
    and can lower performance on others; coverage of tools, conditions and error cases in the training
    tasks is a requirement.

## Known limits

- Synthetic data from one generator; all snapshots share its structure (384 products, the same
  attribute vocabulary). No real catalogue has been tested.
- Evaluation paraphrases and the paraphrased training instructions of step 10 come from the same model
  and prompt.
- eval_v2 has been used to compare several models (never to design a format).
- The verifier does not check the working (step 11).
- Formats v5 and later roughly double the generated tokens per episode compared with v4.

## Layout

| Path | Contents |
|---|---|
| `commerce_gym/` | Snapshot, metric definitions, tools, episode loop, SQL oracle, verifier, RL reward, reference policy |
| `commerce_data/` | Task generator, evaluation-set builder, Codex paraphraser, SFT data builder (working formats v2 to v8), observation-id augmentation |
| `evaluation/` | Agent runner (OpenAI-compatible endpoint), Codex CLI runner and its MCP tool server, grounding check, hold-out reports |
| `training/` | LoRA SFT, sampler and rollout utilities, GRPO loop, self-distillation sampler |
| `benchmarks/esci/` | Zero-shot ESCI evaluation |
| `configs/` | One JSON file per run (`mpf/` evaluation, `sft/` training, `rl/` sampling and GRPO) |
| `scripts/` | Snapshot build; `gpu02/` serving, training and evaluation pipelines; `local/` Codex rollouts |
| `tests/` | 60 tests: oracle, boundaries, point-in-time, verifier, leakage, generator, data builders, grounding |
| `reports/stage1_report.md` | All configurations, results, assumptions and decisions |
| `data/`, `results/`, `third_party/` | Local only; data manifests are tracked |

## Reproduce

```bash
export PYTHONPATH=.
python scripts/build_snapshot.py
python -m commerce_data.generate_tasks --snapshot data/snapshots/synth_us_20261001_v1.sqlite \
    --out data/tasks/mpf_smoke_v1 --n 200 --seed 1
uv run --with pytest python -m pytest -q

# training data from teacher rollouts, in a given working format
python -m commerce_data.build_sft --working v7 --rollouts <rollouts.jsonl> --tasks <tasks_hidden.jsonl> --out data/sft/<name>
# train, serve and evaluate one adapter (needs a GPU, vLLM, torch, peft)
TAG=<name> NAME=<served-name> GPU=0 PORT=8311 bash scripts/gpu02/pipeline_sft_eval.sh
# evaluate the published adapter on the 200 smoke tasks built above: download, serve, run the agent
hf download HenryLa/CommerceLM-MPF-Qwen3-4B-LoRA --local-dir adapters/mpf-control-v2
vllm serve Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --dtype bfloat16 \
    --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
    --enable-lora --max-lora-rank 64 --port 8318 \
    --lora-modules mpf-control-v2=$PWD/adapters/mpf-control-v2
python -m evaluation.run_mpf_agent --config configs/mpf/qwen3-4b_control_v2_greedy.json
# grounding of an evaluation run
python -m evaluation.faithfulness results/mpf_eval_v1/<run>.jsonl
```

Teacher rollouts and paraphrases need the Codex CLI with a logged-in account
(`evaluation/run_mpf_codex.py`, `commerce_data/paraphrase_codex.py`). Model: `Qwen/Qwen3-4B`, revision
`1cfa9a7208912126459214e8b04321603b3df60c`.
