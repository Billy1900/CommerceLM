# Stage 1 report: benchmark review, baseline plan, and the minimal CommerceGym for MPF

Date: 2026-12-09. Specification: `Agents_e_commerce.md` (file on disk: `Agents_e_commercial.md`), v0.1.

## 0. Status

| Stage-1 item | Status |
|---|---|
| Review ESCI and ShoppingBench (data, licence, environment, metrics, reported results) | Done (sections 1-2) |
| Reproduce baselines with Qwen3-4B | **Done** for what can be run: MPF in both modes (3.1), ESCI (3.2), ShoppingBench product / shop / voucher (3.3). Product and voucher match the paper; shop comes out lower. Knowledge intent not run (needs a paid web-search key) |
| Capability gaps and failure patterns of the original model | Measured on MPF (section 4). First ShoppingBench failure pattern in 3.3; a per-episode analysis of those rollouts is not done yet |
| Minimal CommerceGym for MPF: design | Done (section 5) |
| Task generator, deterministic oracle, tool interfaces, verifier | Done (section 6); the repository has 60 tests |
| Data generation and training (started 2026-12-10 on the project owner's instruction) | SFT v1 to v8, GRPO, voting, self-distillation, controls, grounding and capability hold-outs: sections 8a to 8o. The README gives the order and the reason for each step |

Everything in this report labelled "reported" comes from a paper or README, not from our runs.

## 1. Amazon ESCI (Shopping Queries Dataset)

- Repository: `amazon-science/esci-data`, commit `7916cdf6ab75a462e77f20ab40428a10923998d5` (2024-10-07).
- Licence: Apache-2.0 (`LICENSE`, and the README states the project is Apache-2.0). No separate data
  licence is given. Commercial use should still be cleared by legal review before relying on it.
- Data (checked locally with pandas): 2,621,288 judgements, 130,652 queries, 1,814,924 product rows.
  US test split: 425,762 judgements / 22,458 queries (large version), 181,701 / 8,956 (small version).
  Label share, large version: E 65.16%, S 21.91%, C 2.89%, I 10.04%; small version: E 43.78%, S 34.30%,
  C 5.15%, I 16.76%. These match the README. The paper (arXiv 2206.06588) prints slightly different
  totals (for example 2,621,738) and a 70/15/15 split with a private test set that is not in the repository.
- Tasks and metrics: Task 1 ranking, nDCG with gains E 1.0, S 0.1, C 0.01, I 0.0; Task 2 four-class,
  micro-F1; Task 3 substitute or not, micro-F1. The repository scores Task 1 with Terrier 5.5 / trec_eval.
- Reported baselines. README: Task 1 nDCG 0.83; Task 2 macro/micro F1 0.23/0.62; Task 3 0.44/0.76.
  Paper Table 4 (public test, US column): BM25 nDCG 0.675, fine-tuned cross-encoder 0.857, frozen-BERT MLP
  Task 2 micro-F1 0.685, Task 3 micro-F1 0.795.
- Finding (measured here, no model involved): on a 300-query US test sample, predicting "E" for every pair
  gives Task 2 micro-F1 0.646 and macro-F1 0.196; predicting "not substitute" gives Task 3 micro-F1 0.783
  and macro-F1 0.439. On the whole US large test set the majority class is 65.1%. So the published
  frozen-BERT classifiers are close to the trivial predictor, and **micro-F1 on ESCI is dominated by the
  class prior: macro-F1 and per-class F1 have to be reported alongside it.** A label-blind product order
  already scores nDCG 0.74 on the Task 1 sample, so nDCG has a high floor too.
- Fit for this project: atomic relevance only (T04-T06, T18). Shopper queries, no merchant metrics, no tools.

## 2. ShoppingBench

- Repository: `yjwjy/ShoppingBench`, commit `204dfba767cf849fe33535e42293e8973fb017ea` (2026-11-02).
  Paper: arXiv 2508.04266, version read: v4 (18 Jun 2026).
- Licence: Apache-2.0 for the repository. The corpus is 2.7M product records "sourced from Lazada.com"
  (prices in PHP); neither the paper nor the repository gives data-usage terms for them. **Treat the
  corpus as research-only until rights are confirmed; do not train a commercial model on it.**
  The repository also vendors LLaMA-Factory and verl (their own licences apply).
- What is in the repository: test instructions only, 250 product + 250 shop + 250 voucher + 150 web = 900;
  the product corpus (`resources/documents.jsonl.gz`, 1.47 GB, about 4.8 GB unpacked); the sandbox
  (Pyserini 1.0.0 BM25 index, Flask server on port 5631); rollout and evaluation scripts.
  **Not in the repository:** the 2,410 training instructions, the 5,552 SFT step samples, the RL parquet
  files and any trained checkpoint. The SFT and SFT+RL rows cannot be reproduced from the release.
- Environment: tools `find_product` (BM25, 10 per page, 5 pages, price/service/shop filters, sort),
  `view_product_information`, `recommend_product`, `terminate`, plus `web_search`. The agent uses a
  text protocol (`<think>`, `<tool_call>` JSON array, `<response>`), not native tool calling; the whole
  history is re-sent in one user message; `MAX_STEPS = 30`.
- Metrics (`src/agent/run_evaluate.py`, `rewards/orm.py`): per product, a rule score = matched /
  total over title (cosine similarity of Qwen3-Embedding-0.6B >= 0.5), price range, services, and
  SKU/attribute pairs; an exact product-ID hit scores 1. Success: product intent rule = 1; shop intent
  rule = 1 and all products from one shop; voucher intent rule = 1 and total within budget after the
  voucher. Only the first recommended ID is scored for the product intent. The paper's overall ASR is
  the mean weighted by test-set size (250/150/250/250), not the mean of the four intents.
- Reported results (paper Table 1, ASR %; not ours):

  | Model | Product | Knowledge | Shop | Voucher | Overall |
  |---|---:|---:|---:|---:|---:|
  | Qwen3-4B | 36.4 | 18.7 | 8.8 | 8.4 | 18.0 |
  | Qwen3-8B | 40.0 | 22.7 | 13.6 | 11.2 | 21.8 |
  | GPT-4.1 | 59.6 | 62.0 | 46.4 | 30.4 | 48.2 |
  | SFT Qwen3-4B | 55.6 | 52.7 | 39.2 | 30.4 | 43.6 |
  | SFT+RL Qwen3-4B | 60.8 | 46.7 | 53.2 | 33.2 | 48.7 |

  This confirms the figures carried in the specification (18.0 / 43.6 / 48.7 / 48.2), 2,410 training
  instructions, 5,552 step samples and 8 x A100-80G. Training as reported: SFT 5 epochs, LR 5e-5, cutoff
  20,480 tokens, about 2 h; GRPO LR 1e-6, batch 128, 4 samples per prompt, temperature 0.2, 16,384-token
  context, about 9 h. LoRA or full fine-tuning is not stated.
- **The RL reward is a reference-action reward, not a task reward.** Paper: format reward plus a tool
  reward that matches the predicted tool name, parameters and values against the teacher's step. Code
  agrees: `src/rl/preprocess.py` makes each sample one step with the teacher output as ground truth,
  scored by `verl/utils/reward_score/shoppingbench_toolrl.py`. No environment rollout happens during RL.
  This is the "B6" condition of the specification; ShoppingBench has no "B7" (environment-level) result.
- Things that will affect a reproduction:
  1. The shipped Qwen3-4B config has no `base_url` (a hosted API was used), sets `temperature: 0` with
     thinking on, and passes `extra_body.enable_thinking`. The Qwen3-4B model card warns against greedy
     decoding in thinking mode, and vLLM takes the switch as `chat_template_kwargs`. How Qwen3-4B was
     served, the evaluation temperature and the maximum steps are not stated in the paper.
  2. Knowledge intent: `run_rollout.py` drops `web_search` unless `task == "knowledge"`, but the shipped
     config uses `task: "web"`; it also needs a paid Serper key. Left out of the first run.
  3. The paper describes six tools including a discount/budget calculator; `python_execute.py` exists but
     is not in the released tool list.
  4. `run.sh` rewrites tracked config files with `sed` and `git checkout`; our script calls the Python
     entry points with its own config files instead.
  5. The paper's own error analysis of GPT-4.1 includes a "metric issue" category (label matching too
     strict, e.g. "high waist" vs "high"), so part of the ASR gap is scorer noise.
  6. The paper calls GPT-4.1 the best agent in the text while Table 1 has SFT+RL 0.5 points higher.
- Qwen3-4B (model card): Apache-2.0, 4.0B parameters, 32,768-token native context, thinking mode on by
  default; recommended sampling temperature 0.6 / top-p 0.95 / top-k 20 (thinking) and 0.7 / 0.8 / 20
  (non-thinking); transformers >= 4.51.0, vLLM >= 0.8.5. `Qwen3-4B-Instruct-2507` also exists
  (non-thinking only, 262,144-token context); the paper used `Qwen3-4B`, so that is the baseline here.

## 3. Baseline reproduction

Setup actually used (GPU02, `~/shop_RL`): H100 80GB, driver 580.173.02, Python 3.12.3, vLLM 0.35.0,
torch 2.14.0+cu130, transformers 5.25.1; `Qwen/Qwen3-4B` revision `1cfa9a7208912126459214e8b04321603b3df60c`,
bfloat16, `--max-model-len 32768 --seed 0 --enable-auto-tool-choice --tool-call-parser hermes
--reasoning-parser qwen3`, on one shared GPU. `VLLM_USE_FLASHINFER_SAMPLER=0` was needed: the FlashInfer
sampling kernel failed to compile with the machine's CUDA compiler. The served commands are in
`~/shop_RL/serve.sh` and `~/shop_RL/pipeline.sh` on GPU02.

| Run | Config | Status |
|---|---|---|
| MPF 200 smoke tasks, non-thinking (temperature 0.7, top-p 0.8, 2,048 max tokens) | `configs/mpf/qwen3-4b_nothink.json` | Done |
| MPF 200 smoke tasks, thinking (temperature 0.6, top-p 0.95, 8,192 max tokens) | `configs/mpf/qwen3-4b_think.json` | Done |
| ESCI Tasks 1-3, zero-shot, 300 + 300 US test queries, seed 0, non-thinking | `configs/esci/qwen3-4b_nothink.json` | Done |
| ShoppingBench product / shop / voucher (750 tasks), `asshipped` then `modelcard` | `scripts/gpu02/run_shoppingbench.sh` | Done (750 tasks x 2 variants) |

ShoppingBench is served by a second model instance without a reasoning parser, so the benchmark's own
parser sees the raw `<think>` text. Its knowledge intent is not run (section 2).

### 3.1 MPF results (measured, one run each, one sampling seed)

| | Non-thinking | Thinking |
|---|---:|---:|
| Strict success, all 200 | **0.5%** (1/200; 95% CI 0-1.5%) | **25.0%** (50/200; 95% CI 19-31%) |
| Correct list, ignoring evidence | 0.5% | 39.0% |
| MPF-01 attribute (50) | 2% | 14% |
| MPF-02 metric (50) | 0% | 32% |
| MPF-04 multi-source (70) | 0% | 31% |
| MPF-06 with injected failures (30) | 0% | 17% |
| Mean shaped reward | 0.35 | 0.74 |
| Mean tool calls (budget 12) | 3.1 | 3.1 |
| Completion tokens per episode | 478 | 7,886 |
| Median seconds per episode | 2.2 | 56 |

References on the same tasks: always submitting an empty list scores 8% (16/200); the scripted reference
policy that reads the hidden spec scores 100%. Confidence intervals are bootstrap over tasks only. By split,
thinking mode: train 26%, val 24%, test_id 21%, OOD category 31%, OOD template 20%; these splits are small
(16-25 tasks) and no training has happened, so the differences are noise. Records and summaries:
`results/mpf/` (local copy, not in git).

Repeats and prompt ablation (Qwen3-4B, thinking, 200 tasks each, measured 2026-12-09; sampling seed set in
the request, environment seed unchanged):

| Run | Strict success | Correct list | Mean recall | Mean evidence score | Tool calls | Episodes that paginate | Episodes using a keyword |
|---|---:|---:|---:|---:|---:|---:|---:|
| First run (no request seed) | 25.0% | 39.0% | - | - | 3.09 | - | - |
| Seed 1 | 26.0% | 39.0% | 0.67 | 0.53 | 3.06 | 27 | 111 |
| Seed 2 | 25.5% | 36.5% | - | - | 3.06 | - | - |
| Seed 3 | 26.5% | 38.5% | - | - | 3.13 | - | - |
| Seed 1 + procedure in the system prompt | 22.0% (CI 16.5-27.5%) | **51.5%** | 0.77 | 0.43 | 3.69 | 98 | 1 |
| Codex `gpt-6-astra` (reference) | 99.5% | 100% | 1.00 | 0.99 | 4.04 | 158 | 0 |

The baseline is stable across seeds (25.0-26.5%; mean of the four runs 25.8%). Stating the procedure
(`configs/mpf/qwen3-4b_think_procedure_s1.json`) changes behaviour: keyword filters almost disappear and
pagination rises from 27 to 98 episodes, and the correct-list rate rises by 12.5 points. Strict success does
not rise (22.0% against 26.0%; paired on tasks: 22 lost, 14 gained), because evidence citation gets worse:
59 episodes end with the correct list and incomplete evidence, against 26 without the procedure. So the model
can follow a stated retrieval procedure in part, still paginates in only half of the episodes, and loses
track of which observation supports which product once more observations are in context. One prompt
wording and one seed; not a tuned prompt.

Frontier reference (B2), measured 2026-12-09: Codex CLI agent with `gpt-6-astra`, reasoning effort medium,
on the same 200 tasks, tools served over MCP (`evaluation/run_mpf_codex.py`, `evaluation/mpf_mcp_server.py`,
`configs/mpf/codex_gpt-6-astra.json`). Strict success **99.5%** (199/200; 95% CI 98.5-100%), correct list
100%, mean 4.0 tool calls, median 23 s per episode. The one failure (MPF_000026) has the correct list with
incomplete evidence. By family: MPF-01 98%, MPF-02 / 04 / 06 100%. No episode used a tool other than the
five MPF tools (event logs scanned), no endpoint errors. Caveats: the agent runs inside the Codex harness
with its own system prompt (ours is sent in the user message), so this is an upper reference, not a
same-harness comparison; the CLI updated itself from 0.172.0 to 0.175.0 during the run, which crashed the
runner at 195 episodes, and the last 5 were run after resuming.

Note on provenance: the non-thinking numbers come from the first run, which was slow because the runner
re-opened the snapshot for every episode. The runner was then changed to load it once; outcomes are not
affected by that change, and the thinking run used the fixed runner.

### 3.2 ESCI results (measured, zero-shot, non-thinking, 300 + 300 US test queries, seed 0)

| | Qwen3-4B | Trivial baseline, same sample | Reported fine-tuned baseline (US, full test set) |
|---|---:|---:|---:|
| Task 1 ranking nDCG (6,001 pairs) | 0.798 | 0.740 (label-blind product-id order) | 0.857 |
| Task 2 four-class micro-F1 (5,716 pairs) | 0.651 | 0.646 (all Exact) | 0.685 |
| Task 2 macro-F1 | 0.372 | 0.196 | not reported |
| Task 3 substitute micro-F1 | 0.773 | 0.783 (all "not substitute") | 0.795 |
| Task 3 macro-F1 | 0.522 | 0.439 | not reported |

Per-class F1 on Task 2: Exact 0.818, Substitute 0.175, Complement 0.053, Irrelevant 0.440. Predicted class
shares are E 69%, I 25%, S 6%, C 0.2%; of 1,240 gold substitutes, 138 are recognised, 599 are called Exact
and 502 Irrelevant. Unparsed outputs: 0.02%. The sample and the zero-shot setting differ from the paper's
fine-tuned full-test numbers, so the last column is context, not a like-for-like comparison.

### 3.3 ShoppingBench results (measured, 250 tasks per intent, thinking on, one run each)

| | `asshipped` (temperature 0) | `modelcard` (0.6 / 0.95 / top-k 20, seed 0) | Reported (paper v4) |
|---|---:|---:|---:|
| Success rate (ASR) | **37.6%** | **37.6%** | 36.4% |
| Ground-truth product returned | 21.2% | 18.8% | - |
| Format score | 0.985 | 0.993 | - |
| Recommended-product / title / price / service match | 0.752 | 0.708 | - |
| SKU and attribute match | 0.471 | 0.449 | - |
| Rule match score | 0.612 | 0.582 | - |

The product-intent number reproduces the paper within 1.2 points (one run each; with 250 tasks the 95%
interval is roughly +/-6 points).

Success rate by intent:

| Intent | `asshipped` | `modelcard` | Reported (paper v4) |
|---|---:|---:|---:|
| Product | 37.6% (94/250) | 37.6% (94/250) | 36.4% |
| Shop | 3.2% (8/250) | 4.4% (11/250) | 8.8% |
| Voucher | 8.8% (22/250) | 6.4% (16/250) | 8.4% |
| Mean of the three | 16.5% | 16.1% | 17.9% |

Other evaluator outputs: shop match rate 5.2% / 7.6%; voucher budget match rate 41.2% / 45.6%; format score
0.83 / 0.96 on shop and 0.79 / 0.95 on voucher (greedy decoding produces more malformed turns than the
model-card sampling). Voucher agrees with the paper. Shop is below it in both variants: 8.8% lies outside a
95% interval around either of our runs (about 1-6% and 2-7%), so this is probably not sampling noise. The
cause is not established; candidates are the serving stack (vLLM 0.35 against the authors' unspecified
endpoint), the chat template revision, or the paper's run using settings other than the released config.
Records: `results/shoppingbench/` (local copy, not in git).

Two operational notes. The search server crashed at start-up until `OPENAI_API_KEY` was set to a
placeholder (pyserini builds an OpenAI client on import). The evaluator crashed inside the tokenizer
(`ThreadPoolBuildError`, per-user process limit of 1,000 on GPU02) until `RAYON_NUM_THREADS=4
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4` were set; the first pipeline therefore stopped after the
product rollouts, and the rest was resumed by `pipeline_sb2.sh`. The first shop rollout then stalled
(64 of 250 tasks in 2 h 47 min): with a `shop_id` filter the upstream search server loads and JSON-parses
up to 100,000 BM25 hits per query, queries exceeded the client's 60 s timeout, and retries piled up on the
server (1,144 timeouts). That partial rollout was discarded. Shop and voucher now run against
`~/shop_RL/server_fast.py`, which looks `shop_id` up in a docid map before loading a document; on 10 test
queries its output was identical to upstream and 2-3x faster. The product rollouts had no timeouts, so
their numbers stand. Observed failure pattern in the product
rollouts: the model often omits the required `page` argument of `find_product`. The shipped code retries
such a call 10 times with a 3 s sleep and then returns nothing. Calls lost this way (`asshipped` /
`modelcard`): product 161 / 208, voucher 379 / 622, shop 1,276 / 1,202, that is about five lost searches per
shop task. This is the largest visible contributor to the shop failures, and it is a tool-argument error a
schema-checked tool interface would surface to the model instead of hiding.

## 4. Capability gaps of the original model

### 4.1 Measured on MPF

Qwen3-4B issues well-formed tool calls (0% invalid in non-thinking mode, 1.9% in thinking mode), never ran
out of turns and never fabricated a product ID. It fails on procedure, not on syntax:

| Pattern (episodes out of 200) | Non-thinking | Thinking |
|---|---:|---:|
| A required product never appeared in any search result it requested | 128 | 100 |
| ... of which failed | 128 | 100 |
| Left further result pages unread | 163 | 118 |
| Put words in the lossy `keyword` filter | 199 | 107 |
| Asked for a page smaller than 20 (typically limit = K) | 87 | 15 |
| Attribute task, never opened product details | 15 | 13 |
| Empty-answer tasks solved (of 16) | 1 | 16 |

Outcome labels, non-thinking: constraint violation 131, more than K products 33, wrong selection 26, missed
items 6, duplicates 2, wrong order 1, success 1. Thinking: wrong selection 66, success 50, correct list but
incomplete evidence 28, missed items 24, constraint violation 19, more than K products 10, wrong order 3.

Reading:

1. **Incomplete candidate retrieval is the largest gap in both modes.** The model treats the first page as
   the whole market: it asks for K results, or ignores `next_cursor`, or narrows with title keywords although
   the tool description says titles are unreliable. It then ranks correctly within a truncated set, which the
   verifier scores as a wrong selection. Half of all thinking-mode episodes fail before any reasoning about
   metrics starts.
2. **Without thinking the model does not apply the thresholds.** It fetches the metrics and then submits
   products that violate them (131 of 200), and does not return an empty list when nothing qualifies (1 of 16).
   Thinking fixes most of this at about 16 times the output tokens.
3. **Evidence citation is a separate, smaller gap:** 28 thinking-mode episodes have the right list but an
   incomplete citation, so strict success (25%) is well below list correctness (39%).
4. **Recovery from an injected failure works when the rest works** (5 of 30 MPF-06 tasks solved); it is not
   the binding constraint.
5. Neither mode is near ceiling on any family, including the difficulty-1 families. By the specification's
   go/no-go rule there is no reason yet to skip MPF-01/02.

Caveats: 200 template-written tasks on a synthetic 384-product snapshot, one run per mode, one prompt. The
keyword pattern is partly an interface effect (a keyword field invites use). A frontier-model run (B2) is
still needed to show the tasks are solvable from the instruction alone; until then, "25%" measures this
model on this interface, not the difficulty of merchant scouting.

### 4.2 From the published ShoppingBench table (not ours)

Qwen3-4B is 23 points below GPT-4.1 on the single-product intent and 38 / 22 points below on shop / voucher,
which need several products satisfying a joint constraint; its relevance score (CAR 66.4 on product) is far
above its success rate (36.4), which the paper attributes to partially matched attributes. Our own failure
analysis on ShoppingBench waits for the run in section 3.

## 5. Design of the minimal CommerceGym for MPF

- **Data.** A seeded synthetic snapshot (`commerce_gym/snapshot.py`): 384 products in 8 categories, about
  12% in a second market (UK), 29,770 daily sales rows over 75 days, 43,049 product-creator rows, every row
  with `event_date`, `available_at`, `revision_version`. No real data is used; this stands in for an
  authorized FastMoss extract. Planted hazards: revisions and records published after `as_of`, products with
  no previous-window sales, products with no creator-attributed sales, titles that omit attributes.
- **Metric definitions** (`commerce_gym/metrics.py`), all in integers so every component agrees exactly:
  current window = the 30 days before `as_of`, previous window = the 30 before that; latest revision
  available at `as_of`; growth = units_30d / units_prev_30d - 1 truncated to basis points, undefined when the
  previous window is 0; top-1 creator share = largest creator's units / all creator-attributed units
  (not total product units), undefined when nothing is attributed. An undefined metric never satisfies a
  threshold.
- **Task families implemented:** MPF-01 attribute retrieval, MPF-02 metric filtering, MPF-04 multi-source
  (adds creator concentration), MPF-06 robust retrieval (MPF-04 plus one or two injected, retryable tool
  failures; undefined metrics occur naturally). **Not implemented:** MPF-03 (semantic competitors need
  independently validated relevance labels) and MPF-05 (implicit intent needs a clarification policy and
  expert-defined metrics). Both need data or decisions we do not have.
- **Tools** (`mpf_tools_v1`): `product_search` (keyword, category, market, price range, cursor, <= 20 per
  page), `get_product_details` (<= 20 IDs), `get_sales_metrics` (<= 50), `get_creator_metrics` (<= 50),
  `submit_answer` (ranked products, each with the obs_ids it relies on). Typed errors
  (`unknown_tool`, `invalid_arguments`, `limit_exceeded`, `transient_unavailable`), explicit nulls, observation
  IDs, bounded pages. Left out for now: `filter_products`, `get_market_stats`, `calculate_metrics`, and any SQL
  tool; none is needed by the four families.
- **Episode** (`commerce_gym/env.py`): `reset(task_id, seed)`, `step(action)`, `verify(answer, trace, task_id)`.
  12 tool calls per episode including the submission; every call costs a turn, including invalid ones;
  running out of turns ends the episode as a failure. The snapshot is opened read-only.
- **Oracle** (`commerce_gym/oracle.py`): SQL over the snapshot. The tools aggregate the same raw rows in
  Python; the two implementations are compared on every product in the tests.
- **Verifier** (`mpf_v1`): strict success = exact ID list in order + no duplicates + no unknown IDs + every
  product cites successful observations that mention it and together cover each data source the task
  depends on. Training reward = 0.5 nDCG + 0.3 constraint score + 0.2 evidence score, set to 0 by the failure
  gates (malformed, too many, duplicate, fabricated, no submission). No cost terms yet.
- **Leakage control:** the policy sees `task_id`, `snapshot_id`, `as_of`, the instruction, the system prompt
  and the tool schemas. Spec, oracle list, split and fault plan live only in `tasks_hidden.jsonl`.
- **Splits:** by hashed structured spec into train / val / test_id (70/15/15), with one category
  ("pet grooming glove") and one instruction template (T3) held out as OOD tests.

## 6. Correctness evidence

`uv run --with pytest python -m pytest -q` -> 46 passed (Python 3.13.2 locally, 3.12.3 on GPU02).

- The worked example of specification section 6.1 returns `[P001, P002, P005]` from both the oracle and an
  episode played through the tools.
- Boundaries: price bounds inclusive, growth strict (exactly 20% is excluded), share inclusive (exactly 40%
  is included); ties by product ID; undefined growth / share; zero sales rows; empty and partial lists;
  window edges; late revisions, late publication and future-dated rows ignored.
- SQL oracle and Python tools agree on all 384 products of the synthetic snapshot.
- Verifier gates, evidence rules, reward ordering (an empty or fabricated answer scores 0 and never beats an
  honest partial answer), turn budget, typed errors, pagination, reproducible fault injection, read-only
  snapshot, no hidden field in any observation.
- Generator: same seed gives identical tasks; all specs unique; split rules hold; every constraint appears
  in the instruction text.
- 200 smoke tasks (`data/tasks/mpf_smoke_v1`, seed 1): MPF-01 50, MPF-02 50, MPF-04 70, MPF-06 30; train 123,
  val 17, test_id 19, test_ood_category 16, test_ood_template 25; 16 with an empty correct answer, 59 with
  fewer than K. The scripted reference policy, which reads the hidden spec and uses only the public tools,
  solves 200/200 in 3.0-5.5 tool calls on average (maximum 7 of 12). Submitting an empty list succeeds on
  16/200 (8%), which is the floor for strict ASR.

The reference policy is a solvability check, not a baseline: it does not read the instruction. Baseline B0
of the specification (a pipeline that parses the instruction) is not built.

## 7. Assumptions and decisions

1. Built in this repository (`AuthTrace`) with the layout of specification section 11; no commit made.
2. Synthetic data until an authorized extract exists; schema follows specification section 3.2.
3. Integer metric arithmetic and truncation, chosen so the displayed value is the value the oracle uses.
4. Tie-break by product ID is stated in every instruction, so exact order is a fair requirement.
5. With a growth ranking, products with undefined growth are excluded and the instruction says so.
6. Evidence is checked at the level of "the cited observation reports on this product and the needed sources
   are covered", not value by value, because the answer carries no metric values yet.
7. Instructions are template-rendered English. Teacher paraphrasing and equivalence checking come later.
8. Thresholds are sampled from observed values to create boundary cases; some read unnaturally
   (for example "growth strictly above -56%"). Acceptable for correctness work, to be fixed before
   using the tasks as training data.
9. Categories hold about 42 US products, so tasks are solvable in 12 turns. Real categories will be far
   larger and will need server-side filtering or a larger budget; the budget is a parameter.
10. The environment needs only the Python standard library; pandas is used only by the ESCI script.

## 8. Next steps, in order

Decision (2026-12-09): the ShoppingBench reproduction is closed as it stands (product and voucher match,
shop is lower, cause not investigated). Work from here concentrates on MPF, our own target task.

1. Repeat the MPF thinking baseline with 3 sampling seeds, and once with a system prompt that states the
   retrieval procedure, to separate "does not know the procedure" from "cannot execute it" (launched on
   GPU02 on 2026-12-09: `configs/mpf/qwen3-4b_think_s{1,2,3}.json`, `qwen3-4b_think_procedure_s1.json`).
2. Run a frontier model on the same MPF tasks (B2, needs an API key) and build the instruction-parsing
   deterministic baseline (B0).
3. SFT v1 and v2 are done (sections 8a, 8b). Next: locate the errors inside the working (which line
   type fails), paraphrased instructions and a larger held-out test set, then RL with the verifier reward.

## 8a. First SFT run (v1), measured 2026-12-10

Data. A second snapshot (`synth_us_20261001_train_v1`, seed 77001, same schema, different products and
sales) and 1,043 tasks on it (`data/tasks/mpf_sft_v1`, generator seed 101; train/val splits only, so no
held-out category and no T3 template; instructions deduplicated against the 200 evaluation tasks). Teacher:
Codex `gpt-6-astra`, reasoning effort medium, same runner as the frontier reference. All 1,043 episodes were
verifier strict successes with no other tool use, so none were dropped: 840 train and 203 val conversations,
5,317 tool-call turns (`commerce_data/build_sft.py`; a test replays a converted conversation through the
evaluation runner and checks that prompts match). The teacher's reasoning is not visible, so the
conversations contain tool calls only.

Training. `training/sft_lora.py`, `configs/sft/qwen3-4b_mpf_sft_v1.json`: LoRA r 32 / alpha 64 / dropout 0.05
on all attention and MLP projections (66 M trainable parameters), 2 epochs, 1,410 steps, lr 1e-4 cosine,
batches of up to 24,000 tokens, loss on the tool-call tokens only, non-thinking prompt format, seed 0;
84 minutes on one H100. Validation loss 0.241 -> 0.0128 -> 0.0097.

Evaluation on the 200 smoke tasks (evaluation snapshot, non-thinking, one run each):

| Model | Strict success | Correct list | MPF-01 | MPF-02 | MPF-04 | MPF-06 | Tool calls | Invalid call rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base, non-thinking | 0.5% | 0.5% | 2% | 0% | 0% | 0% | 3.1 | - |
| Base, thinking (4 runs) | 25.0-26.5% | 36.5-39.0% | 12-16% | 26-32% | 31-36% | 17-23% | 3.1 | - |
| SFT v1 epoch 1, greedy | 34.5% (CI 28-40.5%) | 35.0% | 44% | 20% | 40% | 30% | 4.26 | 4.7% |
| **SFT v1 final, greedy** | **48.0%** (CI 41.5-54.5%) | 49.5% | 56% | 30% | 54% | 50% | 4.09 | 0.2% |
| SFT v1 final, temperature 0.7 | 47.5% (CI 40.5-54%) | 49.0% | 62% | 28% | 53% | 43% | 4.08 | 0% |
| Codex `gpt-6-astra` (reference) | 99.5% | 100% | 98% | 100% | 100% | 100% | 4.04 | 0% |

SFT v1 final, greedy, by split: train-distribution tasks 52.8% (123), val 47% (17), test_id 53% (19),
held-out template 36% (25), held-out category 25% (16). The held-out groups are small, but both are lower.

What SFT fixed and what it did not. Retrieval is solved: in all 200 episodes every expected product was
retrieved (109 of 200 for the base model in thinking mode), and evidence is cited correctly (3 incomplete,
against 22-28). Every one of the 104 remaining failures happens after complete retrieval, at the final
selection: wrong selection 47, right set in the wrong order 25, constraint violation 21, missed items 8.
Success falls with answer size: empty answer 15/16, 1-2 products 46/60, 3-5 products 35/106, 6 or more
0/18. The student has to filter and sort up to 48 candidates and write the answer in one step with no
visible working, which the teacher did in hidden reasoning. Next step for v2: put the working in the
training target (a deterministic filter-and-sort table derived from the observations, before
`submit_answer`), or train and run in thinking mode with such a rationale.

## 8b. Second SFT run (v2): explicit working before the answer, measured 2026-12-10

One change from v1: the final assistant turn carries, as text before the `submit_answer` call, a working
derived deterministically from the observations in the trace (`commerce_data/build_sft.py --working`): the
conditions restated in tool units, one line per candidate that stops at the first failed condition, the
kept list with its sort key, the ranked list, the answer. An episode is used only if this working reproduces
the teacher's verified answer; 58 of 1,043 are dropped because the teacher skipped values the working needs,
leaving 797 train / 188 val conversations (5,033 turns, 1.32 M target tokens against 0.51 M in v1). Same
hyperparameters and seed as v1 (`configs/sft/qwen3-4b_mpf_sft_v2.json`), 1,438 steps; validation loss
0.257 -> 0.0056 -> 0.0036. Evaluation `max_tokens` raised from 2,048 to 4,096 to fit the working.

| Model (non-thinking, 200 smoke tasks, one run each) | Strict success | Correct list | MPF-01 | MPF-02 | MPF-04 | MPF-06 |
|---|---:|---:|---:|---:|---:|---:|
| SFT v1 final, greedy | 48.0% | 49.5% | 56% | 30% | 54% | 50% |
| SFT v2 epoch 1, greedy (199 scored, 1 endpoint error) | 68.8% | 72.4% | 70% | 59% | 79% | 60% |
| **SFT v2 final, greedy** | **77.5%** (CI 71.5-83%) | 79.0% | 84% | 70% | 81% | 70% |
| SFT v2 final, temperature 0.7 | 78.0% (CI 72-83.5%) | 79.5% | 86% | 64% | 83% | 77% |
| Codex `gpt-6-astra` (reference) | 99.5% | 100% | 98% | 100% | 100% | 100% |

Paired against v1 (greedy): 68 tasks gained, 9 lost. By answer size: empty 16/16, 1-2 products 54/60,
3-5 products 76/106, 6 or more 9/18 (v1: 15/16, 46/60, 35/106, 0/18). By split: train-distribution 82%
(123), val 65% (17), test_id 68% (19), held-out template 80% (25), held-out category 62.5% (16); the small
groups have wide intervals. Mean completion tokens per episode rise from about 330 to 1,640.

Remaining 45 failures (greedy): retrieval is complete in all of them, and in all of them the submitted
list equals the "Answer" line of the model's own working. In 42 the working itself is wrong (wrong order
17, wrong selection 16, others 9), in 3 the list is right and the evidence incomplete. So the residual
error is inside the written working: mis-ranking or mis-checking within long candidate lists, not
retrieval, not copying the answer, not format.

## 8c. Error localisation, SFT v3, and a larger evaluation set, measured 2026-12-10

Error localisation for v2 (greedy, 42 episodes with a wrong working; the model's working compared line by
line with the working its own observations imply): first wrong line is the counted "Kept N" list in 18 (the
per-candidate lines are all right; often only the count is wrong), the "Ranked" line in 16 (full sort of
10-30 items), a skipped lookup in 6, the conditions line in 1, a per-candidate verdict in 1. Per-candidate
checking is essentially solved.

SFT v3 (`--working v3`): sort key written on every KEEP line, kept list without a count, and only the top-k
ranked instead of the full list. Same data, hyperparameters and seed. Validation loss 0.255 -> 0.0028.

Evaluation set `mpf_eval_v1`: a third snapshot (`synth_us_20261001_eval_v1`, seed 88002), 500 tasks
(generator seed 202; MPF-01 130, MPF-02 130, MPF-04 182, MPF-06 58), no instruction text shared with the
training or smoke sets. 250 instructions were rewritten by Codex `gpt-6-astra`
(`commerce_data/paraphrase_codex.py`; text only, no tools, no access to spec or answer; each rewrite must
contain the category, attribute values, prices, percentages, unit thresholds and result limit of the
original; 0 rejected). Splits: paraphrase 213, in-distribution template 181, held-out category 63 (37 of
them paraphrased), held-out template 43. The rewrites are conservative (sentence structure changes, wording
stays close). Codex `gpt-6-astra` as agent on this set: 499/500 strict (99.8%), correct list 500/500,
paraphrase split 213/213, so the rewrites preserve the task.

| Model (greedy unless noted, one run each) | Smoke 200 | Eval 500 | In-dist. (181) | Paraphrase (213) | Held-out category (63) | Held-out template (43) |
|---|---:|---:|---:|---:|---:|---:|
| Base, thinking, seed 1 | 26.0% | 21.6% (CI 18-25%) | 24% | 21% | 16% | 26% |
| SFT v1 (tool calls only) | 48.0% | 42.0% (CI 38-46%) | 43% | 39% | 46% | 47% |
| SFT v2 (working, counted list, full ranking) | 77.5% | **76.0%** (CI 72-79%) | 75% | 79% | 70% | 74% |
| SFT v3 (no count, top-k only) | 76.0% | 71.0% (CI 67-75%) | 75% | 70% | 60% | 74% |
| Codex `gpt-6-astra` | 99.5% | 99.8% | 100% | 100% | 100% | 98% |

v3 is not better than v2: on the 500 tasks it loses 61 and gains 36 (paired), on the smoke set 16 against 13.
Removing the count worked (first error in the kept list: 2 episodes on the 500, against 34 for v2), but
picking the top-k directly is worse than writing the full ranking (first error in the top-k line: 87,
against 43 in v2's ranked line). The hypothesis that a shorter ranking is easier was wrong. v3 on the 500
by answer size: empty 41/42, 1-2 products 151/158, 3-5 products 149/243, 6 or more 14/57.

On the larger set the SFT gains hold on paraphrased instructions and on held-out templates; the held-out
category is lower for v2 and v3 (70% and 60%, 63 tasks). v4 (launched): v3's KEEP lines and uncounted list
with v2's full ranking (`--working v4`).

## 8d. SFT v4, measured 2026-12-10

`--working v4`: v3's KEEP lines (with the sort key) and uncounted kept list, v2's full ranking. Same data,
hyperparameters and seed; validation loss 0.252 -> 0.0032.

| Model (one run each) | Smoke 200 | Eval 500 | In-dist. (181) | Paraphrase (213) | Held-out category (63) | Held-out template (43) |
|---|---:|---:|---:|---:|---:|---:|
| SFT v2, greedy | 77.5% | 76.0% (CI 72-79%) | 75% | 79% | 70% | 74% |
| **SFT v4, greedy** | 81.0% (CI 75.5-86%) | **81.2%** (CI 77.4-84.4%) | 83% | 80% | 83% | 77% |
| SFT v4, temperature 0.7 | 78.0% | not run | | | | |

On the 500 tasks v4 gains 53 and loses 27 against v2 (paired; two-sided sign test p about 0.005). By family:
MPF-01 73%, MPF-02 77%, MPF-04 90%, MPF-06 83%. By answer size: empty 41/42, 1-2 products 151/158,
3-5 products 186/243, 6 or more 28/57. First wrong line in the 94 failures: the ranked line 55, a skipped
lookup 10, evidence incomplete 10, incomplete retrieval 8, a per-candidate line 6, other 5. The kept-list
error is gone (1). What is left is mostly ordering long lists.

## 8e. First RL run (GRPO from SFT v4), measured 2026-12-10/11

Reward `rl_reward_v1` (`commerce_gym/rewards.py`): 1.0 for a strict success; 0 for a failure gate; otherwise
0.7 x (0.6 nDCG + 0.25 constraint + 0.15 evidence); -0.02 per invalid tool call. It uses verifier metrics
only. The verifier already gives 0 to an empty list for a non-empty task and rejects evidence that does
not mention the product, so neither can be exploited.

Sampler `training/rollout.py`: raw `/v1/completions` on the chat-template prompt, so the exact sampled
text of every turn is kept. Check: greedy on the 200 smoke tasks gives 80.5% (81.0% through the chat
endpoint). RL tasks `data/tasks/mpf_rl_v1`: 1,724 train-split tasks on three training snapshots (two new,
seeds 77002 and 77003), instructions deduplicated against every other set.

Diagnostic before training (SFT v4, 240 RL tasks, `configs/rl/diag_v4_rl.json`):

| Sampling | pass@1 | at least 1 of 8 | all 8 | groups with reward spread |
|---|---:|---:|---:|---:|
| greedy | 86.3% | - | - | - |
| temperature 0.7 | 82.1% | 92.5% | 60.4% | 38.8% |
| temperature 1.0 | 77.1% | 93.8% | 45.8% | 56.7% |

Training (`training/rl_grpo.py`, `configs/rl/grpo_v1.json`): 30 iterations of 48 tasks x 8 rollouts at
temperature 1.0 (half the tasks drawn from those with 3 or more answers), advantages normalised within
each task and clipped at 3, token-level weighted log-likelihood, lr 1e-5, 4 optimiser steps per iteration
(120 in total), no dropout, sampling server on one H100 and trainer on another; 5 h 50 min. Checkpoint
chosen on 203 validation tasks (greedy): 88.7% at start, 89.7 / 87.7 / 90.1 / 90.6 / **91.1** / 90.6 at
iterations 5-30; iteration 25 selected.

| Model (greedy, one run each) | Eval 500 | Smoke 200 | In-dist. (181) | Paraphrase (213) | Held-out category (63) | Held-out template (43) |
|---|---:|---:|---:|---:|---:|---:|
| SFT v4 | 81.2% (CI 77.4-84.4%) | 81.0% | 83% | 80% | 83% | 77% |
| RL v1, iteration 25 | 81.8% (CI 78.2-85.0%) | 82.0% | 82% | 83% | 79% | 79% |

**No measurable gain.** On the 500 tasks RL gains 29 and loses 26 against SFT v4 (sign test p = 0.79); on
the smoke set 11 against 9. The pre-set criterion (3 points, paired p < 0.05) is not met. The validation
gain of 2.4 points is 5 tasks of 203 and did not transfer.

What changed during training: sampled pass@1 at temperature 1.0 rose from 0.66-0.71 (iterations 1-3) to
0.80-0.91 (iterations 20-30) and the mean negative log-likelihood of sampled tokens fell from 0.005-0.011 to
about 0.001, while the number of tasks with reward spread fell from 28-32 to 5-8 of 48. The update mostly
made the temperature-1 policy more deterministic, pulling it towards its own most likely output, which is
what greedy decoding already returned. Where the most likely ranking is wrong it stayed wrong: the first
wrong line is still the ranked line in 46 failures (55 before), and by answer size the result is unchanged
(3-5 products 192/243 against 186/243, 6 or more 25/57 against 28/57). Working format (100%), evidence per
product (2.64) and output length are unchanged, so nothing degraded either. The 55 tasks that flipped in
either direction between two close adapters also show how unstable individual ranking outcomes are, which
limits what a 500-task set can resolve.

## 8f. Majority voting over samples of SFT v4, measured 2026-12-11

Question: do the remaining failures of SFT v4 disappear if several samples vote? `training/rollout.py`
samples 8 rollouts per task and takes the most frequent submitted list (configs
`configs/rl/vote_v4_{rl,eval}.json`, one seed).

| Set | Temperature | One sample | Vote of 8 | At least 1 of 8 correct | Mean share of the most frequent answer |
|---|---|---|---|---|---|
| 240 RL tasks | 0.4 | 84.8% | 86.3% | 90.0% | 96% |
| 240 RL tasks | 0.7 | 83.0% | 86.3% | 92.1% | 93% |
| 240 RL tasks | 1.0 | 78.7% | 85.0% | 93.3% | 86% |
| 500 evaluation tasks | 0.7 | 77.3% | 80.8% | 89.6% | 89% |

Greedy decoding scores 86.3% on the 240 RL tasks and 80.2% on the 500 evaluation tasks with this sampler
(81.2% through the chat endpoint). Voting equals greedy. The most frequent answer is the wrong one on
the failed tasks, so the errors are systematic and not sampling noise. A correct answer does exist among
8 samples for a further 6 to 9 points of tasks; only a verifier can pick it, which motivates 8h.

## 8g. SFT v5: a pairwise check after the ranking, measured 2026-12-11

Analysis of the v4 ranking lines on the 500 evaluation tasks: most errors swap one or two neighbours
whose values are close (63.99 before 60.00, 1597 before 1747), mostly in lists of 11 or more products;
16 cases lose or duplicate a product. The model is reliable at comparing two numbers.

Format v5 (`build_sft.py --working v5`): after "Ranked" a "Check" line compares every neighbouring pair
and marks it ok or NO; ranking and check repeat until the check is clean. In 269 of 797 training
examples the first ranking is deliberately flawed (one or two swaps); that line is excluded from the
loss (`no_loss` spans, `training/sft_lora.py`), so the model learns to detect and repair, not to write
the flaw. Data, hyperparameters and seed as v4; `max_tokens` per turn raised from 4,096 to 6,144.

| Set | SFT v4 | SFT v5 | Paired (gained / lost) |
|---|---|---|---|
| 500 evaluation tasks | 81.2% (406) | 85.6% (428) | +57 / -35, sign test p = 0.03 |
| 200 smoke tasks | 81.0% (162) | 82.5% (165) | +21 / -18, p = 0.75 |

Episodes that ended in an endpoint error count as failures here; the `strict_asr` field of the summary
files excludes them and reads 94.5% and 91.7%, which is not comparable with earlier rows.

The new failure: 47 of 500 evaluation episodes (20 of 200 smoke) end in an endpoint error. In these the
check marks a pair NO, and the model then writes the same ranking again, and repeats this until the
token limit; the context then overflows. Detection works, repair does not: of 153 episodes with a
repair, 121 succeed. 17 episodes fail with a clean final check (errors before the ranking step). By
answer size: 0: 42/42, 1-2: 152/158, 3-5: 194/243, 6+: 40/57.

## 8h. SFT v6: a named fix after a failed check, measured 2026-12-11

One change from v5 (`build_sft.py --working v6`): a check with a NO is followed by
"Fix: swap A and B" for each failing pair, and the next ranking applies exactly those swaps; this
repeats until the check is clean. Same data, hyperparameters, seed and `max_tokens` as v5.

| Set | SFT v4 | SFT v5 | SFT v6 | v6 vs v4 (gained / lost) | v6 vs v5 |
|---|---|---|---|---|---|
| 500 evaluation tasks | 81.2% (406) | 85.6% (428) | 89.4% (447) | +72 / -31, p < 0.001 | +45 / -26, p = 0.03 |
| 200 smoke tasks | 81.0% (162) | 82.5% (165) | 87.5% (175) | +27 / -14, p = 0.06 | +22 / -12, p = 0.12 |

Endpoint errors count as failures. They fall from 47 to 20 (evaluation) and from 20 to 8 (smoke). Of
166 evaluation episodes with at least one fix, 138 succeed. The 20 remaining errors are long lists
(20 or more products) whose first ranking has many faults: each round of swaps moves a product one
place, so the repair needs more rounds than the token limit allows. Other failures: constraint
violation 11, incomplete evidence 9, wrong selection 9, other 4. By answer size: 0: 40/42, 1-2:
154/158, 3-5: 211/243, 6+: 42/57. By split: in-distribution 166/181, new category 53/63, new template
38/43, paraphrased 190/213. Mean completion tokens per episode 3,237 (v4: about 1,700).

## 8i. Verifier-filtered self-distillation from SFT v4, measured 2026-12-11

`training/distill_sample.py` (config `configs/rl/distill_v1_sample.json`) samples SFT v4 8 times at
temperature 1.0 on each of the 1,724 RL tasks (three training snapshots) and keeps, per task, the first
rollout the verifier accepts as a strict success, text unchanged. 10,650 of 13,792 episodes succeed;
1,599 tasks yield a row (771 of them from groups with both successes and failures); 125 tasks have no
success and yield nothing. These rows plus the 797 SFT v4 conversations (2,396 in total, 12,395 turn
examples) train a new adapter from the base model with the v4 hyperparameters and seed
(`configs/sft/qwen3-4b_mpf_distill_v1.json`, pipeline `scripts/gpu02/pipeline_distill_v1.sh`).

| Set | SFT v4 | Self-distilled | SFT v6 | Distilled vs v4 (gained / lost) | Distilled vs v6 |
|---|---|---|---|---|---|
| 500 evaluation tasks | 81.2% (406) | 87.0% (435) | 89.4% (447) | +47 / -18, p < 0.001 | +34 / -46, p = 0.22 |
| 200 smoke tasks | 81.0% (162) | 89.5% (179) | 87.5% (175) | +20 / -3, p < 0.001 | +20 / -16, p = 0.62 |

No endpoint errors; mean completion tokens per episode 1,671, the same as v4 and about half of v6.
Remaining failures on the evaluation set: wrong order 35, constraint violation 13, wrong selection 11,
incomplete evidence 5, no submission 1. By answer size: 0: 42/42, 1-2: 157/158, 3-5: 205/243, 6+: 31/57.

Reading: (1) self-distillation gives what GRPO (8e) and voting (8f) did not, a clear gain over v4 with
the v4 format. (2) It is confounded with data size: three times the conversations and optimiser steps,
and tasks from three snapshots instead of one; no run separates these from the verifier filter. (3) The
distilled model and v6 are not distinguishable on these sets, and they fail on different tasks (34 and
46 unshared wins on the evaluation set): ordering is still the main failure of the distilled model
(35 of 65), which is what v6 addresses, so the two changes may add. Not yet tested.

## 8j. Self-distillation from SFT v6 (v6 format + verifier filter), measured 2026-12-11

The two changes of 8h and 8i combined (`scripts/gpu02/pipeline_distill_v2.sh`, configs
`configs/rl/distill_v2_sample.json`, `configs/sft/qwen3-4b_mpf_distill_v2.json`). SFT v6 is sampled 8
times at temperature 1.0 on the 1,724 RL tasks (`max_tokens` 6,144, two servers, tasks split in two
shards). 11,654 of 13,347 completed episodes are strict successes (445 episodes ended in an endpoint
error and are not counted); 1,683 tasks yield one row each (716 from groups with both successes and
failures), 41 tasks have no success. In 544 kept rows the model's own rankings that failed their check
are excluded from the loss (`failed_rankings` in `training/distill_sample.py`), as for the deliberately
flawed rankings of v5/v6. Training: these rows plus the 797 SFT v6 conversations (2,480), from the base
model, v6 hyperparameters and seed.

| Set | SFT v4 | SFT v6 | Distilled from v4 (8i) | Distilled from v6 | vs v6 (gained / lost) | vs 8i |
|---|---|---|---|---|---|---|
| 500 evaluation tasks | 81.2% (406) | 89.4% (447) | 87.0% (435) | **94.2% (471)** | +40 / -16, p = 0.002 | +49 / -13, p < 0.001 |
| 200 smoke tasks | 81.0% (162) | 87.5% (175) | 89.5% (179) | **96.5% (193)** | +22 / -4, p < 0.001 | +18 / -4, p = 0.004 |

No endpoint errors (v6: 20 and 8): the repair loops that ran into the token limit are gone. Mean
completion tokens per episode 2,142 (v6: 3,237; v4: 1,658). Of 134 evaluation episodes with a fix, 122
succeed. Remaining 29 failures on the evaluation set: constraint violation 11, incomplete evidence 7,
wrong selection 6, wrong order 4, too many products 1. By answer size: 0: 42/42, 1-2: 155/158, 3-5:
223/243, 6+: 51/57. By split: in-distribution 175/181, new category 57/63, new template 42/43,
paraphrased 197/213. By family: MPF-01 114/130, MPF-02 120/130, MPF-04 180/182, MPF-06 57/58.

Reading: the two changes add. Ordering is no longer the main failure; what remains is mostly the
per-product condition judgement (MPF-01 attributes, MPF-02 thresholds) and evidence. Codex gpt-6-astra
is at 99.8% / 99.5% on the same sets. Limits: one seed per run; the data-size confound of 8i applies
here too; the smoke set has been used for many comparisons since 8a.

## 8k. Control for 8j (teacher rollouts instead of self-sampled ones) and a second held-out set, measured 2026-12-12

**Control.** 8i and 8j changed three things at once: the verifier filter over the model's own samples,
three times the data, three snapshots instead of one. The control keeps the last two and replaces the
first: Codex gpt-6-astra solves the same 1,683 RL tasks that gave a row in 8j
(`scripts/local/codex_rl_rollouts.sh`, `configs/mpf/codex_gpt-6-astra_rl_train_v{1,2,3}.json`; 1,678
strict successes, none contaminated). `build_sft.py --working v6` keeps 1,581 (97 working not derivable,
5 incomplete evidence). With the 797 SFT v6 conversations this is 2,378 rows (8j: 2,480). Training as
8j (`configs/sft/qwen3-4b_mpf_control_v1.json`).

**Second held-out set** `mpf_eval_v2` (`commerce_data/build_eval_set.py`): new snapshot
`synth_us_20261001_eval_v2` (seed 88003), 500 tasks (generator seed 303), no instruction shared with
any other set, 250 paraphrased by Codex (0 rejected). Splits: in-distribution 191, new category 69, new
template 27, paraphrased 213. No model or format was designed from it; every model was run on it once.

| Model | eval_v1 (500) | smoke (200) | **eval_v2 (500)** | eval_v2 endpoint errors |
|---|---|---|---|---|
| SFT v4 | 81.2% | 81.0% | 78.8% (394) | 0 |
| SFT v6 | 89.4% | 87.5% | 84.2% (421) | 23 |
| Self-distilled from v4 (8i) | 87.0% | 89.5% | 85.2% (426) | 0 |
| Self-distilled from v6 (8j) | 94.2% | 96.5% | 93.0% (465) | 0 |
| Control: teacher rollouts, v6 format | 97.6% (488) | 94.5% (189) | 93.2% (466) | 8 |
| Codex gpt-6-astra | 99.8% | 99.5% | 99.8% (499) | - |

Endpoint errors count as failures. Paired sign tests on eval_v2: v6 vs v4 +68 / -41 (p = 0.01); 8i vs
v4 +54 / -22 (p < 0.001); 8j vs v6 +57 / -13 and 8j vs 8i +53 / -14 (both p < 0.001); control vs 8j
+23 / -22 (p = 1.0). Control vs 8j on eval_v1: +19 / -2 (p < 0.001); on smoke: +3 / -7 (p = 0.34).

Reading:
1. The ordering of the models holds on a set that played no part in their design; every model scores
   1 to 5 points lower there than on eval_v1.
2. The verifier filter over self-sampled rollouts is not what produced the gain of 8i/8j. Teacher
   rollouts on the same tasks do as well (eval_v2, smoke) or better (eval_v1). The gain comes from more
   tasks on more snapshots. The statement in 8j that "the two changes add" should read: the v6 format
   and more, more varied training data add.
3. Self-distillation needs no teacher and reaches the same score as teacher data on eval_v2. Its model
   has no endpoint errors; the control has 8 (repair loops on long lists), 1 and 4 on the other sets.
4. Remaining failures of 8j on eval_v2 (35): constraint violation 20, wrong selection 7, wrong order 6,
   other 2. MPF-01 is the weakest family for both 8j and the control (102/121 each); MPF-02 135/140
   and 129/140, MPF-04 188/196 and 193/196, MPF-06 40/43 and 42/43.

**Training seeds of 8j** (`configs/sft/qwen3-4b_mpf_distill_v2_s{1,2}.json`; same data, seeds 0, 1, 2;
greedy evaluation; the two extra seeds were not run on eval_v2):

| Set | Seed 0 | Seed 1 | Seed 2 | Mean | Sample sd |
|---|---|---|---|---|---|
| eval_v1 (500) | 94.2% (471) | 94.6% (473) | 96.2% (481) | 95.0% | 1.1 |
| smoke (200) | 96.5% (193) | 98.0% (196) | 98.0% (196) | 97.5% | 0.9 |

No endpoint errors in any seed. The seed spread on eval_v1 is 2 points, so the 3.4-point lead of the
control over seed 0 there (97.6% vs 94.2%) is 1.4 points over the best seed; the control has one seed.
Every other model in this report has one training seed.

## 8l. Error localisation after 8k and two fixes for the skipped attribute lookup, measured 2026-12-13

**Localisation** (three seeds of 8j and the control, eval_v1 and smoke only; eval_v2 not inspected).
The most frequent first error is that the model never calls `get_product_details` on a task with
attribute conditions and then writes "ok" for attributes it has not seen: 6 to 13 episodes per model,
all failures. It occurs on paraphrased instructions (32 of 284 MPF-01 episodes on eval_v1) and almost
never on templated ones (1 of 236); MPF-01 succeeds on 86.3% of paraphrased and 97.9% of templated
instructions. Every training instruction is templated, and the teacher always makes the lookup. The
other failures are spread over incomplete evidence, a final turn without working, and single
judgement errors.

**Two fixes**, each one change to the control of 8k (same 2,378 rows, hyperparameters, seed):
- A, plan first (`build_sft.py --working v7`, `configs/sft/qwen3-4b_mpf_control_v2.json`): the first
  assistant turn states the conditions, the ranking rule and the tools to use before its tool call.
- B, paraphrased training instructions (`paraphrase_codex.py --keep-split`,
  `configs/sft/qwen3-4b_mpf_control_v3.json`): a random half of the training instructions (1,188) is
  reworded by Codex gpt-6-astra (0 rejected); traces and working unchanged, format v6. No training
  instruction occurs in an evaluation set.

| | eval_v1 (500) | smoke (200) | eval_v2 (500) | eval_v2 paraphrased MPF-01 | Skipped lookups (eval_v1 / eval_v2) |
|---|---|---|---|---|---|
| Control (8k) | 97.6% (488) | 94.5% (189) | 93.2% (466) | 38/53 | 8 / 12 |
| A: plan first | 96.8% (484) | 95.5% (191) | 96.4% (482) | 50/53 | 2 / 1 |
| B: paraphrased instructions | 96.8% (484) | 94.0% (188) | 97.0% (485) | 51/53 | 1 / 0 |

Paired against the control: eval_v2 A +28 / -12 (p = 0.02), B +30 / -11 (p = 0.004); eval_v1 both
+10 / -14 (p = 0.54); smoke A +7 / -5, B +5 / -6 (not significant). Endpoint errors: control 1 / 4 / 8,
A 0 / 0 / 1, B 1 / 0 / 2.

Reading: both changes remove the targeted failure, and both raise eval_v2 by 3 to 4 points. On eval_v1
and smoke they are within the 1-point seed spread measured in 8k. A and B are not distinguishable.
Caveats: one seed each; in B the training and evaluation paraphrases come from the same model and
prompt, so part of its gain on paraphrased instructions may be that style; eval_v2 has now been used to
compare seven models, although no design decision was taken from its errors. A and B combined is not
tested. Codex gpt-6-astra: 99.8% on both 500-task sets.

## 8m. Grounding of the written working, measured 2026-12-13

`evaluation/faithfulness.py` checks, for every value cited on a candidate line of the final working,
whether a tool returned that value for that product in the same episode. It uses neither the task
specification nor the answer. A claim is supported, a wrong value, or unobserved (no tool returned the
field for the product). Episodes that ended in an endpoint error are left out. Full table:
`results/faithfulness/grounding_v1.json` (not in git). Episodes whose every claim is supported:

| Model | eval_v1 | smoke | eval_v2 | Successes with an unsupported claim (eval_v1 / eval_v2) |
|---|---|---|---|---|
| SFT v4 | 93.5% | 95.5% | 92.1% | 23 / 21 |
| SFT v6 | 94.0% | 94.7% | 90.5% | 21 / 21 |
| Self-distilled from v4 (8i) | 97.6% | 99.5% | 93.0% | 2 / 13 |
| Self-distilled from v6 (8j), seed 0 | 94.6% | 98.4% | 93.2% | 17 / 15 |
| Control, teacher rollouts (8k) | 97.6% | 98.9% | 96.8% | 7 / 8 |
| A: plan first (8l) | 98.8% | 100.0% | 99.2% | 3 / 4 |
| B: paraphrased instructions (8l) | 97.6% | 97.9% | 98.4% | 10 / 6 |

Claim-level grounding is 98.0% or more for every model and set (about 65 claims per episode).

Reading:
1. Most unsupported claims are attribute values for products whose details were never requested (the
   failure of 8l); for 8j on the two 500-task sets, 406 of 565 unsupported claims are of this kind.
2. Strict success does not imply a grounded working. 8j has 15 to 17 successes per 500 with an
   unsupported claim, for example "share null fail" for a product whose creator metrics were never
   requested. The verifier checks the answer and the evidence ids, not the working.
3. Models trained on verifier-filtered self-samples are less grounded on eval_v2 (93%) than models
   trained on teacher rollouts (97% to 99%): a filter on the outcome keeps rollouts whose working
   contains made-up values, and training on them passes the habit on. A grounding check on the kept
   rollouts would be the corresponding filter; not yet tested.
4. The plan-first format has the highest grounding on all three sets.

Limits: the parser reads the v4 to v7 line format (";" or "," between parts); a line the model writes
in another shape is not counted. The check covers cited values, not whether "ok"/"fail" follows from
the value, and not the ranking lines.

## 8n. Capability hold-out: does the method transfer to task types absent from training? Measured 2026-12-13/14

Four models, each trained as "A: plan first" (8l) with every training row that needs one capability
removed (rows selected by capability, not by family label, because MPF-06 tasks also carry MPF-04
conditions). Evaluation on all three sets, pooled (1,200 tasks); `python -m evaluation.holdout_report`.
The full model is A. The untuned row is Qwen3-4B with thinking (section 4.1) on eval_v1 and smoke only.

| Held-out capability | Training rows left | Held-out tasks: hold-out model | Full model | Untuned, thinking | Other tasks: hold-out / full |
|---|---|---|---|---|---|
| Creator-share condition (tool `get_creator_metrics`) | 1,136 | 18.5% (107/579) | 97.9% | 25.6% (87/340) | 92.4% / 95.0% |
| Attribute conditions (tool `get_product_details`) | 1,841 | 1.3% (4/301) | 96.3% | 15.6% (28/180) | 94.2% / 96.4% |
| Growth condition or growth sort (tool already used) | 833 | 77.7% (583/750) | 96.8% | 24.5% (107/437) | 88.9% / 95.8% |
| Retry after a tool error (MPF-06) | 2,028 | 80.9% (106/131) | 96.9% | 13.6% (12/88) | 94.7% / 96.4% |

Reading:
1. A capability that needs a tool never used in training is not acquired from the tool description in
   the prompt. The model without attribute rows calls `get_product_details` in 1 of 301 attribute
   tasks; the one without creator-share rows calls `get_creator_metrics` in 89 of 579. Both score
   below the untuned model on those tasks: training on the other task types removes what little the
   base model could do there.
2. A new condition or sort key on a tool the model already uses transfers in part (78%; this model
   also had the least data, and loses 7 points on its other tasks). Growth-sort tasks 166/214,
   growth-condition tasks 417/536.
3. Tool errors never seen in training are mostly survived (81%); 21 of the 25 failures are incomplete
   evidence, not a wrong list.
4. Scope of every success rate in 8a to 8l: tasks of the types seen in training, with new products,
   new wording and, for one category, new attribute names. They are not evidence that the method
   yields a policy that reads tool descriptions and plans for a new task type.

Limits: one seed each; removing a capability also removes data (the "other tasks" column shows the
size of that effect: 2 to 3 points, 7 for the growth model). During these runs two evaluation servers
failed to start because another user's job took the GPU; both were evaluated later with
`scripts/gpu02/eval_only.sh`.

## 8o. Format v8 (explicit comparisons, cited source observations) on the two transferable hold-outs, measured 2026-12-14

Localisation of the 8n failures (eval_v1 and smoke only). Retry hold-out: 14 of 15 failures have the
right answer and cite the failed observation instead of the retried one. Growth hold-out: spread over
judgement errors (a strict ">" treated as ">=" among them), incomplete evidence, repair loops, a plan
that drops the growth condition, and no sales lookup.

Format v8 (`build_sft.py --working v8`): as v7, and (1) every check names its comparison ("growth
0.1733 > 0.1733 fail"), (2) every candidate line names the observations its values came from
("P00290 [o1, o3, o5]: ..."), and the answer cites exactly those. Converted teacher data: the verifier
accepts the evidence of all 7,601 submitted products and all 163,108 cited values are grounded. Final
working is about 45% longer. Same rows as 8n; only the format differs.

| Model (format) | Held-out tasks, v7 (8n) | Held-out tasks, v8 | Paired (gained / lost) |
|---|---|---|---|
| Growth hold-out (750 tasks) | 77.7% (583) | 78.8% (591) | +100 / -92, p = 0.61 |
| Retry hold-out (131 tasks) | 80.9% (106) | 49.6% (65) | +2 / -43, p < 0.001 |
| Full data, all 1,200 tasks (v7 = A of 8l) | 96.4% (1,157) | 96.3% (1,156) | not different on any set |

Reading:
1. v8 does not improve transfer to the unseen condition, and does not change the full-data model
   (mean completion tokens per episode about 2,850 against 2,100).
2. v8 makes the unseen-error case much worse. Episodes that cite a failed observation: 20 with v7, 63
   with v8. The model writes the ids by position: in error-free training the n-th result is always
   "o<n>", so "search is o1, sales is o3" is a rule that fits every training example. Writing the ids on
   every line repeats that rule about 30 times per episode. My assumption that naming the source would
   make the model read the id from the tool result was wrong.
3. Remaining growth failures with v8 (93 on eval_v1 and smoke): cited observation does not contain the
   product 25, no working written 18, selection or judgement 30, a percentage in the instruction
   compared with the ratio the tool returns 10, verdict contradicts the written comparison 8.

One v8 training (retry hold-out) failed twice at the same step inside the cuDNN attention kernel on two
GPUs; it ran with `disable_cudnn_sdp` (same data, order, hyperparameters, seed).

**Observation-id augmentation** (`commerce_data/augment_obs_ids.py`): the observation ids of a random
half of the training conversations are renumbered to an increasing sequence with gaps (o2, o4, o5, o8),
consistently in tool results, working and evidence, so that an id cannot be obtained by counting calls.
No error example is added. Retry hold-out, 131 held-out tasks (`python -m
evaluation.retry_holdout_compare`):

| Model | Held-out tasks | Episodes citing a failed observation | Paired vs v7 |
|---|---|---|---|
| v7 (8n) | 80.9% (106) | 20 | |
| v7 + id augmentation | 75.6% (99) | 27 | +14 / -21, p = 0.31 |
| v8 | 49.6% (65) | 63 | +2 / -43, p < 0.001 |
| v8 + id augmentation | 44.3% (58) | 68 | +10 / -58, p < 0.001 |
| Full data, v7 (errors seen in training) | 96.9% (127) | 0 | |

The augmentation does not help in either format. The traces show why the explanation in point 2 above
was incomplete: the model does read the id, but it attributes data by call order within a tool ("page 1
products come from the first product_search call, sales from the first get_sales_metrics call") and
counts the failed call as the first. In error-free data that rule and "the observation that contains
the product" always agree, so nothing in training selects the second.

**Decision (2026-12-14).** Exploration of transfer to capabilities absent from training stops here. The
working conclusion, shared with the project owner: post-training is effective for the task types it is
trained on and can lower performance on others (8n), which is the expected behaviour; tool errors and
every condition type that matter in deployment belong in the training data (full-data model: 96.9% on
MPF-06). Not tried: inserting unrelated real tool calls into teacher traces to break the call-order
rule; a task generator with more condition types.

## 9. Reproduce

```bash
export PYTHONPATH=.
python scripts/build_snapshot.py            # content sha256 99d81c6d8b26...
python -m commerce_data.generate_tasks --snapshot data/snapshots/synth_us_20261001_v1.sqlite \
    --out data/tasks/mpf_smoke_v1 --n 200 --seed 1
uv run --with pytest python -m pytest -q
python benchmarks/esci/eval_esci_llm.py --config configs/esci/qwen3-4b_nothink.json --dry-run   # needs pandas, pyarrow
```
