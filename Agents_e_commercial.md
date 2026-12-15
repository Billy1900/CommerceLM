# CommerceLM-01: Verifier-Guided Post-training for Business Agents

> AllyNext / FastMoss research proposal · v0.1 · 2026-12-08
>
> 本文是独立的研究与实验执行计划，而非已完成的实验报告。所有资源预算、数据规模、阈值及验收指标均为初始假设，须通过实际 benchmark、数据权限审核和 profiling 验证。

## 1. Executive Summary

目标：利用已有开放权重模型，通过 SFT + RL，建立低成本、可验证、具有电商领域专项能力的 Business Agent，而非从零预训练通用模型。

首个任务：**Merchant Product Finder (MPF)**，即根据商家自然语言需求，在固定市场快照中自主检索、筛选、排序商品并提供可核验的证据。

核心研究问题：

> Can proprietary commerce data be transformed into scalable, verifiable training environments that improve small business agents through supervised fine-tuning and reinforcement learning, under matched tool and inference budgets?

初期以 Qwen3-4B 作为复现基线，2 × H100 80GB 作为可用试验资源。首先建立 benchmark、传统算法及通用模型 baseline，再决定是否进行 SFT 和 RL。不要提前假设后训练必然优于传统方法。

## 2. Overall architecture and roadmap

```mermaid
flowchart TD
    A[FastMoss raw market data] --> B[Versioned point-in-time database]
    B --> C[CommerceData: task generator and oracle]
    B --> D[CommerceGym: local tools and snapshots]
    C --> E[Frontier teacher rollouts]
    D --> E
    E --> F[Verifier and quality control]
    F --> G[SFT / preference data]
    C --> H[Online RL tasks]
    D --> H
    G --> I[CommerceLM]
    H --> I
    I --> J[CommerceBench and production feedback]
    J --> C
```

| Component | Purpose |
|---|---|
| CommerceBench | External benchmarks + internal held-out tasks |
| CommerceData | Task generation, teacher rollout, verification, provenance |
| CommerceGym | Executable, resettable business environments |
| CommerceLM | Open-weight model adapted by SFT/RL |
| CommerceFlywheel | Authorized user feedback, failure mining and periodic retraining |

Business roadmap:

1. Text: information extraction, product retrieval, competitor identification, market analysis.
2. Agentic reasoning: multi-source research, constrained product scouting, recovery from tool failures.
3. Visual understanding: product image analysis, OCR, quality assessment.
4. Image generation/editing: product identity preservation, background and creative optimization.
5. Video: scripts/storyboards first; specialized video generation/editing only after demonstrated gaps.
6. Long-horizon business operations: inventory, pricing, advertising and outcome-driven decision-making.

Do not train an all-in-one model initially. Use a Business LLM as controller, SQL/Python for deterministic analytics, retrieval/reranking models for semantic matching, forecasting models for demand prediction, and dedicated VLM/image/video models for visual tasks.

## 3. FastMoss as an AI-native data platform

Traditional big data produces records, dashboards and API responses. Post-training requires tasks, demonstrations, environments, verification and feedback. Raw records remain necessary; they are not automatically training examples.

| Data service | Function |
|---|---|
| Online Data Service | Production agent accesses fresh market observations |
| Historical Replay Service | Reconstruct data available at a given decision time |
| Training Data Service | Generate tasks, oracles and verified trajectories |
| Feedback Data Service | Authorized user corrections, preferences, actions and outcomes |

Public starting points (verify current schemas, access and terms):

- FastMoss developer center: https://developers.fastmoss.com/
- Agent skills: https://github.com/FastMoss/fastmoss-skills
- AllyNext: https://www.allynext.com/

Internal requirements to confirm with FastMoss:

- Historical snapshots, including delisted/failed products; point-in-time availability and revision history.
- Stable IDs linking products, shops, creators, videos and advertising records.
- Measured versus estimated sales/GMV; missingness, aggregation windows, currencies, timezone, attribution rules.
- Actual merchant costs and outcomes if available; do not infer profit from GMV alone.
- Bulk export and local replay access; production API/MCP schemas and quotas.
- Explicit rights for training, derived datasets, model commercialization and sharing data with external teacher providers. Corporate affiliation does not imply training rights.
- Consent, anonymization, retention and deletion policies for merchant activity and feedback.

### 3.1 Minimum data request

| Asset | Proposed initial scope |
|---|---|
| Market | US TikTok Shop |
| Categories | 5–10 |
| Products | 100K–500K (start smaller for smoke test) |
| Daily history | 180 days |
| Product–creator links | 500K+ if available |
| Product–video links | 500K+ if available |
| Authorized real merchant instructions | 500–1,000 |
| Expert-validated held-out tasks | 300–500 |

### 3.2 Point-in-time data model

Suggested relational tables: `products`, `product_daily`, `shops`, `creators`, `creator_daily`, `product_creator_daily`, `product_video_daily`, `advertising_daily`, `category_daily`. Version mutable product metadata as well as metrics.

```json
{
  "product_id": "P001",
  "event_time": "2026-10-01T00:00:00Z",
  "available_at": "2026-10-02T08:00:00Z",
  "sales_units": 350,
  "estimated_gmv_usd": 10150,
  "source": "fastmoss",
  "measurement_type": "estimated",
  "revision_version": 1
}
```

At snapshot time T, only use records and revisions available at or before T. Never use later corrections, future outcomes or future candidate availability as agent input. Record provenance, currency, timezone, units, metric version, missing values and dataset checksums.

## 4. Public benchmark selection

| Benchmark | Role | Metrics / scope |
|---|---|---|
| Amazon ESCI | Atomic semantic relevance baseline | nDCG, macro/micro F1, substitute identification |
| ShoppingBench | Main agentic post-training prototype | Official task success metrics, tool interactions |
| Alibaba EcomGPT/EcomInstruct | Task taxonomy reference | Product attributes, classification, matching |
| Alibaba EcomBench | Later merchant-side evaluation candidate | Merchant operations and business tasks |
| Qwen E-CommerceBench | Later long-horizon simulation candidate | Autonomous business operation |

References to inspect before implementation:

- ESCI: https://github.com/amazon-science/esci-data
- ESCI official description: https://www.amazon.science/code-and-datasets/shopping-queries-dataset-a-large-scale-esci-benchmark-for-improving-product-search
- ShoppingBench paper: https://arxiv.org/abs/2508.04266
- ShoppingBench repository: https://github.com/yjwjy/ShoppingBench
- ShoppingBench example dataset: https://github.com/yjwjy/ShoppingBench/blob/main/data/synthesize_product_test.jsonl
- EcomGPT: https://github.com/Alibaba-NLP/EcomGPT
- EcomBench: https://huggingface.co/datasets/Alibaba-NLP/EcomBench
- Qwen E-CommerceBench: https://github.com/QwenLM/E-CommerceBench
- verl: https://github.com/verl-project/verl
- TRL: https://github.com/huggingface/trl

**Verification status:** These are references and results carried forward from the preceding discussion, not independently re-executed in this export. Verify repositories, paper versions, licenses, dataset availability, official scoring code and exact experiment details on the target machine. Do not treat public research datasets as automatically commercially licensed.

### 4.1 ESCI

Consumer query–product relevance labels: Exact (E), Substitute (S), Complement (C), Irrelevant (I). Join examples and product metadata using product ID and locale as appropriate. Use official splits and evaluator. ESCI does not directly measure merchant competitor relevance, market data analysis or agentic behavior.

### 4.2 ShoppingBench

The preceding literature review reported Qwen3-4B ASR of 18.0%, SFT 43.6%, SFT+RL 48.7%, and GPT-4.1 48.2%; approximately 2,410 training instructions, 900 test instructions, 5,552 extracted SFT step samples and 8 A100 80GB GPUs. These are **reported historical results to verify against the exact paper version and Table 1**, not our results. Do not conflate step samples with optimizer steps or weighted ASR with pooled success rate.

Key idea: ground user constraints in real products, distill teacher tool trajectories, and optimize tool behavior. Distinguish reference-action reward from genuine environment-level task reward. Our goal is to transfer the paradigm to merchant-side retrieval, not claim consumer shopping and merchant scouting are identical.

## 5. Business task taxonomy (40 atomic capabilities)

| ID | Task | Preferred initial approach |
|---|---|---|
| T01 | Product category classification | Classifier/SFT |
| T02 | Attribute extraction | SFT |
| T03 | Attribute normalization | Rules/SFT |
| T04 | Same-product matching | Embedding/reranker |
| T05 | Substitute identification | Ranking/SFT |
| T06 | Complement identification | Ranking/SFT |
| T07 | Selling-point extraction | SFT |
| T08 | Review pain-point extraction | SFT |
| T09 | Natural language to query constraints | SFT/RLVR |
| T10 | Text-to-SQL | SFT/RLVR |
| T11 | API parameter generation | SFT/RLVR |
| T12 | Structured filtering | SQL |
| T13 | Business metric calculation | SQL/Python |
| T14 | Trend detection | Statistics |
| T15 | Sales anomaly detection | Statistics |
| T16 | Missing/conflicting data detection | Rules/SFT/RLVR |
| T17 | Competitor retrieval | Retrieval/agent RL |
| T18 | Competitor relevance ranking | Reranker/ranking |
| T19 | Multi-constraint competitor filtering | Tools/RLVR |
| T20 | Price band analysis | SQL/SFT |
| T21 | Product differentiation | SFT/preference |
| T22 | Growth driver analysis | Analytics/agent reasoning; avoid unsupported causal claims |
| T23 | Marketing strategy comparison | SFT/preference |
| T24 | Evidence-grounded competitive report | SFT/RLVR |
| T25 | Best-seller discovery | SQL/ranking |
| T26 | Emerging growth discovery | Time-series models |
| T27 | Market saturation analysis | Analytics/SFT |
| T28 | Margin assessment | Calculator/tools |
| T29 | Demand forecasting | Forecasting models |
| T30 | Multi-objective product ranking | Learning-to-rank |
| T31 | Supply-chain risk analysis | Tools/SFT |
| T32 | Opportunity assessment | Outcome learning |
| T33 | Task planning | SFT/agent RL |
| T34 | Tool selection | SFT/RLVR |
| T35 | Multi-turn execution | Agent RL |
| T36 | Failure recovery | Agent RL |
| T37 | Implicit intent recognition | SFT/agent RL |
| T38 | Evidence cross-checking | Agent RL |
| T39 | Long-context evidence management | SFT/agent RL |
| T40 | Completion/termination | Agent RL |

Prioritize T17–19, T34–36, T38 only after baselines demonstrate gaps. Deterministic tasks should remain tools, not unnecessary learned arithmetic.

## 6. Merchant Product Finder (MPF)

Input: merchant instruction, versioned market snapshot, available tools. Output: ordered product IDs, requested metrics and evidence references, explicit limitations or clarification where appropriate.

| Family | Difficulty | Example |
|---|---:|---|
| MPF-01 Attribute retrieval | 1 | Products with specified functions |
| MPF-02 Metric filtering | 1 | Price, growth and sales constraints |
| MPF-03 Semantic competitor retrieval | 2 | Products serving the same use case |
| MPF-04 Multi-source retrieval | 3 | Join product, creator and advertising observations |
| MPF-05 Implicit business intent | 4 | Low creator concentration, low competition |
| MPF-06 Robust retrieval | 4 | Missing data, conflicting records, simulated tool failure |

### 6.1 Worked task (synthetic)

Find up to three portable blenders in US TikTok Shop priced $20–40 inclusive, 30-day sales growth strictly above 20%, top-1 creator sales share at most 40%, ranked by 30-day units descending. For this example assume all products are portable blenders in the requested market, and the creator concentration threshold is explicitly specified by the merchant.

| ID | Price USD | Units | Growth | Top-1 creator share |
|---|---:|---:|---:|---:|
| P001 | 29 | 15000 | .35 | .24 |
| P002 | 35 | 8000 | .22 | .18 |
| P003 | 19 | 20000 | .40 | .15 |
| P004 | 32 | 18000 | .45 | .85 |
| P005 | 25 | 5000 | .28 | .12 |
| P006 | 39 | 9000 | .08 | .20 |

Oracle: `[P001, P002, P005]`.

Define growth = (current 30-day units − preceding 30-day units) / preceding 30-day units, with explicit zero/missing denominator handling. Creator share should use a documented attribution denominator, not blindly divide incompatible metrics.

```sql
SELECT product_id, sales_30d
FROM snapshot_product_metrics
WHERE snapshot_id = :snapshot_id
  AND market = 'US'
  AND category = 'portable_blender'
  AND price_usd BETWEEN 20 AND 40
  AND growth_30d > 0.20
  AND top1_creator_share <= 0.40
ORDER BY sales_30d DESC, product_id ASC
LIMIT 3;
```

In real data the category predicate is only a proxy for semantic relevance; use independently validated relevance labels for semantic tasks. If fewer than K products qualify, returning fewer is correct. No fabricated IDs or invented metrics. An undefined implicit constraint should trigger clarification or a disclosed assumption, according to a task-specific policy.

## 7. CommerceData: training data engine

### 7.1 Answer-first generation

1. Select a frozen snapshot and eligible target population.
2. Sample a structured task specification with hard constraints, ranking objective, and explicit metric definitions.
3. Compute oracle with independent code. Ensure nontrivial distractors and boundary cases.
4. Generate natural language paraphrases with a teacher, then verify equivalence to the structured specification. Reject semantic drift (e.g. adding portability when not in the original predicate).
5. Run teacher agent without oracle access using local tools.
6. Verify output, retain provenance and failure type, deduplicate successful trajectories.
7. Export assistant-only SFT examples, same-task preference pairs, and RL tasks with hidden verifier.

Teacher roles: task paraphraser, agent policy, semantic critic. The oracle is independent program code wherever possible. Use authorized teacher outputs and do not request private chain-of-thought; observable actions and concise decision explanations suffice.

### 7.2 Master schema (illustrative)

```json
{
  "task_id": "MPF_000001",
  "task_version": "v1",
  "family": "MPF-04",
  "difficulty": 3,
  "snapshot_id": "us_20261001_v1",
  "as_of": "2026-10-01T00:00:00Z",
  "tool_schema_version": "v1",
  "instruction": "Find up to 3 portable blenders ...",
  "constraints": {
    "market": "US", "price_min": 20, "price_max": 40,
    "growth_gt": 0.20, "top1_creator_share_lte": 0.40,
    "top_k": 3, "sort": "sales_30d_desc"
  },
  "oracle": {
    "verifier_id": "mpf_v1",
    "expected_product_ids": ["P001", "P002", "P005"]
  },
  "provenance": {
    "source": "synthetic_example",
    "dataset_version": "v1",
    "generator_version": "v1",
    "training_rights_status": "pending_review"
  },
  "split": "train"
}
```

Keep oracle, structured hidden task spec (unless intended as policy input), split metadata and future outcomes outside policy observations. Store teacher trajectories separately keyed by task ID.

### 7.3 Tool trajectory example

```json
{
  "task_id": "MPF_000001",
  "teacher_model": "authorized_teacher_checkpoint",
  "messages": [
    {"role":"user","content":"Find up to 3 portable blenders in US at $20–40, growth >20%, top creator share <=40%, ranked by sales."},
    {"role":"assistant","tool_calls":[{"id":"c1","name":"product_search","arguments":{"keyword":"portable blender","market":"US","price_min":20,"price_max":40}}]},
    {"role":"tool","tool_call_id":"c1","content":{"product_ids":["P001","P002","P004","P005","P006"],"next_cursor":null}},
    {"role":"assistant","tool_calls":[{"id":"c2","name":"get_sales_metrics","arguments":{"product_ids":["P001","P002","P004","P005","P006"],"window_days":30}}]},
    {"role":"tool","tool_call_id":"c2","content":{"metrics":{"P001":[15000,0.35],"P002":[8000,0.22],"P004":[18000,0.45],"P005":[5000,0.28],"P006":[9000,0.08]}}},
    {"role":"assistant","tool_calls":[{"id":"c3","name":"get_creator_metrics","arguments":{"product_ids":["P001","P002","P004","P005"],"window_days":30}}]},
    {"role":"tool","tool_call_id":"c3","content":{"top1_share":{"P001":0.24,"P002":0.18,"P004":0.85,"P005":0.12}}},
    {"role":"assistant","content":{"products":[{"id":"P001","units":15000,"evidence":["c1","c2","c3"]},{"id":"P002","units":8000,"evidence":["c1","c2","c3"]},{"id":"P005","units":5000,"evidence":["c1","c2","c3"]}]}}
  ],
  "verification":{"success":true,"reward":1.0}
}
```

Illustrative internal format, not guaranteed to be directly accepted by a model chat template or training library. Implement exporters for the selected checkpoint and framework, including correct tool-call serialization, masking tool outputs from SFT loss, and per-turn training masks.

### 7.4 Scaling and splits

Start with 100–300 smoke tasks, then 1K, 5K, 10K, 30K, 100K; reach 1M only if learning curves justify cost. Proposed 5K training task distribution: 1K each MPF-01/02/03, 1,250 MPF-04, 500 MPF-05, 250 MPF-06. Four teacher rollouts/task yields 20K attempted trajectories; 60% acceptance would yield 12K successful trajectories before deduplication (assumption only).

Split by underlying task specification, product family, category, snapshot time and template family before paraphrasing. Keep separate in-distribution validation and temporal/category/entity OOD tests. A held-out set of 300–500 expert-checked tasks is separate from the proposed 5K training tasks. Prevent overlap with public benchmark test queries; acknowledge possible pretraining contamination.

Track unique semantic tasks, coverage, acceptance rate, teacher disagreement, oracle validity, token lengths, cost, failure taxonomy and diversity. Do not equate paraphrases with independent tasks.

## 8. CommerceGym: environment specification

### 8.1 Local tool interface

Proposed canonical names (map to actual FastMoss production APIs after inspection):

| Tool | Role |
|---|---|
| `product_search` | Semantic search and coarse filters, pagination |
| `filter_products` | Structured filters |
| `get_product_details` | Product attributes and metadata |
| `get_sales_metrics` | Point-in-time sales/growth statistics |
| `get_creator_metrics` | Creator attribution and concentration |
| `get_market_stats` | Category distributions and competition |
| `calculate_metrics` | Deterministic arithmetic |
| `submit_answer` | Structured terminal answer (or equivalent final message) |

Training uses local read-only snapshot data, not live MCP. Production uses matching interface with live data adapters. Include typed schemas, error responses, pagination, observation IDs, bounded result sizes, explicit nulls and simulated reproducible failure modes. The agent must not access hidden oracle tables or unrestricted filesystem/network. If a SQL tool is included, enforce read-only access to allowed views and resource limits.

### 8.2 Episode contract

- `reset(task_id, seed) -> observation`: load immutable snapshot, instruction and tool definitions.
- `step(action) -> observation, reward, done, info`: validate action schema, execute permitted tool, record cost and observation provenance.
- `verify(final_answer, trace, task_id) -> metrics`: independent scorer.
- Limits: initial 8–12 tool turns, 4K–8K context budget; tune after profiling. Timeouts and invalid actions handled consistently.
- Reproducibility: snapshot checksums, tool version, task version, seed, model checkpoint and decoding settings.

### 8.3 Reward

Primary evaluation is strict task success (ASR): correct eligible set/order under tie policy, no duplicates, all hard constraints satisfied, required evidence verified. Empty results and legitimate partial lists handled by oracle.

Training reward example:

`R_quality = 0.5 * ranking + 0.3 * constraint_score + 0.2 * evidence_score`

`R = R_quality - lambda_tool * normalized_tool_cost - lambda_token * normalized_token_cost`

For invalid/fabricated IDs or major hard-constraint violations use an explicit failure gate; ensure invalid cheap outputs cannot outrank legitimate solutions. Introduce costs only after quality is learned; calibrate weights, test reward hacking. Ranking may use nDCG@K or set precision/recall as appropriate; use exact SQL oracle for deterministic predicates and independent adjudication for semantic relevance. Evidence must refer to actual tool observations and values, not just valid-looking IDs.

Curriculum: 1 constraint → multiple constraints → multiple sources → ambiguity → missing/conflicting observations → recoverable tool failures. Sample tasks near policy's current capability boundary, but retain easy/hard coverage. GRPO groups with identical rewards provide little relative learning signal; log reward variance.

### 8.4 Historical replay and future outcome tasks (later)

Selection based on current constraints is not prediction of future profitability. For temporal tasks, future outcomes are hidden labels only. Use forward-time evaluation, accounting for survivorship bias, merchant policy, marketing spend, inventory and selection confounding. Observed sales are not counterfactual merchant profits. Real outcome optimization needs consented merchant data and controlled experimentation; do not infer causality from observational GMV alone.

## 9. Post-training experiments

### 9.1 Baselines and ablations

| ID | Method |
|---|---|
| B0 | BM25 + structured filters / deterministic pipeline |
| B1 | Dense retrieval + reranker + structured filters |
| B2 | Frontier model + same tools and snapshot |
| B3 | Qwen3-4B unmodified checkpoint + same tools |
| B4 | 8B-class open-weight instruct model + same tools |
| B5 | 4B + LoRA SFT |
| B6 | 4B + SFT + reference tool-level RL |
| B7 | 4B + SFT + environment-level RL |

Optional: structured query planner with deterministic execution, prompt optimization, SFT-only with equal compute, preference optimization, teacher-free oracle-generated demonstrations. A strong SQL/reranker baseline is essential. Match tool access, candidate corpus, retrieval budgets, context and output requirements; report both matched budgets and quality/cost tradeoffs. For ESCI use its native evaluation rather than agent-specific ASR.

### 9.2 Initial configuration (proposed, not measured)

- Model: Qwen3-4B instruct-capable checkpoint, verify exact revision/chat template/license. Compare 8B only after pilot. Starting from an already post-trained checkpoint is intentional (post-post-training); raw base checkpoint is a separate experiment.
- Hardware: 2 × H100 80GB; start with LoRA/BF16, 4K context, gradient checkpointing if needed.
- SFT: 1–3 epochs; LoRA rank 16–32, LR sweep 1e-5 to 1e-4; assistant-only loss; validation-based early stopping. These are trial settings, not proven optimal.
- RL: GRPO with group size 4 initially, then 8 if memory/throughput permits. Start with short deterministic tasks; evaluate reference-action and environment reward separately. Use model-specific rollout and training support; profile KV cache, model/ref copies, activation and optimizer memory. Sequential rollout/training or adapter-based methods may be necessary on two GPUs.
- Framework candidates: TRL or verl; check actual version support for multi-turn tool environments, chat templates, adapters and rollout engine. Pin versions after smoke tests.
- Seeds: at least 3 for final comparisons if feasible; paired bootstrap confidence intervals on held-out tasks.

### 9.3 Evaluation metrics

Strict ASR, constraint satisfaction, precision/recall@K, nDCG@K, ESCI macro/micro F1, evidence accuracy, unsupported claim rate, invalid tool call rate, recovery success, abstention/clarification accuracy, latency, tokens, tool calls, cost per successful episode. Report per family, difficulty, held-out category/time and failure type. Do not tune on the test set.

### 9.4 Go / No-Go gates

- If SQL/reranker solves an atomic task reliably, keep it as a tool.
- If 4B baseline is near ceiling, advance difficulty rather than train saturated tasks.
- If teacher cannot reliably solve tasks, fix environment/specification before distillation.
- Proposed SFT+RL target: >=15 percentage points improvement over raw 4B on internal strict ASR, with OOD gains and acceptable cost; not a performance guarantee.
- Require reproducible incremental benefit over SFT alone before investing in online RL.
- Scale data if held-out learning curves improve; scale parameters only if evidence suggests capacity limitation.
- Evaluate cost at matched quality; target lower cost than frontier baseline without sacrificing critical correctness.

## 10. Multimodal data schemas (future phases)

Image understanding: `{image_id, product_metadata, instruction, defects, quality_labels, suggested_edits, provenance}`.

Image editing: `{source_image, instruction, target_image, product_mask, preserve_identity_constraints, preference_labels, provenance}`. Candidate rewards: product geometry/logo/color fidelity, instruction following, OCR correctness, aesthetics, platform compliance. Use dedicated diffusion/flow models, not text GRPO unchanged.

Video: `{product_images, instruction, target_video, storyboard:[{start_sec,end_sec,purpose,description}], temporal_consistency, product_fidelity, motion_quality, provenance}`. Script generation can use Business LLM earlier. CTR/CVR/watch-time are outcome observations with confounders, not direct unconditional visual rewards.

Indicative later-stage planning (H100-class; not minimum hardware): image understanding 4–32B VLM, 4–16 GPUs, 50K–300K samples; image editing 4–16 GPUs for specialized adaptation, 50K–300K pairs; video adaptation 16–64 GPUs, 50K–300K clips. Validate model licensing, resolution, frame length, method and actual cost before investment.

## 11. Suggested repository layout

```text
CommerceLM/
  README.md
  configs/                 # benchmark, model, SFT, RL experiment configs
  data/                    # local ignored data, manifests only in git
  commerce_data/           # point-in-time ingestion, task generation, export
  commerce_gym/            # environment, tool adapters, oracle, reward
  benchmarks/              # ESCI, ShoppingBench, MPF adapters
  training/                # SFT and RL entrypoints
  evaluation/              # metrics, baselines, confidence intervals
  tests/                   # schema, oracle, leakage, reward, failure recovery
  scripts/                 # download, smoke tests, profiling
  reports/                 # reproducible experiment reports
  pyproject.toml
  .gitignore
```

This is a proposed structure, not an implemented repository. Do not invent command-line entrypoints or claim that training code already exists.

### 11.1 First actions on the target machine

```bash
nvidia-smi
python --version
git --version
mkdir -p commerce-research && cd commerce-research
git clone https://github.com/amazon-science/esci-data.git
git clone https://github.com/yjwjy/ShoppingBench.git
```

Inspect repositories and licenses before downloading datasets or executing third-party code; record `git rev-parse HEAD` in each repository. Create isolated Python environments according to actual repository requirements; avoid blindly mixing framework dependencies. Establish data manifests, model revisions, reproducible configs and secret handling (API keys via approved environment/secret store, never committed).

Execution order:

- [ ] Confirm GPU, driver, CUDA/PyTorch compatibility and storage.
- [ ] Inspect official benchmark data, code, licensing and score definitions.
- [ ] Run a small official evaluation with 4B and strong baseline; log actual metrics.
- [ ] Audit baseline failures and decide whether MPF-04/05/06 is the first unsaturated task.
- [ ] Build synthetic MPF fixture and SQL oracle; unit-test threshold boundaries, ties, missingness and empty results.
- [ ] Obtain authorized FastMoss extract or use licensed public data until available.
- [ ] Build point-in-time snapshot and local tool environment; test train/serve schema parity.
- [ ] Generate 100–300 smoke tasks and verified teacher trajectories.
- [ ] Establish held-out split and evaluation before training.
- [ ] Run LoRA SFT, then compare held-out quality with baseline.
- [ ] Profile short-rollout GRPO; compare tool-level and environment-level rewards.
- [ ] Decide whether to scale to 1K/5K tasks, larger checkpoint or more GPUs.

## 12. Resources, staffing and milestones

2 × H100 80GB pilot is a resource constraint, not proof that all proposed RL configurations fit. For a hypothetical 14-day dedicated rental at $2.50/GPU-hour, cost = 2 × 24 × 14 × 2.50 = $1,680. Teacher example: 5K tasks × 4 rollouts × (4K input tokens × $3/M + 1K output tokens × $15/M) = $540; total $2,220 excluding other costs. Input counts must include cumulative multi-turn billing; all rates and token counts are assumptions, not quotes.

| Role | Initial headcount |
|---|---:|
| Research lead / post-training | 1–2 |
| Data engineer | 1 |
| Environment / evaluation engineer | 1 |
| ML infrastructure engineer | 1 |
| E-commerce expert | Shared |

Proposed 8-week research schedule, conditional on access and infrastructure:

| Weeks | Milestone |
|---|---|
| 1–2 | Benchmark reproduction, baseline gap and data access audit |
| 2–3 | Snapshot, task generator, oracle and tool MVP |
| 3–4 | Verified teacher rollouts and independent test set |
| 4–5 | SFT and failure analysis |
| 5–7 | Tool-level vs environment-level RL pilot |
| 7–8 | Scaling curves, cost/quality evaluation, next-stage decision |

Deliverables: versioned CommerceBench, CommerceData pipeline, CommerceGym, model adapter/checkpoint and reproducible experiment report. The timeline is a planning estimate, not a guarantee.

## 13. Open questions and blockers

1. Does the public benchmark still provide executable environment, corpus and evaluator under acceptable terms?
2. Are modern 4B–8B models already saturated on basic product retrieval? Is there a real gap on multi-source retrieval and failure recovery?
3. Can FastMoss provide historical, point-in-time-correct exports and commercial model training rights? Can proprietary data be sent to teacher providers?
4. Which implicit merchant metrics are reliably defined and measured? How much expert annotation is required?
5. What is actual 2×H100 rollout throughput, memory footprint and cost?
6. Does environment-level RL yield additional robust generalization beyond SFT or tool-level reward?
7. How will AllyNext capture consented merchant actions/outcomes and separate causal effects from observational correlations?

No benchmark has been run, no internal data has been obtained, and no training environment has been implemented in this document. The first milestone is to establish a real capability gap and a reliable oracle, not simply to produce a fine-tuned checkpoint.

