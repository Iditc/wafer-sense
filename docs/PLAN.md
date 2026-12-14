# WaferSense Plan

Remaining work after weeks 1–2, in 33 working days (day 0 to day 31, plus day 3b). Days are work units, not calendar dates.

## Where we stand

| Done | Result (val) |
|---|---|
| EDA, lot-based split, 64×64 two-channel maps | Ten findings, no lot leakage |
| Baseline CNN (`cnn_cosine`) | F1 macro 0.895, 3.2% missed, 1.4% false alarms |
| Autoencoder and density rule | 62–68% of defects missed |
| SimCLR, no labels | 23% missed; weak on Scratch |
| Fair checks | CNN beats SimCLR on 1% / 10% labels and on unseen Scratch |
| SimCLR fine-tune | No gain over a random start (F1 0.894) |

**Decision (day 1):** `cnn_cosine` is frozen as the classifier and the embedding. Its file hashes and val results are in `results/metrics/frozen_model.json`.

## Rules for the whole plan

- Test set stays closed until day 30 and is used once, with the metrics fixed in advance (see Test-set evaluation).
- Model choice: highest val F1 macro among models that miss at most 4% of defects.
- Seed noise is about 0.003 in F1 macro; smaller gaps do not count.
- Every model run reports a confusion matrix and precision, recall and F1.
- New-type results come only from models that never saw the held-out type.
- Root-cause output is a literature-based hypothesis, not ground truth.
- A day is done only when its tests pass (see Testing).

## Testing

| Level | What it checks | When it runs |
|---|---|---|
| **Unit tests** | One function, on small synthetic data | Every push (CI) |
| **Integration tests** | Several parts together, such as data → model → metrics | Every push (CI) |
| **Smoke tests** | A real script runs 1–2 epochs on a few wafers | Before each Colab batch |
| **Data checks** | Real processed data: no lot leakage, valid values, expected counts | After data changes |
| **Model checks** | Frozen model still reaches its recorded val metrics | After any model or index change |

- Unit and integration tests use `pytest` and need **no GPU, raw data or network**.
- Tests that need real data or a checkpoint are marked `@pytest.mark.data` and are skipped in CI.
- External services (Bedrock, AWS) are mocked in unit tests.
- A bug fix starts with a test that fails because of the bug.
- Tests target behavior and important logic; there is no coverage percentage goal.

## Day 0: Test foundation

| Work | Tests | Done when |
|---|---|---|
| `pytest` setup, shared fixtures, `data` marker | Small synthetic wafers and labels in `tests/conftest.py` | `pytest` runs from the repo root |
| Data | `resize_nearest`, `encode`, `augment`, lot split with `check_no_leakage` | Values, shapes and rotations verified; a leaking split fails |
| Sampling and weights | `class_weights`, `sample_labels` | Absent class gets weight 0; every class is kept |
| Models | `WaferCNN`, `SimCLR`, `random_view`, `nt_xent`, `load_encoder` | Shapes correct; matching pairs give lower loss; weights load exactly |
| Metrics | `evaluate`, `defect_vs_ok`, `operating_point` | Match hand-computed examples |
| Embedding tests | `nearest`, `similar_cases`, `anomaly`, `new_type` | Match a small example with a known answer |
| Integration | One training step on synthetic data | Loss is finite and weights change |
| CI | GitHub Actions runs `pytest` on CPU | Green check on every push |

## Week 3: Similar cases and new defect types

| Day | Work | Output | Done when |
|---|---|---|---|
| 1 | Freeze the model: name, checkpoint, embedding version in `src/config.py` | Frozen train and val embeddings | Reloaded embeddings match the saved ones |
| 2 | FAISS index over labeled train wafers | `src/features/retrieval.py` | precision@5 matches the current 0.866 |
| 3 | Retrieval review: precision at k = 1, 5, 10, 20; how often neighbors share a lot; each neighbor shown with its lot | Query + neighbors figures with lot names, failure notes | Weak types (Loc, Scratch) explained; k and a per-lot neighbor limit chosen |
| 3b | Compare similarity methods: cosine (current), Euclidean, whitened cosine, mean over 8 rotations and flips, an earlier conv block, and defect-die overlap with no model. Score each by precision@5 per type **and** by a label-free measure: how much the neighbors' defect dies overlap the query's | `src/features/similarity.py`, one comparison table, example figures | One method chosen for search; the gallery uses it if it beats cosine by more than noise |
| 4 | Leave-one-type-out CNNs for the other 7 defect types (two Colab sessions) | 8 held-out models with `cnn_noscratch` | All runs on Drive |
| 5 | Compare new-type scores: max softmax, energy, kNN distance, Mahalanobis | `src/openset/scores.py`, AUROC per type | One score and threshold chosen on val |

**Tests:** FAISS matches brute-force search on random vectors; a wafer finds itself first; the index never returns val or test wafers; the per-lot limit is respected and still returns k neighbors; each similarity method gives the best match for an identical wafer, rotation-averaged embeddings are the same for a wafer and its rotations, and defect-die overlap is 1 for a rotated copy; each score ranks a known outlier highest; held-out runs contain no wafer of the held-out type. **Model check:** frozen checkpoint reproduces F1 0.895.

## Week 4: Active learning and model review

The 638K unlabeled wafers have no true labels, so active learning is **simulated**: labeled train wafers start hidden and are revealed when selected.

**Learner (decided before day 6):** a linear probe on the frozen `cnn_frac01` embedding, refit each round. That CNN saw only the same 1% start labels (`sample_labels`, seed 0), so no label leaks in, and a round takes seconds on CPU. Every seed starts from that same 1%; seeds change only the selection. Rejected: a probe on `cnn_cosine` (its embedding already learned all labels), a probe on SimCLR (honest but weak: 0.565 at 1%, 0.77 at 100%), and retraining the full CNN each round (about 120 Colab runs). **Known gap:** the frozen embedding cannot learn new features (probe 0.797 vs full CNN 0.895 at 100% labels), so a strategy that picks hard or rare wafers may look weaker than it is. Day 8b checks this with the full CNN.

| Day | Work | Output | Done when |
|---|---|---|---|
| 6 | Simulation loop: start from 1% of labels, fixed val | `src/active/simulate.py` | Random selection reproduces the 1% probe baseline (F1 0.646) |
| 7 | Strategies: random, entropy, margin, diversity (k-center) | `src/active/strategies.py` | All run on a small subset |
| 8 | Full simulation, 3 seeds | F1 vs labels-used curves | Labels needed to reach F1 0.75 per strategy (0.85 is above the probe's ceiling of ~0.80) |
| 8b | Full-CNN check on Colab: the winning strategy vs random, 1 seed, about 4 label budgets (~8 runs, ~4 GPU hours) | Same curves with the full CNN | Same direction as day 8, or the difference written down |
| 9 | Label check: wafers whose neighbors and model disagree with their label | Ranked list and figures of likely wrong labels | Share of suspect labels estimated |
| 10 | **Model review gate** (see below) | Written go / no-go | Done: go, metric-learning loss |

**Tests:** a wafer is never selected twice; labels stay hidden until selected; the budget is respected; same seed gives the same selection; entropy and margin pick the known most uncertain sample; k-center picks spread-out points; val wafers never enter the pool.

## Week 5: Model v2 (only if the gate says go) and explainability

| Day | Work | Output | Done when |
|---|---|---|---|
| 11 | Add a metric-learning loss to the CNN: ArcFace (cosine head + angle margin), chosen over supervised contrastive because rare classes such as Near-full (0.1%) rarely have a same-class partner in a batch | `--loss arcface` in `train_cnn` | Done: tests and a CPU smoke run pass |
| 12 | Train on Colab, 2 seeds; run the 4 embedding tests | Metrics and confusion matrices | Done: F1 0.878 / 0.888 vs 0.896 / 0.892 |
| 13 | Keep or reject v2. If kept: re-freeze, rebuild index, redo thresholds | Updated frozen model | Done: v2 rejected, `cnn_cosine` stays |
| 14 | Grad-CAM for the frozen model (last conv layer, 8x8, upsampled to 64x64) | `src/features/explain.py`, `gradcam_by_type.png` | Done: heatmaps for every defect type, 3 random correct val wafers each |
| 15 | Check the heatmaps: remove the highlighted dies and measure the score drop | Faithfulness result | Done: beat random for local patterns (macro drop 0.29 vs 0.06 at 10% repaired); not for Edge-Ring, Near-full, weak for Donut |

If the gate says no-go, days 11–13 move the rest of the plan forward.

**Tests:** the new loss is lower for well-separated classes and its gradients are finite; the old training path gives the same result when the option is off; Grad-CAM output matches the wafer size, stays in 0–1 and changes when the target class changes. **Model check (if v2 is kept):** rerun all embedding tests and rebuild the index.

## Week 6: Lot-level detection and yield

**Plan review (2026-12-09), checked on the data:** 77% of lots have no labels and only 10% are fully labeled, so lot rates cannot come from labels; labeled lots are also defect-heavy (39% have more than half defective wafers), so a label-based "normal rate" would be inflated. WM-811K has no time stamps or tool ids (lot names are only `lot1` … `lot47543`), so CUSUM across lots has no real order to run on and is dropped.

| Day | Work | Output | Done when |
|---|---|---|---|
| 16 | Run the frozen model on **all** 811K wafers (CPU; build the 64×64 cache of all wafers). Per-lot defect rates by type from the predictions, baseline from train lots only. Yield impact in the same pass: dies lost per wafer and per lot | Predictions parquet, `src/features/lot_stats.py` | Done: 689K train+val wafers predicted (labeled val F1 0.8955 = frozen); lot rates track labels on 3,294 fully labeled lots (corr 0.996); lot rates 4–16× more spread than binomial, so day 17 must allow for it |
| 17 | Excursion detector: binomial test of a lot's rate per type against the baseline, plus a **within-lot run test** (same defect on consecutive wafer indices: a tool going bad hits wafers in a row) | `src/features/excursion.py` | Done: beta-binomial flags 6.9% of train lots at p < 0.01 (≈ 8 tests × 1%), plain binomial 19.6%; run test finds drifts the rate test misses (lot18808: Edge-Loc on wafers 17–25) |
| 18 | Evaluate with **injected** excursions of both kinds (raised rate, consecutive run), since real ones are not labeled | Detection rate vs false alerts | Done: alert at p < 0.003 (~3% of val lots). See the day 18 notes below |
| 19 | **Similar-lot search:** each lot summarized as one vector (mean embedding and defect-type mix), nearest past lots returned. Half day: deck for weeks 4–5 (active learning, model v2, Grad-CAM). Check AWS Bedrock access for Claude (account, model access, cost); fallback is the Anthropic API | `similar_lots()`, deck | A val lot's nearest past lots share its main defect type; Bedrock answers one test call |
| 20 | One `analyze_wafer()` report combining all features, including the Grad-CAM heatmap with a per-type trust flag from day 15 | Structured JSON per wafer | Works end to end on val wafers |

**Day 18 notes (2026-12-13).** Injected excursions showed the first detector (one fab-wide baseline) almost blind to spread excursions: WM-811K lots differ so much naturally that even 8 of 25 wafers of a type looked normal. What was tried, on the same val injections at about 3% of lots alerted:
- Run test that tolerates one missed wafer: 8-wafer runs 72% → 87%, 6-wafer runs slightly lower (a gap makes chance runs likelier).
- Change point inside a lot (CUSUM idea within the lot's wafer order): catches short steps the run test misses; kept.
- Stacked map (same die failing across a lot, raw maps, no classifier): blind to stamped patterns at this budget, but finds a different real event, single dies failing on every wafer of a lot (a probe-card-like problem the classifier calls O.K.). Kept as a separate "repeating die" alert.
- Lot numbers: neighbouring lots are alike mainly because they are the same product (89% of neighbours share a die size), not a clean time order, so CUSUM across lots stays out.
- **Per-product baseline** (product = die size; rates shrunk toward the fab rate for small products): the big gain. Spread 6 / 10 / 15 wafers caught 9% / 19% / 33% → 42% / 63% / 89% with predictions swapped in, 7% / 11% / 13% → 24% / 41% / 57% with defects drawn into the maps and re-classified. 6-wafer runs: 86% (swapped), 55% (drawn).
Final detector: rate (per product) + run + change, alert at p < 0.003; repeating-die alert from the stacked map.

**Tests:** every wafer gets exactly one prediction; normal synthetic lots raise no alert at the expected rate; an injected rate excursion and an injected run of consecutive wafers are detected; the run test ignores the same defects spread out of order; empty and one-wafer lots do not crash; dies lost equal a hand-counted map; `analyze_wafer()` output follows a fixed schema; a lot vector does not depend on wafer order; similar-lot search returns only train lots and never the query lot. **Integration:** wafer in, complete report out.

## Week 7: LLM agent

| Day | Work | Output | Done when |
|---|---|---|---|
| 21 | Root-cause knowledge base from literature, with sources | Pattern-to-cause table | Every entry has a citation that was checked |
| 22 | Agent tools: classify, similar cases, new-type check, Grad-CAM (with its trust flag), lot history, yield | `src/agent/tools.py` | Each tool tested alone |
| 23 | Agent on Claude via AWS Bedrock | `src/agent/agent.py` | Full report for one wafer |
| 24 | Evaluate on a fixed case set: grounding, citations, correct tool use. **MLflow** tracks each agent version (prompt, tools, model) with its scores, cost and latency; past training runs are imported from their JSON metrics so the whole project is in one place | Scored results, MLflow runs | Unsupported claims measured; every agent version logged |
| 25 | Guardrails: uncertainty wording, cost and latency limits. Half day: deck for weeks 6–7 | Final agent, deck | Says "unknown" on unseen patterns; says a heatmap is unreliable for Edge-Ring, Near-full and Donut |

**Tests:** each tool validates its input and output; the Grad-CAM tool returns its trust flag; a mocked LLM drives the tool loop; tool errors and Bedrock timeouts are handled; the step limit stops endless loops; every cause in a report has a source from the knowledge base; MLflow logging is mocked in unit tests. **Evaluation:** a small fixed case set runs with the real model before each agent change.

## Week 8: Product and final evaluation

| Day | Work | Output | Done when |
|---|---|---|---|
| 26 | FastAPI service: `/analyze`, `/health`; input validation (map shape, values 0/1/2, size limit) | `src/api/` | `/analyze` returns a report; invalid maps are rejected |
| 27 | Streamlit interface for engineers | Demo app | Full flow from upload to report |
| 28 | **Security hardening:** API key, rate limit, cost cap on Bedrock calls, secrets only from the environment or AWS Secrets Manager, least-privilege IAM role, no secrets in the image | Hardened service | Security tests pass; image scan shows no secrets |
| 29 | Docker and AWS (ECR, ECS Fargate, S3); budget alarm; service stopped or scaled to zero after the demo | Deployed service | Public health check passes |
| 30 | Recheck model limits on val, then **one test-set evaluation** (see below) | Final metrics | Reported as measured, with no retuning |
| 31 | README, demo video, final deck | Portfolio-ready project | A new reader can follow and run it |

**Tests:** API success and error responses, including invalid wafer maps; requests without the API key are refused; the rate limit answers 429; the Docker image builds and `/health` responds in CI; a post-deployment smoke test calls the live service. **Before day 30:** all tests and model checks must pass, because the test set is opened only once.

## Test-set evaluation (fixed on 2026-12-09, before any test result)

Every threshold and operating point comes from val; nothing is retuned on test. Measured once on day 30:

| Feature | Test metric |
|---|---|
| Classifier (frozen `cnn_cosine`) | F1 macro, per-class precision / recall / F1, confusion matrix, missed-defect and false-alarm rates |
| Similar cases | precision@5 per type and macro, gallery = labeled train wafers |
| Distance to O.K. | AUROC; missed defects at the val false-alarm rate |
| New-type detection | kNN distance on the 8 held-out models' test embeddings: AUROC per type and macro; share caught at the val threshold |
| Grad-CAM | Deletion test at 10% repaired: Grad-CAM vs random drop per type |
| Excursions | Detection rate and false alerts on lots injected into test lots, at the val operating point |

The agent is not scored on test: it has its own fixed case set (day 24).

## Model review gate (day 10)

Improve the original model **once**, after the features show what is actually weak.

**Go if at least one is true:**
- Retrieval or new-type detection fails on a type because of the embedding.
- Active learning or the label check shows a clear, fixable weakness.

**Candidates, in order:**
1. Fix or remove wrong labels found on day 9, then retrain.
2. Metric-learning loss, which directly targets the embedding.
3. Augmentation aimed at thin patterns such as Scratch.

**v2 replaces `cnn_cosine` only if**, over 2 seeds, it misses at most 4% of defects and either:
- raises val F1 macro by at least 0.01, or
- raises new-type AUROC by at least 0.03 with no F1 loss beyond noise.

**Limit:** 3 days. If v2 does not pass, `cnn_cosine` stays.

**Decision (2026-12-06): go, with candidate 2 (metric-learning loss).**
- Evidence for go: Scratch and Loc are weak in both classification and retrieval
  (F1 0.74 / 0.81, precision@5 0.78 / 0.74), a consistent embedding weakness;
  Center is the weakest type for new-type detection (kNN AUROC 0.72).
- Candidate 1 skipped: the label check found little noise (0.33% of val; 2.4–2.7%
  in Loc and Edge-Loc), and checking train labels needs several cross-validation
  trainings, for a gain unlikely to reach +0.01 F1 (seed noise alone is ~0.003).
- Active learning showed no model weakness: margin reached all-label F1 with 8,470 labels.
- Plan: add the loss as an option of `train_cnn` (default path unchanged),
  train on Colab with 2 seeds, compare with `cnn_cosine` by the rule above.

**Outcome (2026-12-06): v2 (ArcFace) rejected, `cnn_cosine` stays.**

| Val metric | `cnn_cosine` / `cnn_seed1` | `cnn_arcface` / `_seed1` |
|---|---|---|
| F1 macro | 0.896 / 0.892 | 0.878 / 0.888 |
| Missed defects | 3.2% / 3.6% | 2.9% / 3.8% |
| Similar cases, precision@5 | 0.866 | 0.871 / 0.875 |
| New type (Scratch) AUROC | 0.918 | 0.844 / 0.840 |
| Defects caught by distance to O.K. at 1.4% false alarms | 88% | 45% / 65% |

(`cnn_cosine` embedding tests: seed 42 only.)
- F1 fell by 0.011 on average instead of rising by 0.01; new-type AUROC fell instead of rising by 0.03.
- ArcFace tightened Loc and Edge-Loc a little (precision@5 +0.03 to +0.05) but hurt
  the distance to O.K. and the new-type score, which the later features rely on.
- Not under-trained: best epochs 23 and 26 of 30, val F1 had levelled off.
- Leave-one-type-out ArcFace runs (~4 GPU hours) skipped: the cheap check already fell.
