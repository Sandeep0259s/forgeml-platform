# ForgeML v2.5 — Rolling World ML Challenge Gauntlet (`BENCHMARKS.md`)

This living log tracks ForgeML v2 across diverse real-world ML challenges, recording **verified scores, platform drawbacks/failure modes exposed under real competition pressure, and permanent ForgeML upgrades shipped to fix them**. After each challenge is solved and recorded, raw challenge files are pruned to keep local disk usage lean.

---

## Summary Scoreboard

| # | Challenge | Task & Data Scale | ForgeML Native Pipeline | Primary / Official Score | Disk Pruned |
|---|---|---|---|---|---|
| 1 | **Amazon ML Challenge 2026** *(3-Source Business Entity Resolution)* | `71.8M` possible S1×(S2+S3) pairs (`2,500` S1 × `28,746` S2+S3 across US & India) · Open-set country generalization | Stage-0 `retrieval.py` (`tfidf_char`) → 7-model Auto-Tournament + Optuna HPO + OOF Stacking + Isotonic Calibration + $F_{0.5}$ threshold + p99 SLA gate | **Official Macro $F_{0.5}$ = `0.98157`** (US `0.99443`, India `0.96871`, p99 `9.21ms`) · **Zero-Shot `US → Unseen India` = `0.95735`** *(vs `0.9767` v1 custom script)* | **`1.32 GB`** freed |

---

## Challenge #1 — Amazon ML Challenge 2026 (3-Source Multilingual Entity Resolution)

- **Problem:** Match deduplicated `Source 1` businesses against noisy `Source 2` + `Source 3` records (`business_name`, `business_address`, `country`), evaluated by per-entity **Official Macro $F_{0.5}$** (including 0-match entities) with an **unseen test country (`France`)**.
- **Native ForgeML Execution (Zero Custom Glue Scripts):**
  - **Stage-0 Blocking (`forgeml.retrieval.build_candidate_pairs`):** Blocked `2,500` S1 entities (1,250 US + 1,250 India) against `28,746` S2+S3 candidates (`71.8M` pairs) → **`67,820` candidate pairs (`99.91%` reduction)** with **`99.22%` recall ceiling (`8,678 / 8,746` true links)** in **`24.76s`**, generating **33 domain-agnostic pairwise + group-relative features**.
  - **Auto-Tournament + Optuna HPO + OOF Stacking (`f0_5`, Group-Split by `left_entity_id`, dropping `country` for open-set generalization):**
    - **#1 `Stacking Ensemble (linear + catboost + lightgbm)`:** `f0_5 = 0.98989 ± 0.00040` *(winner!)*
    - **#2 `Linear (Optuna HPO 5t)`:** `f0_5 = 0.98978 ± 0.00077` *(beat default `0.98963`)*
    - **#3 `CatBoost (Optuna HPO 5t)`:** `f0_5 = 0.98973 ± 0.00090` *(beat default `0.98932`)*
    - **#4–#10:** Linear (`0.98963`), CatBoost (`0.98932`), LightGBM (`0.98885`), Extra Trees (`0.98874`), XGBoost (`0.98845`), HistGB (`0.98783`), Random Forest (`0.98666`).
  - **Untouched 500-Entity Holdout:**
    - Bundled optimal $F_{0.5}$ threshold = **`0.8000`** (auto-tuned via Isotonic Calibration + threshold search).
    - **Official Macro $F_{0.5}$ = `0.98157`** (Precision `99.07%`, Recall `96.76%`, 0-match exact rate `96.30%`, US slice `0.99443`, India slice `0.96871`).
    - **Single-row p99 serving latency:** **`9.21 ms`** (`p50 = 6.17 ms`), passing the `50 ms` SLA gate.
  - **Open-Set Zero-Shot Country Shift (`Train US Only → Test 100% Unseen India`, `n = 1,250` entities):**
    - **Official Macro $F_{0.5}$ = `0.95735`** (Precision `98.56%`, Recall `92.42%`, 0-match exact rate `94.81%`).

### Real ForgeML Gaps Discovered & Fixed Directly in Core Code
1. **Same-Name ID Collision Bug (`src/forgeml/retrieval.py`):** When both left and right tables shared `entity_id`, `row[right_id_col]` overwrote `row[left_id_col]`, breaking group-by and losing query IDs. **Fixed:** auto-namespaces to `left_<col>` / `right_<col>` + regression-tested.
2. **Dropped `block_by` Slice Column (`src/forgeml/retrieval.py`):** Partition key (`country`) wasn't carried into output pairs, blocking slice/domain-shift analysis. **Fixed:** now preserved cleanly on output pairs (excluded from model features when configured).
3. **Slow Brute-Force Retrieval & Missing Group-Relative Rank Signals (`src/forgeml/retrieval.py`):** Replaced sklearn brute `NearestNeighbors` with chunked sparse matmul top-K (`M_l @ M_r.T` + `argpartition`) and added acronym similarity, exact-norm match, multi-source index, `rank_in_group`, `ratio_to_best_in_group`, and `gap_to_best_mean_in_group`.
4. **4x–12x Nested Calibration Bottleneck (`src/forgeml/trainers/tabular_trainer.py`, `src/forgeml/tournament.py`):** Previously `_fit_single_pipeline()` fit an uncalibrated estimator and threw it away before running 3-fold `CalibratedClassifierCV` — AND ran it on every tournament/HPO/stacking screening fold (causing `621s` tournament + `287s` final stacking fit). **Fixed:** eliminated the throwaway pre-fit, capped stacking calibration CV at 2 folds, and deferred inner calibration to the final winner unless optimizing `brier_score`/`log_loss` (~3x–4x speedup!).

---

## Queued Challenges for Next Sessions
2. **Multimodal Product Pricing** *(Text + Image + Specs → `SMAPE`)*
3. **Time-Series Demand / Sales Forecasting** *(Multi-entity causal `TimeSeriesSplit` + lags/rolling → `RMSE`/`SMAPE`)*
4. **Extreme-Imbalance Credit Card / Financial Fraud** *(<0.2% positives → `PR-AUC`, `Recall@1%FPR`, `expected_cost`)*
5. **Medical Screening Asymmetric Risk** *(Minimizing missed diagnoses → `F2`, calibration, subgroup slice fairness)*
6. **Search / E-Commerce Learning-to-Rank** *(`XGBRanker`/`LGBMRanker`/`CatBoost YetiRank` → `NDCG@10`, `MRR`)*
7. **Unsupervised Cybersecurity / Industrial Anomaly Detection** *(Zero/scarce labels → PyTorch Autoencoder, Isolation Forest, LOF)*
8. **Multi-Table Relational Credit Default** *(Home Credit–style 1-to-many joins + aggregations → `ROC-AUC` + Optuna + Stacking)*
9. **NLP-Tabular Multilingual Reviews / Support Ticket Routing** *(Free-text embeddings + tabular metadata)*
10. **Vision Classification + Grad-CAM Saliency** *(Real image dataset via `timm_vision` on RTX 5070 Ti)*
