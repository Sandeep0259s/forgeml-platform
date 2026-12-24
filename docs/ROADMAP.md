# ForgeML Platform Roadmap

## v1 — Completed & Verified
- **Guided Local MLOps Control Plane (Unified Port `5000` UI + CLI):**
  - Automatic dataset profiler, Stage 1 split/leakage validator, Feature Audit (constant, high-missing, collinear, skewed, ID-like, group-column detection), and YAML compiler with diffs.
  - Zero-leakage, train-only Feature Engineering & Feature Selection bundled inside exported serving pipelines (`auto`/standard/robust/minmax scaling, `log1p`/`yeo_johnson`, `onehot`/`ordinal`/`frequency`, datetime expansion, missingness indicators, `mutual_info`/`l1`/`model_importance`).
  - **All 12 built-in supervised tabular model families** (`linear`, `naive_bayes`, `knn`, `svm`, `decision_tree`, `random_forest`, `extra_trees`, `gradient_boosting`, `xgboost`, `lightgbm`, `catboost`, `mlp`) + **unlimited custom models** (`adapter: "custom"` `class_path` + auto-discovered `custom_adapters/*.py` `BaseTrainer` plugins) + **Small LLM QLoRA 4-bit SFT** (`qlora_sft`).
  - **All 4 tabular problem types:** Binary Classification, Multiclass Classification, Multi-Label Classification, and Regression.
  - **Auto-Tournament Mode:** Fair multi-model, multi-preset / custom-grid, multi-split (`cv_5fold`, `cv_3fold`, `holdout_80_20`, `holdout_70_30`, `train_val_test_70_15_15`), group-aware anti-leakage benchmarking with live SSE leaderboard and automatic winner promotion.
  - **Stage 3 Evaluation & Promotion Gate + Stage 4 Atomic Serving:** SHAP explainability, ROC/PR/Confusion/Per-Label-F1/Residual plots, strict HTTP 422 `schema.json` validation, MLflow SQLite tracking, and live `POST /predict/<model_id>`.

---

## v2 — General-Purpose Real-World ML Platform (All 10 Production Pillars)
Designed as **reusable YAML/UI platform primitives** (no one-off competition glue code), calibrated for local RTX 5070 Ti (12 GB VRAM) / 32 GB RAM (`conda` env `ml`):

### v2.1 — Rich Data, Text, Time-Series & Out-of-Core Engine
1. **Native Free-Text & Multilingual Embedding Columns (`features.py`):**
   - Auto-detect free-text columns (high cardinality + multi-word strings) inside the profiler.
   - Train-only featurizers bundled into the serving pipeline: **TF-IDF (word + char n-grams + TruncatedSVD)** and **GPU Sentence-Transformers / multilingual embeddings** (handles English, Hindi, Tamil, French, etc.) — unlocking NLP-tabular hybrids, product pricing, ticket routing, and text matching out of the box.
2. **Time-Series & Temporal Causality (`time_column`):**
   - Expanding & rolling **`TimeSeriesSplit`** (blocks future-into-past leakage in Stage 1).
   - Declarative **lag, rolling-window, diff, and calendar/cyclical features** + multi-horizon forecasting & temporal Auto-Tournament.
3. **Out-of-Core / Beyond-RAM Data Engine (10M–100M+ Rows):**
   - Lazy/columnar **DuckDB + Polars + Parquet** ingestion and preprocessing backend so multi-GB tables stream cleanly without exhausting 32 GB RAM.

### v2.2 — Real-World Decision Quality: Asymmetric Costs, Calibration, Slices & New Problem Families
4. **Asymmetric Costs, Custom Metrics, Calibration & Threshold Optimization:**
   - First-class support for **$F_\beta$ ($F_{0.5}$, $F_2$), SMAPE, Recall@X%FPR, and custom cost/profit matrices** in evaluation, Auto-Tournament, and promotion gates.
   - Automatic **Platt / Isotonic probability calibration** and **OOF decision-threshold optimization** stored directly in the promoted `prod/` bundle.
5. **Slice-Based Evaluation & Open-Set / OOD Generalization:**
   - Per-subgroup evaluation tables & plots (by country, cohort, region, or time window) plus **worst-slice promotion guardrails** (prevents a 95% global model from shipping with 45% subgroup accuracy).
   - Input OOD / unseen-category & distribution-shift scoring at inference time.
6. **Unsupervised, Anomaly Detection & Weakly Labeled Tasks:**
   - New task types: **`anomaly_detection`** (Isolation Forest, Local Outlier Factor, One-Class SVM, PyTorch Autoencoder) and **`clustering`** (K-Means, HDBSCAN, GMM) + uncertainty/active-learning sampling hooks for unlabeled or `<0.1%` rare-event data.
7. **Ranking & Recommendation (`learning_to_rank`):**
   - Pairwise/listwise ranking trainers (`XGBRanker`, `LGBMRanker`, `CatBoost YetiRank`) grouped by `query_id` / `session_id` / `entity_id`, optimizing **`NDCG@K`, `MRR`, `MAP@K`, and `Recall@K`**.

### v2.3 — Multi-Table Relational, Two-Stage Retrieval & True Multimodal
8. **Multi-Table Relational Joins & Generic Two-Stage `Retrieve → Rerank` Pipelines:**
   - Declarative YAML multi-table joins and temporal/group aggregations (DuckDB/Polars) for fraud (users + txns + devices), healthcare (patients + labs + visits), and e-commerce.
   - Reusable **Stage 0 Blocking / Candidate Generation** primitive (**FAISS ANN + BM25 / TF-IDF hybrid retrieval** + pairwise similarity featurizer) feeding directly into ForgeML's tabular/ranking trainers — solving Entity Resolution, Search, and Recommendations with zero bespoke glue scripts.
9. **True Vision & Multimodal Fusion (`timm_vision` + `multimodal_fusion`):**
   - Image classification/regression via `timm` (ConvNeXt, EfficientNet, Swin, ViT) with Grad-CAM saliency plots and ONNX/TorchScript export.
   - Unified **Multimodal Fusion** combining tabular + text embeddings + image embeddings (e.g., product pricing, medical imaging + EHR + clinical notes).

### v2.4 — HPO, Ensembling & Post-Deployment Production Reality
10. **Bayesian HPO (Optuna), Stacking Ensembles & Post-Deployment Lifecycle Ops:**
    - Automated **Optuna / Hyperband** tuning on top Auto-Tournament finalists + stacking/blending meta-learners.
    - **Latency & Throughput Promotion Gate** (`p95`/`p99` ms budget alongside offline accuracy).
    - **Drift Monitoring & Continuous Training (CT):** Live prediction logging, KS/PSI/Evidently data & concept drift detection on `prod/`, delayed-label feedback ingestion, and automated Prefect retraining triggers.
    - **Production Serving Gateway:** Canary/shadow traffic splitting, instant A/B rollback, telemetry, and auto-generated Model Cards.

---

## v3 — Generative Vision / Image Generation
- Fine-tuning & serving diffusion / image-generation adapters (e.g., SDXL / Flux LoRA / DreamBooth) calibrated for 12 GB VRAM with prompt-safety guardrails and visual evaluation grids.
