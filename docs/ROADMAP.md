# ForgeML Platform Roadmap

## v1.0.0 — Completed, Tagged & Verified
- Unified Dark/Light Control Plane on port `5000` (Experiments, Guided Setup Wizard, Auto-Tournament, Persistent Live SSE Monitor, Serving Playground, `prod/` Registry).
- All 12 built-in supervised tabular model families + unlimited custom models (`adapter: "custom"` + `custom_adapters/*.py` plugins) + Small LLM QLoRA 4-bit SFT (`qlora_sft`).
- Binary, Multiclass, Multi-Label, Regression, and Instruction SFT tasks.
- Zero-leakage Feature Audit, Engineering & Selection bundled inside serving pipelines.
- Fair multi-model, multi-param, multi-split Auto-Tournament (`cv_5fold`, `cv_3fold`, `holdout_80_20`, `holdout_70_30`, `train_val_test_70_15_15`, plus `GroupKFold`/`GroupShuffleSplit`).
- 4-stage reproducible pipeline with hard leakage failure, SHAP/plots, baseline promotion gate, strict HTTP 422 serving, and atomic `prod/` hot-reload.

---

## v2 — Universal Predictive ML, Cloud Portability & Multi-Challenge Gauntlet
*Goal: Solve any real-world non-generative ML problem directly from ForgeML YAML/UI without bespoke glue code, packaged for both local GPUs and cloud/containerized deployment.*

### v2.1 — Rich Data, Free-Text/Multilingual, Time-Series Causality & Out-of-Core Engine ✅ Completed
1. **Native Free-Text & Multilingual Embedding Columns (`features.py`):**
   - Auto-detect free-text columns (high cardinality + multi-word strings) during profiling.
   - Train-only bundled text featurizers: **TF-IDF (word + char n-grams + TruncatedSVD)** (fast, CPU-safe) and optional **GPU Sentence-Transformers / multilingual embeddings** (English, Hindi, Tamil, French, etc.).
2. **Time-Series & Temporal Causality (`time_column`):**
   - Chronological holdout + expanding/rolling **`TimeSeriesSplit`** (blocks future-into-past leakage in Stage 1).
   - Declarative **lag, rolling-window, diff, and cyclical calendar features** + temporal Auto-Tournament.
3. **Out-of-Core / Beyond-RAM Data Engine (10M–100M+ Rows):**
   - Columnar **DuckDB / Polars / Parquet** ingestion & streaming sampling (plus remote `http://` / `s3://` / `hf://` dataset paths) so multi-GB tables run cleanly within 32 GB RAM.

### v2.2 — Decision Quality & New Predictive Task Families ✅ Completed
4. **Asymmetric Costs, Custom Metrics, Calibration & Threshold Tuning:**
   - First-class **$F_\beta$ ($F_{0.5}$, $F_2$), SMAPE, Recall@X%FPR, and custom cost/profit matrices** in evaluation, Auto-Tournament, and promotion gates.
   - Automatic **Platt / Isotonic probability calibration** and **OOF decision-threshold optimization** stored directly in the promoted `prod/` bundle.
5. **Slice-Based Evaluation & Open-Set / OOD Guardrails:**
   - Per-subgroup evaluation tables & plots (country, cohort, region, time window) + **worst-slice promotion gate** + inference-time OOD scoring.
6. **Unsupervised, Anomaly Detection & Clustering:**
   - New tasks: **`anomaly_detection`** (Isolation Forest, LOF, One-Class SVM, PyTorch Autoencoder) and **`clustering`** (K-Means, HDBSCAN, GMM).
7. **Learning-to-Rank (`learning_to_rank`):**
   - Pairwise/listwise ranking trainers (`XGBRanker`, `LGBMRanker`, `CatBoost YetiRank`) optimizing **`NDCG@K`, `MRR`, `MAP@K`, `Recall@K`**.

### v2.3 — Multi-Table Relational, Two-Stage Retrieval & Vision/Multimodal ✅ Completed
8. **Declarative Multi-Table Joins & Generic Two-Stage `Retrieve → Rerank` Pipelines:**
   - YAML-configured DuckDB multi-table joins & group/temporal aggregations (fraud, EHR, e-commerce).
   - Reusable **Stage 0 Blocking / Candidate Generation** (**FAISS ANN + BM25 / TF-IDF hybrid retrieval** + pairwise similarity featurizer) feeding directly into tabular/ranking trainers.
9. **Vision (`timm_vision`) & Unified Multimodal Fusion (`multimodal_fusion`):**
   - Image classification/regression via `timm` (ConvNeXt, EfficientNet, Swin, ViT) with Grad-CAM saliency maps and ONNX/TorchScript export.
   - Unified tabular + text + image multimodal fusion trainer.

### v2.4 — HPO, Ensembling, Live Drift Ops & Cloud/Container Portability ✅ Completed
10. **Optuna Bayesian HPO & Stacking/Blending Ensembles** on Auto-Tournament finalists.
11. **Production SLA & Drift CT:** **p99 Latency Promotion Gate**, live prediction logging, KS/PSI/Evidently drift detection, and automated Prefect retraining triggers.
12. **Containerization & Cloud-Ready Deployment (Any Device / Any Cloud):**
    - Production **CPU + CUDA GPU Dockerfiles** and one-command `docker-compose.yml` (Control Plane + Serving API + MLflow + persistent volumes) so anyone can run ForgeML on any machine or cloud GPU VM (AWS/GCP/Azure/RunPod).
    - **Env-configurable Cloud Storage & Tracking:** Seamless switch from local `sqlite:///mlflow.db` + `prod/` to remote Postgres/MLflow and **S3 / GCS / MinIO** object stores via `FORGEML_*` env vars, plus optional API key auth for cloud exposure.

### v2.5 — Rolling World ML Challenge Gauntlet (`docs/BENCHMARKS.md`)
- Systematically benchmark ForgeML v2 across **10+ diverse real-world ML challenges** (Amazon ER 2026, Amazon Multimodal Pricing 2025, Time-Series Demand/Energy Forecasting, Fraud/Imbalanced Cost, Medical Screening $F_2$, Search Learning-to-Rank, Unsupervised Cyber/Industrial Anomaly Detection, Multi-Table Credit Default, NLP-Tabular Ticket/Review Prediction, Vision Classification, etc.).
- After each solved challenge: record results & newly discovered gaps in `docs/BENCHMARKS.md`, add missing general-purpose primitives to ForgeML, and **prune raw challenge datasets** to keep local storage clean.

---

## v3 — Generative AI, Frontier Modalities & Distributed Enterprise Scale
- **Image Generation & Editing:** Diffusion / SDXL / Flux **LoRA & DreamBooth** fine-tuning calibrated for 12 GB VRAM, visual evaluation grids, prompt safety guardrails, and serving.
- **Advanced LLM Workflows:** Preference alignment (**DPO / GRPO**), RAG evaluation harness, and quantized **GGUF / llama.cpp / vLLM** production serving.
- **Audio & Video Modalities:** Speech/audio classification, Whisper fine-tuning, and video frame+audio pipelines.
- **Human-in-the-Loop Active Learning UI:** Uncertainty sampling queue + built-in labeling UI for unlabeled/cold-start datasets.
- **Enterprise Serving & Distributed Scale-Out:** Canary/shadow traffic splitting, instant A/B rollback, auto-generated Model Cards, Kubernetes/Helm charts, and multi-GPU / Ray cluster execution.
