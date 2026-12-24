"""Tests for ForgeML v2.3: Multi-Table Joins, Retrieve->Rerank, timm_vision & Multimodal Fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from forgeml.config import (
    DatasetConfig,
    EvaluationConfig,
    ExportConfig,
    FeatureEngineeringConfig,
    HardwareConfig,
    MLflowConfig,
    RunConfig,
    TableJoinConfig,
)
from forgeml.retrieval import RetrievalConfig, build_candidate_pairs
from forgeml.serving.app import create_app
from forgeml.tournament import TournamentRequest, run_auto_tournament
from pipelines.train_promote_flow import train_promote_flow


def _save_synthetic_png(path: Path, rgb: tuple[float, float, float]) -> str:
    import matplotlib.image as mpimg

    img = np.zeros((32, 32, 3), dtype=np.float32)
    img[:, :, 0] = np.clip(rgb[0], 0.0, 1.0)
    img[:, :, 1] = np.clip(rgb[1], 0.0, 1.0)
    img[:, :, 2] = np.clip(rgb[2], 0.0, 1.0)
    # Add a central square pattern so gradient/saliency is non-trivial
    img[8:24, 8:24, :] = np.clip(1.0 - img[8:24, 8:24, :] * 0.5, 0.0, 1.0)
    mpimg.imsave(str(path), img)
    return str(path)


def test_declarative_multi_table_relational_joins_and_aggregations(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_users = 150
    users = pd.DataFrame(
        {
            "user_id": [f"U{i:04d}" for i in range(n_users)],
            "account_age": rng.integers(10, 1000, size=n_users),
            "tier": rng.choice(["basic", "pro", "enterprise"], size=n_users),
        }
    )

    txn_rows = []
    fraud_labels = []
    for i in range(n_users):
        uid = f"U{i:04d}"
        is_fraud = int(i % 5 == 0)
        fraud_labels.append(is_fraud)
        n_tx = int(rng.integers(3, 10))
        for _ in range(n_tx):
            amt = float(rng.normal(950, 120) if is_fraud else rng.normal(80, 25))
            intl = int(rng.random() < (0.8 if is_fraud else 0.05))
            txn_rows.append({"user_id": uid, "amount": max(1.0, round(amt, 2)), "is_intl": intl})

    users["is_fraud"] = fraud_labels
    users_csv = tmp_path / "users.csv"
    txns_csv = tmp_path / "transactions.csv"
    users.to_csv(users_csv, index=False)
    pd.DataFrame(txn_rows).to_csv(txns_csv, index=False)

    join_cfg = TableJoinConfig(
        path=str(txns_csv),
        left_on="user_id",
        right_on="user_id",
        how="left",
        prefix="txn",
        aggregations={"amount": ["count", "mean", "max"], "is_intl": ["sum"]},
    )

    # Full 4-stage pipeline with declarative 1-to-many join (zero glue scripts!)
    cfg = RunConfig(
        run_id="fraud_rel_v1",
        model_id="fraud_relational",
        adapter="random_forest",
        task_type="classification",
        dataset=DatasetConfig(
            path=str(users_csv),
            target_column="is_fraud",
            group_column="user_id",
            joins=[join_cfg],
            test_size=0.2,
            val_size=0.15,
        ),
        hyperparameters={"n_estimators": 40, "max_depth": 5},
        evaluation=EvaluationConfig(primary_metric="f1_macro", min_improvement=0.0),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"),
        hardware=HardwareConfig(device="cpu"),
    )
    out = train_promote_flow(
        cfg,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=tmp_path / "prod",
    )
    assert out["promoted"] is True
    assert out["stages"][2]["primary_score"] > 0.90

    # Also verify relational joins work directly in Auto-Tournament
    summary = run_auto_tournament(
        TournamentRequest(
            dataset_path=str(users_csv),
            model_id="fraud_rel_tourney",
            task_type="classification",
            target_column="is_fraud",
            group_column="user_id",
            joins=[join_cfg],
            models=["linear", "random_forest"],
            depth="fast",
            split_schemes=["holdout_80_20"],
            promote_winner=False,
        ),
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        runs_config_dir=tmp_path / "runs",
    )
    assert summary.winner is not None and summary.winner.mean_score is not None
    assert summary.winner.mean_score > 0.90


def test_generic_two_stage_retrieve_to_rerank_and_api(tmp_path: Path) -> None:
    left_df = pd.DataFrame(
        [
            {
                "s1_id": "S1-1",
                "name": "Apex Coffee Roasters LLC",
                "addr": "120 Main St, Seattle, WA",
                "country": "US",
            },
            {
                "s1_id": "S1-2",
                "name": "Bright Smile Dental Care",
                "addr": "445 Oak Ave, Austin, TX",
                "country": "US",
            },
            {
                "s1_id": "S1-3",
                "name": "Rajesh Electronics Pvt Ltd",
                "addr": "14 MG Road, Bengaluru, KA",
                "country": "India",
            },
            {
                "s1_id": "S1-4",
                "name": "Boulangerie Lumiere SAS",
                "addr": "22 Rue de Rivoli, Paris",
                "country": "France",
            },
        ]
    )
    right_df = pd.DataFrame(
        [
            {
                "s2_id": "S2-10",
                "name": "Apex Coffee Roasters",
                "addr": "120 Main Street, Seattle, WA",
                "country": "US",
            },
            {
                "s2_id": "S2-11",
                "name": "Apex Hardware Supply",
                "addr": "999 Pine Blvd, Seattle, WA",
                "country": "US",
            },
            {
                "s2_id": "S2-20",
                "name": "Bright Smile Dental",
                "addr": "445 Oak Avenue, Austin, TX",
                "country": "US",
            },
            {
                "s2_id": "S2-30",
                "name": "राजेश इलेक्ट्रॉनिक्स",
                "addr": "14 MG Road, Bengaluru, Karnataka",
                "country": "India",
            },
            {
                "s2_id": "S2-40",
                "name": "Boulangerie Lumière",
                "addr": "22 Rue de Rivoli, Paris",
                "country": "France",
            },
            {
                "s2_id": "S2-41",
                "name": "Cafe du Coin",
                "addr": "88 Avenue Victor Hugo, Lyon",
                "country": "France",
            },
        ]
    )
    gt_df = pd.DataFrame(
        [
            {"s1_id": "S1-1", "matched": "S2-10"},
            {"s1_id": "S1-2", "matched": "S2-20"},
            {"s1_id": "S1-3", "matched": "S2-30"},
            {"s1_id": "S1-4", "matched": "S2-40"},
        ]
    )
    l_csv, r_csv, g_csv = tmp_path / "left.tsv", tmp_path / "right.tsv", tmp_path / "gt.tsv"
    out_csv = tmp_path / "pairs.csv"
    left_df.to_csv(l_csv, sep="\t", index=False)
    right_df.to_csv(r_csv, sep="\t", index=False)
    gt_df.to_csv(g_csv, sep="\t", index=False)

    for mode in ("tfidf_char", "bm25"):
        pairs_df, res = build_candidate_pairs(
            RetrievalConfig(
                left_path=str(l_csv),
                right_paths=[str(r_csv)],
                left_id_col="s1_id",
                right_id_col="s2_id",
                text_fields=[("name", "name"), ("addr", "addr")],
                block_by="country",
                retriever=mode,
                top_k=3,
                min_sim=0.10,
                ground_truth_path=str(g_csv),
                output_path=str(out_csv),
            )
        )
        assert res.n_pairs >= 4
        assert res.recall_ceiling == 1.0  # All 4 matches (incl. Hindi & French!) recalled
        assert "is_match" in pairs_df.columns
        assert "country" in pairs_df.columns
        assert "rank_in_group" in pairs_df.columns
        assert out_csv.exists()

    # Regression test (v2.5 Gauntlet #1): identical left & right ID column names must not collide
    l_same = left_df.rename(columns={"s1_id": "entity_id"})
    r_same = right_df.rename(columns={"s2_id": "entity_id"})
    l_same_csv, r_same_csv = tmp_path / "l_same.tsv", tmp_path / "r_same.tsv"
    l_same.to_csv(l_same_csv, sep="\t", index=False)
    r_same.to_csv(r_same_csv, sep="\t", index=False)
    same_df, same_res = build_candidate_pairs(
        RetrievalConfig(
            left_path=str(l_same_csv),
            right_paths=[str(r_same_csv)],
            left_id_col="entity_id",
            right_id_col="entity_id",
            text_fields=[("name", "name"), ("addr", "addr")],
            block_by="country",
            retriever="tfidf_char",
            top_k=3,
            ground_truth_path=str(g_csv),
        )
    )
    assert same_res.recall_ceiling == 1.0
    assert {"left_entity_id", "right_entity_id", "country"}.issubset(same_df.columns)
    assert same_df["left_entity_id"].str.startswith("S1-").all()
    assert same_df["right_entity_id"].str.startswith("S2-").all()

    # Verify REST API /api/retrieval/build-pairs endpoint
    app = create_app(prod_dir=tmp_path / "prod", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = TestClient(app)
    resp = client.post(
        "/api/retrieval/build-pairs",
        json={
            "left_path": str(l_csv),
            "right_paths": [str(r_csv)],
            "left_id_col": "s1_id",
            "right_id_col": "s2_id",
            "text_fields": [["name", "name"], ["addr", "addr"]],
            "block_by": "country",
            "retriever": "tfidf_char",
            "top_k": 3,
            "ground_truth_path": str(g_csv),
        },
    )
    assert resp.status_code == 200
    assert resp.json()["recall_ceiling"] == 1.0


def test_timm_vision_and_multimodal_fusion_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    vis_rows = []
    mm_rows = []
    class_colors = {
        "red_item": (0.90, 0.10, 0.10),
        "green_item": (0.10, 0.88, 0.12),
        "blue_item": (0.12, 0.15, 0.92),
    }
    class_names = list(class_colors.keys())
    for i in range(45):
        cls = class_names[i % 3]
        base_rgb = class_colors[cls]
        noisy = tuple(float(np.clip(c + rng.normal(0, 0.04), 0, 1)) for c in base_rgb)
        img_p = _save_synthetic_png(img_dir / f"img_{i:03d}.png", noisy)
        vis_rows.append({"image_path": img_p, "label": cls})

        weight = float(rng.uniform(0.5, 5.0))
        base_price = {"red_item": 25.0, "green_item": 60.0, "blue_item": 110.0}[cls]
        desc = f"premium deluxe {cls.replace('_', ' ')} edition pack lightweight quality item_{i}"
        price = round(base_price + 8.0 * weight + float(rng.normal(0, 1.5)), 2)
        mm_rows.append(
            {
                "image_path": img_p,
                "description": desc,
                "weight_kg": round(weight, 2),
                "category": cls,
                "price": price,
            }
        )

    vis_csv = tmp_path / "vision_manifest.csv"
    mm_csv = tmp_path / "multimodal_pricing.csv"
    pd.DataFrame(vis_rows).to_csv(vis_csv, index=False)
    pd.DataFrame(mm_rows).to_csv(mm_csv, index=False)

    # 1. timm_vision end-to-end (fast_histogram keeps CI sub-second; real timm tested in conda ml!)
    cfg_v = RunConfig(
        run_id="vis_v1",
        model_id="color_vision",
        adapter="timm_vision",
        task_type="image_classification",
        dataset=DatasetConfig(
            path=str(vis_csv),
            target_column="label",
            image_column="image_path",
            test_size=0.2,
            val_size=0.15,
        ),
        hyperparameters={"backbone": "fast_histogram", "head": "linear", "svd_components": 16},
        evaluation=EvaluationConfig(primary_metric="f1_macro", min_improvement=0.0),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"),
        hardware=HardwareConfig(device="cpu"),
    )
    out_v = train_promote_flow(
        cfg_v,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=tmp_path / "prod",
    )
    assert out_v["promoted"] is True
    assert out_v["stages"][2]["primary_score"] > 0.90
    assert (
        tmp_path / "eval" / "color_vision" / "vis_v1" / "plots" / "gradcam_saliency.png"
    ).exists()

    # 2. multimodal_fusion (Tabular + Free-Text + Vision -> Price Regression with SMAPE!)
    cfg_mm = RunConfig(
        run_id="mm_price_v1",
        model_id="product_pricing_mm",
        adapter="multimodal_fusion",
        task_type="multimodal_regression",
        dataset=DatasetConfig(
            path=str(mm_csv),
            target_column="price",
            image_column="image_path",
            test_size=0.2,
            val_size=0.15,
        ),
        feature_engineering=FeatureEngineeringConfig(
            text_strategy="tfidf_char", text_svd_components=8
        ),
        hyperparameters={
            "backbone": "fast_histogram",
            "head_adapter": "linear",
            "image_svd_components": 12,
        },
        evaluation=EvaluationConfig(
            primary_metric="smape", higher_is_better=False, min_improvement=0.0
        ),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"),
        hardware=HardwareConfig(device="cpu"),
    )
    out_mm = train_promote_flow(
        cfg_mm,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=tmp_path / "prod",
    )
    assert out_mm["promoted"] is True
    assert out_mm["stages"][2]["primary_score"] < 15.0  # SMAPE < 15%

    # 3. Serve BOTH Vision & Multimodal models live via FastAPI!
    app = create_app(prod_dir=tmp_path / "prod", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = TestClient(app)

    rv = client.post("/predict/color_vision", json={"image_path": vis_rows[0]["image_path"]})
    assert rv.status_code == 200
    assert rv.json()["prediction"] == vis_rows[0]["label"]
    assert rv.json()["heatmap_uri"] == "/models/color_vision/plots/gradcam_saliency.png"

    rm = client.post(
        "/predict/product_pricing_mm",
        json={
            "image_path": mm_rows[0]["image_path"],
            "description": mm_rows[0]["description"],
            "weight_kg": mm_rows[0]["weight_kg"],
            "category": mm_rows[0]["category"],
        },
    )
    assert rm.status_code == 200
    assert isinstance(rm.json()["prediction"], float)
