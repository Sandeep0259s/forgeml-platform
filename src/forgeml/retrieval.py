"""Generic two-stage Retrieve -> Rerank & Entity Resolution blocking/featurization engine (v2.3)."""

from __future__ import annotations

import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from forgeml.data.clean import load_dataframe

RetrieverMode = Literal["tfidf_char", "bm25", "faiss_dense", "hybrid"]

_LEGAL_SUFFIXES = {
    "inc",
    "incorporated",
    "llc",
    "llp",
    "ltd",
    "limited",
    "pvt",
    "private",
    "corp",
    "corporation",
    "co",
    "company",
    "plc",
    "sarl",
    "sas",
    "sa",
    "gmbh",
}


class RetrievalConfig(BaseModel):
    """Reusable Stage-0 Blocking & Pairwise Featurization config for ER, Search, and RecSys."""

    left_path: str = Field(..., min_length=1, description="Primary/query table path.")
    right_paths: list[str] = Field(
        ..., min_length=1, description="One or more candidate table paths."
    )
    left_id_col: str = Field(..., min_length=1)
    right_id_col: str = Field(..., min_length=1)
    text_fields: list[tuple[str, str]] = Field(
        ...,
        min_length=1,
        description="Pairs of (left_col, right_col) to block and score similarity across.",
    )
    block_by: str | None = Field(
        default=None, description="Optional exact partition key (e.g. country, category)."
    )
    retriever: RetrieverMode = "tfidf_char"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    top_k: int = Field(default=15, ge=1, le=200)
    min_sim: float = Field(default=0.12, ge=0.0, le=1.0)
    max_left_rows: int | None = Field(default=None, ge=10)
    max_right_rows: int | None = Field(default=None, ge=10)
    ground_truth_path: str | None = Field(
        default=None,
        description="Optional ground-truth TSV/CSV with (left_id, right_id) or delimited matches.",
    )
    gt_left_col: str | None = None
    gt_right_col: str | None = None
    gt_delimiter: str | None = ","
    output_path: str | None = None


class RetrievalResult(BaseModel):
    """Summary of Stage-0 candidate generation & pairwise feature matrix."""

    n_left: int
    n_right: int
    n_pairs: int
    avg_candidates_per_left: float
    reduction_ratio: float
    recall_ceiling: float | None = None
    positives_found: int | None = None
    feature_columns: list[str] = Field(default_factory=list)
    output_path: str | None = None
    elapsed_sec: float = 0.0


def _strip_accents(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


def _has_non_latin(s: str) -> int:
    return int(any(ord(ch) > 0x024F and ch.isalpha() for ch in s))


def _norm_text(s: str) -> str:
    s = _strip_accents(s.lower())
    s = re.sub(r"\.(com|in|net|org|co|fr|io)\b", " ", s)
    s = re.sub(r"\bnull\b", " ", s)
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    toks = [t for t in s.split() if t not in _LEGAL_SUFFIXES]
    return " ".join(toks) if toks else re.sub(r"[^a-z0-9\s]", " ", s).strip()


def _extract_nums(s: str) -> set[str]:
    return {re.sub(r"^0+", "", m) or "0" for m in re.findall(r"\d+", s)}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _overlap_min(a: set[str], b: set[str]) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def _seq_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def _bm25_retrieve(
    left_texts: list[str],
    right_texts: list[str],
    top_k: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[list[tuple[int, float]]]:
    """Pure-Python fast inverted-index BM25Okapi top-K retriever."""
    n_docs = len(right_texts)
    doc_toks = [t.split() for t in right_texts]
    doc_lens = [len(toks) for toks in doc_toks]
    avgdl = sum(doc_lens) / max(n_docs, 1)

    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, toks in enumerate(doc_toks):
        for term, tf in Counter(toks).items():
            postings[term].append((idx, tf))

    idf = {
        term: math.log((n_docs - len(plist) + 0.5) / (len(plist) + 0.5) + 1.0)
        for term, plist in postings.items()
    }

    results: list[list[tuple[int, float]]] = []
    for q in left_texts:
        q_toks = set(q.split())
        scores: dict[int, float] = defaultdict(float)
        for term in q_toks:
            if term not in postings:
                continue
            w = idf[term]
            for doc_idx, tf in postings[term]:
                dl = doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * dl / max(avgdl, 1e-6))
                scores[doc_idx] += w * (tf * (k1 + 1.0)) / max(denom, 1e-6)
        if not scores:
            results.append([])
            continue
        top_items = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        max_s = max(top_items[0][1], 1e-6)
        results.append([(d, s / max_s) for d, s in top_items])
    return results


def _faiss_dense_retrieve(
    left_texts: list[str],
    right_texts: list[str],
    top_k: int,
    embedding_model: str,
) -> list[list[tuple[int, float]]]:
    """GPU/CPU Sentence-Transformers dense embeddings + FAISS IndexFlatIP ANN retrieval."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embedding_model)
    emb_r = np.asarray(
        model.encode(
            right_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True
        ),
        dtype=np.float32,
    )
    emb_l = np.asarray(
        model.encode(left_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True),
        dtype=np.float32,
    )
    k = min(top_k, len(right_texts))
    try:
        import faiss

        index = faiss.IndexFlatIP(emb_r.shape[1])
        index.add(emb_r)
        sims, inds = index.search(emb_l, k)
    except ImportError:
        nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
        nn.fit(emb_r)
        dists, inds = nn.kneighbors(emb_l)
        sims = 1.0 - dists

    out: list[list[tuple[int, float]]] = []
    for i in range(len(left_texts)):
        out.append(
            [(int(inds[i, p]), max(0.0, float(sims[i, p]))) for p in range(k) if inds[i, p] >= 0]
        )
    return out


def _tfidf_char_retrieve(
    left_texts: list[str],
    right_texts: list[str],
    top_k: int,
    chunk_size: int = 512,
) -> tuple[list[list[tuple[int, float]]], Any, Any]:
    """Fast chunked sparse char n-gram (3,5) TF-IDF cosine retriever returning top-K + matrices."""
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        max_features=120_000,
        dtype=np.float32,
        sublinear_tf=True,
    )
    safe_r = [t if t.strip() else "_" for t in right_texts]
    safe_l = [t if t.strip() else "_" for t in left_texts]
    M_r = vec.fit_transform(safe_r)
    M_l = vec.transform(safe_l)
    n_left = len(left_texts)
    n_right = len(right_texts)
    k = min(top_k, n_right)
    out: list[list[tuple[int, float]]] = []

    if n_left == 0 or n_right == 0 or k == 0:
        return [[] for _ in range(n_left)], M_l, M_r

    M_r_T = M_r.T.tocsc()
    for start in range(0, n_left, chunk_size):
        end = min(start + chunk_size, n_left)
        # TF-IDF rows are L2-normalized -> dot product equals exact cosine similarity
        sims_block = (M_l[start:end] @ M_r_T).toarray()
        for row_idx in range(sims_block.shape[0]):
            scores = sims_block[row_idx]
            if k < n_right:
                top_idx = np.argpartition(scores, -k)[-k:]
                top_idx = top_idx[np.argsort(-scores[top_idx])]
            else:
                top_idx = np.argsort(-scores)
            out.append([(int(j), max(0.0, float(scores[j]))) for j in top_idx])
    return out, M_l, M_r


def _acronym(text: str) -> str:
    return "".join(w[0] for w in text.split() if w)


def _acronym_sim(s1: str, s2: str) -> float:
    a1, a2 = _acronym(s1), _acronym(s2)
    if not a1 or not a2:
        return 0.0
    if a1 == a2:
        return 1.0
    if a1 in s2.replace(" ", "") or a2 in s1.replace(" ", ""):
        return 0.85
    return _seq_ratio(a1, a2)


def _load_ground_truth_map(cfg: RetrievalConfig) -> dict[str, set[str]]:
    if not cfg.ground_truth_path:
        return {}
    gt_df = load_dataframe(cfg.ground_truth_path)
    l_col = cfg.gt_left_col or gt_df.columns[0]
    r_col = cfg.gt_right_col or gt_df.columns[1]
    gt_map: dict[str, set[str]] = defaultdict(set)
    for lid, rval in zip(gt_df[l_col], gt_df[r_col], strict=True):
        s_lid = str(lid)
        if pd.isna(rval) or not str(rval).strip():
            gt_map.setdefault(s_lid, set())
            continue
        if cfg.gt_delimiter and cfg.gt_delimiter in str(rval):
            gt_map[s_lid].update(x.strip() for x in str(rval).split(cfg.gt_delimiter) if x.strip())
        else:
            gt_map[s_lid].add(str(rval).strip())
    return dict(gt_map)


def build_candidate_pairs(cfg: RetrievalConfig) -> tuple[pd.DataFrame, RetrievalResult]:
    """Run generic Stage-0 blocking & compute pairwise similarity features ready for ForgeML."""
    t0 = time.perf_counter()
    left_df = load_dataframe(cfg.left_path, max_rows=cfg.max_left_rows)
    right_parts = []
    for src_idx, p in enumerate(cfg.right_paths):
        part = load_dataframe(p, max_rows=cfg.max_right_rows)
        part = part.copy()
        part["__forgeml_r_source_idx"] = src_idx
        right_parts.append(part)
    right_df = (
        pd.concat(right_parts, ignore_index=True)
        .drop_duplicates(subset=[cfg.right_id_col])
        .reset_index(drop=True)
    )
    gt_map = _load_ground_truth_map(cfg)

    # Prevent dict key collision when left & right tables share the same ID column name
    if cfg.left_id_col == cfg.right_id_col:
        left_out_col = f"left_{cfg.left_id_col}"
        right_out_col = f"right_{cfg.right_id_col}"
    else:
        left_out_col = cfg.left_id_col
        right_out_col = cfg.right_id_col

    # Partition by block_by column if configured (e.g. country / category)
    has_block = bool(
        cfg.block_by and cfg.block_by in left_df.columns and cfg.block_by in right_df.columns
    )
    if has_block:
        partitions = [
            (
                bval,
                left_df[left_df[cfg.block_by] == bval],
                right_df[right_df[cfg.block_by] == bval],
            )
            for bval in left_df[cfg.block_by].dropna().unique()
        ]
    else:
        partitions = [(None, left_df, right_df)]

    pair_records: list[dict[str, Any]] = []
    recalled_true = 0

    for block_val, l_part, r_part in partitions:
        if l_part.empty or r_part.empty:
            continue
        l_part = l_part.reset_index(drop=True)
        r_part = r_part.reset_index(drop=True)

        # Normalize each text field pair
        norm_l: list[list[str]] = []
        norm_r: list[list[str]] = []
        raw_l: list[list[str]] = []
        raw_r: list[list[str]] = []
        for lc, rc in cfg.text_fields:
            rl = l_part[lc].fillna("").astype(str).tolist()
            rr = r_part[rc].fillna("").astype(str).tolist()
            raw_l.append(rl)
            raw_r.append(rr)
            norm_l.append([_norm_text(x) for x in rl])
            norm_r.append([_norm_text(x) for x in rr])

        # Retrieve top-K per text field & union per left record
        merged_cands: list[dict[int, dict[str, float]]] = [
            defaultdict(dict) for _ in range(len(l_part))
        ]
        sparse_mats: list[tuple[Any, Any]] = []

        for f_idx in range(len(cfg.text_fields)):
            tf_hits, M_l, M_r = _tfidf_char_retrieve(norm_l[f_idx], norm_r[f_idx], cfg.top_k)
            sparse_mats.append((M_l, M_r))
            if cfg.retriever in {"tfidf_char", "hybrid"}:
                for i, hits in enumerate(tf_hits):
                    for j, sim in hits:
                        merged_cands[i][j][f"f{f_idx}_cos"] = sim
            if cfg.retriever == "bm25":
                bm_hits = _bm25_retrieve(norm_l[f_idx], norm_r[f_idx], cfg.top_k)
                for i, hits in enumerate(bm_hits):
                    for j, sim in hits:
                        merged_cands[i][j][f"f{f_idx}_bm25"] = sim
            if cfg.retriever in {"faiss_dense", "hybrid"}:
                # Combined dense retrieval on concatenated text for hybrid/dense
                dense_hits = _faiss_dense_retrieve(
                    raw_l[f_idx], raw_r[f_idx], cfg.top_k, cfg.embedding_model
                )
                for i, hits in enumerate(dense_hits):
                    for j, sim in hits:
                        merged_cands[i][j][f"f{f_idx}_dense"] = sim

        l_ids = l_part[cfg.left_id_col].astype(str).tolist()
        r_ids = r_part[cfg.right_id_col].astype(str).tolist()
        r_srcs = r_part["__forgeml_r_source_idx"].astype(int).tolist()

        for i, cand_dict in enumerate(merged_cands):
            lid = l_ids[i]
            true_set = gt_map.get(lid, set())
            kept_rids: set[str] = set()
            for j, ch_scores in cand_dict.items():
                # Fill exact char TF-IDF cosine across all fields
                cos_vals: list[float] = []
                row: dict[str, Any] = {
                    left_out_col: lid,
                    right_out_col: r_ids[j],
                }
                if has_block and cfg.block_by is not None:
                    row[cfg.block_by] = str(block_val)
                if len(cfg.right_paths) > 1:
                    row["right_source_idx"] = r_srcs[j]
                for f_idx, (lc, _) in enumerate(cfg.text_fields):
                    prefix = f"f{f_idx}_{re.sub(r'[^a-zA-Z0-9]+', '_', lc).strip('_')}"
                    cos_v = ch_scores.get(f"f{f_idx}_cos")
                    if cos_v is None:
                        M_l, M_r = sparse_mats[f_idx]
                        cos_v = float(M_l[i].dot(M_r[j].T).toarray()[0, 0])
                    cos_vals.append(cos_v)

                    s1, s2 = norm_l[f_idx][i], norm_r[f_idx][j]
                    r1, r2 = raw_l[f_idx][i], raw_r[f_idx][j]
                    t1, t2 = set(s1.split()), set(s2.split())
                    ns1, ns2 = s1.replace(" ", ""), s2.replace(" ", "")

                    row[f"{prefix}_char_cos"] = round(cos_v, 5)
                    row[f"{prefix}_exact_norm"] = int(bool(s1) and s1 == s2)
                    row[f"{prefix}_seq_ratio"] = round(_seq_ratio(s1, s2), 5)
                    row[f"{prefix}_nospace_ratio"] = round(_seq_ratio(ns1, ns2), 5)
                    row[f"{prefix}_acronym_sim"] = round(_acronym_sim(s1, s2), 5)
                    row[f"{prefix}_tok_jaccard"] = round(_jaccard(t1, t2), 5)
                    row[f"{prefix}_tok_overlap"] = round(_overlap_min(t1, t2), 5)
                    row[f"{prefix}_num_jaccard"] = round(
                        _jaccard(_extract_nums(r1), _extract_nums(r2)), 5
                    )
                    row[f"{prefix}_len_ratio"] = round(
                        min(len(s1), len(s2)) / max(1, max(len(s1), len(s2))), 5
                    )
                    row[f"{prefix}_non_latin"] = _has_non_latin(r2)
                    row[f"{prefix}_r_missing"] = int(not r2.strip())
                    if f"f{f_idx}_dense" in ch_scores:
                        row[f"{prefix}_dense_sim"] = round(ch_scores[f"f{f_idx}_dense"], 5)
                    if f"f{f_idx}_bm25" in ch_scores:
                        row[f"{prefix}_bm25_sim"] = round(ch_scores[f"f{f_idx}_bm25"], 5)

                best_sim = max(cos_vals + list(ch_scores.values())) if cos_vals else 0.0
                if best_sim < cfg.min_sim:
                    continue
                row["max_field_cos"] = round(max(cos_vals), 5) if cos_vals else 0.0
                row["mean_field_cos"] = round(float(np.mean(cos_vals)), 5) if cos_vals else 0.0
                row["min_field_cos"] = round(min(cos_vals), 5) if cos_vals else 0.0
                if gt_map:
                    row["is_match"] = int(r_ids[j] in true_set)
                pair_records.append(row)
                kept_rids.add(r_ids[j])
            if true_set:
                recalled_true += len(true_set & kept_rids)

    pairs_df = pd.DataFrame(pair_records)
    if not pairs_df.empty:
        grp = pairs_df.groupby(left_out_col)
        pairs_df["max_cos_in_group"] = grp["max_field_cos"].transform("max")
        pairs_df["mean_cos_in_group"] = grp["mean_field_cos"].transform("max")
        pairs_df["gap_to_best_in_group"] = (
            pairs_df["max_cos_in_group"] - pairs_df["max_field_cos"]
        ).round(5)
        pairs_df["gap_to_best_mean_in_group"] = (
            pairs_df["mean_cos_in_group"] - pairs_df["mean_field_cos"]
        ).round(5)
        pairs_df["ratio_to_best_in_group"] = (
            pairs_df["max_field_cos"] / pairs_df["max_cos_in_group"].clip(lower=1e-5)
        ).round(5)
        pairs_df["rank_in_group"] = grp["mean_field_cos"].rank(ascending=False, method="min")
        pairs_df["cand_count_in_group"] = grp[right_out_col].transform("count")

    if cfg.output_path:
        out_p = Path(cfg.output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == ".parquet":
            pairs_df.to_parquet(out_p, index=False)
        else:
            pairs_df.to_csv(out_p, index=False)

    total_possible = max(1, len(left_df) * len(right_df))
    reduction = 1.0 - (len(pairs_df) / total_possible)
    total_true = sum(
        len(v) for k, v in gt_map.items() if k in set(left_df[cfg.left_id_col].astype(str))
    )
    recall_ceil = round(recalled_true / total_true, 5) if gt_map and total_true > 0 else None

    excluded = {left_out_col, right_out_col, "is_match"}
    if has_block and cfg.block_by is not None:
        excluded.add(cfg.block_by)
    feat_cols = [c for c in pairs_df.columns if c not in excluded]
    summary = RetrievalResult(
        n_left=len(left_df),
        n_right=len(right_df),
        n_pairs=len(pairs_df),
        avg_candidates_per_left=round(len(pairs_df) / max(len(left_df), 1), 2),
        reduction_ratio=round(reduction, 6),
        recall_ceiling=recall_ceil,
        positives_found=int(pairs_df["is_match"].sum()) if "is_match" in pairs_df.columns else None,
        feature_columns=feat_cols,
        output_path=cfg.output_path,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    return pairs_df, summary
