"""Declarative multi-table relational joins & 1-to-many aggregations (DuckDB + pandas fallback)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from forgeml.config import TableJoinConfig
from forgeml.data.clean import load_dataframe


def _aggregate_secondary(
    right_df: pd.DataFrame,
    *,
    right_on: str,
    aggregations: dict[str, list[str]],
    prefix: str,
) -> pd.DataFrame:
    """Aggregate a 1-to-many secondary table cleanly by right_on before joining."""
    if right_on not in right_df.columns:
        raise ValueError(
            f"Join key '{right_on}' not found in secondary table: {list(right_df.columns)}"
        )

    agg_spec: dict[str, list[str]] = {}
    for col, funcs in aggregations.items():
        if col not in right_df.columns:
            raise ValueError(f"Aggregation column '{col}' not found in secondary table.")
        agg_spec[col] = list(funcs)

    if not agg_spec:
        # Default safe deduplication if no explicit aggregations specified
        deduped = right_df.drop_duplicates(subset=[right_on]).copy()
        rename_map = {c: f"{prefix}_{c}" for c in deduped.columns if c != right_on and prefix}
        return deduped.rename(columns=rename_map)

    grouped = right_df.groupby(right_on, as_index=False).agg(agg_spec)
    flat_cols: list[str] = []
    for col_tuple in grouped.columns:
        if isinstance(col_tuple, tuple):
            base, fn = col_tuple
            if not fn or base == right_on:
                flat_cols.append(str(base))
            else:
                name = f"{base}_{fn}"
                flat_cols.append(f"{prefix}_{name}" if prefix else name)
        else:
            flat_cols.append(str(col_tuple))
    grouped.columns = flat_cols
    return grouped


def apply_relational_joins(
    primary_df: pd.DataFrame,
    joins: list[TableJoinConfig],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Declaratively aggregate and join one or more secondary tables onto primary_df."""
    if not joins:
        return primary_df, []

    result = primary_df.copy()
    audit: list[dict[str, Any]] = []

    for idx, jcfg in enumerate(joins):
        if jcfg.left_on not in result.columns:
            raise ValueError(
                f"Primary table missing join key '{jcfg.left_on}' (cols={list(result.columns)})."
            )
        sec_df = load_dataframe(jcfg.path)
        prefix = jcfg.prefix or f"j{idx + 1}"
        agg_df = _aggregate_secondary(
            sec_df,
            right_on=jcfg.right_on,
            aggregations=jcfg.aggregations,
            prefix=prefix,
        )

        # Align join key dtype cleanly when merging string vs int IDs
        if result[jcfg.left_on].dtype != agg_df[jcfg.right_on].dtype:
            result[jcfg.left_on] = result[jcfg.left_on].astype(str)
            agg_df[jcfg.right_on] = agg_df[jcfg.right_on].astype(str)

        before_cols = len(result.columns)
        merged = result.merge(
            agg_df,
            how=jcfg.how,
            left_on=jcfg.left_on,
            right_on=jcfg.right_on,
            suffixes=("", f"_{prefix}"),
        )
        if jcfg.right_on != jcfg.left_on and jcfg.right_on in merged.columns:
            merged = merged.drop(columns=[jcfg.right_on])

        audit.append(
            {
                "secondary_path": jcfg.path,
                "left_on": jcfg.left_on,
                "right_on": jcfg.right_on,
                "how": jcfg.how,
                "secondary_rows": len(sec_df),
                "aggregated_keys": len(agg_df),
                "columns_added": len(merged.columns) - before_cols,
                "rows_after": len(merged),
            }
        )
        result = merged

    return result, audit
