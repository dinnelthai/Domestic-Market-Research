"""Master Table 1: Hidden Cabal Graph Discovery via Synchronous Non-Default Gas Fingerprints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

# Enable GPU-accelerated Louvain on Colab A100 when nx-cugraph is installed; transparent CPU fallback
os.environ.setdefault("NX_CUGRAPH_AUTOCONFIG", "True")

import networkx as nx
import polars as pl

from src.config import TRADE_TYPE_BUY, TRADE_TYPE_SELL

MASTER1_SCHEMA: Dict[str, pl.DataType] = {
    "wallet": pl.Utf8,
    "cabal_id": pl.Utf8,
    "cabal_size": pl.Int64,
    "co_tokens_max": pl.Int64,
    "co_sync_events_total": pl.Int64,
    "wallet_tokens_traded": pl.Int64,
    "cabal_tokens_count": pl.Int64,
    "grad_rate": pl.Float64,
    "avg_buy_sell_ratio": pl.Float64,
    "inner_offload_ratio": pl.Float64,
    "cabal_tag": pl.Utf8,
}


def build_master1_cabal_tags(
    trades_df: pl.DataFrame,
    output_path: str | Path | None = None,
    min_cluster_size: int = 3,
    max_bucket_wallets: int = 80,
    louvain_resolution: float = 1.0,
) -> pl.DataFrame:
    """Discover Sybil / Cabal wallet clusters via exact (token_id, block_id, trade_type, gas_lamports) matches."""
    if trades_df.height == 0:
        empty_df = pl.DataFrame(schema=MASTER1_SCHEMA)
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            empty_df.write_parquet(output_path, compression="zstd")
        return empty_df

    # 1. Filter out MEV sandwich vanity prefixes, default gas values, and non-swap events (Spec 3.1)
    candidates = (
        trades_df.filter(
            pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL])
            & (~pl.col("is_mev_bot"))
            & (~pl.col("is_default_gas"))
            & (pl.col("gas_lamports") > 5000)
            & (pl.col("trader_wallet").is_not_null())
            & (pl.col("trader_wallet") != "")
            & (pl.col("trader_wallet") != "0x0")
        )
        .select(["token_id", "block_id", "trade_type", "gas_lamports", "trader_wallet"])
        .unique()
    )

    if candidates.height == 0:
        empty_df = pl.DataFrame(schema=MASTER1_SCHEMA)
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            empty_df.write_parquet(output_path, compression="zstd")
        return empty_df

    # Guard against anomalous public-RPC gas collisions (>max_bucket_wallets in a single block)
    bucket_sizes = (
        candidates.group_by(["token_id", "block_id", "trade_type", "gas_lamports"])
        .len()
        .filter((pl.col("len") >= 2) & (pl.col("len") <= max_bucket_wallets))
        .drop("len")
    )
    filtered = candidates.join(
        bucket_sizes, on=["token_id", "block_id", "trade_type", "gas_lamports"], how="inner"
    )

    if filtered.height == 0:
        empty_df = pl.DataFrame(schema=MASTER1_SCHEMA)
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            empty_df.write_parquet(output_path, compression="zstd")
        return empty_df

    # 2. Self-join on 4-tuple to build cross-wallet co-occurrence edges
    left = filtered.rename({"trader_wallet": "wallet_a"})
    right = filtered.rename({"trader_wallet": "wallet_b"})
    pairs = (
        left.join(right, on=["token_id", "block_id", "trade_type", "gas_lamports"], how="inner")
        .filter(pl.col("wallet_a") < pl.col("wallet_b"))
        .group_by(["wallet_a", "wallet_b"])
        .agg(
            [
                pl.col("token_id").n_unique().cast(pl.Int64).alias("co_tokens"),
                pl.len().cast(pl.Int64).alias("co_sync_events"),
            ]
        )
    )

    if pairs.height == 0:
        empty_df = pl.DataFrame(schema=MASTER1_SCHEMA)
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            empty_df.write_parquet(output_path, compression="zstd")
        return empty_df

    # 3. Build weighted co-occurrence graph & run Louvain community detection (GPU cuGraph or CPU NX)
    graph = nx.Graph()
    wallet_edge_stats: Dict[str, Tuple[int, int]] = {}

    for row in pairs.iter_rows(named=True):
        wa = row["wallet_a"]
        wb = row["wallet_b"]
        co_tok = int(row["co_tokens"])
        co_evt = int(row["co_sync_events"])
        weight = float(co_evt) + 2.0 * float(co_tok)
        graph.add_edge(wa, wb, weight=weight, co_tokens=co_tok, co_sync_events=co_evt)

        prev_a = wallet_edge_stats.get(wa, (0, 0))
        wallet_edge_stats[wa] = (max(prev_a[0], co_tok), prev_a[1] + co_evt)
        prev_b = wallet_edge_stats.get(wb, (0, 0))
        wallet_edge_stats[wb] = (max(prev_b[0], co_tok), prev_b[1] + co_evt)

    communities = nx.community.louvain_communities(
        graph, weight="weight", resolution=louvain_resolution, seed=42
    )
    valid_comms = sorted(
        [sorted(c) for c in communities if len(c) >= min_cluster_size],
        key=lambda c: (-len(c), c[0]),
    )

    if not valid_comms:
        empty_df = pl.DataFrame(schema=MASTER1_SCHEMA)
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            empty_df.write_parquet(output_path, compression="zstd")
        return empty_df

    membership_rows: List[Dict[str, object]] = []
    for idx, comm in enumerate(valid_comms, start=1):
        cid = f"CABAL_{idx:04d}"
        csize = len(comm)
        for w in comm:
            max_ct, sum_ce = wallet_edge_stats.get(w, (1, 1))
            membership_rows.append(
                {
                    "wallet": w,
                    "cabal_id": cid,
                    "cabal_size": csize,
                    "co_tokens_max": max_ct,
                    "co_sync_events_total": sum_ce,
                }
            )

    members_df = pl.DataFrame(membership_rows)

    # 4. Aggregate historical behavior per wallet & cabal across all inner-pool trades
    swaps = trades_df.filter(pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL]))
    cabal_swaps = swaps.join(
        members_df.select(["wallet", "cabal_id"]),
        left_on="trader_wallet",
        right_on="wallet",
        how="inner",
    )

    wallet_tok_cnt = cabal_swaps.group_by("trader_wallet").agg(
        pl.col("token_id").n_unique().cast(pl.Int64).alias("wallet_tokens_traded")
    )

    cabal_token_level = cabal_swaps.group_by(["cabal_id", "token_id"]).agg(
        [
            pl.col("is_graduated").max().cast(pl.Float64).alias("is_grad"),
            pl.when(pl.col("trade_type") == TRADE_TYPE_BUY)
            .then(pl.col("sol_amount"))
            .otherwise(0.0)
            .sum()
            .alias("buy_sol"),
            pl.when(pl.col("trade_type") == TRADE_TYPE_SELL)
            .then(pl.col("sol_amount"))
            .otherwise(0.0)
            .sum()
            .alias("sell_sol"),
            pl.when(pl.col("trade_type") == TRADE_TYPE_BUY)
            .then(pl.col("token_amount"))
            .otherwise(0.0)
            .sum()
            .alias("buy_tok"),
            pl.when(pl.col("trade_type") == TRADE_TYPE_SELL)
            .then(pl.col("token_amount"))
            .otherwise(0.0)
            .sum()
            .alias("sell_tok"),
        ]
    ).with_columns(
        [
            (pl.col("buy_sol") / (pl.col("sell_sol") + 0.05)).alias("token_bs_ratio"),
            (pl.col("sell_tok") / (pl.col("buy_tok") + 1.0)).clip(0.0, 1.5).alias("token_offload_ratio"),
        ]
    )

    cabal_summary = cabal_token_level.group_by("cabal_id").agg(
        [
            pl.len().cast(pl.Int64).alias("cabal_tokens_count"),
            pl.col("is_grad").mean().alias("grad_rate"),
            pl.col("token_bs_ratio").mean().alias("avg_buy_sell_ratio"),
            pl.col("token_offload_ratio").mean().alias("inner_offload_ratio"),
        ]
    ).with_columns(
        pl.when((pl.col("grad_rate") < 0.15) & (pl.col("inner_offload_ratio") > 0.85))
        .then(pl.lit("SERIAL_RUGGER"))
        .when(pl.col("grad_rate") >= 0.50)
        .then(pl.lit("STRONG_MM_CABAL"))
        .otherwise(pl.lit("MIXED_SYBIL_CLUSTER"))
        .alias("cabal_tag")
    )

    result = (
        members_df.join(wallet_tok_cnt, left_on="wallet", right_on="trader_wallet", how="left")
        .join(cabal_summary, on="cabal_id", how="left")
        .with_columns(pl.col("wallet_tokens_traded").fill_null(0))
        .select(list(MASTER1_SCHEMA.keys()))
        .sort(["cabal_id", "wallet"])
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        result.write_parquet(out, compression="zstd")

    return result
