"""Master Table 4: Early Bottom-Cohort Dynamic Exit Calibration & Cook System Ignition Recipes."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl

from src.config import (
    MAX_INNER_RETURN_CLIP_PCT,
    PUMPFUN_SWAP_FEE_RATE,
    STANDARD_MINT_SUPPLY_UI,
    TRADE_TYPE_BUY,
    TRADE_TYPE_SELL,
    get_chain_config,
)

EXIT_THRESHOLDS: Tuple[float, ...] = (0.20, 0.35, 0.50, 0.70)


def _eval_master4_exit_chunk(args: Tuple[List[pl.DataFrame], float, float]) -> List[Dict[str, Any]]:
    parts_chunk, bottom_curve_cutoff_pct, fee_mult = args
    events: List[Dict[str, Any]] = []
    for part in parts_chunk:
        n = part.height
        if n < 5:
            continue

        tid = str(part["token_id"][0])
        is_grad = int(part["is_graduated"][0])
        archetype = "GRADUATED_RUNNER" if is_grad == 1 else "UNGRADUATED_OR_RUG"

        ttypes = part["trade_type"].to_numpy()
        wallets = part["trader_wallet"].to_list()
        mev_flags = part["is_mev_bot"].to_numpy()
        tok_amts = part["token_amount"].to_numpy()
        curve_pcts = part["curve_pct"].to_numpy()
        prices = part["price_sol_per_m"].to_numpy()
        tx_idxs = part["tx_idx"].to_numpy()

        first_cross_idx = -1
        for i in range(n):
            if curve_pcts[i] > bottom_curve_cutoff_pct:
                first_cross_idx = i
                break
        early_end_idx = first_cross_idx if first_cross_idx > 0 else (int(np.argmax(curve_pcts)) + 1)

        cohort_bought: Dict[str, float] = {}
        for i in range(min(n, max(1, early_end_idx))):
            if ttypes[i] == TRADE_TYPE_BUY and not mev_flags[i] and wallets[i]:
                cohort_bought[wallets[i]] = cohort_bought.get(wallets[i], 0.0) + float(tok_amts[i])

        if not cohort_bought:
            cutoff_i = max(1, n // 5)
            for i in range(cutoff_i):
                if ttypes[i] == TRADE_TYPE_BUY and not mev_flags[i] and wallets[i]:
                    cohort_bought[wallets[i]] = cohort_bought.get(wallets[i], 0.0) + float(tok_amts[i])

        total_cohort_tokens = sum(cohort_bought.values())
        if total_cohort_tokens <= 0:
            continue

        suffix_max = np.maximum.accumulate(prices[::-1])[::-1]
        suffix_min = np.minimum.accumulate(prices[::-1])[::-1]
        terminal_price = float(np.median(prices[-min(3, n) :]))

        cohort_remaining = dict(cohort_bought)
        cum_cohort_sold = 0.0
        triggered_set: set[float] = set()

        for i in range(1, n):
            w = wallets[i]
            if ttypes[i] == TRADE_TYPE_SELL and w in cohort_remaining and cohort_remaining[w] > 0:
                sold_now = min(cohort_remaining[w], float(tok_amts[i]))
                cohort_remaining[w] -= sold_now
                cum_cohort_sold += sold_now

            sold_ratio = cum_cohort_sold / total_cohort_tokens
            for thr in EXIT_THRESHOLDS:
                if thr not in triggered_set and sold_ratio >= thr:
                    triggered_set.add(thr)
                    trig_p = float(prices[i])
                    f_max = float(suffix_max[i + 1]) if (i + 1) < n else trig_p
                    f_min = float(suffix_min[i + 1]) if (i + 1) < n else trig_p
                    win_end = min(n, i + 11)
                    near_min = float(np.min(prices[i:win_end]))

                    rem_upside = float(
                        np.clip(((f_max - trig_p) / trig_p) * 100.0, 0.0, MAX_INNER_RETURN_CLIP_PCT)
                    )
                    hold_ret = float(
                        np.clip((((terminal_price * fee_mult) - trig_p) / trig_p) * 100.0, -99.0, MAX_INNER_RETURN_CLIP_PCT)
                    )
                    max_dd = float(np.clip(((f_min - trig_p) / trig_p) * 100.0, -99.9, 0.0))
                    collapsed_10 = bool(near_min <= trig_p * 0.72)

                    events.append(
                        {
                            "token_id": tid,
                            "pool_archetype": archetype,
                            "is_graduated": is_grad,
                            "cohort_sell_threshold": thr,
                            "trigger_tx_idx": int(tx_idxs[i]),
                            "trigger_curve_pct": round(float(curve_pcts[i]), 2),
                            "trigger_price_sol_per_m": round(trig_p, 6),
                            "remaining_max_upside_pct": round(rem_upside, 3),
                            "hold_to_end_return_pct": round(hold_ret, 3),
                            "post_trigger_max_drawdown_pct": round(max_dd, 3),
                            "peak_collapsed_within_10_swaps": collapsed_10,
                        }
                    )
    return events


def build_master4_exit_calibration(
    trades_df: pl.DataFrame,
    output_path: str | Path | None = None,
    bottom_curve_cutoff_pct: float = 25.0,
    chain: str = "sol",
    max_workers: int | None = None,
) -> pl.DataFrame:
    """Module A: Track <=25% curve early bottom-cohort wallets across 20%/35%/50%/70% sell thresholds."""
    cfg = get_chain_config(chain)
    schema_cols = [
        "token_id",
        "pool_archetype",
        "is_graduated",
        "cohort_sell_threshold",
        "trigger_tx_idx",
        "trigger_curve_pct",
        "trigger_price_sol_per_m",
        "remaining_max_upside_pct",
        "hold_to_end_return_pct",
        "post_trigger_max_drawdown_pct",
        "peak_collapsed_within_10_swaps",
    ]

    inner_df = (
        trades_df.filter((~pl.col("is_outer_pool")) & pl.col("is_valid_swap"))
        if {"is_outer_pool", "is_valid_swap"}.issubset(trades_df.columns)
        else trades_df
    )
    swaps = inner_df.filter(
        pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL])
        & (pl.col("price_sol_per_m") > 0)
    ).sort(["token_id", "tx_idx"])

    if swaps.height == 0:
        empty = pl.DataFrame({c: [] for c in schema_cols})
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            empty.write_parquet(output_path, compression="zstd")
        return empty

    fee_mult = 1.0 - 2.0 * cfg.swap_fee_rate
    parts = swaps.select(
        ["token_id", "is_graduated", "trade_type", "trader_wallet", "is_mev_bot", "token_amount", "curve_pct", "price_sol_per_m", "tx_idx"]
    ).partition_by("token_id", maintain_order=True)
    workers = max_workers or min(12, max(1, os.cpu_count() or 1))
    events: List[Dict[str, Any]] = []
    if workers > 1 and len(parts) >= 200:
        n_chunks = min(len(parts), workers * 2)
        chunk_sz = (len(parts) + n_chunks - 1) // n_chunks
        tasks = [
            (parts[idx : idx + chunk_sz], bottom_curve_cutoff_pct, fee_mult)
            for idx in range(0, len(parts), chunk_sz)
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_eval_master4_exit_chunk, tasks):
                events.extend(res)
    else:
        events = _eval_master4_exit_chunk((parts, bottom_curve_cutoff_pct, fee_mult))

    df_out = (
        pl.DataFrame(events).select(schema_cols).sort(["token_id", "cohort_sell_threshold"])
        if events
        else pl.DataFrame({c: [] for c in schema_cols})
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df_out.write_parquet(out, compression="zstd")

    return df_out


def _eval_master4_cook_chunk(args: Tuple[List[pl.DataFrame], int, float, float]) -> List[Dict[str, Any]]:
    parts_chunk, ignition_slot_window, default_open_p, cook_denom_min = args
    recipes: List[Dict[str, Any]] = []
    for part in parts_chunk:
        tid = str(part["token_id"][0])
        has_gen = bool(part["has_genesis_mint"][0])
        is_grad = int(part["is_graduated"][0])
        dev_w = str(part["dev_wallet"][0])

        slots_since = part["slot_since_start"].to_numpy()
        ttypes = part["trade_type"].to_numpy()
        sols = part["sol_amount"].to_numpy()
        toks = part["token_amount"].to_numpy()
        mevs = part["is_mev_bot"].to_numpy()
        wallets = part["trader_wallet"].to_list()
        prices = part["price_sol_per_m"].to_numpy()
        curve_pcts = part["curve_pct"].to_numpy()

        ign_mask = slots_since <= ignition_slot_window
        ign_buy_sol = float(sols[ign_mask & (ttypes == TRADE_TYPE_BUY)].sum())
        ign_buy_tok = float(toks[ign_mask & (ttypes == TRADE_TYPE_BUY)].sum())
        ign_sell_tok = float(toks[ign_mask & (ttypes == TRADE_TYPE_SELL)].sum())
        ign_net_tok = max(0.0, ign_buy_tok - ign_sell_tok)
        supply_lock_pct = min(100.0, (ign_net_tok / STANDARD_MINT_SUPPLY_UI) * 100.0)

        ign_wallets = {
            wallets[i]
            for i in range(part.height)
            if ign_mask[i] and ttypes[i] == TRADE_TYPE_BUY and wallets[i]
        }

        wave_end = min(part.height, max(5, min(40, part.height // 3)))
        p_open = float(prices[0]) if len(prices) > 0 else default_open_p
        p_wave_high = float(np.max(prices[:wave_end])) if wave_end > 0 else p_open
        wave_peak_idx = int(np.argmax(prices[:wave_end]))
        wave_peak_curve = float(curve_pcts[wave_peak_idx])

        post_wave_end = min(part.height, wave_peak_idx + 40)
        p_pullback_low = (
            float(np.min(prices[wave_peak_idx:post_wave_end]))
            if post_wave_end > wave_peak_idx
            else p_wave_high
        )
        wave_span = max(1e-9, p_wave_high - p_open)
        fib_retrace = (
            min(1.5, max(0.0, (p_wave_high - p_pullback_low) / wave_span))
            if p_wave_high > p_open * 1.05
            else 0.0
        )
        held_786 = bool(fib_retrace <= 0.786)

        organic_sol = 0.0
        organic_buyers: set[str] = set()
        for i in range(part.height):
            if slots_since[i] <= ignition_slot_window:
                continue
            if ttypes[i] == TRADE_TYPE_BUY and (not mevs[i]):
                w = wallets[i]
                if w and w != dev_w and w not in ign_wallets:
                    organic_sol += float(sols[i])
                    organic_buyers.add(w)

        denom_ign = max(cook_denom_min, ign_buy_sol)
        leverage_mult = organic_sol / denom_ign

        recipes.append(
            {
                "token_id": tid,
                "has_genesis_mint": has_gen,
                "is_graduated": is_grad,
                "ignition_sol_first_5_slots": round(ign_buy_sol, 4),
                "first_5_slots_supply_lock_pct": round(supply_lock_pct, 3),
                "first_5_slots_unique_buyers": len(ign_wallets),
                "first_wave_peak_curve_pct": round(wave_peak_curve, 2),
                "max_fib_retrace_ratio": round(fib_retrace, 4),
                "held_fib_786_support": held_786,
                "post_5_slots_organic_retail_sol": round(organic_sol, 4),
                "post_5_slots_unique_retail_buyers": len(organic_buyers),
                "retail_leverage_multiplier": round(leverage_mult, 3),
            }
        )
    return recipes


def build_master4_cook_ignition_recipes(
    trades_df: pl.DataFrame,
    output_path: str | Path | None = None,
    ignition_slot_window: int = 5,
    chain: str = "sol",
    max_workers: int | None = None,
) -> pl.DataFrame:
    """Module B: Reverse-engineer Cook System first-5-slot/block ignition budget, Fib pullback & retail leverage."""
    cfg = get_chain_config(chain)
    schema_cols = [
        "token_id",
        "has_genesis_mint",
        "is_graduated",
        "ignition_sol_first_5_slots",
        "first_5_slots_supply_lock_pct",
        "first_5_slots_unique_buyers",
        "first_wave_peak_curve_pct",
        "max_fib_retrace_ratio",
        "held_fib_786_support",
        "post_5_slots_organic_retail_sol",
        "post_5_slots_unique_retail_buyers",
        "retail_leverage_multiplier",
    ]

    inner_df = (
        trades_df.filter((~pl.col("is_outer_pool")) & pl.col("is_valid_swap"))
        if {"is_outer_pool", "is_valid_swap"}.issubset(trades_df.columns)
        else trades_df
    )
    swaps = inner_df.filter(
        pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL])
    ).sort(["token_id", "tx_idx"])

    if swaps.height == 0:
        empty = pl.DataFrame({c: [] for c in schema_cols})
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            empty.write_parquet(output_path, compression="zstd")
        return empty

    parts = swaps.select(
        ["token_id", "has_genesis_mint", "is_graduated", "dev_wallet", "slot_since_start", "trade_type", "sol_amount", "token_amount", "is_mev_bot", "trader_wallet", "price_sol_per_m", "curve_pct"]
    ).partition_by("token_id", maintain_order=True)
    workers = max_workers or min(12, max(1, os.cpu_count() or 1))
    recipes: List[Dict[str, Any]] = []
    if workers > 1 and len(parts) >= 200:
        n_chunks = min(len(parts), workers * 2)
        chunk_sz = (len(parts) + n_chunks - 1) // n_chunks
        tasks = [
            (parts[idx : idx + chunk_sz], ignition_slot_window, cfg.default_open_price_coin_per_m, cfg.cook_denom_min_coin)
            for idx in range(0, len(parts), chunk_sz)
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_eval_master4_cook_chunk, tasks):
                recipes.extend(res)
    else:
        recipes = _eval_master4_cook_chunk(
            (parts, ignition_slot_window, cfg.default_open_price_coin_per_m, cfg.cook_denom_min_coin)
        )

    df_out = pl.DataFrame(recipes).select(schema_cols).sort("token_id")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df_out.write_parquet(out, compression="zstd")

    return df_out


def build_master4_all(
    trades_df: pl.DataFrame,
    master_tables_dir: str | Path,
    chain: str = "sol",
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """Convenience runner producing both Master Table 4 Parquet artifacts."""
    mdir = Path(master_tables_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    df_exit = build_master4_exit_calibration(
        trades_df, output_path=mdir / "master_4_exit_calibration.parquet", chain=chain
    )
    df_cook = build_master4_cook_ignition_recipes(
        trades_df, output_path=mdir / "master_4_cook_ignition_recipes.parquet", chain=chain
    )
    return df_exit, df_cook
