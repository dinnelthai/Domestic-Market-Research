"""Master Table 3: Dual-Latency (Auto 1-2 Slots vs Manual 5-8 Slots) Entry EV Matrix & LightGBM Baseline."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl

from src.config import (
    AUTO_BOT_MIN_TRADE_OFFSET,
    AUTO_BOT_SLOT_DELAY_RANGE,
    MANUAL_TRADER_SLOT_DELAY_RANGE,
    MAX_INNER_RETURN_CLIP_PCT,
    PUMPFUN_SWAP_FEE_RATE,
    TRADE_TYPE_BUY,
    TRADE_TYPE_SELL,
    assert_no_leakage_columns,
    get_chain_config,
)
from src.etl_parquet import extract_early_window_features


def _curve_bucket_label(pct: float) -> str:
    b = min(9, max(0, int(pct // 10.0)))
    return f"{b * 10:02d}-{(b + 1) * 10:02d}%"


def compute_delayed_fill_prices_for_token(
    block_ids: np.ndarray,
    prices: np.ndarray,
    chain: str = "sol",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized/O(N) two-pointer computation of delayed realistic entry fills for a single token's swaps.

    Returns:
      - auto_fill_price: fill price under Auto-Bot latency (1-2 slots/blocks OR >= +3 trades)
      - auto_fill_idx: index of first filled swap under Auto-Bot mode (-1 if unfillable)
      - manual_fill_price: fill price under Manual Trader latency (SOL 5-8 slots / BSC 4-7 blocks ~2-3.5s)
      - manual_fill_idx: index of first filled swap under Manual mode (-1 if unfillable)
    """
    cfg = get_chain_config(chain)
    n = len(prices)
    auto_fill = np.full(n, np.nan, dtype=np.float64)
    auto_idx = np.full(n, -1, dtype=np.int64)
    manual_fill = np.full(n, np.nan, dtype=np.float64)
    manual_idx = np.full(n, -1, dtype=np.int64)

    if n < 2:
        return auto_fill, auto_idx, manual_fill, manual_idx

    auto_min_slot, auto_max_slot = cfg.auto_bot_slot_delay_range
    man_min_slot, man_max_slot = cfg.manual_trader_slot_delay_range
    auto_min_trade_offset = cfg.auto_bot_min_trade_offset

    p_auto = 0
    p_man = 0

    for i in range(n):
        sig_slot = block_ids[i]

        # Auto-Bot: advance pointer to max(i + auto_min_trade_offset, first trade >= sig_slot + auto_min_slot)
        if p_auto <= i:
            p_auto = i + 1
        while p_auto < n and block_ids[p_auto] < sig_slot + auto_min_slot:
            p_auto += 1
        eff_auto = max(min(n, i + auto_min_trade_offset), p_auto)
        if eff_auto >= n and p_auto < n:
            eff_auto = p_auto
        if eff_auto < n:
            auto_idx[i] = eff_auto
            end_slot = max(sig_slot + auto_max_slot, block_ids[eff_auto])
            k = eff_auto
            acc_p = 0.0
            cnt = 0
            while k < n and block_ids[k] <= end_slot and cnt < 5:
                acc_p += prices[k]
                cnt += 1
                k += 1
            auto_fill[i] = acc_p / cnt if cnt > 0 else prices[eff_auto]

        # Manual Trader: advance pointer to first swap block >= sig_slot + man_min_slot (5-8 slots human latency)
        if p_man <= i:
            p_man = i + 1
        while p_man < n and block_ids[p_man] < sig_slot + man_min_slot:
            p_man += 1
        if p_man < n:
            manual_idx[i] = p_man
            target_block = block_ids[p_man]
            upper_slot = min(target_block, sig_slot + man_max_slot)
            if upper_slot < target_block:
                upper_slot = target_block
            k = p_man
            acc_p = 0.0
            cnt = 0
            while k < n and block_ids[k] <= upper_slot and cnt < 5:
                acc_p += prices[k]
                cnt += 1
                k += 1
            manual_fill[i] = acc_p / cnt if cnt > 0 else prices[p_man]

    return auto_fill, auto_idx, manual_fill, manual_idx


def _simulate_unified_causal_exit(
    prices: np.ndarray,
    curve_pcts: np.ndarray,
    f_idx: int,
    f_price: float,
) -> float:
    """Strictly causal unified exit rule (identical state machine for graduated and dead pools).

    No lookahead `is_graduated` branching and no artificial stop-loss price floor:
      - Take profit at next tradeable swap once curve_pct >= 96.0%;
      - Hard stop-loss (-30%) or trailing profit lock (after +60% gain, -25% pullback from running peak)
        filled at the ACTUAL next tradeable swap price (preserving full gap-down slippage);
      - Otherwise liquidate at the final inner-pool swap price.
    """
    n = len(prices)
    run_peak = f_price
    for j in range(f_idx + 1, n):
        pj = float(prices[j])
        run_peak = max(run_peak, pj)
        if curve_pcts[j] >= 96.0:
            return float(prices[min(n - 1, j + 1)])
        if pj <= f_price * 0.70:
            return float(prices[min(n - 1, j + 1)])
        if run_peak >= f_price * 1.60 and pj <= run_peak * 0.75:
            return float(prices[min(n - 1, j + 1)])
    return float(prices[-1])


def _eval_master3_chunk(
    args: Tuple[List[pl.DataFrame], str, float]
) -> Tuple[List[str], List[str], List[bool], List[str], List[int], List[float], List[float], List[float]]:
    parts_chunk, chain, round_trip_fee = args
    col_exec_mode: List[str] = []
    col_curve_bucket: List[str] = []
    col_above_vwap: List[bool] = []
    col_token_id: List[str] = []
    col_is_grad: List[int] = []
    col_slip: List[float] = []
    col_upside: List[float] = []
    col_net_ev: List[float] = []

    for part in parts_chunk:
        n = part.height
        if n < 4:
            continue

        tid = str(part["token_id"][0])
        is_grad = int(part["is_graduated"][0])
        block_ids = part["block_id"].to_numpy()
        prices = part["price_sol_per_m"].to_numpy()
        vwaps = part["live_vwap_sol_per_m"].to_numpy()
        curve_pcts = part["curve_pct"].to_numpy()
        ttypes = part["trade_type"].to_numpy()

        suffix_max = np.maximum.accumulate(prices[::-1])[::-1]
        auto_fill, auto_idx, man_fill, man_idx = compute_delayed_fill_prices_for_token(
            block_ids, prices, chain=chain
        )

        buy_indices = np.flatnonzero(ttypes[: n - 1] == TRADE_TYPE_BUY)
        if len(buy_indices) > 250:
            step = max(1, len(buy_indices) // 250)
            buy_indices = buy_indices[::step]

        for i_raw in buy_indices:
            i = int(i_raw)
            sig_p = prices[i]
            if sig_p <= 0:
                continue

            bucket = _curve_bucket_label(float(curve_pcts[i]))
            above_vwap = bool(sig_p >= vwaps[i])

            for mode_name, f_price, f_idx in (
                ("auto_1_2_slots", auto_fill[i], int(auto_idx[i])),
                ("manual_5_8_slots", man_fill[i], int(man_idx[i])),
            ):
                if f_idx < 0 or math.isnan(f_price) or f_price <= 0:
                    continue

                slip_pct = float(np.clip(((f_price - sig_p) / sig_p) * 100.0, -95.0, 500.0))
                future_peak = suffix_max[f_idx + 1] if (f_idx + 1) < n else f_price
                max_upside_pct = float(
                    np.clip(((future_peak - f_price) / f_price) * 100.0, 0.0, MAX_INNER_RETURN_CLIP_PCT)
                )

                realized_exit = _simulate_unified_causal_exit(prices, curve_pcts, f_idx, f_price)
                net_ev_pct = float(
                    np.clip(
                        (((realized_exit * (1.0 - round_trip_fee)) - f_price) / f_price) * 100.0,
                        -99.0,
                        MAX_INNER_RETURN_CLIP_PCT,
                    )
                )
                col_exec_mode.append(mode_name)
                col_curve_bucket.append(bucket)
                col_above_vwap.append(above_vwap)
                col_token_id.append(tid)
                col_is_grad.append(is_grad)
                col_slip.append(slip_pct)
                col_upside.append(max_upside_pct)
                col_net_ev.append(net_ev_pct)

    return (
        col_exec_mode,
        col_curve_bucket,
        col_above_vwap,
        col_token_id,
        col_is_grad,
        col_slip,
        col_upside,
        col_net_ev,
    )


def build_master3_entry_ev_matrix(
    trades_df: pl.DataFrame,
    output_path: str | Path | None = None,
    chain: str = "sol",
    max_workers: int | None = None,
) -> pl.DataFrame:
    """Build Master Table 3: Curve Progress (10% buckets) x Above-VWAP x Dual-Latency Entry EV Matrix."""
    cfg = get_chain_config(chain)
    inner_df = (
        trades_df.filter((~pl.col("is_outer_pool")) & pl.col("is_valid_swap"))
        if {"is_outer_pool", "is_valid_swap"}.issubset(trades_df.columns)
        else trades_df
    )
    swaps = inner_df.filter(
        pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL])
        & (pl.col("price_sol_per_m") > 0)
    ).sort(["token_id", "tx_idx"])

    schema_cols = [
        "exec_mode",
        "curve_bucket",
        "above_live_vwap",
        "signal_count",
        "unique_tokens",
        "grad_win_rate",
        "median_slippage_pct",
        "median_max_upside_pct",
        "median_net_ev_pct",
        "mean_net_ev_pct",
        "ev_sharpe_proxy",
    ]
    if swaps.height == 0:
        empty = pl.DataFrame({c: [] for c in schema_cols})
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            empty.write_parquet(output_path, compression="zstd")
        return empty

    round_trip_fee = 2.0 * cfg.swap_fee_rate
    parts = swaps.select(
        ["token_id", "is_graduated", "block_id", "price_sol_per_m", "live_vwap_sol_per_m", "curve_pct", "trade_type"]
    ).partition_by("token_id", maintain_order=True)

    workers = max_workers or min(12, max(1, os.cpu_count() or 1))
    if workers > 1 and len(parts) >= 200:
        n_chunks = min(len(parts), workers * 2)
        chunk_sz = (len(parts) + n_chunks - 1) // n_chunks
        tasks = [
            (parts[idx : idx + chunk_sz], cfg.chain, round_trip_fee)
            for idx in range(0, len(parts), chunk_sz)
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunk_results = list(pool.map(_eval_master3_chunk, tasks))
    else:
        chunk_results = [_eval_master3_chunk((parts, cfg.chain, round_trip_fee))]

    col_exec_mode: List[str] = []
    col_curve_bucket: List[str] = []
    col_above_vwap: List[bool] = []
    col_token_id: List[str] = []
    col_is_grad: List[int] = []
    col_slip: List[float] = []
    col_upside: List[float] = []
    col_net_ev: List[float] = []
    for res in chunk_results:
        col_exec_mode.extend(res[0])
        col_curve_bucket.extend(res[1])
        col_above_vwap.extend(res[2])
        col_token_id.extend(res[3])
        col_is_grad.extend(res[4])
        col_slip.extend(res[5])
        col_upside.extend(res[6])
        col_net_ev.extend(res[7])

    if not col_exec_mode:
        empty = pl.DataFrame({c: [] for c in schema_cols})
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            empty.write_parquet(output_path, compression="zstd")
        return empty

    raw_ev = pl.DataFrame(
        {
            "exec_mode": col_exec_mode,
            "curve_bucket": col_curve_bucket,
            "above_live_vwap": col_above_vwap,
            "token_id": col_token_id,
            "is_graduated": col_is_grad,
            "slippage_pct": col_slip,
            "max_upside_pct": col_upside,
            "net_ev_pct": col_net_ev,
        }
    )
    matrix = (
        raw_ev.group_by(["exec_mode", "curve_bucket", "above_live_vwap"])
        .agg(
            [
                pl.len().cast(pl.Int64).alias("signal_count"),
                pl.col("token_id").n_unique().cast(pl.Int64).alias("unique_tokens"),
                pl.col("is_graduated").mean().round(4).alias("grad_win_rate"),
                pl.col("slippage_pct").median().round(3).alias("median_slippage_pct"),
                pl.col("max_upside_pct").median().round(3).alias("median_max_upside_pct"),
                pl.col("net_ev_pct").median().round(3).alias("median_net_ev_pct"),
                pl.col("net_ev_pct").mean().round(3).alias("mean_net_ev_pct"),
                (pl.col("net_ev_pct").mean() / (pl.col("net_ev_pct").std().fill_null(1.0) + 1e-6))
                .round(4)
                .alias("ev_sharpe_proxy"),
            ]
        )
        .select(schema_cols)
        .sort(["exec_mode", "curve_bucket", "above_live_vwap"])
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        matrix.write_parquet(out, compression="zstd")

    return matrix


def train_lightgbm_early_baseline(trades_df: pl.DataFrame) -> Dict[str, Any]:
    """Train anti-leakage LightGBM baseline on early-window features (Stage 1 verification)."""
    feat_df, feature_cols = extract_early_window_features(trades_df)
    assert_no_leakage_columns(feature_cols)

    n_samples = feat_df.height
    if n_samples == 0:
        return {"n_tokens": 0, "cv_auc": 0.5, "top_features": [], "feature_columns": feature_cols}

    X = feat_df.select(feature_cols).to_numpy()
    y = feat_df["is_graduated"].to_numpy()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    if n_samples < 6 or n_pos < 2 or n_neg < 2:
        return {
            "n_tokens": n_samples,
            "n_graduated": n_pos,
            "n_ungraduated": n_neg,
            "cv_auc": 0.5,
            "top_features": [(c, 0.0) for c in feature_cols[:5]],
            "feature_columns": feature_cols,
            "note": "Insufficient minority class count for stratified CV; feature matrix verified leak-free.",
        }

    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    try:
        import lightgbm as lgb
        use_lgb = True
    except (ImportError, OSError):
        from sklearn.ensemble import RandomForestClassifier
        use_lgb = False

    n_splits = min(5, n_pos, n_neg)
    skf = StratifiedKFold(n_splits=max(2, n_splits), shuffle=True, random_state=42)
    oof_preds = np.zeros(n_samples, dtype=np.float64)
    importances = np.zeros(len(feature_cols), dtype=np.float64)

    for tr_idx, va_idx in skf.split(X, y):
        if use_lgb:
            clf = lgb.LGBMClassifier(
                n_estimators=80,
                learning_rate=0.05,
                num_leaves=7,
                min_child_samples=max(2, len(tr_idx) // 8),
                subsample=0.9,
                colsample_bytree=0.9,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
            )
            clf.fit(X[tr_idx], y[tr_idx])
            oof_preds[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
            importances += clf.feature_importances_ / skf.n_splits
        else:
            clf = RandomForestClassifier(
                n_estimators=80,
                max_depth=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            )
            clf.fit(X[tr_idx], y[tr_idx])
            oof_preds[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
            importances += clf.feature_importances_ / skf.n_splits

    auc = float(roc_auc_score(y, oof_preds))
    ranked = sorted(zip(feature_cols, importances.tolist()), key=lambda kv: kv[1], reverse=True)
    return {
        "n_tokens": n_samples,
        "n_graduated": n_pos,
        "n_ungraduated": n_neg,
        "cv_auc": round(auc, 4),
        "top_features": [(k, round(v, 3)) for k, v in ranked[:10]],
        "feature_columns": feature_cols,
    }
