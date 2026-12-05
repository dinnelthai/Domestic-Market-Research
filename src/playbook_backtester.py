"""Dual-Mode Three-Stage Inner-Pool Playbook Backtester & Rule Exporter (Spec Section 4)."""

from __future__ import annotations

from itertools import product
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import polars as pl

from src.config import (
    MAX_INNER_RETURN_CLIP_PCT,
    PUMPFUN_SWAP_FEE_RATE,
    STANDARD_MINT_SUPPLY_UI,
    TRADE_TYPE_BUY,
    TRADE_TYPE_SELL,
)
from src.master1_cabal_graph import compute_out_of_sample_rugger_wallets_by_token
from src.master3_entry_ev import compute_delayed_fill_prices_for_token


def _extract_outer_pool_benchmarks(trades_df: pl.DataFrame) -> Dict[str, Dict[str, float]]:
    """Extract post-graduation outer-pool AMM realized price benchmarks (strictly separated from inner curve)."""
    if "is_outer_pool" not in trades_df.columns:
        return {}
    outer = trades_df.filter(
        pl.col("is_outer_pool")
        & pl.col("is_valid_swap")
        & pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL])
        & (pl.col("sol_amount") >= 0.01)
        & (pl.col("token_amount") >= 500.0)
    ).sort(["token_id", "tx_idx"])
    if outer.height == 0:
        return {}

    out_map: Dict[str, Dict[str, float]] = {}
    for part in outer.partition_by("token_id", maintain_order=True):
        tid = str(part["token_id"][0])
        ps = part["price_sol_per_m"].to_numpy()
        p_open = float(ps[0])
        # Filter extreme router glitches >50x opening outer price
        valid_ps = ps[(ps >= p_open * 0.02) & (ps <= p_open * 50.0)]
        if len(valid_ps) == 0:
            continue
        out_map[tid] = {
            "outer_open_price": p_open,
            "outer_peak_price": float(np.percentile(valid_ps, 95)) if len(valid_ps) >= 5 else float(np.max(valid_ps)),
            "outer_end_median_price": float(np.median(valid_ps[-min(5, len(valid_ps)) :])),
            "outer_swaps": float(len(valid_ps)),
        }
    return out_map


def _precompute_token_states(
    trades_df: pl.DataFrame,
    master1_df: pl.DataFrame | None = None,
    master2_df: pl.DataFrame | None = None,
) -> List[Dict[str, Any]]:
    """Precompute strictly causal tick-by-tick microstructure arrays per token for fast grid search."""
    oos_ruggers_by_token = compute_out_of_sample_rugger_wallets_by_token(trades_df, master1_df)
    cabal_wallets: Set[str] = set()
    if master1_df is not None and master1_df.height > 0:
        cabal_wallets = set(master1_df["wallet"].to_list())

    purity_lookup: Dict[str, float] = {}
    if master2_df is not None and master2_df.height > 0:
        for r in master2_df.select(["token_id", "true_turnover_purity_score"]).iter_rows(named=True):
            purity_lookup[str(r["token_id"])] = float(r["true_turnover_purity_score"])

    outer_benchmarks = _extract_outer_pool_benchmarks(trades_df)

    inner_df = (
        trades_df.filter((~pl.col("is_outer_pool")) & pl.col("is_valid_swap"))
        if {"is_outer_pool", "is_valid_swap"}.issubset(trades_df.columns)
        else trades_df
    )
    swaps = inner_df.filter(
        pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL])
        & (pl.col("price_sol_per_m") > 0)
    ).sort(["token_id", "tx_idx"])

    states: List[Dict[str, Any]] = []
    for part in swaps.partition_by("token_id", maintain_order=True):
        n = part.height
        if n < 5:
            continue

        tid = str(part["token_id"][0])
        is_grad = int(part["is_graduated"][0])
        has_gen = bool(part["has_genesis_mint"][0])
        dev_w = str(part["dev_wallet"][0])

        block_ids = part["block_id"].to_numpy()
        btimes = part["block_time"].to_numpy()
        slots_since = part["slot_since_start"].to_numpy()
        ttypes = part["trade_type"].to_numpy()
        sols = part["sol_amount"].to_numpy()
        toks = part["token_amount"].to_numpy()
        prices = part["price_sol_per_m"].to_numpy()
        cum_sols = part["cum_net_sol"].to_numpy()
        curve_pcts = part["curve_pct"].to_numpy()
        mevs = part["is_mev_bot"].to_numpy()
        wallets = part["trader_wallet"].to_list()

        auto_fill, auto_idx, man_fill, man_idx = compute_delayed_fill_prices_for_token(block_ids, prices)

        # Causal running state arrays
        dev_dump_ratio = np.zeros(n, dtype=np.float64)
        snipe3_offload_ratio = np.zeros(n, dtype=np.float64)
        post_dump_min_curve = np.zeros(n, dtype=np.float64)
        consec_inflow_slots = np.zeros(n, dtype=np.int64)
        support_sol_reserve = np.zeros(n, dtype=np.float64)
        seen_serial_rugger = np.zeros(n, dtype=bool)

        bottom30_sold_ratio = np.zeros(n, dtype=np.float64)
        early_float_turnover = np.zeros(n, dtype=np.float64)
        organic_accel_15s = np.zeros(n, dtype=np.float64)
        live_purity = np.zeros(n, dtype=np.float64)
        cabal_hold_pct = np.zeros(n, dtype=np.float64)

        dev_holdings: Dict[str, float] = {}
        dev_bought = 0.0
        dev_sold = 0.0
        snipe_holdings: Dict[str, float] = {}
        snipe_total_init = 0.0
        snipe_cum_sold = 0.0

        bottom30_holdings: Dict[str, float] = {}
        bottom30_total_init = 0.0
        bottom30_cum_sold = 0.0

        cabal_net_tokens = 0.0
        rugger_wallets_for_tok = oos_ruggers_by_token.get(tid, set())
        rugger_seen_flag = dev_w in rugger_wallets_for_tok

        peak_curve_so_far = 0.0
        dip_min_curve = 100.0
        dip_min_sol = 0.0
        had_pullback = False

        # Slot-level net SOL flow tracking for consecutive inflow slots
        cur_slot = int(block_ids[0])
        cur_slot_net_sol = 0.0
        streak_pos_slots = 0

        # Causal purity trackers
        cum_total_sol = 0.0
        cum_mev_sol = 0.0
        cum_cabal_buy_sol = 0.0
        cum_buy_sol = 0.0
        cum_wash_sol = 0.0
        slot_buy_acc = 0.0
        slot_sell_acc = 0.0
        organic_buyers_seen: Set[str] = set()
        organic_buy_tx_cnt = 0

        left_15 = 0
        left_30 = 0

        for i in range(n):
            w = wallets[i]
            tt = int(ttypes[i])
            sol = float(sols[i])
            tok = float(toks[i])
            cpct = float(curve_pcts[i])
            bid = int(block_ids[i])

            if w in rugger_wallets_for_tok:
                rugger_seen_flag = True
            seen_serial_rugger[i] = rugger_seen_flag

            # Update slot boundary stats
            if bid != cur_slot:
                if cur_slot_net_sol > 0:
                    streak_pos_slots += 1
                elif cur_slot_net_sol < 0:
                    streak_pos_slots = 0
                cum_wash_sol += 2.0 * min(slot_buy_acc, slot_sell_acc)
                cur_slot = bid
                cur_slot_net_sol = 0.0
                slot_buy_acc = 0.0
                slot_sell_acc = 0.0

            if tt == TRADE_TYPE_BUY:
                cur_slot_net_sol += sol
                slot_buy_acc += sol
                cum_buy_sol += sol
                if w in cabal_wallets:
                    cum_cabal_buy_sol += sol
                    cabal_net_tokens += tok
                if not mevs[i] and w:
                    organic_buyers_seen.add(w)
                    organic_buy_tx_cnt += 1
            else:
                cur_slot_net_sol -= sol
                slot_sell_acc += sol
                if w in cabal_wallets:
                    cabal_net_tokens = max(0.0, cabal_net_tokens - tok)

            cum_total_sol += sol
            if mevs[i]:
                cum_mev_sol += sol

            eff_streak = streak_pos_slots + (1 if cur_slot_net_sol > 0 else 0)
            consec_inflow_slots[i] = eff_streak

            # Dev + Slot-0/1 bundler insider tracking
            is_insider_buy = (w == dev_w) or (slots_since[i] <= 1 and not mevs[i] and bool(w))
            if tt == TRADE_TYPE_BUY and is_insider_buy:
                dev_holdings[w] = dev_holdings.get(w, 0.0) + tok
                dev_bought += tok
            elif tt == TRADE_TYPE_SELL and w in dev_holdings and dev_holdings[w] > 0:
                s_dev = min(dev_holdings[w], tok)
                dev_holdings[w] -= s_dev
                dev_sold += s_dev
            # For mid-stream truncated files missing genesis, infer neutral 0.80 offload once past 25% curve
            dev_dump_ratio[i] = (
                min(1.0, dev_sold / dev_bought)
                if dev_bought > 1.0
                else (1.0 if has_gen else 0.80)
            )

            if slots_since[i] <= 3:
                if tt == TRADE_TYPE_BUY and not mevs[i] and w:
                    snipe_holdings[w] = snipe_holdings.get(w, 0.0) + tok
                    snipe_total_init += tok
                elif tt == TRADE_TYPE_SELL and w in snipe_holdings and snipe_holdings[w] > 0:
                    s_amt = min(snipe_holdings[w], tok)
                    snipe_holdings[w] -= s_amt
                    snipe_cum_sold += s_amt
            else:
                if tt == TRADE_TYPE_SELL and w in snipe_holdings and snipe_holdings[w] > 0:
                    s_amt = min(snipe_holdings[w], tok)
                    snipe_holdings[w] -= s_amt
                    snipe_cum_sold += s_amt

            snipe3_offload_ratio[i] = (
                (snipe_cum_sold / snipe_total_init) if snipe_total_init > 1.0 else (0.0 if has_gen else 0.70)
            )

            # Pullback & support curve floor tracking
            if cpct >= peak_curve_so_far:
                peak_curve_so_far = cpct
                if not had_pullback:
                    dip_min_curve = cpct
                    dip_min_sol = float(cum_sols[i])
            else:
                if peak_curve_so_far - cpct >= 2.0:
                    had_pullback = True
                if cpct <= dip_min_curve:
                    dip_min_curve = cpct
                    dip_min_sol = float(cum_sols[i])

            post_dump_min_curve[i] = dip_min_curve if had_pullback else cpct * 0.92
            support_sol_reserve[i] = max(0.5, dip_min_sol if had_pullback else float(cum_sols[i]) * 0.88)

            # Bottom <30% curve cohort tracking (for Playbook 02 & Playbook 03)
            if cpct < 30.0:
                if tt == TRADE_TYPE_BUY and not mevs[i] and w:
                    bottom30_holdings[w] = bottom30_holdings.get(w, 0.0) + tok
                    bottom30_total_init += tok
                elif tt == TRADE_TYPE_SELL and w in bottom30_holdings and bottom30_holdings[w] > 0:
                    s_amt = min(bottom30_holdings[w], tok)
                    bottom30_holdings[w] -= s_amt
                    bottom30_cum_sold += s_amt
            else:
                if tt == TRADE_TYPE_SELL and w in bottom30_holdings and bottom30_holdings[w] > 0:
                    s_amt = min(bottom30_holdings[w], tok)
                    bottom30_holdings[w] -= s_amt
                    bottom30_cum_sold += s_amt

            b30_ratio = (bottom30_cum_sold / bottom30_total_init) if bottom30_total_init > 1.0 else 0.20
            bottom30_sold_ratio[i] = b30_ratio
            early_float_turnover[i] = max(b30_ratio, snipe3_offload_ratio[i])

            # 15-second organic buyer acceleration vs prior 15-second window [t-30, t-15)
            t_now = int(btimes[i])
            while left_15 < i and int(btimes[left_15]) < t_now - 15:
                left_15 += 1
            while left_30 < i and int(btimes[left_30]) < t_now - 30:
                left_30 += 1

            recent_org_sol = 0.0
            for k in range(left_15, i + 1):
                if ttypes[k] == TRADE_TYPE_BUY and not mevs[k]:
                    recent_org_sol += float(sols[k])
            prev_org_sol = 0.0
            for k in range(left_30, left_15):
                if ttypes[k] == TRADE_TYPE_BUY and not mevs[k]:
                    prev_org_sol += float(sols[k])
            organic_accel_15s[i] = recent_org_sol / max(0.5, prev_org_sol)

            # Causal live purity score [0, 100]
            cur_wash = (cum_wash_sol + 2.0 * min(slot_buy_acc, slot_sell_acc)) / (cum_total_sol + 1e-9)
            cur_cabal = cum_cabal_buy_sol / (cum_buy_sol + 1e-9)
            cur_mev = cum_mev_sol / (cum_total_sol + 1e-9)
            cur_disp = len(organic_buyers_seen) / max(1.0, float(organic_buy_tx_cnt))
            causal_p = 100.0 * (
                0.35 * (1.0 - min(1.0, cur_wash))
                + 0.30 * (1.0 - min(1.0, cur_cabal))
                + 0.20 * min(1.0, cur_disp)
                + 0.15 * (1.0 - min(1.0, cur_mev))
            )
            live_purity[i] = max(0.0, min(100.0, causal_p))
            cabal_hold_pct[i] = (cabal_net_tokens / STANDARD_MINT_SUPPLY_UI) * 100.0

        states.append(
            {
                "token_id": tid,
                "is_graduated": is_grad,
                "has_genesis_mint": has_gen,
                "n": n,
                "prices": prices,
                "cum_sols": cum_sols,
                "curve_pcts": curve_pcts,
                "ttypes": ttypes,
                "auto_fill": auto_fill,
                "auto_idx": auto_idx,
                "man_fill": man_fill,
                "man_idx": man_idx,
                "dev_dump_ratio": dev_dump_ratio,
                "snipe3_offload_ratio": snipe3_offload_ratio,
                "post_dump_min_curve": post_dump_min_curve,
                "consec_inflow_slots": consec_inflow_slots,
                "support_sol_reserve": support_sol_reserve,
                "seen_serial_rugger": seen_serial_rugger,
                "bottom30_sold_ratio": bottom30_sold_ratio,
                "early_float_turnover": early_float_turnover,
                "organic_accel_15s": organic_accel_15s,
                "live_purity": live_purity,
                "cabal_hold_pct": cabal_hold_pct,
                "static_purity": purity_lookup.get(tid, float(live_purity[-1])),
                "outer_bench": outer_benchmarks.get(tid),
            }
        )

    return states


def _simulate_trade_outcome(
    st: Dict[str, Any],
    fill_idx: int,
    fill_price: float,
    stop_sol_reserve: float | None = None,
    target_curve_exit_pct: float = 95.0,
) -> float:
    """Simulate realistic single-position trade PnL% with next-tick gap-down slippage and fee deduction."""
    prices = st["prices"]
    cum_sols = st["cum_sols"]
    curve_pcts = st["curve_pcts"]
    n = st["n"]
    fee_mult = 1.0 - 2.0 * PUMPFUN_SWAP_FEE_RATE

    exit_price = float(prices[-1])
    for j in range(fill_idx + 1, n):
        if stop_sol_reserve is not None and cum_sols[j] < stop_sol_reserve:
            exit_price = float(prices[min(n - 1, j + 1)])
            break
        if curve_pcts[j] >= target_curve_exit_pct:
            exit_price = float(prices[min(n - 1, j + 1)])
            break
        if prices[j] <= fill_price * 0.68:
            exit_price = float(prices[min(n - 1, j + 1)])
            break

    raw_ret = (((exit_price * fee_mult) - fill_price) / fill_price) * 100.0
    return float(np.clip(raw_ret, -99.0, MAX_INNER_RETURN_CLIP_PCT))


def _summarize_returns(returns: List[float], grad_flags: List[int]) -> Dict[str, Any]:
    if not returns:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "grad_rate": 0.0,
            "mean_ev_pct": 0.0,
            "median_ev_pct": 0.0,
            "profit_factor": 0.0,
            "sharpe": 0.0,
        }
    arr = np.array(returns, dtype=np.float64)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    pf = float(wins.sum() / max(1e-6, abs(losses.sum()))) if len(wins) > 0 else 0.0
    std = float(arr.std()) if len(arr) > 1 else 1.0
    sharpe = float(arr.mean() / max(1.0, std))
    return {
        "trades": int(len(arr)),
        "win_rate": round(float((arr > 0).mean()), 4),
        "grad_rate": round(float(np.mean(grad_flags)), 4),
        "mean_ev_pct": round(float(arr.mean()), 3),
        "median_ev_pct": round(float(np.median(arr)), 3),
        "profit_factor": round(min(99.9, pf), 3),
        "sharpe": round(sharpe, 4),
    }


def run_playbook_lab(
    trades_df: pl.DataFrame,
    master1_df: pl.DataFrame | None = None,
    master2_df: pl.DataFrame | None = None,
    output_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Execute full grid search for Playbooks 01, 02, and 03 across Auto (1-2 slots) & Manual (5-8 slots)."""
    states = _precompute_token_states(trades_df, master1_df=master1_df, master2_df=master2_df)

    # ==========================================================================
    # Playbook 01 Grid Search: Early Absorption (Curve 20% - 45%, strictly > 15%)
    # ==========================================================================
    pb1_grid: List[Dict[str, Any]] = []
    for dev_min, snipe_min, floor_pct, conf_slots in product(
        [0.70, 0.80, 0.90],
        [0.50, 0.65, 0.80],
        [12.0, 18.0, 25.0],
        [2, 3, 5],
    ):
        rets = {"auto_1_2_slots": [], "manual_5_8_slots": []}
        grads = {"auto_1_2_slots": [], "manual_5_8_slots": []}

        for st in states:
            n = st["n"]
            sig_idx = -1
            for i in range(n - 1):
                cp = st["curve_pcts"][i]
                # Strictly exclude 0%-15% blind snipe zone; target 20%-45%
                if cp < 20.0 or cp > 45.0:
                    continue
                if st["ttypes"][i] != TRADE_TYPE_BUY:
                    continue
                if st["seen_serial_rugger"][i]:
                    continue
                if (
                    st["dev_dump_ratio"][i] >= dev_min
                    and st["snipe3_offload_ratio"][i] >= snipe_min
                    and st["post_dump_min_curve"][i] >= floor_pct
                    and st["consec_inflow_slots"][i] >= conf_slots
                ):
                    sig_idx = i
                    break

            if sig_idx < 0:
                continue

            stop_res = float(st["support_sol_reserve"][sig_idx]) * 0.95
            for mode, f_arr, idx_arr in (
                ("auto_1_2_slots", st["auto_fill"], st["auto_idx"]),
                ("manual_5_8_slots", st["man_fill"], st["man_idx"]),
            ):
                fi = int(idx_arr[sig_idx])
                fp = float(f_arr[sig_idx])
                if fi >= 0 and not math.isnan(fp) and fp > 0:
                    pnl = _simulate_trade_outcome(st, fi, fp, stop_sol_reserve=stop_res, target_curve_exit_pct=94.0)
                    rets[mode].append(pnl)
                    grads[mode].append(st["is_graduated"])

        pb1_grid.append(
            {
                "params": {
                    "dev_dump_min_ratio": dev_min,
                    "snipe_3slot_offload_min": snipe_min,
                    "support_curve_floor_pct": floor_pct,
                    "confirm_inflow_slots": conf_slots,
                },
                "auto_1_2_slots": _summarize_returns(rets["auto_1_2_slots"], grads["auto_1_2_slots"]),
                "manual_5_8_slots": _summarize_returns(rets["manual_5_8_slots"], grads["manual_5_8_slots"]),
            }
        )

    # ==========================================================================
    # Playbook 02 Grid Search: Final Sprint (Curve 60% - 78%)
    # ==========================================================================
    pb2_grid: List[Dict[str, Any]] = []
    for max_sold, accel_min, purity_min in product(
        [0.15, 0.25, 0.35],
        [1.1, 1.4, 1.8],
        [50.0, 60.0, 68.0],
    ):
        rets = {"auto_1_2_slots": [], "manual_5_8_slots": []}
        grads = {"auto_1_2_slots": [], "manual_5_8_slots": []}

        for st in states:
            n = st["n"]
            sig_idx = -1
            for i in range(n - 1):
                cp = st["curve_pcts"][i]
                if cp < 60.0 or cp > 78.0:
                    continue
                if st["ttypes"][i] != TRADE_TYPE_BUY or st["seen_serial_rugger"][i]:
                    continue
                if (
                    st["bottom30_sold_ratio"][i] <= max_sold
                    and st["organic_accel_15s"][i] >= accel_min
                    and st["live_purity"][i] >= purity_min
                ):
                    sig_idx = i
                    break

            if sig_idx < 0:
                continue

            stop_res = float(st["cum_sols"][sig_idx]) * 0.82
            for mode, f_arr, idx_arr in (
                ("auto_1_2_slots", st["auto_fill"], st["auto_idx"]),
                ("manual_5_8_slots", st["man_fill"], st["man_idx"]),
            ):
                fi = int(idx_arr[sig_idx])
                fp = float(f_arr[sig_idx])
                if fi >= 0 and not math.isnan(fp) and fp > 0:
                    pnl = _simulate_trade_outcome(st, fi, fp, stop_sol_reserve=stop_res, target_curve_exit_pct=96.0)
                    rets[mode].append(pnl)
                    grads[mode].append(st["is_graduated"])

        pb2_grid.append(
            {
                "params": {
                    "bottom_cohort_max_sold": max_sold,
                    "organic_buyer_accel_15s": accel_min,
                    "purity_score_min": purity_min,
                },
                "auto_1_2_slots": _summarize_returns(rets["auto_1_2_slots"], grads["auto_1_2_slots"]),
                "manual_5_8_slots": _summarize_returns(rets["manual_5_8_slots"], grads["manual_5_8_slots"]),
            }
        )

    # ==========================================================================
    # Playbook 03 Verification: Pre-Graduation Bifurcation (Curve 92% - 96%)
    # ==========================================================================
    danger_front_run_edge: List[float] = []
    healthy_whitelist: List[Dict[str, Any]] = []
    whitelist_outer_1_5x_hits: List[int] = []
    whitelist_outer_peak_gains: List[float] = []
    danger_tokens_flagged = 0

    for st in states:
        n = st["n"]
        dec_idx = -1
        for i in range(n):
            if 92.0 <= st["curve_pcts"][i] <= 96.0:
                dec_idx = i
                break
        if dec_idx < 0:
            continue

        p_94 = float(st["prices"][dec_idx])
        p_inner_end = float(st["prices"][-1])
        ob = st.get("outer_bench")
        p_post_grad_settle = float(ob["outer_end_median_price"]) if ob else p_inner_end

        cabal_pct = float(st["cabal_hold_pct"][dec_idx])
        purity = float(st["live_purity"][dec_idx])
        turnover = float(st["early_float_turnover"][dec_idx])

        is_danger = (cabal_pct > 15.0) or (purity < 50.0)
        is_healthy = (turnover >= 0.80 and purity >= 65.0) or (turnover >= 0.60 and purity >= 70.0)

        if is_danger:
            danger_tokens_flagged += 1
            # Compare exiting at 93%-96% inner curve vs holding into graduation / outer-pool settlement
            edge_pct = float(np.clip(((p_94 - p_post_grad_settle) / max(1e-9, p_94)) * 100.0, -100.0, 100.0))
            danger_front_run_edge.append(edge_pct)

        if is_healthy and st["is_graduated"] == 1:
            outer_peak_gain_pct = None
            hit_1_5x = None
            if ob and p_inner_end > 0:
                outer_peak_gain_pct = round(
                    float(np.clip(((ob["outer_peak_price"] - p_inner_end) / p_inner_end) * 100.0, -95.0, 2000.0)),
                    2,
                )
                hit_1_5x = int(ob["outer_peak_price"] >= p_inner_end * 1.50)
                whitelist_outer_1_5x_hits.append(hit_1_5x)
                whitelist_outer_peak_gains.append(outer_peak_gain_pct)

            healthy_whitelist.append(
                {
                    "token_id": st["token_id"],
                    "decision_curve_pct": round(float(st["curve_pcts"][dec_idx]), 2),
                    "early_float_turnover": round(turnover, 3),
                    "live_purity_score": round(purity, 2),
                    "cabal_hold_pct": round(cabal_pct, 2),
                    "recommended_inner_sell_pct": 55,
                    "realized_outer_peak_gain_pct": outer_peak_gain_pct,
                    "hit_outer_1_5x": hit_1_5x,
                }
            )

    def _pick_best(grid: List[Dict[str, Any]], mode_key: str) -> Dict[str, Any]:
        max_tr = max((g[mode_key]["trades"] for g in grid), default=0)
        min_req = min(5, max_tr) if max_tr >= 3 else 1
        eligible = [g for g in grid if g[mode_key]["trades"] >= min_req]
        pool = eligible if eligible else ([g for g in grid if g[mode_key]["trades"] > 0] or grid)
        return max(
            pool,
            key=lambda g: (
                g[mode_key]["sharpe"],
                g[mode_key]["mean_ev_pct"],
                g[mode_key]["trades"],
            ),
        )

    best_pb1_auto = _pick_best(pb1_grid, "auto_1_2_slots")
    best_pb1_manual = _pick_best(pb1_grid, "manual_5_8_slots")
    best_pb2_auto = _pick_best(pb2_grid, "auto_1_2_slots")
    best_pb2_manual = _pick_best(pb2_grid, "manual_5_8_slots")

    pb3_summary = {
        "decision_zone_curve_pct": [92.0, 96.0],
        "danger_exit_rule": {
            "cabal_unexited_supply_max_pct": 15.0,
            "min_acceptable_purity_score": 50.0,
            "action": "SELL_100_PCT_AT_93_96_CURVE",
            "flagged_tokens_count": danger_tokens_flagged,
            "mean_front_run_protection_pct": round(
                float(np.mean(danger_front_run_edge)) if danger_front_run_edge else 0.0, 3
            ),
        },
        "healthy_partial_hold_rule": {
            "early_float_turnover_min": 0.80,
            "purity_score_min": 65.0,
            "action": "SELL_55_PCT_PRINCIPAL_KEEP_45_PCT_FOR_OUTER_1_5_WAVE",
            "outer_1_5_whitelist_count": len(healthy_whitelist),
            "outer_verified_sample_count": len(whitelist_outer_1_5x_hits),
            "outer_1_5x_realized_hit_rate": round(
                float(np.mean(whitelist_outer_1_5x_hits)) if whitelist_outer_1_5x_hits else 0.0, 4
            ),
            "outer_median_peak_gain_pct": round(
                float(np.median(whitelist_outer_peak_gains)) if whitelist_outer_peak_gains else 0.0, 2
            ),
            "outer_1_5_whitelist": healthy_whitelist[:50],
        },
    }

    auto_bot_payload: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "latency_profile": "auto_1_2_slots (1-2 slots OR >= +3 trades realistic fill)",
        "excluded_blind_snipe_curve_pct": [0.0, 15.0],
        "playbook_01_early_absorption": {
            "target_curve_pct": [20.0, 45.0],
            "optimal_params": best_pb1_auto["params"],
            "backtest_metrics_auto_1_2_slots": best_pb1_auto["auto_1_2_slots"],
            "shadow_metrics_manual_5_8_slots": best_pb1_auto["manual_5_8_slots"],
        },
        "playbook_02_final_sprint": {
            "target_curve_pct": [60.0, 78.0],
            "optimal_params": best_pb2_auto["params"],
            "backtest_metrics_auto_1_2_slots": best_pb2_auto["auto_1_2_slots"],
            "shadow_metrics_manual_5_8_slots": best_pb2_auto["manual_5_8_slots"],
        },
        "playbook_03_graduation_bifurcation": pb3_summary,
        "grid_counts": {
            "playbook_01_combinations": len(pb1_grid),
            "playbook_02_combinations": len(pb2_grid),
            "evaluated_tokens": len(states),
        },
    }

    checklist_md = _render_manual_checklist_md(
        best_pb1_manual=best_pb1_manual,
        best_pb2_manual=best_pb2_manual,
        pb3_summary=pb3_summary,
        n_tokens=len(states),
    )

    if output_dir is not None:
        odir = Path(output_dir)
        odir.mkdir(parents=True, exist_ok=True)
        (odir / "auto_bot_rules.json").write_text(
            json.dumps(auto_bot_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (odir / "manual_trader_checklist.md").write_text(checklist_md, encoding="utf-8")

    return {
        "auto_bot_rules": auto_bot_payload,
        "manual_checklist_md": checklist_md,
        "pb1_grid": pb1_grid,
        "pb2_grid": pb2_grid,
    }


def _render_manual_checklist_md(
    best_pb1_manual: Dict[str, Any],
    best_pb2_manual: Dict[str, Any],
    pb3_summary: Dict[str, Any],
    n_tokens: int,
) -> str:
    p1 = best_pb1_manual["params"]
    m1 = best_pb1_manual["manual_5_8_slots"]
    p2 = best_pb2_manual["params"]
    m2 = best_pb2_manual["manual_5_8_slots"]
    wl = pb3_summary["healthy_partial_hold_rule"]["outer_1_5_whitelist"]
    wl_preview = ", ".join(f"`{x['token_id'][:12]}...`" for x in wl[:5]) if wl else "暂无满足严苛高纯度样本"

    return f"""# Solana 内盘 5 条手搓看盘铁律（5–8 Slots 人工延迟校准版）

> **回测样本基数**：`{n_tokens}` 个独立内盘标的 | **强制滑点惩罚**：信号出现后向后延迟 `5–8 Slots`（约 `2.0–3.2 秒` 人类读图 + 钱包签名上链耗时）按后续首个真实可成交区块均价建仓，并扣除双边 `2%` 协议摩擦成本。

---

## 核心铁律速查（3 秒肉眼判定清单）

1. **铁律一：严禁 0%–15% 创世盲狙，死守 20% 曲线右侧确认**
   - 开盘前 3 个区块属于同源老鼠仓与靓号夹子（`sssss` / `nnn` / `6666`）互砍高发区，人工延迟 5–8 Slots 追入普遍买在第一波脉冲顶点。只看曲线进度站上 `20%` 后的二次承接。
2. **铁律二：0.5 段主升买点（20%–45% 曲线）——「Dev 清仓 + 前排吐筹 + 缩量不破底」**
   - **触发条件**：Dev 卖出比例 `>= {int(p1['dev_dump_min_ratio']*100)}%`，前 3 Slot 抢跑筹码换手吐出 `>= {int(p1['snipe_3slot_offload_min']*100)}%`，回撤死守曲线 `{int(p1['support_curve_floor_pct'])}%` 底线且连续 `{p1['confirm_inflow_slots']}` 个区块净买入转正。
   - **人工模式实测表现**：触发 `{m1['trades']}` 笔 | 胜率 `{m1['win_rate']*100:.1f}%` | 毕业率 `{m1['grad_rate']*100:.1f}%` | 平均净期望 `{m1['mean_ev_pct']:+.2f}%`（夏普 `{m1['sharpe']:.2f}`）。
3. **铁律三：临门冲刺买点（60%–78% 曲线）——「底仓锁死防 80% 断头铡」**
   - **触发条件**：`<30%` 早期底仓累计卖出 `<= {int(p2['bottom_cohort_max_sold']*100)}%`（底仓锁仓惜售），近 15 秒自然散户买盘加速度 `>= {p2['organic_buyer_accel_15s']}x`，且实时真换手纯度分 `>= {int(p2['purity_score_min'])}`。
   - **人工模式实测表现**：触发 `{m2['trades']}` 笔 | 胜率 `{m2['win_rate']*100:.1f}%` | 毕业率 `{m2['grad_rate']*100:.1f}%` | 平均净期望 `{m2['mean_ev_pct']:+.2f}%`（夏普 `{m2['sharpe']:.2f}`）。
4. **铁律四：50% 底仓出货逃顶线 & 承接低点硬止损**
   - 一旦监控到 `<=25%` 早期底仓钱包池累计抛售跨过 **`50%` 警戒刻度**，或池子累计净 SOL 跌破前排回撤承接低点储备量，无条件市价清仓，绝不格局补仓。
5. **铁律五：92%–96% 毕业临门分流决策（抢跑 vs 出本留润打 1.5 段）**
   - **危险盘抢跑**：若未出清同源分仓团伙持仓 `> 15%` 或换手纯度 `< 50`，在曲线 **`93%–96%` 提前 100% 清仓**，规避发射瞬间外盘砸盘抢跑（本次检验识别危险盘 `{pb3_summary['danger_exit_rule']['flagged_tokens_count']}` 个）。
   - **高纯度格局**：早期浮筹换手 `>= 80%` 且纯度分 `>= 65` 时，内盘先卖 `55%` 收回本金与基础利润，保留 `45%` 零成本底仓进入外盘 1.5 段观察白名单（代表标的：{wl_preview}）。

---

## 双模式核心参数与表现对照表

| 战法阶段 | 曲线区间 | 人工 5–8 Slots 最优参数摘要 | 成交笔数 | 人工净期望 EV | 盈亏比 (PF) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **战法 01：前排换手承接** | `20%–45%` | `Dev出货>={int(p1['dev_dump_min_ratio']*100)}%`, `3Slot吐筹>={int(p1['snipe_3slot_offload_min']*100)}%`, `守住>={int(p1['support_curve_floor_pct'])}%` | {m1['trades']} | `{m1['mean_ev_pct']:+.2f}%` | `{m1['profit_factor']:.2f}` |
| **战法 02：临门一脚冲刺** | `60%–78%` | `底仓卖出<={int(p2['bottom_cohort_max_sold']*100)}%`, `15s加速>={p2['organic_buyer_accel_15s']}x`, `纯度>={int(p2['purity_score_min'])}` | {m2['trades']} | `{m2['mean_ev_pct']:+.2f}%` | `{m2['profit_factor']:.2f}` |
| **战法 03：毕业临门分流** | `92%–96%` | `团伙持仓>15%或纯度<50全清` / `纯度>=65出55%留45%` | {pb3_summary['danger_exit_rule']['flagged_tokens_count'] + pb3_summary['healthy_partial_hold_rule']['outer_1_5_whitelist_count']} | 保护效应 `{pb3_summary['danger_exit_rule']['mean_front_run_protection_pct']:+.2f}%` | 白名单 `{pb3_summary['healthy_partial_hold_rule']['outer_1_5_whitelist_count']}` 个 |
"""
