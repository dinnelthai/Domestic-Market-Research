"""Automated Data-Driven Microstructure Explorer & Alpha/Lethal Rule Discovery Engine.

Runs automatically on every batch without hardcoded human curve assumptions to discover:
  1. Out-of-Sample (OOS) validated +EV entry structures via shallow Decision Trees & 2D subgroup scans;
  2. OOS validated Lethal Rug structures (highest loss rate & negative EV subgroups to auto-block);
  3. Unsupervised Dev/Pool behavioral archetypes (KMeans over causal opening/exit vectors);
  4. Hidden Multi-Burner-Dev rotation syndicates (graph-linking fresh dev_wallets via shared Slot-0/1 bundlers & SPL dumpers).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    BSC_KNOWN_LAUNCHPAD_CONTRACTS,
    BSC_ZERO_AND_DEAD_ADDRESSES,
    KNOWN_NON_MIGRATION_RECEIVERS,
    KNOWN_MIGRATION_AUTHORITIES,
    MAX_INNER_RETURN_CLIP_PCT,
    PUMPFUN_SWAP_FEE_RATE,
    TRADE_TYPE_BUY,
    TRADE_TYPE_GRAD_OR_TRANSFER,
    TRADE_TYPE_MINT,
    TRADE_TYPE_SELL,
    assert_no_leakage_columns,
    get_chain_config,
)
from src.master3_entry_ev import compute_delayed_fill_prices_for_token
from src.master5_burner_syndicates import build_master5_burner_syndicates

DISCOVERY_FEATURE_COLUMNS: Tuple[str, ...] = (
    "curve_pct",
    "elapsed_sec",
    "slot_since_start",
    "vwap_ratio",
    "s01_bundle_supply_pct",
    "s01_unexited_pct",
    "s01_offload_ratio",
    "s01_mid_bleed_flag",
    "s01_wallet_cnt",
    "spl_transfer_cnt",
    "zero_buy_dump_flag",
    "org_buyers_total",
    "buyer_dispersion",
    "u10s_uniq_buyers",
    "net10s_sol",
    "sec_since_peak",
    "dev_prior_launches",
)


def _sim_discovery_return(
    prices: np.ndarray,
    curves: np.ndarray,
    bts: np.ndarray,
    zbd: np.ndarray,
    s01_first_sell_idx: int,
    f_idx: int,
    f_price: float,
    tp_pct: float = 0.45,
    sl_pct: float = 0.16,
    max_hold_sec: int = 75,
    swap_fee_rate: float = PUMPFUN_SWAP_FEE_RATE,
) -> float:
    """Causal adaptive trade outcome with next-tick fill slippage, insider-dump abort & round-trip fee."""
    n = len(prices)
    fee_mult = 1.0 - 2.0 * swap_fee_rate
    t0 = int(bts[f_idx])
    peak = f_price
    for j in range(f_idx + 1, n):
        pj = float(prices[j])
        peak = max(peak, pj)
        nxt = float(prices[min(n - 1, j + 1)])
        if zbd[j] and not zbd[f_idx]:
            return float(np.clip(((nxt * fee_mult - f_price) / f_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
        if s01_first_sell_idx == j and j > f_idx:
            return float(np.clip(((nxt * fee_mult - f_price) / f_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
        if curves[j] >= 94.0:
            return float(np.clip(((nxt * fee_mult - f_price) / f_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
        if pj >= f_price * (1.0 + tp_pct):
            return float(np.clip(((nxt * fee_mult - f_price) / f_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
        if peak >= f_price * 1.25 and pj <= peak * 0.86:
            return float(np.clip(((nxt * fee_mult - f_price) / f_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
        if pj <= f_price * (1.0 - sl_pct):
            return float(np.clip(((nxt * fee_mult - f_price) / f_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
        if (int(bts[j]) - t0) >= max_hold_sec and pj < f_price * 1.10:
            return float(np.clip(((nxt * fee_mult - f_price) / f_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
    return float(np.clip(((float(prices[-1]) * fee_mult - f_price) / f_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))


def _extract_tree_leaf_rules(
    tree: DecisionTreeRegressor,
    feature_names: List[str],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    g_te: np.ndarray,
    min_test_samples: int = 10,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract human-readable leaf rules from a fitted shallow regression tree and validate on OOS test split."""
    t_ = tree.tree_
    paths: Dict[int, List[str]] = {0: []}

    def _walk(node_id: int) -> None:
        left = int(t_.children_left[node_id])
        right = int(t_.children_right[node_id])
        if left == right:
            return
        fname = feature_names[int(t_.feature[node_id])]
        thr = float(t_.threshold[node_id])
        paths[left] = paths[node_id] + [f"{fname} <= {thr:.3f}"]
        paths[right] = paths[node_id] + [f"{fname} > {thr:.3f}"]
        _walk(left)
        _walk(right)

    _walk(0)
    tr_leaves = tree.apply(x_tr)
    te_leaves = tree.apply(x_te)

    alpha_rules: List[Dict[str, Any]] = []
    lethal_rules: List[Dict[str, Any]] = []
    for leaf_id, conds in paths.items():
        if int(t_.children_left[leaf_id]) != int(t_.children_right[leaf_id]) or not conds:
            continue
        tr_mask = tr_leaves == leaf_id
        te_mask = te_leaves == leaf_id
        if int(te_mask.sum()) < min_test_samples or int(tr_mask.sum()) < min_test_samples:
            continue
        tr_y = y_tr[tr_mask]
        te_y = y_te[te_mask]
        te_g = g_te[te_mask]
        wins = te_y[te_y > 0]
        losses = -te_y[te_y <= 0]
        pf = float(wins.sum() / max(1e-6, losses.sum())) if len(wins) > 0 else 0.0
        rec = {
            "rule": " AND ".join(conds),
            "train_signals": int(tr_mask.sum()),
            "train_mean_ev_pct": round(float(tr_y.mean()), 2),
            "oos_signals": int(te_mask.sum()),
            "oos_win_rate": round(float((te_y > 0).mean()), 3),
            "oos_loss_rate": round(float((te_y <= 0).mean()), 3),
            "oos_grad_rate": round(float(te_g.mean()), 4),
            "oos_mean_ev_pct": round(float(te_y.mean()), 2),
            "oos_median_ev_pct": round(float(np.median(te_y)), 2),
            "oos_profit_factor": round(min(99.9, pf), 2),
        }
        if tr_y.mean() > 1.0 and te_y.mean() > 0.5 and pf >= 1.15:
            alpha_rules.append(rec)
        if tr_y.mean() < -3.0 and te_y.mean() < -3.0 and (te_y <= 0).mean() >= 0.58:
            lethal_rules.append(rec)

    alpha_rules.sort(key=lambda r: (r["oos_profit_factor"], r["oos_mean_ev_pct"]), reverse=True)
    lethal_rules.sort(key=lambda r: r["oos_mean_ev_pct"])
    return alpha_rules, lethal_rules


def _scan_2d_subgroup_hypotheses(
    df_cand: pl.DataFrame,
    chain: str = "sol",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scan interpretable 2-condition microstructure hypotheses with strict Train -> OOS validation."""
    cfg = get_chain_config(chain)
    n10_lo, n10_hi = cfg.discovery_net10_thresholds
    coin = cfg.coin_symbol
    if df_cand.height < 40:
        return [], []

    tr = df_cand.filter(pl.col("_is_train"))
    te = df_cand.filter(~pl.col("_is_train"))
    if tr.height < 20 or te.height < 15:
        return [], []

    min_n = max(6, min(18, te["token_id"].n_unique() // 40))
    clean_guard = (
        (pl.col("spl_transfer_cnt") == 0)
        & (pl.col("zero_buy_dump_flag") == 0)
        & (pl.col("s01_mid_bleed_flag") == 0)
        & (pl.col("dev_prior_launches") == 0)
        & (pl.col("s01_unexited_pct") <= 18.0)
    )
    predicates: List[Tuple[str, pl.Expr]] = [
        ("clean_structure_guard", clean_guard),
        ("u10s_uniq_buyers >= 10", pl.col("u10s_uniq_buyers") >= 10),
        ("u10s_uniq_buyers >= 8", pl.col("u10s_uniq_buyers") >= 8),
        ("u10s_uniq_buyers >= 6", pl.col("u10s_uniq_buyers") >= 6),
        ("buyer_dispersion >= 0.58", pl.col("buyer_dispersion") >= 0.58),
        ("buyer_dispersion >= 0.50", pl.col("buyer_dispersion") >= 0.50),
        ("buyer_dispersion < 0.35", pl.col("buyer_dispersion") < 0.35),
        (f"net10s_{coin.lower()} >= {n10_hi}", pl.col("net10s_sol") >= n10_hi),
        (f"net10s_{coin.lower()} >= {n10_lo}", pl.col("net10s_sol") >= n10_lo),
        ("vwap_ratio >= 1.02", pl.col("vwap_ratio") >= 1.02),
        ("s01_offload_ratio == 0.0 (Bundle Locked)", pl.col("s01_offload_ratio") <= 0.01),
        ("s01_offload_ratio >= 0.80 (Bundle Cleared)", pl.col("s01_offload_ratio") >= 0.80),
        ("s01_mid_bleed_flag == 1 (5%-70% Partial Dump)", pl.col("s01_mid_bleed_flag") == 1),
        ("spl_or_zerobuy_dump == 1", (pl.col("spl_transfer_cnt") > 0) | (pl.col("zero_buy_dump_flag") == 1)),
        ("dev_prior_launches >= 2 (Factory Dev)", pl.col("dev_prior_launches") >= 2),
        ("curve_pct >= 75%", pl.col("curve_pct") >= 75.0),
        ("elapsed_sec <= 120s", pl.col("elapsed_sec") <= 120),
        ("sec_since_peak == 0 (New High Breakout)", pl.col("sec_since_peak") == 0),
        ("sec_since_peak > 15s (Momentum Stalled)", pl.col("sec_since_peak") > 15),
    ]

    alpha_out: List[Dict[str, Any]] = []
    lethal_out: List[Dict[str, Any]] = []

    # Evaluate 1st-trigger-per-token on both raw 2D pairs AND clean_guard + 2D pairs
    combos: List[Tuple[str, pl.Expr]] = []
    for i in range(1, len(predicates)):
        for j in range(i + 1, len(predicates)):
            n1, e1 = predicates[i]
            n2, e2 = predicates[j]
            if n1.split()[0] == n2.split()[0]:
                continue
            combos.append((f"{n1} AND {n2}", e1 & e2))
            if "spl_or_zerobuy" not in n1 and "spl_or_zerobuy" not in n2 and "mid_bleed" not in n1 and "mid_bleed" not in n2 and "Factory" not in n1 and "Factory" not in n2 and "< 0.35" not in n1 and "< 0.35" not in n2:
                combos.append((f"clean_guard AND {n1} AND {n2}", clean_guard & e1 & e2))

    for rule_str, comb in combos:
        tr_sub = tr.filter(comb).unique(subset=["token_id"], keep="first", maintain_order=True)
        if tr_sub.height < min_n:
            continue
        tr_mean = float(tr_sub["ret_pct"].mean() or 0.0)
        if abs(tr_mean) < 1.5:
            continue
        te_sub = te.filter(comb).unique(subset=["token_id"], keep="first", maintain_order=True)
        if te_sub.height < min_n:
            continue
        te_arr = te_sub["ret_pct"].to_numpy()
        te_mean = float(te_arr.mean())
        wins = te_arr[te_arr > 0]
        losses = -te_arr[te_arr <= 0]
        pf = float(wins.sum() / max(1e-6, losses.sum())) if len(wins) > 0 else 0.0
        rec = {
            "rule": rule_str,
            "train_signals": tr_sub.height,
            "train_mean_ev_pct": round(tr_mean, 2),
            "oos_signals": te_sub.height,
            "oos_win_rate": round(float((te_arr > 0).mean()), 3),
            "oos_loss_rate": round(float((te_arr <= 0).mean()), 3),
            "oos_grad_rate": round(float(te_sub["is_grad"].mean() or 0.0), 4),
            "oos_mean_ev_pct": round(te_mean, 2),
            "oos_median_ev_pct": round(float(np.median(te_arr)), 2),
            "oos_profit_factor": round(min(99.9, pf), 2),
        }
        if tr_mean > 1.5 and te_mean > 1.5 and pf >= 1.25:
            alpha_out.append(rec)
        elif tr_mean < -4.0 and te_mean < -4.0 and (te_arr <= 0).mean() >= 0.60:
            lethal_out.append(rec)

    alpha_out.sort(key=lambda x: (x["oos_profit_factor"], x["oos_mean_ev_pct"]), reverse=True)
    lethal_out.sort(key=lambda x: x["oos_mean_ev_pct"])
    return alpha_out[:10], lethal_out[:10]


def run_alpha_discovery(
    trades_df: pl.DataFrame,
    output_dir: str | Path | None = None,
    chain: str = "sol",
) -> Dict[str, Any]:
    """Execute full bottom-up data exploration: subgroup rule mining, archetype clustering, and burner-dev linking."""
    assert_no_leakage_columns(list(DISCOVERY_FEATURE_COLUMNS))
    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"

    if trades_df.height == 0:
        empty_res = {
            "chain": cfg.chain,
            "coin_symbol": cfg.coin_symbol,
            "evaluated_candidate_signals": 0,
            "discovered_alpha_structures": [],
            "discovered_lethal_structures": [],
            "unsupervised_pool_archetypes": [],
            "burner_dev_rotation_syndicates": [],
        }
        return empty_res

    inner_df = (
        trades_df.filter(~pl.col("is_outer_pool"))
        if "is_outer_pool" in trades_df.columns
        else trades_df
    ).sort(["token_id", "tx_idx"])

    # Global high-freq market-wide bots (>=150 tokens) excluded from private bundler linking
    w_tok_cnt = inner_df.filter(pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL])).group_by("trader_wallet").agg(
        pl.col("token_id").n_unique().alias("nt")
    )
    global_bots: Set[str] = set(w_tok_cnt.filter(pl.col("nt") >= 150)["trader_wallet"].to_list())

    # Causal prior launch count per dev_wallet ordered by start_time
    tok_meta = (
        inner_df.group_by("token_id")
        .agg([
            pl.col("dev_wallet").first().alias("dev"),
            pl.col("start_time").min().alias("t0"),
            pl.col("has_genesis_mint").max().alias("has_mint"),
            pl.col("is_graduated").max().alias("is_grad"),
        ])
        .sort("t0")
    )
    dev_prior: Dict[str, int] = {}
    dev_seen_cnt: Dict[str, int] = {}
    for r in tok_meta.iter_rows(named=True):
        d = str(r["dev"] or "")
        if d and d != "UNKNOWN_DEV":
            dev_prior[str(r["token_id"])] = dev_seen_cnt.get(d, 0)
            dev_seen_cnt[d] = dev_seen_cnt.get(d, 0) + 1
        else:
            dev_prior[str(r["token_id"])] = 0

    tok_ordered = tok_meta.sort(["t0", "token_id"])["token_id"].to_list()
    n_train_toks = max(1, int(len(tok_ordered) * 0.60))
    train_token_ids: Set[str] = set(str(x) for x in tok_ordered[:n_train_toks])

    cand_rows, pool_arch_rows, bundler_links, spl_links = _run_discovery_token_scan(
        inner_df=inner_df,
        global_bots=global_bots,
        dev_prior=dev_prior,
        train_token_ids=train_token_ids,
        chain=cfg.chain,
    )
    return _finalize_alpha_discovery(
        trades_df=trades_df,
        cand_rows=cand_rows,
        pool_arch_rows=pool_arch_rows,
        output_dir=output_dir,
        chain=cfg.chain,
    )


def _discovery_token_chunk(
    args: Tuple[List[pl.DataFrame], Set[str], Dict[str, int], Set[str], str]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    parts_chunk, global_bots, dev_prior, train_token_ids, chain = args
    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"
    cand_rows: List[Dict[str, Any]] = []
    pool_arch_rows: List[Dict[str, Any]] = []
    bundler_links: List[Tuple[str, str]] = []
    spl_links: List[Tuple[str, str]] = []

    for part in parts_chunk:
        tid = str(part["token_id"][0])
        dev_w = str(part["dev_wallet"][0] or "")
        has_mint = bool(part["has_genesis_mint"][0])
        is_grad = int(part["is_graduated"][0])
        t0 = int(part["start_time"][0])
        prior_l = dev_prior.get(tid, 0)

        tts = part["trade_type"].to_numpy()
        bids = part["block_id"].to_numpy()
        bts = part["block_time"].to_numpy()
        sols = part["sol_amount"].to_numpy()
        toks = part["token_amount"].to_numpy()
        prices = part["price_sol_per_m"].to_numpy()
        vwaps = part["live_vwap_sol_per_m"].to_numpy()
        curves = part["curve_pct"].to_numpy()
        mevs = part["is_mev_bot"].to_numpy()
        val_sw = part["is_valid_swap"].to_numpy() if "is_valid_swap" in part.columns else np.ones(part.height, dtype=bool)
        ws = part["trader_wallet"].to_list()
        rcvs = part["receiver"].to_list()
        start_slot = int(bids[0])

        # First collect causal SPL dispersion & valid swap stream
        sw_idx_map: List[int] = []
        spl_cnt_at_sw: List[int] = []
        zbd_at_sw: List[bool] = []
        spl_c = 0
        zbd_flag = False
        wb_tok: Dict[str, float] = {}
        ws_tok: Dict[str, float] = {}
        local_t3_wallets: Set[str] = set()

        for k in range(part.height):
            tt = int(tts[k])
            w = ws[k]
            rcv = rcvs[k]
            if tt == TRADE_TYPE_GRAD_OR_TRANSFER:
                if is_bsc:
                    is_non_disp_bsc = (
                        rcv == tid
                        or rcv in BSC_ZERO_AND_DEAD_ADDRESSES
                        or rcv in BSC_KNOWN_LAUNCHPAD_CONTRACTS
                        or w in BSC_KNOWN_LAUNCHPAD_CONTRACTS
                    )
                    if not is_non_disp_bsc and toks[k] >= 1_000_000.0:
                        spl_c += 1
                        if dev_w and dev_w != "UNKNOWN_DEV" and w == dev_w and rcv:
                            spl_links.append((dev_w, rcv))
                    continue
                is_mig = (w in KNOWN_MIGRATION_AUTHORITIES) or (toks[k] >= 50_000_000.0 and rcv not in KNOWN_NON_MIGRATION_RECEIVERS)
                if not is_mig and rcv not in KNOWN_NON_MIGRATION_RECEIVERS and toks[k] >= 1_000_000.0:
                    spl_c += 1
                    if dev_w and dev_w != "UNKNOWN_DEV" and w == dev_w and rcv:
                        spl_links.append((dev_w, rcv))
                continue
            if tt not in (TRADE_TYPE_BUY, TRADE_TYPE_SELL) or not val_sw[k] or prices[k] <= 0:
                continue
            if tt == TRADE_TYPE_BUY and w:
                wb_tok[w] = wb_tok.get(w, 0.0) + float(toks[k])
            elif tt == TRADE_TYPE_SELL and w:
                ws_tok[w] = ws_tok.get(w, 0.0) + float(toks[k])
                if ws_tok[w] > wb_tok.get(w, 0.0) * 1.10 + 1_500_000.0 and sols[k] >= cfg.insider_min_buy_coin:
                    zbd_flag = True
                    local_t3_wallets.add(w)
            sw_idx_map.append(k)
            spl_cnt_at_sw.append(spl_c)
            zbd_at_sw.append(zbd_flag)

        m = len(sw_idx_map)
        if m < 6:
            continue

        s_bids = bids[sw_idx_map]
        s_bts = bts[sw_idx_map]
        s_tts = tts[sw_idx_map]
        s_sols = sols[sw_idx_map]
        s_toks = toks[sw_idx_map]
        s_prices = prices[sw_idx_map]
        s_vwaps = vwaps[sw_idx_map]
        s_curves = curves[sw_idx_map]
        s_mevs = mevs[sw_idx_map]
        s_ws = [ws[idx] for idx in sw_idx_map]
        s_zbd = np.array(zbd_at_sw, dtype=bool)

        auto_fill, auto_idx, _, _ = compute_delayed_fill_prices_for_token(s_bids, s_prices, chain=cfg.chain)

        # First pass to locate causal s01_first_sell_idx for realistic insider-sell abort
        s01_first_sell_idx = -1
        tmp_s01_bag: Dict[str, float] = {}
        for i_pre in range(m):
            w_p = s_ws[i_pre]
            tt_p = int(s_tts[i_pre])
            sol_p = float(s_sols[i_pre])
            tok_p = float(s_toks[i_pre])
            soff_p = int(s_bids[i_pre] - start_slot)
            is_s01_p = has_mint and (
                (w_p == dev_w)
                or (soff_p <= 1 and not s_mevs[i_pre] and w_p not in global_bots and sol_p >= cfg.s01_bundler_min_buy_coin)
            )
            if tt_p == TRADE_TYPE_BUY and is_s01_p and soff_p <= 2:
                tmp_s01_bag[w_p] = tmp_s01_bag.get(w_p, 0.0) + tok_p
            elif tt_p == TRADE_TYPE_SELL and w_p in tmp_s01_bag and tmp_s01_bag[w_p] > 0:
                tmp_s01_bag[w_p] -= min(tmp_s01_bag[w_p], tok_p)
                if s01_first_sell_idx < 0 and sol_p >= cfg.insider_first_sell_min_coin:
                    s01_first_sell_idx = i_pre
            if tt_p == TRADE_TYPE_SELL and s_zbd[i_pre] and s01_first_sell_idx < 0:
                s01_first_sell_idx = i_pre

        s01_bag: Dict[str, float] = {}
        s01_init_tok = 0.0
        s01_init_sol = 0.0
        s01_sold_tok = 0.0
        ins_sell_sol = 0.0
        ins_buy_sol = 0.0
        ins_sell_txs = 0
        retail_buy_sol = 0.0

        org_buyers: Set[str] = set()
        org_buy_txs = 0
        bump_cnt: Dict[str, List[int]] = {}
        bump_set: Set[str] = set()
        peak_c = 0.0
        peak_t = int(s_bts[0])
        l10 = 0

        # Capture natural curve-zone crossings (20%, 35%, 55%, 75%) + first velocity breakout for unbiased discovery
        zone_hit: Set[int] = set()
        surge_captured = False

        for i in range(m):
            w = s_ws[i]
            tt = int(s_tts[i])
            sol = float(s_sols[i])
            tok = float(s_toks[i])
            soff = int(s_bids[i] - start_slot)

            is_s01 = has_mint and (
                (w == dev_w)
                or (soff <= 1 and not s_mevs[i] and w not in global_bots and sol >= cfg.s01_bundler_min_buy_coin)
            )
            if tt == TRADE_TYPE_BUY and is_s01 and soff <= 2:
                s01_bag[w] = s01_bag.get(w, 0.0) + tok
                s01_init_tok += tok
                s01_init_sol += sol
                ins_buy_sol += sol
                if dev_w and dev_w != "UNKNOWN_DEV" and w != dev_w:
                    bundler_links.append((dev_w, w))
            elif tt == TRADE_TYPE_SELL and w in s01_bag and s01_bag[w] > 0:
                sd = min(s01_bag[w], tok)
                s01_bag[w] -= sd
                s01_sold_tok += sd
                ins_sell_sol += sol
                ins_sell_txs += 1
            elif tt == TRADE_TYPE_SELL and w in local_t3_wallets:
                ins_sell_sol += sol
                ins_sell_txs += 1
            elif tt == TRADE_TYPE_BUY and not s_mevs[i]:
                retail_buy_sol += sol

            if tt == TRADE_TYPE_BUY and not s_mevs[i] and w:
                org_buyers.add(w)
                org_buy_txs += 1

            if w and sol < cfg.bump_bot_max_coin:
                bc = bump_cnt.setdefault(w, [0, 0])
                bc[0 if tt == TRADE_TYPE_BUY else 1] += 1
                if bc[0] >= 3 and bc[1] >= 3:
                    bump_set.add(w)

            if s_curves[i] >= peak_c:
                peak_c = float(s_curves[i])
                peak_t = int(s_bts[i])

            while l10 < i and (s_bts[i] - s_bts[l10]) > 10:
                l10 += 1

            cp_cur = float(s_curves[i])
            z_bucket = 0 if cp_cur < 30.0 else (1 if cp_cur < 50.0 else (2 if cp_cur < 72.0 else 3))
            need_eval = False
            if i < m - 2 and tt == TRADE_TYPE_BUY and 16.0 <= cp_cur <= 90.0:
                if z_bucket not in zone_hit:
                    need_eval = True
                elif not surge_captured and (i - l10) >= 6 and s_prices[i] >= s_vwaps[i]:
                    need_eval = True

            if need_eval:
                fi = int(auto_idx[i])
                fp = float(auto_fill[i])
                if fi >= 0 and not math.isnan(fp) and fp > 0:
                    u10_set = set()
                    net10 = 0.0
                    for k10 in range(l10, i + 1):
                        if s_tts[k10] == TRADE_TYPE_BUY and not s_mevs[k10]:
                            u10_set.add(s_ws[k10])
                            net10 += float(s_sols[k10])
                        elif s_tts[k10] == TRADE_TYPE_SELL:
                            net10 -= float(s_sols[k10])

                    if z_bucket not in zone_hit or (len(u10_set) >= 7 and net10 >= cfg.discovery_surge_net10_coin and not surge_captured):
                        zone_hit.add(z_bucket)
                        if len(u10_set) >= 7 and net10 >= cfg.discovery_surge_net10_coin:
                            surge_captured = True
                        sup_pct = (s01_init_tok / 1e9) * 100.0
                        unex_pct = max(0.0, (s01_init_tok - s01_sold_tok) / 1e9 * 100.0)
                        off_ratio = (s01_sold_tok / s01_init_tok) if s01_init_tok > 1.0 else 1.0
                        mid_bleed = 1 if (sup_pct >= 12.0 and 0.05 <= off_ratio <= 0.70) else 0
                        ret_pct = _sim_discovery_return(
                            s_prices, s_curves, s_bts, s_zbd, s01_first_sell_idx, fi, fp, swap_fee_rate=cfg.swap_fee_rate
                        )

                        cand_rows.append({
                            "token_id": tid,
                            "_is_train": tid in train_token_ids,
                            "is_grad": is_grad,
                            "ret_pct": ret_pct,
                            "curve_pct": cp_cur,
                            "elapsed_sec": float(max(0, int(s_bts[i]) - t0)),
                            "slot_since_start": float(soff),
                            "vwap_ratio": float(s_prices[i] / max(1e-9, s_vwaps[i])),
                            "s01_bundle_supply_pct": sup_pct,
                            "s01_unexited_pct": unex_pct,
                            "s01_offload_ratio": off_ratio,
                            "s01_mid_bleed_flag": float(mid_bleed),
                            "s01_wallet_cnt": float(len(s01_bag)),
                            "spl_transfer_cnt": float(spl_cnt_at_sw[i]),
                            "zero_buy_dump_flag": float(1 if zbd_at_sw[i] else 0),
                            "org_buyers_total": float(len(org_buyers)),
                            "buyer_dispersion": float(len(org_buyers) / max(1, org_buy_txs)),
                            "u10s_uniq_buyers": float(len(u10_set)),
                            "net10s_sol": net10,
                            "sec_since_peak": float(max(0, int(s_bts[i]) - peak_t)),
                            "dev_prior_launches": float(prior_l),
                        })

        if dev_w and dev_w != "UNKNOWN_DEV":
            for tw in local_t3_wallets:
                spl_links.append((dev_w, tw))

        if has_mint and (ins_buy_sol >= cfg.insider_first_sell_min_coin or retail_buy_sol >= cfg.cook_denom_min_coin):
            pool_arch_rows.append({
                "token_id": tid,
                "dev_wallet": dev_w,
                "is_grad": is_grad,
                "s01_lock_pct": (s01_init_tok / 1e9) * 100.0,
                "spl_transfers": float(spl_c),
                "zero_buy_dumpers": float(len(local_t3_wallets)),
                "bump_bots": float(len(bump_set)),
                "buyer_dispersion": float(len(org_buyers) / max(1, org_buy_txs)),
                "ins_sell_txs": float(ins_sell_txs),
                "retail_buy_sol": retail_buy_sol,
                "insider_net_sol": ins_sell_sol - ins_buy_sol,
            })

    return cand_rows, pool_arch_rows, bundler_links, spl_links


def _run_discovery_token_scan(
    inner_df: pl.DataFrame,
    global_bots: Set[str],
    dev_prior: Dict[str, int],
    train_token_ids: Set[str],
    chain: str,
    max_workers: int | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    parts = inner_df.partition_by("token_id", maintain_order=True)
    workers = max_workers or min(12, max(1, os.cpu_count() or 1))
    if workers > 1 and len(parts) >= 200:
        n_chunks = min(len(parts), workers * 2)
        chunk_sz = (len(parts) + n_chunks - 1) // n_chunks
        tasks = []
        for idx in range(0, len(parts), chunk_sz):
            chunk = parts[idx : idx + chunk_sz]
            tids = {str(p["token_id"][0]) for p in chunk}
            sub_dp = {t: dev_prior.get(t, 0) for t in tids}
            sub_tr = tids & train_token_ids
            tasks.append((chunk, global_bots, sub_dp, sub_tr, chain))
        c_all: List[Dict[str, Any]] = []
        a_all: List[Dict[str, Any]] = []
        b_all: List[Tuple[str, str]] = []
        s_all: List[Tuple[str, str]] = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for c_r, a_r, b_l, s_l in pool.map(_discovery_token_chunk, tasks):
                c_all.extend(c_r)
                a_all.extend(a_r)
                b_all.extend(b_l)
                s_all.extend(s_l)
        return c_all, a_all, b_all, s_all
    return _discovery_token_chunk((parts, global_bots, dev_prior, train_token_ids, chain))


def _finalize_alpha_discovery(
    trades_df: pl.DataFrame,
    cand_rows: List[Dict[str, Any]],
    pool_arch_rows: List[Dict[str, Any]],
    output_dir: str | Path | None,
    chain: str,
) -> Dict[str, Any]:
    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"

    # 1. Decision Tree + 2D Subgroup Rule Discovery
    alpha_rules: List[Dict[str, Any]] = []
    lethal_rules: List[Dict[str, Any]] = []
    if len(cand_rows) >= 40:
        df_cand = pl.DataFrame(cand_rows)
        a_2d, l_2d = _scan_2d_subgroup_hypotheses(df_cand, chain=cfg.chain)
        alpha_rules.extend(a_2d)
        lethal_rules.extend(l_2d)

        tr_df = df_cand.filter(pl.col("_is_train"))
        te_df = df_cand.filter(~pl.col("_is_train"))
        if tr_df.height >= 30 and te_df.height >= 20:
            fcols = list(DISCOVERY_FEATURE_COLUMNS)
            x_tr = tr_df.select(fcols).to_numpy()
            y_tr = tr_df["ret_pct"].to_numpy()
            x_te = te_df.select(fcols).to_numpy()
            y_te = te_df["ret_pct"].to_numpy()
            g_te = te_df["is_grad"].to_numpy()
            tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(10, tr_df.height // 25), random_state=42)
            tree.fit(x_tr, y_tr)
            t_alpha, t_lethal = _extract_tree_leaf_rules(
                tree, fcols, x_tr, y_tr, x_te, y_te, g_te, min_test_samples=max(6, te_df.height // 30)
            )
            alpha_rules.extend(t_alpha)
            lethal_rules.extend(t_lethal)

        alpha_rules.sort(key=lambda r: (r["oos_profit_factor"], r["oos_mean_ev_pct"]), reverse=True)
        lethal_rules.sort(key=lambda r: r["oos_mean_ev_pct"])

    # 2. Unsupervised Manipulation Archetype Clustering
    archetypes_summary: List[Dict[str, Any]] = []
    if len(pool_arch_rows) >= 12:
        pdf = pl.DataFrame(pool_arch_rows)
        c_cols = ["s01_lock_pct", "spl_transfers", "zero_buy_dumpers", "bump_bots", "buyer_dispersion", "ins_sell_txs"]
        mat = pdf.select(c_cols).to_numpy()
        mu = mat.mean(axis=0, keepdims=True)
        sd = np.where(mat.std(axis=0, keepdims=True) < 1e-6, 1.0, mat.std(axis=0, keepdims=True))
        z = (mat - mu) / sd
        k_clusters = min(5, max(2, len(pool_arch_rows) // 20))
        km = KMeans(n_clusters=k_clusters, n_init=10, random_state=42)
        labels = km.fit_predict(z)
        pdf = pdf.with_columns(pl.Series("cluster_id", labels))
        for cid in range(k_clusters):
            sub = pdf.filter(pl.col("cluster_id") == cid)
            if sub.height == 0:
                continue
            archetypes_summary.append({
                "cluster_id": f"ARCHETYPE_{cid:02d}",
                "tokens_count": sub.height,
                "share_pct": round(sub.height / pdf.height * 100.0, 2),
                "grad_rate": round(float(sub["is_grad"].mean() or 0.0), 4),
                "insider_win_rate": round(float((sub["insider_net_sol"] > (0.01 if is_bsc else 0.05)).mean()), 3),
                "med_s01_lock_pct": round(float(sub["s01_lock_pct"].median() or 0.0), 2),
                "pct_using_spl_dumper": round(float((sub["zero_buy_dumpers"] > 0).mean()), 3),
                "pct_using_bump_bot": round(float((sub["bump_bots"] > 0).mean()), 3),
                "med_ins_sell_txs": round(float(sub["ins_sell_txs"].median() or 0.0), 1),
                "mean_insider_net_sol": round(float(sub["insider_net_sol"].mean() or 0.0), 2),
                "total_insider_net_sol": round(float(sub["insider_net_sol"].sum()), 1),
                "sample_tokens": sub.sort("insider_net_sol", descending=True)["token_id"].head(3).to_list(),
            })
        archetypes_summary.sort(key=lambda x: x["total_insider_net_sol"], reverse=True)

    # 3. Burner-Dev Rotation Syndicate Graph (delegated to Master Table 5 single source of truth)
    _, m5_watchlist = build_master5_burner_syndicates(trades_df, chain=cfg.chain)
    syndicate_list: List[Dict[str, Any]] = m5_watchlist.get("top_syndicates", [])

    payload: Dict[str, Any] = {
        "chain": cfg.chain,
        "coin_symbol": cfg.coin_symbol,
        "evaluated_candidate_signals": len(cand_rows),
        "discovered_alpha_structures": alpha_rules[:10],
        "discovered_lethal_structures": lethal_rules[:10],
        "unsupervised_pool_archetypes": archetypes_summary,
        "burner_dev_rotation_syndicates": syndicate_list[:15],
    }

    if output_dir is not None:
        odir = Path(output_dir)
        odir.mkdir(parents=True, exist_ok=True)
        (odir / "discovered_patterns.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (odir / "discovery_report.md").write_text(_render_discovery_md(payload), encoding="utf-8")

    return payload


def _render_discovery_md(payload: Dict[str, Any]) -> str:
    coin = payload.get("coin_symbol", "SOL")
    chain_lbl = payload.get("chain", "sol").upper()
    xfer_lbl = "ERC20" if chain_lbl == "BSC" else "SPL"
    lines = [
        f"# {chain_lbl} 自动微观结构探索与规律发现报告 (`Alpha & Lethal Pattern Discovery`)",
        "",
        f"- **扫描候选信号点总数**：`{payload['evaluated_candidate_signals']:,}`（严格时间前后切分 `60% 探索集 -> 40% 样本外验证集`）",
        "",
        "## 1. 自动发现的样本外 +EV 特殊结构 (`Top Discovered Alpha Subgroups`)",
    ]
    if payload["discovered_alpha_structures"]:
        lines.append("| 结构条件组合 | 探索集 EV | 样本外笔数 | 样本外胜率 | 样本外均值 EV | 样本外 PF |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for r in payload["discovered_alpha_structures"][:8]:
            lines.append(
                f"| `{r['rule']}` | `{r['train_mean_ev_pct']:+.2f}%` | {r['oos_signals']} | "
                f"`{r['oos_win_rate']*100:.1f}%` | **`{r['oos_mean_ev_pct']:+.2f}%`** | **`{r['oos_profit_factor']:.2f}`** |"
            )
    else:
        lines.append("_当前批次样本较少，暂无跨过严格样本外显著性门槛的新增子结构。_")

    lines.extend(["", "## 2. 自动发现的高致死率陷阱结构 (`Top Discovered Lethal Subgroups`)"])
    if payload["discovered_lethal_structures"]:
        lines.append("| 致死陷阱条件组合 | 样本外触发数 | 样本外亏损率 | 样本外毕业率 | 样本外均值 EV |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for r in payload["discovered_lethal_structures"][:8]:
            lines.append(
                f"| `{r['rule']}` | {r['oos_signals']} | **`{r['oos_loss_rate']*100:.1f}%`** | "
                f"`{r['oos_grad_rate']*100:.2f}%` | **`{r['oos_mean_ev_pct']:+.2f}%`** |"
            )
    else:
        lines.append("_暂无新增样本外高致死率子结构。_")

    lines.extend(["", "## 3. 无监督自动聚类的庄家操盘流派 (`Unsupervised Pool Archetypes`)"])
    if payload["unsupervised_pool_archetypes"]:
        lines.append(f"| 聚类编号 | 盘数 (占比) | 毕业率 | 内部人胜率 | 中位首块锁筹 | {xfer_lbl}隐身砸盘率 | BumpBot率 | 内部人总净利 ({coin}) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for a in payload["unsupervised_pool_archetypes"]:
            lines.append(
                f"| `{a['cluster_id']}` | {a['tokens_count']} (`{a['share_pct']}%`) | `{a['grad_rate']*100:.2f}%` | "
                f"`{a['insider_win_rate']*100:.1f}%` | `{a['med_s01_lock_pct']:.1f}%` | `{a['pct_using_spl_dumper']*100:.1f}%` | "
                f"`{a['pct_using_bump_bot']*100:.1f}%` | **`{a['total_insider_net_sol']:+.1f}`** |"
            )

    lines.extend(["", "## 4. 自动顺藤摸瓜识破的「换壳烧录 Dev」隐身集团 (`Master 5 Burner-Dev Syndicates`)"])
    if payload["burner_dev_rotation_syndicates"]:
        lines.append(f"| 集团代号 | 黑/白名单定性 | 烧录 Dev 数 | 私有桥接号数 | 发盘数 | 毕业数 (率) | 集团总净利 ({coin}) |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
        for s in payload["burner_dev_rotation_syndicates"][:12]:
            bridges_cnt = int(s.get("bundler_bridge_wallets_count", 0)) + int(s.get("spl_dumper_bridge_wallets_count", 0))
            gr_pct = float(s.get("grad_rate", 0.0)) * 100.0
            lines.append(
                f"| `{s.get('syndicate_id', 'SYN')}` | `{s.get('syndicate_tag', '')}` | "
                f"**{s['burner_dev_wallets_count']}** | **{bridges_cnt}** | {s['total_launches']} | "
                f"{s['graduated_count']} (`{gr_pct:.1f}%`) | **`{s['total_insider_net_sol']:+.2f}`** |"
            )
    else:
        lines.append("_当前批次未检测到多钱包共享私密捆绑号的换壳集团。_")

    return "\n".join(lines) + "\n"
