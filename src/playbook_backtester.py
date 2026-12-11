"""Dual-Mode Event-Driven Special-Structure Playbook Backtester & Lethal-Gate Engine (v2.0).

Replaces rigid curve-bucket slicing with 3 special microstructure triggers + 5 global lethal gates:
  - Global 5-Gate Lethal Filter:
      L1: Serial Launch-Factory Dev (dev_prior_launches >= 2)
      L2: Hidden SPL Transfer Dispersion or Zero-Buy White-Wallet Dump
      L3: Out-of-Sample SERIAL_RUGGER Cabal Presence
      L4: Two-Sided Bundle Gate (Cut 5%-70% Mid-Distribution TWAP Bleed; Keep 0% Locked OR >=75% Cleared)
      L5: Fake-Wash Low Buyer Dispersion & Stalled Curve Decay
  - Structure 01 (`playbook_01_early_absorption` v2.0):
      Locked-Bundle Crowd Follow (5-12s 0% bundler sell + crowd entry + instant bundler-sell abort)
      OR Full-Stack (`Dev + Slot0/1`) >=75% Clean Washout V-Reversal.
  - Structure 02 (`playbook_02_final_sprint` v2.0):
      All-Curve (20%-88%) Organic Multi-Buyer Velocity Surge (high 10s unique buyer burst + high dispersion).
  - Structure 03 (`playbook_03_graduation_bifurcation` v2.0):
      Fast High-Certainty Graduation Sprint (76%-90%) + 92%-96% Danger Front-Run vs 60%/40% Outer 1.5x Runner.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import polars as pl

from src.config import (
    BSC_KNOWN_LAUNCHPAD_CONTRACTS,
    BSC_ZERO_AND_DEAD_ADDRESSES,
    KNOWN_MIGRATION_AUTHORITIES,
    KNOWN_NON_MIGRATION_RECEIVERS,
    MAX_INNER_RETURN_CLIP_PCT,
    PUMPFUN_SWAP_FEE_RATE,
    STANDARD_MINT_SUPPLY_UI,
    TRADE_TYPE_BUY,
    TRADE_TYPE_GRAD_OR_TRANSFER,
    TRADE_TYPE_SELL,
    get_chain_config,
)
from src.master1_cabal_graph import compute_out_of_sample_rugger_wallets_by_token
from src.master3_entry_ev import compute_delayed_fill_prices_for_token
from src.master5_burner_syndicates import compute_oos_burner_empire_bridges_by_token


def _extract_outer_pool_benchmarks(trades_df: pl.DataFrame, chain: str = "sol") -> Dict[str, Dict[str, float]]:
    """Extract post-graduation outer-pool AMM realized price benchmarks (strictly separated from inner curve)."""
    if "is_outer_pool" not in trades_df.columns:
        return {}
    cfg = get_chain_config(chain)
    outer = trades_df.filter(
        pl.col("is_outer_pool")
        & pl.col("is_valid_swap")
        & pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL])
        & (pl.col("sol_amount") >= cfg.outer_min_swap_coin)
        & (pl.col("token_amount") >= 500.0)
    ).sort(["token_id", "tx_idx"])
    if outer.height == 0:
        return {}

    out_map: Dict[str, Dict[str, float]] = {}
    for part in outer.partition_by("token_id", maintain_order=True):
        tid = str(part["token_id"][0])
        ps = part["price_sol_per_m"].to_numpy()
        p_open = float(ps[0])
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
    master5_df: pl.DataFrame | None = None,
    chain: str = "sol",
) -> List[Dict[str, Any]]:
    """Precompute strictly causal tick-by-tick microstructure & lethal-gate arrays per token."""
    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"
    oos_ruggers_by_token = compute_out_of_sample_rugger_wallets_by_token(trades_df, master1_df)
    oos_burner_bridges_by_token = compute_oos_burner_empire_bridges_by_token(trades_df, chain=cfg.chain)
    cabal_wallets: Set[str] = set()
    if master1_df is not None and master1_df.height > 0:
        cabal_wallets = set(master1_df["wallet"].to_list())

    seq_prob_lookup: Dict[str, float] = {}
    if master2_df is not None and master2_df.height > 0 and "seq_grad_prob" in master2_df.columns:
        for r in master2_df.select(["token_id", "seq_grad_prob"]).iter_rows(named=True):
            seq_prob_lookup[str(r["token_id"])] = float(r["seq_grad_prob"] or 0.0)

    outer_benchmarks = _extract_outer_pool_benchmarks(trades_df, chain=cfg.chain)

    inner_all = (
        trades_df.filter(~pl.col("is_outer_pool"))
        if "is_outer_pool" in trades_df.columns
        else trades_df
    ).sort(["token_id", "tx_idx"])

    # Exclude global market-wide bots (>=150 tokens) from Dev private bundler attribution
    w_cnt = (
        inner_all.filter(pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL]))
        .group_by("trader_wallet")
        .agg(pl.col("token_id").n_unique().alias("nt"))
    )
    global_bots: Set[str] = set(w_cnt.filter(pl.col("nt") >= 150)["trader_wallet"].to_list())

    # Causal prior launch count per dev_wallet ordered by start_time
    tok_meta = (
        inner_all.group_by("token_id")
        .agg([pl.col("dev_wallet").first().alias("dev"), pl.col("start_time").min().alias("t0")])
        .sort("t0")
    )
    dev_prior: Dict[str, int] = {}
    dev_seen: Dict[str, int] = {}
    for r in tok_meta.iter_rows(named=True):
        d = str(r["dev"] or "")
        if d and d != "UNKNOWN_DEV":
            dev_prior[str(r["token_id"])] = dev_seen.get(d, 0)
            dev_seen[d] = dev_seen.get(d, 0) + 1
        else:
            dev_prior[str(r["token_id"])] = 0

    return _precompute_token_states_dispatch(
        inner_all=inner_all,
        oos_ruggers_by_token=oos_ruggers_by_token,
        oos_burner_bridges_by_token=oos_burner_bridges_by_token,
        cabal_wallets=cabal_wallets,
        seq_prob_lookup=seq_prob_lookup,
        outer_benchmarks=outer_benchmarks,
        global_bots=global_bots,
        dev_prior=dev_prior,
        chain=cfg.chain,
    )


def _precompute_states_chunk(
    args: Tuple[
        List[pl.DataFrame],
        Dict[str, Set[str]],
        Dict[str, Set[str]],
        Set[str],
        Dict[str, float],
        Dict[str, Dict[str, float]],
        Set[str],
        Dict[str, int],
        str,
    ]
) -> List[Dict[str, Any]]:
    (
        parts_chunk,
        oos_ruggers_by_token,
        oos_burner_bridges_by_token,
        cabal_wallets,
        seq_prob_lookup,
        outer_benchmarks,
        global_bots,
        dev_prior,
        chain,
    ) = args
    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"
    states: List[Dict[str, Any]] = []
    for part in parts_chunk:
        tid = str(part["token_id"][0])
        launchpad = str(part["launchpad"][0]) if "launchpad" in part.columns else ("pumpfun" if not is_bsc else "other_bsc_launchpad")
        is_grad = int(part["is_graduated"][0])
        has_gen = bool(part["has_genesis_mint"][0])
        dev_w = str(part["dev_wallet"][0] or "")
        start_time = int(part["start_time"][0])

        all_tt = part["trade_type"].to_numpy()
        all_bids = part["block_id"].to_numpy()
        all_bts = part["block_time"].to_numpy()
        all_sols = part["sol_amount"].to_numpy()
        all_toks = part["token_amount"].to_numpy()
        all_prices = part["price_sol_per_m"].to_numpy()
        all_vwaps = part["live_vwap_sol_per_m"].to_numpy()
        all_cum_sols = part["cum_net_sol"].to_numpy()
        all_curves = part["curve_pct"].to_numpy()
        all_slots_since = part["slot_since_start"].to_numpy()
        all_mevs = part["is_mev_bot"].to_numpy()
        all_valid = part["is_valid_swap"].to_numpy() if "is_valid_swap" in part.columns else np.ones(part.height, dtype=bool)
        all_ws = part["trader_wallet"].to_list()
        all_rcvs = part["receiver"].to_list()

        # Pass 1 over inner_all events: capture causal SPL transfers & zero-buy white-wallet dumps
        sw_indices: List[int] = []
        spl_disp_at_sw: List[int] = []
        zbd_at_sw: List[bool] = []
        spl_bridge_hit_at_sw: List[bool] = []
        spl_cnt = 0
        zbd_seen = False
        spl_bridge_hit = False
        wb_map: Dict[str, float] = {}
        ws_map: Dict[str, float] = {}
        burner_bridges_for_tok = oos_burner_bridges_by_token.get(tid, set())

        for k in range(part.height):
            tt_k = int(all_tt[k])
            w_k = all_ws[k]
            rcv_k = all_rcvs[k]
            if tt_k == TRADE_TYPE_GRAD_OR_TRANSFER:
                if is_bsc:
                    is_non_disp_bsc = (
                        rcv_k == tid
                        or rcv_k in BSC_ZERO_AND_DEAD_ADDRESSES
                        or rcv_k in BSC_KNOWN_LAUNCHPAD_CONTRACTS
                        or w_k in BSC_KNOWN_LAUNCHPAD_CONTRACTS
                    )
                    if not is_non_disp_bsc and all_toks[k] >= 1_000_000.0:
                        spl_cnt += 1
                        if has_gen and w_k == dev_w and rcv_k in burner_bridges_for_tok:
                            spl_bridge_hit = True
                    continue
                is_mig = (w_k in KNOWN_MIGRATION_AUTHORITIES) or (
                    all_toks[k] >= 50_000_000.0 and rcv_k not in KNOWN_NON_MIGRATION_RECEIVERS
                )
                if not is_mig and rcv_k not in KNOWN_NON_MIGRATION_RECEIVERS and all_toks[k] >= 1_000_000.0:
                    spl_cnt += 1
                    if has_gen and w_k == dev_w and rcv_k in burner_bridges_for_tok:
                        spl_bridge_hit = True
                continue
            if tt_k not in (TRADE_TYPE_BUY, TRADE_TYPE_SELL) or not all_valid[k] or all_prices[k] <= 0:
                continue
            if tt_k == TRADE_TYPE_BUY and w_k:
                wb_map[w_k] = wb_map.get(w_k, 0.0) + float(all_toks[k])
            elif tt_k == TRADE_TYPE_SELL and w_k:
                ws_map[w_k] = ws_map.get(w_k, 0.0) + float(all_toks[k])
                if ws_map[w_k] > wb_map.get(w_k, 0.0) * 1.10 + 1_500_000.0 and all_sols[k] >= cfg.insider_min_buy_coin:
                    zbd_seen = True
                    if has_gen and w_k in burner_bridges_for_tok:
                        spl_bridge_hit = True
            sw_indices.append(k)
            spl_disp_at_sw.append(spl_cnt)
            zbd_at_sw.append(zbd_seen)
            spl_bridge_hit_at_sw.append(spl_bridge_hit)

        n = len(sw_indices)
        if n < 5:
            continue

        block_ids = all_bids[sw_indices]
        btimes = all_bts[sw_indices]
        slots_since = all_slots_since[sw_indices]
        ttypes = all_tt[sw_indices]
        sols = all_sols[sw_indices]
        toks = all_toks[sw_indices]
        prices = all_prices[sw_indices]
        vwaps = all_vwaps[sw_indices]
        cum_sols = all_cum_sols[sw_indices]
        curve_pcts = all_curves[sw_indices]
        mevs = all_mevs[sw_indices]
        wallets = [all_ws[idx] for idx in sw_indices]
        spl_disp_arr = np.array(spl_disp_at_sw, dtype=np.int32)
        zbd_arr = np.array(zbd_at_sw, dtype=bool)

        auto_fill, auto_idx, man_fill, man_idx = compute_delayed_fill_prices_for_token(
            block_ids, prices, chain=cfg.chain
        )

        s01_supply_pct = np.zeros(n, dtype=np.float64)
        s01_unexited_pct = np.zeros(n, dtype=np.float64)
        s01_offload_ratio = np.zeros(n, dtype=np.float64)
        s01_wallet_cnt = np.zeros(n, dtype=np.int32)
        s01_mid_bleed = np.zeros(n, dtype=bool)
        seen_serial_rugger = np.zeros(n, dtype=bool)
        seen_burner_empire_bridge = np.zeros(n, dtype=bool)

        consec_inflow_slots = np.zeros(n, dtype=np.int64)
        support_sol_reserve = np.zeros(n, dtype=np.float64)
        early_float_turnover = np.zeros(n, dtype=np.float64)
        buyer_dispersion = np.zeros(n, dtype=np.float64)
        org_buyers_cnt = np.zeros(n, dtype=np.int32)
        u10s_buyers = np.zeros(n, dtype=np.int32)
        net10s_sol = np.zeros(n, dtype=np.float64)
        live_purity = np.zeros(n, dtype=np.float64)
        cabal_hold_pct = np.zeros(n, dtype=np.float64)
        peak_curve_arr = np.zeros(n, dtype=np.float64)
        sec_since_peak = np.zeros(n, dtype=np.int64)

        s01_holdings: Dict[str, float] = {}
        s01_init_tok = 0.0
        s01_sold_tok = 0.0
        s01_first_sell_idx = -1

        bottom30_holdings: Dict[str, float] = {}
        bottom30_total_init = 0.0
        bottom30_cum_sold = 0.0

        cabal_net_tokens = 0.0
        rugger_wallets_for_tok = oos_ruggers_by_token.get(tid, set())
        rugger_seen_flag = dev_w in rugger_wallets_for_tok
        burner_seen_flag = dev_w in burner_bridges_for_tok

        peak_curve_so_far = 0.0
        peak_time_so_far = int(btimes[0])
        dip_min_curve = 100.0
        dip_min_sol = 0.0
        had_pullback = False

        cur_slot = int(block_ids[0])
        cur_slot_net_sol = 0.0
        streak_pos_slots = 0

        cum_total_sol = 0.0
        cum_mev_sol = 0.0
        cum_cabal_buy_sol = 0.0
        cum_buy_sol = 0.0
        cum_wash_sol = 0.0
        slot_buy_acc = 0.0
        slot_sell_acc = 0.0
        organic_buyers_seen: Set[str] = set()
        organic_buy_tx_cnt = 0
        left_10 = 0

        for i in range(n):
            w = wallets[i]
            tt = int(ttypes[i])
            sol = float(sols[i])
            tok = float(toks[i])
            cpct = float(curve_pcts[i])
            bid = int(block_ids[i])

            if (
                has_gen
                and (
                    (
                        tt == TRADE_TYPE_BUY
                        and slots_since[i] <= 2
                        and not mevs[i]
                        and sol >= cfg.insider_min_buy_coin
                        and w in burner_bridges_for_tok
                    )
                    or spl_bridge_hit_at_sw[i]
                )
            ):
                burner_seen_flag = True
            seen_burner_empire_bridge[i] = burner_seen_flag

            if (
                w in rugger_wallets_for_tok
                and w not in global_bots
                and tt == TRADE_TYPE_BUY
                and (slots_since[i] <= 5 or cpct < 30.0)
                and sol >= cfg.rugger_min_buy_coin
            ):
                rugger_seen_flag = True
            seen_serial_rugger[i] = rugger_seen_flag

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

            consec_inflow_slots[i] = streak_pos_slots + (1 if cur_slot_net_sol > 0 else 0)

            # Full-Stack Slot/Block 0..2 Insider + Bundler tracking
            is_s01_ins = has_gen and (
                (w == dev_w)
                or (
                    slots_since[i] <= 2
                    and not mevs[i]
                    and w not in global_bots
                    and sol >= cfg.s01_bundler_min_buy_coin
                )
            )
            if tt == TRADE_TYPE_BUY and is_s01_ins and slots_since[i] <= 2:
                s01_holdings[w] = s01_holdings.get(w, 0.0) + tok
                s01_init_tok += tok
            elif tt == TRADE_TYPE_SELL and w in s01_holdings and s01_holdings[w] > 0:
                sd = min(s01_holdings[w], tok)
                s01_holdings[w] -= sd
                s01_sold_tok += sd
                if s01_first_sell_idx < 0 and sol >= cfg.insider_first_sell_min_coin:
                    s01_first_sell_idx = i
            if tt == TRADE_TYPE_SELL and zbd_arr[i] and s01_first_sell_idx < 0:
                s01_first_sell_idx = i

            sup_p = (s01_init_tok / STANDARD_MINT_SUPPLY_UI) * 100.0
            off_r = (s01_sold_tok / s01_init_tok) if s01_init_tok > 1.0 else (0.85 if not has_gen else 1.0)
            s01_supply_pct[i] = sup_p
            s01_unexited_pct[i] = max(0.0, (s01_init_tok - s01_sold_tok) / STANDARD_MINT_SUPPLY_UI * 100.0)
            s01_offload_ratio[i] = off_r
            s01_wallet_cnt[i] = len(s01_holdings)
            # Two-Sided Bundle Gate: flag 5%-70% active mid-distribution TWAP bleed!
            s01_mid_bleed[i] = bool(sup_p >= 12.0 and (0.05 <= off_r <= 0.70))

            if cpct >= peak_curve_so_far:
                peak_curve_so_far = cpct
                peak_time_so_far = int(btimes[i])
                if not had_pullback:
                    dip_min_curve = cpct
                    dip_min_sol = float(cum_sols[i])
            else:
                if peak_curve_so_far - cpct >= 2.0:
                    had_pullback = True
                if cpct <= dip_min_curve:
                    dip_min_curve = cpct
                    dip_min_sol = float(cum_sols[i])

            peak_curve_arr[i] = peak_curve_so_far
            sec_since_peak[i] = max(0, int(btimes[i]) - peak_time_so_far)
            support_sol_reserve[i] = max(
                0.1 if is_bsc else 0.5, dip_min_sol if had_pullback else float(cum_sols[i]) * 0.88
            )

            if cpct < 30.0:
                if tt == TRADE_TYPE_BUY and not mevs[i] and w:
                    bottom30_holdings[w] = bottom30_holdings.get(w, 0.0) + tok
                    bottom30_total_init += tok
                elif tt == TRADE_TYPE_SELL and w in bottom30_holdings and bottom30_holdings[w] > 0:
                    sb = min(bottom30_holdings[w], tok)
                    bottom30_holdings[w] -= sb
                    bottom30_cum_sold += sb
            else:
                if tt == TRADE_TYPE_SELL and w in bottom30_holdings and bottom30_holdings[w] > 0:
                    sb = min(bottom30_holdings[w], tok)
                    bottom30_holdings[w] -= sb
                    bottom30_cum_sold += sb

            early_float_turnover[i] = (
                (bottom30_cum_sold / bottom30_total_init) if bottom30_total_init > 1.0 else (0.0 if has_gen else 0.70)
            )

            while left_10 < i and (btimes[i] - btimes[left_10]) > 10:
                left_10 += 1
            u10_set: Set[str] = set()
            n10 = 0.0
            for k10 in range(left_10, i + 1):
                if ttypes[k10] == TRADE_TYPE_BUY and not mevs[k10]:
                    u10_set.add(wallets[k10])
                    n10 += float(sols[k10])
                elif ttypes[k10] == TRADE_TYPE_SELL:
                    n10 -= float(sols[k10])
            u10s_buyers[i] = len(u10_set)
            net10s_sol[i] = n10

            disp = len(organic_buyers_seen) / max(1, organic_buy_tx_cnt)
            buyer_dispersion[i] = disp
            org_buyers_cnt[i] = len(organic_buyers_seen)

            wash_cur = cum_wash_sol + 2.0 * min(slot_buy_acc, slot_sell_acc)
            wash_r = min(1.0, wash_cur / max(1e-6, cum_total_sol))
            cabal_sh = min(1.0, cum_cabal_buy_sol / max(1e-6, cum_buy_sol))
            mev_sh = min(1.0, cum_mev_sol / max(1e-6, cum_total_sol))
            live_purity[i] = float(
                np.clip(100.0 * (1.0 - (0.40 * wash_r + 0.30 * cabal_sh + 0.20 * (1.0 - disp) + 0.10 * mev_sh)), 0.0, 100.0)
            )
            cabal_hold_pct[i] = (cabal_net_tokens / STANDARD_MINT_SUPPLY_UI) * 100.0

        states.append(
            {
                "token_id": tid,
                "launchpad": launchpad,
                "is_graduated": is_grad,
                "has_genesis_mint": has_gen,
                "start_time": start_time,
                "dev_prior_launches": dev_prior.get(tid, 0),
                "seq_grad_prob": seq_prob_lookup.get(tid, 0.5),
                "s01_first_sell_idx": s01_first_sell_idx,
                "n": n,
                "btimes": btimes,
                "prices": prices,
                "vwaps": vwaps,
                "cum_sols": cum_sols,
                "curve_pcts": curve_pcts,
                "ttypes": ttypes,
                "spl_disp": spl_disp_arr,
                "zbd": zbd_arr,
                "auto_fill": auto_fill,
                "auto_idx": auto_idx,
                "man_fill": man_fill,
                "man_idx": man_idx,
                "s01_supply_pct": s01_supply_pct,
                "s01_unexited_pct": s01_unexited_pct,
                "s01_offload_ratio": s01_offload_ratio,
                "s01_wallet_cnt": s01_wallet_cnt,
                "s01_mid_bleed": s01_mid_bleed,
                "consec_inflow_slots": consec_inflow_slots,
                "support_sol_reserve": support_sol_reserve,
                "seen_serial_rugger": seen_serial_rugger,
                "seen_burner_empire_bridge": seen_burner_empire_bridge,
                "early_float_turnover": early_float_turnover,
                "buyer_dispersion": buyer_dispersion,
                "org_buyers_cnt": org_buyers_cnt,
                "u10s_buyers": u10s_buyers,
                "net10s_sol": net10s_sol,
                "live_purity": live_purity,
                "cabal_hold_pct": cabal_hold_pct,
                "peak_curve_arr": peak_curve_arr,
                "sec_since_peak": sec_since_peak,
                "outer_bench": outer_benchmarks.get(tid),
            }
        )
    return states


def _precompute_token_states_dispatch(
    inner_all: pl.DataFrame,
    oos_ruggers_by_token: Dict[str, Set[str]],
    oos_burner_bridges_by_token: Dict[str, Set[str]],
    cabal_wallets: Set[str],
    seq_prob_lookup: Dict[str, float],
    outer_benchmarks: Dict[str, Dict[str, float]],
    global_bots: Set[str],
    dev_prior: Dict[str, int],
    chain: str,
    max_workers: int | None = None,
) -> List[Dict[str, Any]]:
    parts = inner_all.partition_by("token_id", maintain_order=True)
    workers = max_workers or min(12, max(1, os.cpu_count() or 1))
    if workers > 1 and len(parts) >= 200:
        n_chunks = min(len(parts), workers * 2)
        chunk_sz = (len(parts) + n_chunks - 1) // n_chunks
        tasks = []
        for idx in range(0, len(parts), chunk_sz):
            chunk = parts[idx : idx + chunk_sz]
            tids = {str(p["token_id"][0]) for p in chunk}
            sub_rug = {t: oos_ruggers_by_token[t] for t in tids if t in oos_ruggers_by_token}
            sub_brg = {t: oos_burner_bridges_by_token[t] for t in tids if t in oos_burner_bridges_by_token}
            sub_seq = {t: seq_prob_lookup[t] for t in tids if t in seq_prob_lookup}
            sub_out = {t: outer_benchmarks[t] for t in tids if t in outer_benchmarks}
            sub_dp = {t: dev_prior.get(t, 0) for t in tids}
            tasks.append((chunk, sub_rug, sub_brg, cabal_wallets, sub_seq, sub_out, global_bots, sub_dp, chain))
        out_states: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_precompute_states_chunk, tasks):
                out_states.extend(res)
        return out_states
    return _precompute_states_chunk(
        (parts, oos_ruggers_by_token, oos_burner_bridges_by_token, cabal_wallets, seq_prob_lookup, outer_benchmarks, global_bots, dev_prior, chain)
    )


def _simulate_v2_adaptive_exit(
    st: Dict[str, Any],
    fill_idx: int,
    fill_price: float,
    tp_pct: float = 0.45,
    sl_pct: float = 0.16,
    max_hold_sec: int = 75,
    abort_on_insider_sell: bool = True,
    allow_outer_runner: bool = True,
    swap_fee_rate: float = PUMPFUN_SWAP_FEE_RATE,
) -> float:
    """Simulate realistic v2.0 trade exit with instant insider-dump abort, time-decay stop, and 94% outer runner."""
    prices = st["prices"]
    curves = st["curve_pcts"]
    btimes = st["btimes"]
    zbd = st["zbd"]
    s01_sell_i = st["s01_first_sell_idx"]
    n = st["n"]
    fee_mult = 1.0 - 2.0 * swap_fee_rate
    t_entry = int(btimes[fill_idx])
    peak = fill_price

    for j in range(fill_idx + 1, n):
        pj = float(prices[j])
        peak = max(peak, pj)
        nxt_p = float(prices[min(n - 1, j + 1)])

        # 1. Zero-millisecond front-run abort if hidden SPL white-wallet or locked S01 bundle initiates dump
        if abort_on_insider_sell:
            if zbd[j] and not zbd[fill_idx]:
                return float(np.clip(((nxt_p * fee_mult - fill_price) / fill_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
            if s01_sell_i == j and j > fill_idx:
                return float(np.clip(((nxt_p * fee_mult - fill_price) / fill_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))

        # 2. Pre-graduation 94% target (60% principal lock + 40% zero-cost outer 1.5x runner if available)
        if curves[j] >= 94.0:
            ob = st.get("outer_bench")
            if allow_outer_runner and st["is_graduated"] == 1 and ob and ob["outer_peak_price"] > 0:
                inner_ret = (nxt_p * fee_mult - fill_price) / fill_price
                outer_p = max(ob["outer_open_price"] * 0.75, fill_price + 0.50 * (ob["outer_peak_price"] - fill_price))
                outer_ret = (outer_p * fee_mult - fill_price) / fill_price
                return float(np.clip((0.60 * inner_ret + 0.40 * outer_ret) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
            return float(np.clip(((nxt_p * fee_mult - fill_price) / fill_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))

        # 3. Take-profit or trailing profit lock
        if pj >= fill_price * (1.0 + tp_pct):
            return float(np.clip(((nxt_p * fee_mult - fill_price) / fill_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
        if peak >= fill_price * 1.25 and pj <= peak * 0.86:
            return float(np.clip(((nxt_p * fee_mult - fill_price) / fill_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))

        # 4. Tight stop-loss & dead-pool 20s collapse time-stop
        if pj <= fill_price * (1.0 - sl_pct):
            return float(np.clip(((nxt_p * fee_mult - fill_price) / fill_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))
        if (int(btimes[j]) - t_entry) >= max_hold_sec and pj < fill_price * 1.10:
            return float(np.clip(((nxt_p * fee_mult - fill_price) / fill_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))

    return float(np.clip(((float(prices[-1]) * fee_mult - fill_price) / fill_price) * 100.0, -95.0, MAX_INNER_RETURN_CLIP_PCT))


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


def _passes_global_lethal_gates(
    st: Dict[str, Any],
    i: int,
    min_disp: float = 0.40,
    max_prior_launches: int = 1,
    small_sample: bool = False,
) -> bool:
    """Enforce the Global Lethal Gates (including L1b OOS Burner-Empire Bridge Unmasking) causally at swap i."""
    if not small_sample and st["dev_prior_launches"] > max_prior_launches:
        return False
    if not small_sample and bool(st["seen_burner_empire_bridge"][i]):
        return False
    if st["spl_disp"][i] > 0 or bool(st["zbd"][i]):
        return False
    if bool(st["seen_serial_rugger"][i]):
        return False
    # Two-Sided Bundle Gate: block active 5%-70% mid-distribution TWAP bleed!
    if bool(st["s01_mid_bleed"][i]):
        return False
    if not small_sample and st["buyer_dispersion"][i] < min_disp:
        return False
    return True


def run_playbook_lab(
    trades_df: pl.DataFrame,
    master1_df: pl.DataFrame | None = None,
    master2_df: pl.DataFrame | None = None,
    master5_df: pl.DataFrame | None = None,
    output_dir: str | Path | None = None,
    chain: str = "sol",
) -> Dict[str, Any]:
    """Execute v2.1 Special-Structure Playbook grid search with Global Lethal Filters + Burner Bridge Unmasking."""
    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"
    states = _precompute_token_states(
        trades_df, master1_df=master1_df, master2_df=master2_df, master5_df=master5_df, chain=cfg.chain
    )
    small_sample = len(states) <= 15
    small_net_floor = 0.2 if is_bsc else 1.0

    # Per-launchpad diagnostic summary (critical for BSC multi-launchpad: Four.meme vs Flap vs Others)
    lp_groups: Dict[str, List[Dict[str, Any]]] = {}
    for st in states:
        lp_groups.setdefault(st.get("launchpad", "unknown"), []).append(st)
    launchpad_breakdown: Dict[str, Dict[str, Any]] = {}
    for lp_name, lp_states in sorted(lp_groups.items(), key=lambda kv: -len(kv[1])):
        n_lp = len(lp_states)
        n_grad_lp = sum(int(s["is_graduated"]) for s in lp_states)
        launchpad_breakdown[lp_name] = {
            "evaluated_tokens": n_lp,
            "graduated_tokens": n_grad_lp,
            "grad_rate": round(n_grad_lp / max(1, n_lp), 4),
            "median_buyer_dispersion": round(
                float(np.median([float(s["buyer_dispersion"][-1]) for s in lp_states])), 3
            ),
            "l2_transfer_or_zbd_rate": round(
                sum(1 for s in lp_states if np.any(s["spl_disp"] > 0) or np.any(s["zbd"])) / max(1, n_lp), 4
            ),
        }

    # Count lethal gate interceptions across candidate >=20% curve tokens for audit transparency
    gate_stats = {
        "evaluated_tokens": len(states),
        "blocked_L1_serial_factory_dev": sum(1 for st in states if st["dev_prior_launches"] >= 1),
        "blocked_L1b_burner_empire_bridge": sum(
            1 for st in states if np.any(st["seen_burner_empire_bridge"])
        ),
        "unmasked_fresh_burner_devs_prior0": sum(
            1
            for st in states
            if st["dev_prior_launches"] == 0 and np.any(st["seen_burner_empire_bridge"])
        ),
        "blocked_L2_spl_wash_or_zerobuy_dump": sum(1 for st in states if np.any(st["spl_disp"] > 0) or np.any(st["zbd"])),
        "blocked_L3_serial_rugger_cabal": sum(1 for st in states if np.any(st["seen_serial_rugger"])),
        "blocked_L4_bundle_mid_bleed_5_70pct": sum(1 for st in states if np.any(st["s01_mid_bleed"])),
        "blocked_L5_low_dispersion_wash": sum(1 for st in states if float(st["buyer_dispersion"][-1]) < 0.40),
    }

    # ==========================================================================
    # Playbook 01 (v2.0 Structure S1): Bundle-Lock Crowd Follow & Clean Full-Stack Washout
    # ==========================================================================
    pb1_grid: List[Dict[str, Any]] = []
    for lock_wait_sec, u10_min, clean_offload_min in product(
        [6, 10, 15],
        [4, 6, 8],
        [0.75, 0.85],
    ):
        rets: Dict[str, List[float]] = {"auto_1_2_slots": [], "manual_5_8_slots": []}
        grads: Dict[str, List[int]] = {"auto_1_2_slots": [], "manual_5_8_slots": []}
        eff_u10 = 2 if small_sample else u10_min

        for st in states:
            n = st["n"]
            sig_idx = -1
            for i in range(2, n - 2):
                cp = float(st["curve_pcts"][i])
                if cp < 18.0 or cp > 65.0:
                    continue
                if st["ttypes"][i] != TRADE_TYPE_BUY:
                    continue
                if not _passes_global_lethal_gates(st, i, min_disp=0.42, max_prior_launches=0, small_sample=small_sample):
                    continue
                if st["prices"][i] < st["vwaps"][i]:
                    continue

                elapsed = int(st["btimes"][i] - st["start_time"])
                # Branch A: Heavy Bundle 0% Sold Lockout after wait_sec + Real Crowd Follow
                is_locked_bundle_ride = (
                    st["has_genesis_mint"]
                    and elapsed >= (2 if small_sample else lock_wait_sec)
                    and elapsed <= (60 if small_sample else lock_wait_sec + 30)
                    and st["s01_wallet_cnt"][i] >= (2 if small_sample else 4)
                    and 14.0 <= st["s01_supply_pct"][i] <= 50.0
                    and st["s01_offload_ratio"][i] <= 0.02
                    and st["u10s_buyers"][i] >= eff_u10
                    and st["net10s_sol"][i] >= (small_net_floor if small_sample else cfg.pb1_net10_min_coin)
                )
                # Branch B: Full-Stack (Dev + Slot/Block 0-1) Clean >=75% Washout V-Reversal
                is_clean_washout = (
                    st["s01_offload_ratio"][i] >= clean_offload_min
                    and st["s01_unexited_pct"][i] <= 6.0
                    and st["consec_inflow_slots"][i] >= 2
                    and st["u10s_buyers"][i] >= eff_u10
                    and st["net10s_sol"][i] >= (small_net_floor if small_sample else cfg.pb1_net10_min_coin)
                )
                if is_locked_bundle_ride or is_clean_washout:
                    sig_idx = i
                    break

            if sig_idx < 0:
                continue

            for mode, f_arr, idx_arr in (
                ("auto_1_2_slots", st["auto_fill"], st["auto_idx"]),
                ("manual_5_8_slots", st["man_fill"], st["man_idx"]),
            ):
                fi = int(idx_arr[sig_idx])
                fp = float(f_arr[sig_idx])
                if fi >= 0 and not math.isnan(fp) and fp > 0:
                    pnl = _simulate_v2_adaptive_exit(
                        st, fi, fp, tp_pct=0.45, sl_pct=0.15, max_hold_sec=65, abort_on_insider_sell=True, allow_outer_runner=True, swap_fee_rate=cfg.swap_fee_rate
                    )
                    rets[mode].append(pnl)
                    grads[mode].append(st["is_graduated"])

        pb1_grid.append(
            {
                "params": {
                    "bundle_zero_sell_wait_sec": lock_wait_sec,
                    "min_u10s_unique_buyers": u10_min,
                    "clean_fullstack_offload_min": clean_offload_min,
                },
                "auto_1_2_slots": _summarize_returns(rets["auto_1_2_slots"], grads["auto_1_2_slots"]),
                "manual_5_8_slots": _summarize_returns(rets["manual_5_8_slots"], grads["manual_5_8_slots"]),
            }
        )

    # ==========================================================================
    # Playbook 02 (v2.0 Structure S2): All-Curve (20%-88%) Organic Multi-Buyer Velocity Surge
    # ==========================================================================
    pb2_grid: List[Dict[str, Any]] = []
    for min_disp, min_u10, min_net10 in product(
        [0.48, 0.54, 0.58],
        [7, 9, 10],
        list(cfg.pb2_net10_grid),
    ):
        rets = {"auto_1_2_slots": [], "manual_5_8_slots": []}
        grads = {"auto_1_2_slots": [], "manual_5_8_slots": []}
        eff_u10 = 3 if small_sample else min_u10
        eff_org = 4 if small_sample else 15
        eff_net = small_net_floor if small_sample else min_net10

        for st in states:
            n = st["n"]
            sig_idx = -1
            for i in range(4, n - 2):
                cp = float(st["curve_pcts"][i])
                if cp < 20.0 or cp > 88.0:
                    continue
                if st["ttypes"][i] != TRADE_TYPE_BUY:
                    continue
                elapsed = int(st["btimes"][i] - st["start_time"])
                if not small_sample and st["has_genesis_mint"] and elapsed > 240 and cp < 55.0:
                    continue
                if not _passes_global_lethal_gates(st, i, min_disp=min_disp, max_prior_launches=0, small_sample=small_sample):
                    continue
                if (
                    st["s01_unexited_pct"][i] <= 18.0
                    and st["org_buyers_cnt"][i] >= eff_org
                    and st["u10s_buyers"][i] >= eff_u10
                    and st["net10s_sol"][i] >= eff_net
                    and st["prices"][i] >= st["vwaps"][i]
                    and cp >= st["peak_curve_arr"][i] * 0.98
                ):
                    sig_idx = i
                    break

            if sig_idx < 0:
                continue

            for mode, f_arr, idx_arr in (
                ("auto_1_2_slots", st["auto_fill"], st["auto_idx"]),
                ("manual_5_8_slots", st["man_fill"], st["man_idx"]),
            ):
                fi = int(idx_arr[sig_idx])
                fp = float(f_arr[sig_idx])
                if fi >= 0 and not math.isnan(fp) and fp > 0:
                    pnl = _simulate_v2_adaptive_exit(
                        st, fi, fp, tp_pct=0.45, sl_pct=0.15, max_hold_sec=75, abort_on_insider_sell=True, allow_outer_runner=True, swap_fee_rate=cfg.swap_fee_rate
                    )
                    rets[mode].append(pnl)
                    grads[mode].append(st["is_graduated"])

        pb2_grid.append(
            {
                "params": {
                    "min_buyer_dispersion": min_disp,
                    "min_u10s_unique_buyers": min_u10,
                    "min_net10s_inflow_sol": min_net10,
                },
                "auto_1_2_slots": _summarize_returns(rets["auto_1_2_slots"], grads["auto_1_2_slots"]),
                "manual_5_8_slots": _summarize_returns(rets["manual_5_8_slots"], grads["manual_5_8_slots"]),
            }
        )

    # ==========================================================================
    # Playbook 03 (v2.0 Structure S3): Fast Graduation Sprint (76%-90%) + 92%-96% Bifurcation
    # ==========================================================================
    pb3_sprint_grid: List[Dict[str, Any]] = []
    for s3_max_elap, s3_u10, s3_net10 in product([180, 300], [6, 8, 10], list(cfg.pb3_net10_grid)):
        s_rets: Dict[str, List[float]] = {"auto_1_2_slots": [], "manual_5_8_slots": []}
        s_grads: Dict[str, List[int]] = {"auto_1_2_slots": [], "manual_5_8_slots": []}
        for st in states:
            n = st["n"]
            s_idx = -1
            for i in range(4, n - 2):
                cp = float(st["curve_pcts"][i])
                if not (76.0 <= cp <= 90.0) or st["ttypes"][i] != TRADE_TYPE_BUY:
                    continue
                elapsed = int(st["btimes"][i] - st["start_time"])
                if not small_sample and st["has_genesis_mint"] and elapsed > s3_max_elap:
                    continue
                if not _passes_global_lethal_gates(st, i, min_disp=0.45, max_prior_launches=0, small_sample=small_sample):
                    continue
                if (
                    st["u10s_buyers"][i] >= (2 if small_sample else s3_u10)
                    and st["net10s_sol"][i] >= (small_net_floor if small_sample else s3_net10)
                    and st["prices"][i] >= st["vwaps"][i]
                    and cp >= st["peak_curve_arr"][i] * 0.98
                ):
                    s_idx = i
                    break
            if s_idx >= 0:
                for mode, f_arr, idx_arr in (
                    ("auto_1_2_slots", st["auto_fill"], st["auto_idx"]),
                    ("manual_5_8_slots", st["man_fill"], st["man_idx"]),
                ):
                    fi = int(idx_arr[s_idx])
                    fp = float(f_arr[s_idx])
                    if fi >= 0 and not math.isnan(fp) and fp > 0:
                        pnl = _simulate_v2_adaptive_exit(
                            st, fi, fp, tp_pct=0.35, sl_pct=0.14, max_hold_sec=120, abort_on_insider_sell=True, allow_outer_runner=True, swap_fee_rate=cfg.swap_fee_rate
                        )
                        s_rets[mode].append(pnl)
                        s_grads[mode].append(st["is_graduated"])
        pb3_sprint_grid.append(
            {
                "params": {
                    "max_elapsed_sec": s3_max_elap,
                    "min_u10s_unique_buyers": s3_u10,
                    "min_net10s_inflow_sol": s3_net10,
                },
                "auto_1_2_slots": _summarize_returns(s_rets["auto_1_2_slots"], s_grads["auto_1_2_slots"]),
                "manual_5_8_slots": _summarize_returns(s_rets["manual_5_8_slots"], s_grads["manual_5_8_slots"]),
            }
        )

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
        has_spl_risk = (st["spl_disp"][dec_idx] > 0) or bool(st["zbd"][dec_idx])

        is_danger = (cabal_pct > 15.0) or (purity < 50.0) or has_spl_risk
        is_healthy = (not has_spl_risk) and ((turnover >= 0.80 and purity >= 65.0) or (turnover >= 0.60 and purity >= 75.0))

        if is_danger:
            danger_tokens_flagged += 1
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
                    "recommended_inner_sell_pct": 60,
                    "realized_outer_peak_gain_pct": outer_peak_gain_pct,
                    "hit_outer_1_5x": hit_1_5x,
                }
            )

    def _pick_best(grid: List[Dict[str, Any]], mode_key: str) -> Dict[str, Any]:
        max_tr = max((g[mode_key]["trades"] for g in grid), default=0)
        min_req = min(15, max_tr) if max_tr >= 15 else (min(5, max_tr) if max_tr >= 3 else 1)
        eligible = [g for g in grid if g[mode_key]["trades"] >= min_req]
        pool = eligible if eligible else ([g for g in grid if g[mode_key]["trades"] > 0] or grid)
        return max(
            pool,
            key=lambda g: (
                g[mode_key]["profit_factor"],
                g[mode_key]["mean_ev_pct"],
                g[mode_key]["trades"],
            ),
        )

    best_pb1_auto = _pick_best(pb1_grid, "auto_1_2_slots")
    best_pb1_manual = _pick_best(pb1_grid, "manual_5_8_slots")
    best_pb2_auto = _pick_best(pb2_grid, "auto_1_2_slots")
    best_pb2_manual = _pick_best(pb2_grid, "manual_5_8_slots")
    best_pb3_sprint = _pick_best(pb3_sprint_grid, "auto_1_2_slots")

    pb3_summary = {
        "sprint_entry_zone_curve_pct": [76.0, 90.0],
        "sprint_optimal_params": best_pb3_sprint["params"],
        "sprint_76_90_auto_1_2_slots": best_pb3_sprint["auto_1_2_slots"],
        "sprint_76_90_manual_5_8_slots": best_pb3_sprint["manual_5_8_slots"],
        "decision_zone_curve_pct": [92.0, 96.0],
        "danger_exit_rule": {
            "cabal_unexited_supply_max_pct": 15.0,
            "min_acceptable_purity_score": 50.0,
            "block_spl_wash_dispersion": True,
            "action": "SELL_100_PCT_AT_93_96_CURVE",
            "flagged_tokens_count": danger_tokens_flagged,
            "mean_front_run_protection_pct": round(
                float(np.mean(danger_front_run_edge)) if danger_front_run_edge else 0.0, 3
            ),
        },
        "healthy_partial_hold_rule": {
            "early_float_turnover_min": 0.80,
            "purity_score_min": 65.0,
            "action": "SELL_60_PCT_PRINCIPAL_KEEP_40_PCT_FOR_OUTER_1_5_WAVE",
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
        "schema_version": "2.1.0",
        "chain": cfg.chain,
        "coin_symbol": cfg.coin_symbol,
        "architecture": "Event-Driven Special Structures + 6-Gate Global Lethal Filter (with OOS Burner Bridge Unmasking)",
        "latency_profile": (
            "auto_1_2_blocks (1-2 BSC blocks ~0.5-1.0s OR >= +3 trades) / manual_4_7_blocks (~2.0-3.5s)"
            if is_bsc
            else "auto_1_2_slots (1-2 slots OR >= +3 trades realistic fill)"
        ),
        "launchpad_breakdown": launchpad_breakdown,
        "global_lethal_gates_v2": gate_stats,
        "playbook_01_early_absorption": {
            "structure_name": "S1_Bundle_ZeroSell_Lock_Ride_And_FullStack_Clean_Washout",
            "target_curve_pct": [18.0, 65.0],
            "optimal_params": best_pb1_auto["params"],
            "backtest_metrics_auto_1_2_slots": best_pb1_auto["auto_1_2_slots"],
            "shadow_metrics_manual_5_8_slots": best_pb1_auto["manual_5_8_slots"],
        },
        "playbook_02_final_sprint": {
            "structure_name": "S2_AllCurve_Organic_MultiBuyer_Velocity_Surge",
            "target_curve_pct": [20.0, 88.0],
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
        gate_stats=gate_stats,
        launchpad_breakdown=launchpad_breakdown,
        chain=cfg.chain,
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
    gate_stats: Dict[str, Any],
    launchpad_breakdown: Dict[str, Dict[str, Any]] | None = None,
    chain: str = "sol",
) -> str:
    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"
    coin = cfg.coin_symbol
    title_prefix = "BSC 全内盘（Four.meme / Flap / 全发射台）" if is_bsc else "Pure Pump.fun"
    xfer_label = "ERC-20" if is_bsc else "SPL"
    manual_delay_label = "人工 4–7 Blocks (2–3.5s)" if is_bsc else "人工 5–8 Slots"

    p1 = best_pb1_manual["params"]
    m1 = best_pb1_manual["manual_5_8_slots"]
    p2 = best_pb2_manual["params"]
    m2 = best_pb2_manual["manual_5_8_slots"]
    p3 = pb3_summary["sprint_optimal_params"]
    m3 = pb3_summary["sprint_76_90_manual_5_8_slots"]
    wl = pb3_summary["healthy_partial_hold_rule"]["outer_1_5_whitelist"]
    wl_preview = ", ".join(f"`{x['token_id'][:12]}...`" for x in wl[:5]) if wl else "暂无满足严苛高纯度样本"

    lp_section = ""
    if is_bsc and launchpad_breakdown:
        lp_lines = [
            "",
            "## BSC 各内盘发射台分布概览",
            "| 发射台 (`launchpad`) | 评估币数 | 毕业数 | 毕业率 | 中位买家分散度 | L2暗仓/白号偷卖率 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for lp_k, lp_v in launchpad_breakdown.items():
            lp_lines.append(
                f"| `{lp_k}` | {lp_v['evaluated_tokens']} | {lp_v['graduated_tokens']} | "
                f"`{lp_v['grad_rate']*100:.2f}%` | `{lp_v['median_buyer_dispersion']:.3f}` | "
                f"`{lp_v['l2_transfer_or_zbd_rate']*100:.1f}%` |"
            )
        lp_section = "\n".join(lp_lines) + "\n"

    return f"""# {title_prefix} 内盘特殊结构作战手册 v2.1（致死结构 + 换壳桥接号实时识破版）

> **评估纯内盘标的基数**：`{gate_stats['evaluated_tokens']}` 个 | **前置致死拦截**：流水线 Dev `{gate_stats['blocked_L1_serial_factory_dev']}` 个 · 换壳集团私有桥接号 `{gate_stats['blocked_L1b_burner_empire_bridge']}` 个（其中识破伪装首盘新人 Dev `{gate_stats['unmasked_fresh_burner_devs_prior0']}` 个） · {xfer_label} 洗筹/白号偷卖 `{gate_stats['blocked_L2_spl_wash_or_zerobuy_dump']}` 个 · 惯犯团伙 `{gate_stats['blocked_L3_serial_rugger_cabal']}` 个 · 捆绑半途派发(`5%-70%`) `{gate_stats['blocked_L4_bundle_mid_bleed_5_70pct']}` 个 · 低分散假量 `{gate_stats['blocked_L5_low_dispersion_wash']}` 个。
{lp_section}
---

## 核心作战铁律（抛弃死板刻度，只打 3 类高胜率特殊结构）

1. **前置六道免死金牌（触发任意一条直接跳过）**
   - 跳过同小时连发多盘的流水线 Dev；**跳过命中 `Master 5` 黑名单换壳集团私有桥接号（`BUNDLER_BRIDGE` / `SPL_DUMPER_BRIDGE`）的伪装首盘**；跳过发生过 `{xfer_label} 转账分仓` 或 `零买入白号砸盘` 的盘；跳过买家分散度 `< 0.40` 的假热闹对倒盘；**跳过首块捆绑组处于 `5%–70%` 半途温水派发态的盘（两头留：只做 `0%` 锁死格局 或 `>=75%` 全换手完毕）**。
2. **结构 S1：重装捆绑锁仓跟庄 & 真·全栈换血（`18%–65%` 曲线）**
   - **触发条件**：创世首块重装捆绑落地 `>={p1['bundle_zero_sell_wait_sec']}s` 仍保持 **`0%` 偷卖**（或全栈已吐出 `>={int(p1['clean_fullstack_offload_min']*100)}%`），且近 10s 涌入 `>={p1['min_u10s_unique_buyers']}` 个独立真买家站上 VWAP；**一旦内部人打出第 1 笔卖单毫秒级抢跑清仓**。
   - **{manual_delay_label} 表现**：`{m1['trades']}` 笔 | 胜率 `{m1['win_rate']*100:.1f}%` | 平均 EV `{m1['mean_ev_pct']:+.2f}%` | PF `{m1['profit_factor']:.2f}`。
3. **结构 S2：全区间多散户自然共振脉冲突破（`20%–88%` 全区间主力策略）**
   - **触发条件**：买家分散度 `>={p2['min_buyer_dispersion']}`，近 10s 独立真买家脉冲 `>={p2['min_u10s_unique_buyers']}` 人、净流入 `>={p2['min_net10s_inflow_sol']} {coin}` 创盘中新高。
   - **{manual_delay_label} 表现**：`{m2['trades']}` 笔 | 胜率 `{m2['win_rate']*100:.1f}%` | 平均 EV `{m2['mean_ev_pct']:+.2f}%` | PF `{m2['profit_factor']:.2f}`。
4. **结构 S3：极速冲刺锁仓（`76%–90%`）+ `94%` 抽六留四博外盘 1.5 段**
   - **触发条件**：创世 `<={p3['max_elapsed_sec']}s` 极速冲抵 `76%–90%`（近 10s `>={p3['min_u10s_unique_buyers']}` 人净买 `>={p3['min_net10s_inflow_sol']} {coin}`）且无 {xfer_label} 暗仓；`94%` 先出 `60%` 锁死利润、留 `40%` 零成本底仓去外盘（代表白名单：{wl_preview}）。
   - **{manual_delay_label} 表现**：`{m3['trades']}` 笔 | 胜率 `{m3['win_rate']*100:.1f}%` | 毕业率 `{m3['grad_rate']*100:.1f}%` | 平均 EV `{m3['mean_ev_pct']:+.2f}%` | PF `{m3['profit_factor']:.2f}`。
"""
