"""Stage 1 ETL: Multi-process JSON -> ZSTD Parquet converter & anti-leakage early window features."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple
import zipfile

import orjson
import polars as pl

from src.config import (
    BSC_EXCLUDED_BLUECHIP_TOKENS,
    BSC_FLAP_SMALL_GRAD_BNB,
    BSC_FOUR_LARGE_GRAD_BNB,
    BSC_GRAD_MAX_BNB,
    BSC_GRAD_MAX_TOKENS_UI,
    BSC_GRAD_MIN_BNB,
    BSC_GRAD_MIN_TOKENS_UI,
    BSC_GRADUATION_BNB_BENCHMARK,
    BSC_KNOWN_LAUNCHPAD_CONTRACTS,
    BSC_VIRTUAL_BNB_INIT,
    BSC_ZERO_AND_DEAD_ADDRESSES,
    GRADUATION_SOL_BENCHMARK,
    KNOWN_MIGRATION_AUTHORITIES,
    KNOWN_NON_MIGRATION_RECEIVERS,
    LAMPORTS_PER_SOL,
    MIGRATION_MIN_TOKENS_UI,
    MIN_PRICE_UPDATE_SOL,
    MIN_PRICE_UPDATE_TOKENS_UI,
    PUMPFUN_ADDRESS_SUFFIX,
    PUMPFUN_INNER_MAX_PRICE_SOL_PER_M,
    PUMPFUN_INNER_MIN_PRICE_SOL_PER_M,
    PUMPFUN_MAX_MINT_SUPPLY_UI,
    PUMPFUN_MAX_SINGLE_SWAP_SOL,
    PUMPFUN_MIN_MINT_SUPPLY_UI,
    PUMPFUN_SWAP_FEE_RATE,
    PUMPFUN_VIRTUAL_SOL_INIT,
    PUMPFUN_VIRTUAL_TOKENS_INIT_M,
    TRADE_TYPE_ADD_LIQ,
    TRADE_TYPE_BUY,
    TRADE_TYPE_GRAD_OR_TRANSFER,
    TRADE_TYPE_MINT,
    TRADE_TYPE_SELL,
    TOKEN_DECIMALS_FACTOR,
    assert_no_leakage_columns,
    classify_bsc_launchpad,
    get_chain_config,
    is_default_or_preset_gas,
    is_vanity_mev_wallet,
)


_MAX_INT64_GAS = 9_000_000_000_000_000_000


def _parse_int_clean(val: Any, default: int = 0) -> int:
    """Strip thousand-separator commas and parse integer safely without float precision loss."""
    if val is None:
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    s = str(val).strip().replace(",", "")
    if not s or s.lower() == "none" or s.lower() == "null":
        return default
    try:
        return int(s)
    except ValueError:
        try:
            return int(float(s))
        except ValueError:
            return default


def _clamp_gas_int64(val: int) -> int:
    if val <= 0:
        return 0
    return val if val <= _MAX_INT64_GAS else _MAX_INT64_GAS


def _sanitize_token_fallback(file_path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", file_path.stem)
    return f"FILE_{stem}"


def extract_archive_to_nvme(archive_path: str | Path, target_dir: str | Path) -> List[Path]:
    """Extract raw_trades.zip / .tar.gz from Google Drive to fast local NVMe directory."""
    archive_path = Path(archive_path)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    else:
        import tarfile

        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(target_dir)

    return sorted(
        p for p in target_dir.rglob("*.json") if not p.name.startswith("._") and "__MACOSX" not in p.parts
    )


def deduplicate_json_files(json_paths: Sequence[Path]) -> List[Path]:
    """Deduplicate identical JSON exports by streaming content MD5 digest while preserving deterministic order."""
    seen_hashes: set[str] = set()
    unique_paths: List[Path] = []
    for p in sorted(json_paths):
        if not p.is_file() or p.name.startswith("._"):
            continue
        h = hashlib.md5()
        with p.open("rb") as fh:
            while chunk := fh.read(4 * 1024 * 1024):
                h.update(chunk)
        digest = h.hexdigest()
        if digest not in seen_hashes:
            seen_hashes.add(digest)
            unique_paths.append(p)
    return unique_paths


def _is_multi_token_json(path: Path) -> bool:
    """Detect multi-token query_result JSON dumps by checking for token_address in the header."""
    with path.open("rb") as fh:
        head = fh.read(4096)
    return b'"token_address"' in head


def parse_single_token_json(file_path: str | Path, chain: str = "sol") -> List[Dict[str, Any]]:
    """Parse, clean, sort, and reconstruct bonding-curve state for a single raw JSON file.

    Strictly enforces Section 2 anti-leakage rules:
      - `launch_time` is renamed to `grad_time_label` (audit only, never used as feature/filter).
      - Sequence is restored via `(is_mint_first ASC, block_id ASC, seq_order ASC)`.
      - `start_time` is strictly `min(block_time)`.
      - `is_graduated` is determined strictly from on-chain liquidity migration (`trade_type==3` SOL / `trade_type==5` BSC).
    """
    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"
    path = Path(file_path)
    raw_bytes = path.read_bytes()
    records = orjson.loads(raw_bytes)
    if not isinstance(records, list) or len(records) == 0:
        return []

    n_rows = len(records)
    parsed: List[Dict[str, Any]] = []

    dev_wallet = "UNKNOWN_DEV"
    token_id = ""
    minted_supply_ui = 0.0
    has_genesis_mint = False
    mint_receivers: set[str] = set()
    callers_seen: set[str] = set()

    for file_idx, row in enumerate(records):
        trade_type = _parse_int_clean(row.get("trade_type"), default=0)
        block_id = _parse_int_clean(row.get("block_id"), default=0)
        block_time = _parse_int_clean(row.get("block_time"), default=0)
        # Rename launch_time -> grad_time_label immediately; drop launch_time forever
        grad_time_label = _parse_int_clean(row.get("launch_time"), default=0)

        amount_coin_raw = _parse_int_clean(row.get("amount_coin"), default=0)
        amount_token_raw = _parse_int_clean(row.get("amount_token"), default=0)
        gas_val = _clamp_gas_int64(_parse_int_clean(row.get("gas"), default=0))

        sol_amount = float(amount_coin_raw) / cfg.coin_decimals_factor
        token_amount = float(amount_token_raw) / cfg.token_decimals_factor

        caller = str(row.get("caller") or "").strip()
        receiver = str(row.get("receiver") or "").strip()
        ori_sender = str(row.get("ori_sender") or "").strip()
        explicit_ta = str(row.get("token_address") or "").strip()
        if is_bsc:
            caller = caller.lower()
            receiver = receiver.lower()
            ori_sender = ori_sender.lower()
            explicit_ta = explicit_ta.lower()

        if explicit_ta and not token_id:
            token_id = explicit_ta
        if caller:
            callers_seen.add(caller)

        # Reverse row index inside file (since raw exports are reverse-chronological)
        seq_order = n_rows - 1 - file_idx

        is_canonical_mint = (
            trade_type == TRADE_TYPE_MINT
            and ((not is_bsc) or token_amount >= 100_000_000.0)
        )
        if is_canonical_mint:
            if receiver:
                mint_receivers.add(receiver)
            if not has_genesis_mint:
                has_genesis_mint = True
                if ori_sender and ori_sender not in BSC_ZERO_AND_DEAD_ADDRESSES:
                    dev_wallet = ori_sender
                if (not is_bsc) and (not token_id) and receiver and receiver != "0x0":
                    token_id = receiver
                minted_supply_ui = max(minted_supply_ui, token_amount)

        parsed.append(
            {
                "trade_type": trade_type,
                "block_id": block_id,
                "block_time": block_time,
                "seq_order": seq_order,
                "sol_amount": sol_amount,
                "token_amount": token_amount,
                "gas_lamports": gas_val,
                "caller": caller,
                "receiver": receiver,
                "ori_sender": ori_sender,
                "grad_time_label": grad_time_label,
            }
        )

    if not token_id:
        token_id = _sanitize_token_fallback(path)

    launchpad = (
        classify_bsc_launchpad(token_id, mint_receivers=mint_receivers, callers=callers_seen)
        if is_bsc
        else "pumpfun"
    )

    return _reconstruct_token_events(
        parsed=parsed,
        token_id=token_id,
        source_file=path.name,
        dev_wallet=dev_wallet,
        has_genesis_mint=has_genesis_mint,
        minted_supply_ui=minted_supply_ui,
        chain=cfg.chain,
        launchpad=launchpad,
    )


def _reconstruct_token_events(
    parsed: List[Dict[str, Any]],
    token_id: str,
    source_file: str,
    dev_wallet: str = "UNKNOWN_DEV",
    has_genesis_mint: bool = False,
    minted_supply_ui: float = 0.0,
    chain: str = "sol",
    launchpad: str = "pumpfun",
) -> List[Dict[str, Any]]:
    """Reconstruct chronological bonding-curve state, VWAP, and outer-pool isolation for one token."""
    if not parsed:
        return []

    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"

    # Sort strictly: genesis mint at index 0, then (block_id ASC, seq_order ASC)
    parsed.sort(
        key=lambda r: (
            0
            if (
                r["trade_type"] == TRADE_TYPE_MINT
                and ((not is_bsc) or r["token_amount"] >= 100_000_000.0)
            )
            else 1,
            r["block_id"],
            r["seq_order"],
        )
    )

    valid_times = [r["block_time"] for r in parsed if r["block_time"] > 0]
    start_time = min(valid_times) if valid_times else 0
    valid_slots = [r["block_id"] for r in parsed if r["block_id"] > 0]
    start_slot = min(valid_slots) if valid_slots else 0

    # First pass to detect opening swap price and true graduation migration event
    first_swap_price = 0.0
    raw_net_sol_check = 0.0
    max_raw_net_sol = 0.0
    fee_rate = cfg.swap_fee_rate
    for r in parsed:
        tt = r["trade_type"]
        if (
            tt in (TRADE_TYPE_BUY, TRADE_TYPE_SELL)
            and r["token_amount"] >= cfg.min_price_update_tokens_ui
            and r["sol_amount"] >= cfg.min_price_update_coin
        ):
            p = r["sol_amount"] / (r["token_amount"] / 1_000_000.0)
            if first_swap_price <= 0.0 and p > 0.0:
                first_swap_price = p
        if tt == TRADE_TYPE_BUY:
            raw_net_sol_check += r["sol_amount"] * (1.0 - fee_rate)
        elif tt == TRADE_TYPE_SELL:
            raw_net_sol_check -= r["sol_amount"] / (1.0 - fee_rate)
        max_raw_net_sol = max(max_raw_net_sol, raw_net_sol_check)

    # Strictly causal curve graduation benchmark selection (uses ONLY launchpad + swap 0, zero future info)
    if is_bsc:
        if launchpad == "flap" and 0.0 < first_swap_price < 0.0032:
            grad_benchmark = BSC_FLAP_SMALL_GRAD_BNB
            v_coin_init = 1.6
        elif launchpad == "four_meme" and has_genesis_mint and first_swap_price > 0.0075:
            grad_benchmark = BSC_FOUR_LARGE_GRAD_BNB
            v_coin_init = 6.0
        else:
            grad_benchmark = BSC_GRADUATION_BNB_BENCHMARK
            v_coin_init = BSC_VIRTUAL_BNB_INIT
    else:
        grad_benchmark = cfg.graduation_coin_benchmark
        v_coin_init = cfg.virtual_coin_init

    # If file is mid-stream truncated (missing genesis mint), infer opening reserve from first swap price
    opening_sol_offset = 0.0
    if not has_genesis_mint and cfg.inner_min_price_coin_per_m < first_swap_price < (cfg.inner_max_price_coin_per_m * 3.0):
        implied_v_sol = math.sqrt(v_coin_init * cfg.virtual_tokens_init_m * first_swap_price)
        opening_sol_offset = max(0.0, min(grad_benchmark * 0.92, implied_v_sol - v_coin_init))

    peak_est_sol = opening_sol_offset + max_raw_net_sol
    supply_mig_floor = max(MIGRATION_MIN_TOKENS_UI, 0.08 * minted_supply_ui) if minted_supply_ui > 0 else MIGRATION_MIN_TOKENS_UI

    is_graduated = 0
    grad_slot = -1
    if is_bsc:
        for r in parsed:
            tt = r["trade_type"]
            is_bsc_tt5_grad = (
                tt == TRADE_TYPE_ADD_LIQ
                and BSC_GRAD_MIN_TOKENS_UI <= r["token_amount"] <= BSC_GRAD_MAX_TOKENS_UI
                and BSC_GRAD_MIN_BNB <= r["sol_amount"] <= BSC_GRAD_MAX_BNB
            )
            is_bsc_lp_transfer_grad = (
                tt == TRADE_TYPE_GRAD_OR_TRANSFER
                and r["caller"] in BSC_KNOWN_LAUNCHPAD_CONTRACTS
                and r["receiver"] not in BSC_ZERO_AND_DEAD_ADDRESSES
                and r["receiver"] != token_id
                and r["token_amount"] >= 150_000_000.0
                and peak_est_sol >= 0.80 * grad_benchmark
            )
            if is_bsc_tt5_grad or is_bsc_lp_transfer_grad:
                is_graduated = 1
                grad_slot = r["block_id"] if grad_slot < 0 else min(grad_slot, r["block_id"])
    else:
        for r in parsed:
            if r["trade_type"] != TRADE_TYPE_GRAD_OR_TRANSFER:
                continue
            is_known_auth = r["ori_sender"] in KNOWN_MIGRATION_AUTHORITIES
            is_pool_pda_migration = (
                r["caller"] != r["ori_sender"]
                and r["receiver"] not in KNOWN_NON_MIGRATION_RECEIVERS
                and (
                    r["token_amount"] >= supply_mig_floor
                    or (minted_supply_ui > 0 and r["token_amount"] >= 0.08 * minted_supply_ui)
                )
            )
            is_synthetic_grad_marker = (
                r["sol_amount"] == 0.0
                and r["caller"] in ("0x0", "BONDING_CURVE_PDA", "MIGRATION_PDA")
                and r["receiver"] not in KNOWN_NON_MIGRATION_RECEIVERS
            )
            if is_known_auth or is_pool_pda_migration or is_synthetic_grad_marker:
                is_graduated = 1
                grad_slot = r["block_id"] if grad_slot < 0 else min(grad_slot, r["block_id"])
            elif (
                minted_supply_ui > 0
                and minted_supply_ui < 50_000_000.0
                and peak_est_sol >= 0.88 * grad_benchmark
                and r["receiver"] not in KNOWN_NON_MIGRATION_RECEIVERS
            ):
                # Custom low-supply curve reaching graduation benchmark with migration transfer
                is_graduated = 1
                grad_slot = r["block_id"] if grad_slot < 0 else max(grad_slot, r["block_id"])

    # Second pass: reconstruct tick-by-tick bonding curve state & VWAP
    # Strictly isolate post-migration outer-pool AMM trades (is_outer_pool = True)
    cum_net_sol = opening_sol_offset
    cum_buy_sol = 0.0
    cum_buy_tokens_m = 0.0
    last_price = first_swap_price if first_swap_price > 0 else cfg.default_open_price_coin_per_m
    prev_slot = start_slot
    migration_seen = False

    enriched: List[Dict[str, Any]] = []
    for tx_idx, r in enumerate(parsed):
        tt = r["trade_type"]
        sol = r["sol_amount"]
        tok = r["token_amount"]
        tok_m = tok / 1_000_000.0

        if is_bsc:
            is_mig_event = (
                1
                if (
                    is_graduated == 1
                    and (
                        (
                            tt == TRADE_TYPE_ADD_LIQ
                            and BSC_GRAD_MIN_TOKENS_UI <= tok <= BSC_GRAD_MAX_TOKENS_UI
                            and BSC_GRAD_MIN_BNB <= sol <= BSC_GRAD_MAX_BNB
                        )
                        or (
                            tt == TRADE_TYPE_GRAD_OR_TRANSFER
                            and r["caller"] in BSC_KNOWN_LAUNCHPAD_CONTRACTS
                            and r["receiver"] not in BSC_ZERO_AND_DEAD_ADDRESSES
                            and r["receiver"] != token_id
                            and tok >= 150_000_000.0
                        )
                    )
                )
                else 0
            )
        else:
            is_mig_event = (
                1
                if (
                    is_graduated == 1
                    and tt == TRADE_TYPE_GRAD_OR_TRANSFER
                    and (
                        r["ori_sender"] in KNOWN_MIGRATION_AUTHORITIES
                        or (r["caller"] != r["ori_sender"] and r["token_amount"] >= supply_mig_floor)
                        or r["caller"] in ("0x0", "BONDING_CURVE_PDA", "MIGRATION_PDA")
                    )
                )
                else 0
            )

        is_outer_pool = bool(
            migration_seen or (grad_slot > 0 and r["block_id"] > grad_slot)
        )
        if is_mig_event == 1:
            migration_seen = True

        is_valid_price_swap = (
            tt in (TRADE_TYPE_BUY, TRADE_TYPE_SELL)
            and tok >= cfg.min_price_update_tokens_ui
            and sol >= cfg.min_price_update_coin
        )
        if is_valid_price_swap:
            raw_p = sol / tok_m
            # Guard against anomalous partial-fill / router residual price glitches (>20x single-tick jump on inner curve)
            if (not is_outer_pool) and last_price > 0 and (raw_p > last_price * 20.0 or raw_p < last_price / 20.0):
                price_sol_per_m = last_price
                is_valid_price_swap = False
            else:
                price_sol_per_m = raw_p
                last_price = price_sol_per_m
        else:
            price_sol_per_m = last_price

        if not is_outer_pool:
            if tt == TRADE_TYPE_BUY:
                cum_net_sol = max(0.0, cum_net_sol + sol * (1.0 - fee_rate))
                if is_valid_price_swap:
                    cum_buy_sol += sol
                    cum_buy_tokens_m += tok_m
            elif tt == TRADE_TYPE_SELL:
                cum_net_sol = max(0.0, cum_net_sol - sol / (1.0 - fee_rate))

        curve_pct = (
            100.0
            if is_outer_pool
            else min(100.0, max(0.0, (cum_net_sol / grad_benchmark) * 100.0))
        )
        live_vwap = (cum_buy_sol / cum_buy_tokens_m) if cum_buy_tokens_m > 1e-9 else price_sol_per_m

        slot_delta = max(0, r["block_id"] - prev_slot) if tx_idx > 0 else 0
        prev_slot = r["block_id"]

        trader_wallet = (
            r["ori_sender"]
            if r["ori_sender"] and r["ori_sender"] not in BSC_ZERO_AND_DEAD_ADDRESSES
            else r["caller"]
        )
        mev_flag = is_vanity_mev_wallet(trader_wallet, chain=cfg.chain) or is_vanity_mev_wallet(
            r["caller"], chain=cfg.chain
        )
        default_gas_flag = is_default_or_preset_gas(r["gas_lamports"], chain=cfg.chain)

        enriched.append(
            {
                "token_id": token_id,
                "launchpad": launchpad,
                "source_file": source_file,
                "has_genesis_mint": has_genesis_mint,
                "dev_wallet": dev_wallet,
                "tx_idx": tx_idx,
                "seq_order": r["seq_order"],
                "block_id": r["block_id"],
                "slot_since_start": max(0, r["block_id"] - start_slot),
                "slot_delta": slot_delta,
                "block_time": r["block_time"],
                "start_time": start_time,
                "elapsed_sec": max(0, r["block_time"] - start_time),
                "trade_type": tt,
                "is_migration_tx": is_mig_event,
                "is_outer_pool": is_outer_pool,
                "is_valid_swap": is_valid_price_swap,
                "trader_wallet": trader_wallet,
                "caller": r["caller"],
                "receiver": r["receiver"],
                "ori_sender": r["ori_sender"],
                "sol_amount": sol,
                "token_amount": tok,
                "price_sol_per_m": price_sol_per_m,
                "cum_net_sol": cum_net_sol,
                "curve_pct": curve_pct,
                "live_vwap_sol_per_m": live_vwap,
                "gas_lamports": r["gas_lamports"],
                "is_mev_bot": mev_flag,
                "is_default_gas": default_gas_flag,
                "is_graduated": is_graduated,
                "grad_time_label": r["grad_time_label"],
            }
        )

    return enriched


PARQUET_SCHEMA: Dict[str, pl.DataType] = {
    "token_id": pl.Utf8,
    "launchpad": pl.Utf8,
    "source_file": pl.Utf8,
    "has_genesis_mint": pl.Boolean,
    "dev_wallet": pl.Utf8,
    "tx_idx": pl.Int64,
    "seq_order": pl.Int64,
    "block_id": pl.Int64,
    "slot_since_start": pl.Int64,
    "slot_delta": pl.Int64,
    "block_time": pl.Int64,
    "start_time": pl.Int64,
    "elapsed_sec": pl.Int64,
    "trade_type": pl.Int32,
    "is_migration_tx": pl.Int8,
    "is_outer_pool": pl.Boolean,
    "is_valid_swap": pl.Boolean,
    "trader_wallet": pl.Utf8,
    "caller": pl.Utf8,
    "receiver": pl.Utf8,
    "ori_sender": pl.Utf8,
    "sol_amount": pl.Float64,
    "token_amount": pl.Float64,
    "price_sol_per_m": pl.Float64,
    "cum_net_sol": pl.Float64,
    "curve_pct": pl.Float64,
    "live_vwap_sol_per_m": pl.Float64,
    "gas_lamports": pl.Int64,
    "is_mev_bot": pl.Boolean,
    "is_default_gas": pl.Boolean,
    "is_graduated": pl.Int8,
    "grad_time_label": pl.Int64,
}


def _process_batch_to_shard(args: Tuple[int, List[str], str, str]) -> Tuple[str, int, int]:
    shard_id, file_strs, out_dir_str, chain = args
    rows: List[Dict[str, Any]] = []
    token_count = 0
    seen_token_ids: set[str] = set()

    for f_str in file_strs:
        token_rows = parse_single_token_json(f_str, chain=chain)
        if not token_rows:
            continue
        tid = token_rows[0]["token_id"]
        if tid in seen_token_ids:
            continue
        seen_token_ids.add(tid)
        token_count += 1
        rows.extend(token_rows)

    if not rows:
        return ("", 0, 0)

    df = pl.DataFrame(rows, schema=PARQUET_SCHEMA)
    # Guarantee launch_time was completely stripped
    assert "launch_time" not in df.columns, "CRITICAL: launch_time leaked into Parquet shard!"

    out_path = Path(out_dir_str) / f"trades_part_{shard_id:04d}.parquet"
    df.write_parquet(out_path, compression="zstd", compression_level=3)
    return (str(out_path), token_count, df.height)


RAW_MULTI_SCHEMA: Dict[str, pl.DataType] = {
    "token_id": pl.Utf8,
    "source_file": pl.Utf8,
    "trade_type": pl.Int32,
    "block_id": pl.Int64,
    "block_time": pl.Int64,
    "seq_order": pl.Int64,
    "sol_amount": pl.Float64,
    "token_amount": pl.Float64,
    "gas_lamports": pl.Int64,
    "caller": pl.Utf8,
    "receiver": pl.Utf8,
    "ori_sender": pl.Utf8,
    "grad_time_label": pl.Int64,
}


def _parse_one_multi_token_file_to_chunks(
    args: Tuple[int, str, str, int, str]
) -> List[str]:
    """Worker: stream-parse a single multi-token query_result JSON file into ZSTD raw chunks."""
    file_idx, path_str, tmp_dir_str, chunk_rows, chain = args
    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"
    path = Path(path_str)
    tmp_dir = Path(tmp_dir_str)
    chunk_paths: List[str] = []
    buf: Dict[str, List[Any]] = {k: [] for k in RAW_MULTI_SCHEMA}

    def _flush() -> None:
        if not buf["token_id"]:
            return
        c_path = tmp_dir / f"raw_f{file_idx:03d}_c{len(chunk_paths):04d}.parquet"
        pl.DataFrame(buf, schema=RAW_MULTI_SCHEMA).write_parquet(
            c_path, compression="zstd", compression_level=1
        )
        chunk_paths.append(str(c_path))
        for lst in buf.values():
            lst.clear()

    def _append_row(row: Dict[str, Any], source_name: str, seq_val: int) -> None:
        tid = str(row.get("token_address") or "").strip()
        if is_bsc:
            tid = tid.lower()
            if not tid or tid in BSC_EXCLUDED_BLUECHIP_TOKENS:
                return
        else:
            # Strictly retain only canonical Pump.fun tokens (...pump)
            if not tid or not tid.endswith(PUMPFUN_ADDRESS_SUFFIX):
                return
        tt_val = _parse_int_clean(row.get("trade_type"), default=0)
        sol_val = float(_parse_int_clean(row.get("amount_coin"), default=0)) / cfg.coin_decimals_factor
        # Reject non-native quote / decimal-corrupted / whale outer-pool swap rows
        if tt_val in (TRADE_TYPE_BUY, TRADE_TYPE_SELL) and sol_val > cfg.max_single_swap_coin:
            return
        caller_val = str(row.get("caller") or "").strip()
        receiver_val = str(row.get("receiver") or "").strip()
        ori_val = str(row.get("ori_sender") or "").strip()
        if is_bsc:
            caller_val = caller_val.lower()
            receiver_val = receiver_val.lower()
            ori_val = ori_val.lower()
        buf["token_id"].append(tid)
        buf["source_file"].append(source_name)
        buf["trade_type"].append(tt_val)
        buf["block_id"].append(_parse_int_clean(row.get("block_id"), default=0))
        buf["block_time"].append(_parse_int_clean(row.get("block_time"), default=0))
        buf["seq_order"].append(seq_val)
        buf["sol_amount"].append(sol_val)
        buf["token_amount"].append(float(_parse_int_clean(row.get("amount_token"), default=0)) / cfg.token_decimals_factor)
        buf["gas_lamports"].append(_clamp_gas_int64(_parse_int_clean(row.get("gas"), default=0)))
        buf["caller"].append(caller_val)
        buf["receiver"].append(receiver_val)
        buf["ori_sender"].append(ori_val)
        # Strictly strip launch_time & launch_datetime; keep only grad_time_label for audit
        buf["grad_time_label"].append(_parse_int_clean(row.get("launch_time"), default=0))
        if len(buf["token_id"]) >= chunk_rows:
            _flush()

    base_seq = 10_000_000_000 - file_idx * 100_000_000
    line_parsed_any = False
    with path.open("rb") as fh:
        for line_idx, raw_line in enumerate(fh):
            s = raw_line.strip()
            if not s or s in (b"[", b"]", b"[,", b"],"):
                continue
            if s.endswith(b","):
                s = s[:-1]
            if not s.startswith(b"{"):
                continue
            try:
                row = orjson.loads(s)
            except orjson.JSONDecodeError:
                continue
            if isinstance(row, dict):
                line_parsed_any = True
                _append_row(row, path.name, base_seq - line_idx)

    if not line_parsed_any:
        records = orjson.loads(path.read_bytes())
        if isinstance(records, list):
            n_rows = len(records)
            for idx, row in enumerate(records):
                if isinstance(row, dict):
                    _append_row(row, path.name, base_seq + (n_rows - 1 - idx))

    _flush()
    return chunk_paths


def _stream_multi_token_files_to_raw_chunks(
    json_paths: Sequence[Path],
    tmp_dir: Path,
    chunk_rows: int = 250_000,
    max_workers: int | None = None,
    chain: str = "sol",
) -> List[Path]:
    """Stream huge multi-token query_result_*.json files into compact ZSTD Parquet chunks in parallel."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sorted_paths = sorted(json_paths)
    tasks = [
        (file_idx, str(path), str(tmp_dir), chunk_rows, chain)
        for file_idx, path in enumerate(sorted_paths)
    ]
    workers = max_workers or min(len(tasks), max(1, (os.cpu_count() or 2)))
    all_chunks: List[Path] = []
    if workers <= 1 or len(tasks) == 1:
        for t in tasks:
            all_chunks.extend(Path(p) for p in _parse_one_multi_token_file_to_chunks(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for chunk_list in pool.map(_parse_one_multi_token_file_to_chunks, tasks):
                all_chunks.extend(Path(p) for p in chunk_list)
    return sorted(all_chunks)


def _reconstruct_bucket_worker(
    args: Tuple[int, List[str], int, int, str, str]
) -> str:
    """Worker: deduplicate and reconstruct all tokens belonging to one hash bucket."""
    bucket_id, raw_chunk_strs, n_hash_buckets, shard_id, out_dir_str, chain = args
    cfg = get_chain_config(chain)
    is_bsc = cfg.chain == "bsc"
    df_b = (
        pl.scan_parquet(raw_chunk_strs)
        .filter((pl.col("token_id").hash() % n_hash_buckets) == bucket_id)
        .unique(
            subset=[
                "token_id",
                "block_id",
                "trade_type",
                "ori_sender",
                "sol_amount",
                "token_amount",
                "gas_lamports",
            ],
            keep="first",
        )
        .collect()
    )
    if df_b.height == 0:
        return ""

    out_rows: List[Dict[str, Any]] = []
    for (tid,), grp in df_b.partition_by("token_id", as_dict=True).items():
        recs = grp.to_dicts()
        tid_str = str(tid)
        dev_wallet = "UNKNOWN_DEV"
        has_genesis_mint = False
        minted_supply_ui = 0.0
        source_file = recs[0]["source_file"]
        mint_receivers: set[str] = set()
        callers_seen: set[str] = set()
        has_bsc_tt5_grad = False
        first_tt5_block: int | None = None

        # Sort records earliest-first for deterministic genesis mint & dev attribution
        recs_chrono = sorted(recs, key=lambda x: (x["block_id"], x["seq_order"]))
        for r in recs_chrono:
            if r["caller"]:
                callers_seen.add(r["caller"])
            if is_bsc and r["trade_type"] == TRADE_TYPE_ADD_LIQ:
                if (
                    BSC_GRAD_MIN_TOKENS_UI <= r["token_amount"] <= BSC_GRAD_MAX_TOKENS_UI
                    and BSC_GRAD_MIN_BNB <= r["sol_amount"] <= BSC_GRAD_MAX_BNB
                ):
                    has_bsc_tt5_grad = True
                    if first_tt5_block is None:
                        first_tt5_block = r["block_id"]
            is_canon_mint = (
                r["trade_type"] == TRADE_TYPE_MINT
                and ((not is_bsc) or r["token_amount"] >= 100_000_000.0)
            )
            if is_canon_mint:
                if r["receiver"]:
                    mint_receivers.add(r["receiver"])
                if not has_genesis_mint:
                    has_genesis_mint = True
                    if r["ori_sender"] and r["ori_sender"] not in BSC_ZERO_AND_DEAD_ADDRESSES:
                        dev_wallet = r["ori_sender"]
                    minted_supply_ui = max(minted_supply_ui, r["token_amount"])

        launchpad = (
            classify_bsc_launchpad(tid_str, mint_receivers=mint_receivers, callers=callers_seen)
            if is_bsc
            else "pumpfun"
        )

        # Guard 0 (BSC All-Inner-Pool Admission):
        # Retain Four.meme (*4444/*ffff), Flap (*7777/*8888), known launchpad contracts,
        # OR any other BSC launchpad token exhibiting canonical 1B genesis mint / TT5 graduation.
        if is_bsc:
            is_known_lp = launchpad in ("four_meme", "flap")
            has_1b_mint = has_genesis_mint and (cfg.min_mint_supply_ui <= minted_supply_ui <= cfg.max_mint_supply_ui)
            if not (is_known_lp or has_1b_mint or has_bsc_tt5_grad):
                continue

        # Guard 1: If genesis mint present, enforce standard 1B token supply
        if has_genesis_mint and not (
            cfg.min_mint_supply_ui <= minted_supply_ui <= cfg.max_mint_supply_ui
        ):
            continue

        # Guard 2: Verify opening swap price lies on the inner bonding curve
        # (excludes old already-graduated AMM tokens and non-native USD-quoted pools)
        sorted_swaps = [
            r
            for r in recs_chrono
            if r["trade_type"] in (TRADE_TYPE_BUY, TRADE_TYPE_SELL)
            and r["sol_amount"] >= cfg.min_price_update_coin
            and r["token_amount"] >= cfg.min_price_update_tokens_ui
        ]
        if is_bsc and not sorted_swaps and not has_genesis_mint and not has_bsc_tt5_grad:
            continue
        if sorted_swaps:
            first_p = sorted_swaps[0]["sol_amount"] / (sorted_swaps[0]["token_amount"] / 1_000_000.0)
            if not (cfg.inner_min_price_coin_per_m <= first_p <= cfg.inner_max_price_coin_per_m):
                continue
            # Reject non-launchpad direct PancakeSwap LP launches (0 bonding-curve swaps before TT5 LP add)
            if (
                is_bsc
                and launchpad == "other_bsc_launchpad"
                and first_tt5_block is not None
                and sorted_swaps[0]["block_id"] >= first_tt5_block
            ):
                continue

        out_rows.extend(
            _reconstruct_token_events(
                parsed=recs,
                token_id=tid_str,
                source_file=source_file,
                dev_wallet=dev_wallet,
                has_genesis_mint=has_genesis_mint,
                minted_supply_ui=minted_supply_ui,
                chain=cfg.chain,
                launchpad=launchpad,
            )
        )

    if not out_rows:
        return ""

    df_out = pl.DataFrame(out_rows, schema=PARQUET_SCHEMA)
    assert "launch_time" not in df_out.columns
    assert "launch_datetime" not in df_out.columns
    out_path = Path(out_dir_str) / f"trades_part_{shard_id:04d}.parquet"
    df_out.write_parquet(out_path, compression="zstd", compression_level=3)
    return str(out_path)


def _process_multi_token_jsons_to_shards(
    json_paths: Sequence[Path],
    out_dir: Path,
    start_shard_id: int = 0,
    n_hash_buckets: int = 16,
    max_workers: int | None = None,
    chain: str = "sol",
) -> int:
    """Convert multi-token query_result JSON dumps to ZSTD Parquet shards using multi-process workers."""
    import shutil

    tmp_dir = out_dir / "_tmp_multi_raw"
    try:
        raw_chunks = _stream_multi_token_files_to_raw_chunks(
            json_paths, tmp_dir, max_workers=max_workers, chain=chain
        )
        if not raw_chunks:
            return start_shard_id

        raw_chunk_strs = [str(p) for p in raw_chunks]
        bucket_tasks = [
            (b, raw_chunk_strs, n_hash_buckets, start_shard_id + b, str(out_dir), chain)
            for b in range(n_hash_buckets)
        ]
        # Scale workers to all available cores (up to 16) for fast multi-core bucket reconstruction
        cpu_cnt = os.cpu_count() or 2
        workers = max_workers or min(n_hash_buckets, max(1, min(16, cpu_cnt)))
        written = 0
        if workers <= 1 or len(bucket_tasks) == 1:
            for bt in bucket_tasks:
                if _reconstruct_bucket_worker(bt):
                    written += 1
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for res in pool.map(_reconstruct_bucket_worker, bucket_tasks):
                    if res:
                        written += 1
        return start_shard_id + written
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def convert_json_dir_to_parquet(
    raw_json_dir: str | Path,
    parquet_out_dir: str | Path,
    files_per_shard: int = 100,
    max_workers: int | None = None,
    chain: str = "sol",
) -> pl.DataFrame:
    """Convert raw JSON directory (single-token or multi-token query_result dumps) into ZSTD Parquet shards."""
    cfg = get_chain_config(chain)
    raw_dir = Path(raw_json_dir)
    out_dir = Path(parquet_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale shards to avoid duplicate reads across runs
    for old_shard in out_dir.glob("trades_part_*.parquet"):
        old_shard.unlink()

    all_jsons = sorted(
        p for p in raw_dir.rglob("*.json") if p.is_file() and not p.name.startswith("._")
    )
    unique_jsons = deduplicate_json_files(all_jsons)
    if not unique_jsons:
        return pl.DataFrame(schema=PARQUET_SCHEMA)

    single_jsons: List[Path] = []
    multi_jsons: List[Path] = []
    for p in unique_jsons:
        if _is_multi_token_json(p):
            multi_jsons.append(p)
        else:
            single_jsons.append(p)

    next_shard_id = 0
    if single_jsons:
        batches: List[Tuple[int, List[str], str, str]] = []
        for idx in range(0, len(single_jsons), max(1, files_per_shard)):
            chunk = [str(p) for p in single_jsons[idx : idx + files_per_shard]]
            batches.append((len(batches), chunk, str(out_dir), cfg.chain))

        workers = max_workers or min(len(batches), max(1, (os.cpu_count() or 2)))
        if workers <= 1 or len(batches) == 1:
            for b in batches:
                _process_batch_to_shard(b)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_process_batch_to_shard, batches))
        next_shard_id = len(batches)

    if multi_jsons:
        n_buckets = 32 if len(multi_jsons) >= 8 else (16 if len(multi_jsons) >= 2 else 4)
        _process_multi_token_jsons_to_shards(
            multi_jsons,
            out_dir=out_dir,
            start_shard_id=next_shard_id,
            n_hash_buckets=n_buckets,
            max_workers=max_workers,
            chain=cfg.chain,
        )

    shards = sorted(out_dir.glob("trades_part_*.parquet"))
    if not shards:
        return pl.DataFrame(schema=PARQUET_SCHEMA)

    df_all = pl.read_parquet(str(out_dir / "trades_part_*.parquet"))
    if not multi_jsons:
        # Deduplicate any identical token_ids across separate single-token worker shards
        dedup_tokens = (
            df_all.select(["token_id", "source_file"])
            .unique(subset=["token_id"], keep="first", maintain_order=True)
        )
        df_clean = df_all.join(dedup_tokens, on=["token_id", "source_file"], how="inner")
        if df_clean.height != df_all.height:
            for old_shard in out_dir.glob("trades_part_*.parquet"):
                old_shard.unlink()
            df_clean.write_parquet(out_dir / "trades_part_0000.parquet", compression="zstd", compression_level=3)
        return df_clean
    return df_all


EARLY_WINDOW_FEATURE_COLUMNS: Tuple[str, ...] = (
    "early_swap_count",
    "early_buy_count",
    "early_sell_count",
    "early_buy_sol",
    "early_sell_sol",
    "early_net_sol",
    "early_buy_sell_ratio",
    "early_unique_buyers",
    "early_mev_vol_share",
    "early_non_default_gas_share",
    "early_median_gas_lamports",
    "early_vwap_ratio_end",
    "early_slot_span",
    "early_elapsed_sec",
    "early_dev_sold_ratio",
)


def extract_early_window_features(
    trades_df: pl.DataFrame,
    max_early_swaps: int = 60,
    max_early_curve_pct: float = 45.0,
) -> Tuple[pl.DataFrame, List[str]]:
    """Extract strictly causal early-window token features (zero future leakage) for baseline ML."""
    assert_no_leakage_columns(list(EARLY_WINDOW_FEATURE_COLUMNS))

    swaps = trades_df.filter(
        (~pl.col("is_outer_pool"))
        & pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL])
        & pl.col("is_valid_swap")
    ).sort(["token_id", "tx_idx"])
    if swaps.height == 0:
        empty_cols = ["token_id", *EARLY_WINDOW_FEATURE_COLUMNS, "is_graduated"]
        return pl.DataFrame({c: [] for c in empty_cols}), list(EARLY_WINDOW_FEATURE_COLUMNS)

    swaps = swaps.with_columns(
        pl.int_range(0, pl.len()).over("token_id").alias("_swap_rank")
    )
    early = swaps.filter(
        (pl.col("_swap_rank") < max_early_swaps) & (pl.col("curve_pct") <= max_early_curve_pct)
    )
    # Fallback: if a mid-stream truncated file starts above max_early_curve_pct, take its first 20 swaps
    fallback = swaps.filter(pl.col("_swap_rank") < min(20, max_early_swaps))
    missing_tids = swaps.select("token_id").unique().join(
        early.select("token_id").unique(), on="token_id", how="anti"
    )
    if missing_tids.height > 0:
        early = pl.concat([early, fallback.join(missing_tids, on="token_id", how="inner")]).sort(
            ["token_id", "tx_idx"]
        )

    agg = early.group_by("token_id", maintain_order=True).agg(
        [
            pl.len().cast(pl.Float64).alias("early_swap_count"),
            (pl.col("trade_type") == TRADE_TYPE_BUY).sum().cast(pl.Float64).alias("early_buy_count"),
            (pl.col("trade_type") == TRADE_TYPE_SELL).sum().cast(pl.Float64).alias("early_sell_count"),
            pl.when(pl.col("trade_type") == TRADE_TYPE_BUY)
            .then(pl.col("sol_amount"))
            .otherwise(0.0)
            .sum()
            .alias("early_buy_sol"),
            pl.when(pl.col("trade_type") == TRADE_TYPE_SELL)
            .then(pl.col("sol_amount"))
            .otherwise(0.0)
            .sum()
            .alias("early_sell_sol"),
            pl.when(pl.col("trade_type") == TRADE_TYPE_BUY)
            .then(pl.col("trader_wallet"))
            .otherwise(None)
            .drop_nulls()
            .n_unique()
            .cast(pl.Float64)
            .alias("early_unique_buyers"),
            (
                pl.when(pl.col("is_mev_bot")).then(pl.col("sol_amount")).otherwise(0.0).sum()
                / (pl.col("sol_amount").sum() + 1e-9)
            ).alias("early_mev_vol_share"),
            (~pl.col("is_default_gas")).mean().cast(pl.Float64).alias("early_non_default_gas_share"),
            pl.col("gas_lamports").median().cast(pl.Float64).alias("early_median_gas_lamports"),
            (pl.col("price_sol_per_m").last() / (pl.col("live_vwap_sol_per_m").last() + 1e-9)).alias(
                "early_vwap_ratio_end"
            ),
            (pl.col("block_id").max() - pl.col("block_id").min()).cast(pl.Float64).alias("early_slot_span"),
            (pl.col("block_time").max() - pl.col("block_time").min())
            .cast(pl.Float64)
            .alias("early_elapsed_sec"),
            (
                pl.when(
                    (pl.col("trade_type") == TRADE_TYPE_SELL) & (pl.col("trader_wallet") == pl.col("dev_wallet"))
                )
                .then(pl.col("token_amount"))
                .otherwise(0.0)
                .sum()
                / (
                    pl.when(
                        (pl.col("trade_type") == TRADE_TYPE_BUY)
                        & (pl.col("trader_wallet") == pl.col("dev_wallet"))
                    )
                    .then(pl.col("token_amount"))
                    .otherwise(0.0)
                    .sum()
                    + 1.0
                )
            )
            .clip(0.0, 2.0)
            .alias("early_dev_sold_ratio"),
            pl.col("is_graduated").first().cast(pl.Int8).alias("is_graduated"),
        ]
    ).with_columns(
        [
            (pl.col("early_buy_sol") - pl.col("early_sell_sol")).alias("early_net_sol"),
            (pl.col("early_buy_sol") / (pl.col("early_sell_sol") + 0.1)).alias("early_buy_sell_ratio"),
        ]
    )

    feature_cols = list(EARLY_WINDOW_FEATURE_COLUMNS)
    assert_no_leakage_columns(feature_cols)
    return agg.select(["token_id", *feature_cols, "is_graduated"]), feature_cols
