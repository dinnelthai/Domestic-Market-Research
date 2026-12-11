#!/usr/bin/env python3
"""16-core semantic + MD5 deduplication and BSC All-Inner-Pool ETL packager for A100 Colab."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import polars as pl
from src.etl_parquet import convert_json_dir_to_parquet


def _fingerprint_file(path: Path) -> tuple[Path, int, str, int, int]:
    sz = path.stat().st_size
    h = hashlib.md5()
    with path.open("rb") as fh:
        head = fh.read(65536)
        h.update(head)
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
        fh.seek(max(0, sz - 65536))
        tail = fh.read(65536)

    def _first_ts(buf: bytes, reverse: bool = False) -> int:
        lines = buf.splitlines()
        if reverse:
            lines = list(reversed(lines))
        for line in lines:
            s = line.strip().rstrip(b",")
            if s.startswith(b"{") and s.endswith(b"}"):
                try:
                    obj = json.loads(s)
                    return int(str(obj.get("block_time", 0)).replace(",", "") or 0)
                except Exception:
                    continue
        return 0

    t_a = _first_ts(head, reverse=False)
    t_b = _first_ts(tail, reverse=True)
    return path, sz, h.hexdigest(), min(t_a, t_b), max(t_a, t_b)


def main() -> None:
    t0 = time.time()
    candidates = sorted(
        p for p in ROOT.glob("query_result_2026-12-11*.json") if p.is_file() and p.stat().st_size > 50_000_000
    )
    print(f"[1/3] Scanning {len(candidates)} large BSC JSON files ({sum(p.stat().st_size for p in candidates)/1e9:.2f} GB)...")

    with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        fps = list(ex.map(_fingerprint_file, candidates))

    seen_md5: set[str] = set()
    seen_window: dict[tuple[int, int, int], Path] = {}
    unique_files: list[Path] = []
    skipped_dups: list[tuple[str, str]] = []

    for path, sz, md5_hex, t_min, t_max in fps:
        if md5_hex in seen_md5:
            skipped_dups.append((path.name, "exact_md5"))
            continue
        win_key = (t_min, t_max, sz // 10_000)  # identical time window + near-identical size (~same query export)
        if t_min > 0 and win_key in seen_window:
            skipped_dups.append((path.name, f"semantic_same_window_as_{seen_window[win_key].name}"))
            continue
        seen_md5.add(md5_hex)
        if t_min > 0:
            seen_window[win_key] = path
        unique_files.append(path)

    print(f"[1/3] Dedup done in {time.time() - t0:.1f}s | Unique: {len(unique_files)} | Skipped duplicates: {len(skipped_dups)}")
    for fn, reason in skipped_dups:
        print(f"      - Skipped: {fn} ({reason})")

    dedup_dir = ROOT / "data" / "bsc_raw_dedup_20261211"
    dedup_dir.mkdir(parents=True, exist_ok=True)
    for old in dedup_dir.glob("*.json"):
        old.unlink()
    for uf in unique_files:
        (dedup_dir / uf.name).symlink_to(uf.resolve())

    pq_dir = ROOT / "data" / "bsc_meme_data" / "parquet_clean"
    workers = min(16, os.cpu_count() or 4)
    print(f"[2/3] Running {workers}-core streaming BSC All-Inner-Pool ETL -> {pq_dir} ...")
    t1 = time.time()
    df = convert_json_dir_to_parquet(
        raw_json_dir=dedup_dir,
        parquet_out_dir=pq_dir,
        max_workers=workers,
        chain="bsc",
    )
    dt_etl = time.time() - t1

    shards = sorted(pq_dir.glob("trades_part_*.parquet"))
    pq_mb = sum(p.stat().st_size for p in shards) / (1024 * 1024)
    tok_ov = df.group_by("token_id").agg(
        [
            pl.col("launchpad").first().alias("launchpad"),
            pl.col("is_graduated").max().alias("is_graduated"),
            pl.col("has_genesis_mint").max().alias("has_genesis_mint"),
            pl.len().alias("rows"),
        ]
    )
    n_tok = tok_ov.height
    n_grad = int(tok_ov["is_graduated"].sum()) if n_tok else 0
    n_mint = int(tok_ov["has_genesis_mint"].sum()) if n_tok else 0
    outer_ev = int(df["is_outer_pool"].sum()) if df.height else 0

    print(f"[3/3] BSC ETL COMPLETE in {dt_etl:.1f}s | Shards: {len(shards)} ({pq_mb:.2f} MB ZSTD Parquet)")
    print(f"      Total clean rows: {df.height:,} (inner: {df.height - outer_ev:,} / outer: {outer_ev:,})")
    print(f"      Unique BSC inner-pool tokens: {n_tok:,} | Graduated: {n_grad:,} ({(n_grad/max(1,n_tok))*100:.2f}%) | Has Genesis Mint: {n_mint:,}")
    lp_stats = (
        tok_ov.group_by("launchpad")
        .agg(
            [
                pl.len().alias("tokens"),
                pl.col("is_graduated").sum().alias("graduated"),
                pl.col("has_genesis_mint").sum().alias("with_mint"),
                pl.col("rows").sum().alias("rows"),
            ]
        )
        .sort("tokens", descending=True)
    )
    print("      Per-Launchpad Breakdown:")
    for r in lp_stats.iter_rows(named=True):
        gr = r["graduated"] / max(1, r["tokens"]) * 100.0
        print(f"        - {r['launchpad']:20s}: tokens={r['tokens']:6,d} | grad={r['graduated']:4,d} ({gr:5.2f}%) | mint={r['with_mint']:5,d} | rows={r['rows']:9,d}")


if __name__ == "__main__":
    main()
