"""Headless end-to-end overnight runner (Stage 01 -> Stage 02 -> Stage 03).

Designed for zero-interaction local or Colab unattended batch runs:
  python -m src.run_all --data-root /content/work/sol_meme_data --epochs 30
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("NX_CUGRAPH_AUTOCONFIG", "True")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns

from src.alpha_discovery import run_alpha_discovery
from src.config import StoragePaths, get_chain_config
from src.etl_parquet import convert_json_dir_to_parquet, extract_archive_to_nvme
from src.master1_cabal_graph import build_master1_cabal_tags
from src.master2_script_purity import build_master2_script_purity
from src.master3_entry_ev import (
    build_master3_entry_ev_matrix,
    train_lightgbm_early_baseline,
)
from src.master4_exit_and_cook import build_master4_all
from src.master5_burner_syndicates import build_master5_burner_syndicates
from src.playbook_backtester import run_playbook_lab


def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("sol_inner_pool_overnight")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def _prepare_raw_json_dir(
    paths: StoragePaths,
    raw_input: Optional[Path],
    logger: logging.Logger,
) -> Path:
    """Resolve raw JSON input from a directory, zip archive(s), or default raw_trades.zip."""
    nvme_dir = paths.local_nvme_json_dir
    nvme_dir.mkdir(parents=True, exist_ok=True)

    candidates: List[Path] = []
    if raw_input is not None:
        if raw_input.is_file() and raw_input.suffix.lower() == ".zip":
            logger.info("Extracting zip archive %s -> %s", raw_input, nvme_dir)
            extract_archive_to_nvme(raw_input, nvme_dir)
            return nvme_dir
        if raw_input.is_dir():
            zips = sorted(raw_input.glob("*.zip"))
            jsons = sorted(raw_input.glob("*.json"))
            if zips:
                for zf in zips:
                    logger.info("Extracting zip archive %s -> %s", zf, nvme_dir)
                    extract_archive_to_nvme(zf, nvme_dir)
            if jsons:
                if raw_input.resolve() == nvme_dir.resolve():
                    return nvme_dir
                if not zips:
                    return raw_input
                for jf in jsons:
                    shutil.copy2(jf, nvme_dir / jf.name)
            return nvme_dir

    # Fallback: check inbox dir, raw_trades.zip, or existing nvme_dir
    inbox_dir = paths.base_dir / "raw_inbox"
    if inbox_dir.exists():
        zips = sorted(inbox_dir.glob("*.zip"))
        jsons = sorted(inbox_dir.glob("*.json"))
        for zf in zips:
            logger.info("Extracting inbox zip %s -> %s", zf, nvme_dir)
            extract_archive_to_nvme(zf, nvme_dir)
        for jf in jsons:
            shutil.copy2(jf, nvme_dir / jf.name)
        if zips or jsons:
            return nvme_dir

    if paths.raw_archive_path.exists():
        logger.info("Extracting default archive %s -> %s", paths.raw_archive_path, nvme_dir)
        extract_archive_to_nvme(paths.raw_archive_path, nvme_dir)
        return nvme_dir

    candidates = sorted(nvme_dir.glob("*.json"))
    if candidates:
        return nvme_dir

    raise FileNotFoundError(
        f"No raw JSON files or zip archive found. Checked raw_input={raw_input}, "
        f"inbox={inbox_dir}, archive={paths.raw_archive_path}, nvme={nvme_dir}."
    )


def _save_stage01_chart(
    token_overview: pl.DataFrame,
    baseline_report: Dict[str, Any],
    out_path: Path,
    coin_symbol: str = "SOL",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    pdf_ov = token_overview.to_pandas()
    if len(pdf_ov) > 0:
        sns.histplot(
            data=pdf_ov,
            x="gross_buy_sol",
            hue="is_graduated",
            bins=min(20, max(5, len(pdf_ov))),
            ax=axes[0],
            palette="viridis",
        )
    axes[0].set_title(f"Gross Inner-Pool Buy {coin_symbol} Distribution by Graduation")
    axes[0].set_xlabel(f"Gross Buy Volume ({coin_symbol})")

    top_feats = baseline_report.get("top_features", [])
    if top_feats:
        f_names = [x[0] for x in top_feats][::-1]
        f_vals = [x[1] for x in top_feats][::-1]
        axes[1].barh(f_names, f_vals, color="#2b8cbe")
        axes[1].set_title(
            f"{baseline_report.get('model_backend', 'Baseline')} Top Early Features "
            f"(CV AUC = {baseline_report.get('cv_auc')})"
        )
    else:
        axes[1].text(0.5, 0.5, "Insufficient class balance for CV", ha="center", va="center")
        axes[1].set_title("Early Window Baseline")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_dashboard_chart(
    m2_df: pl.DataFrame,
    m3_df: pl.DataFrame,
    m4_exit_df: pl.DataFrame,
    m4_cook_df: pl.DataFrame,
    out_path: Path,
    coin_symbol: str = "SOL",
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    m3_vwap = m3_df.filter(pl.col("above_live_vwap") == True).to_pandas() if m3_df.height > 0 else None
    if m3_vwap is not None and len(m3_vwap) > 0:
        sns.barplot(
            data=m3_vwap,
            x="curve_bucket",
            y="median_net_ev_pct",
            hue="exec_mode",
            ax=axes[0, 0],
            palette="Set2",
        )
        axes[0, 0].axhline(0, color="red", linestyle="--", linewidth=1)
        axes[0, 0].set_title("Master 3: Median Net EV (%) by Curve Bucket (Above Live VWAP)")
        axes[0, 0].tick_params(axis="x", rotation=35)

    m2_pd = m2_df.to_pandas() if m2_df.height > 0 else None
    if m2_pd is not None and len(m2_pd) > 0:
        sns.scatterplot(
            data=m2_pd,
            x="same_slot_wash_ratio",
            y="true_turnover_purity_score",
            hue="is_graduated",
            size="total_swap_sol",
            sizes=(40, 260),
            ax=axes[0, 1],
            palette="coolwarm",
        )
        axes[0, 1].axhline(65, color="green", linestyle=":", label="Healthy Purity >= 65")
        axes[0, 1].axhline(50, color="red", linestyle="--", label="Danger Purity < 50")
        axes[0, 1].set_title("Master 2: True Turnover Purity Score vs Same-Slot Wash Ratio")

    m4e_pd = m4_exit_df.to_pandas() if m4_exit_df.height > 0 else None
    if m4e_pd is not None and len(m4e_pd) > 0:
        sns.boxplot(
            data=m4e_pd,
            x="cohort_sell_threshold",
            y="hold_to_end_return_pct",
            hue="pool_archetype",
            ax=axes[1, 0],
        )
        axes[1, 0].axhline(0, color="black", linestyle="--", linewidth=1)
        axes[1, 0].set_title("Master 4A: Hold-to-End Return (%) After Bottom Cohort Offload")

    m4c_pd = (
        m4_cook_df.filter(pl.col("has_genesis_mint")).to_pandas()
        if m4_cook_df.height > 0
        else None
    )
    if m4c_pd is not None and len(m4c_pd) > 0:
        sns.scatterplot(
            data=m4c_pd,
            x="ignition_sol_first_5_slots",
            y="retail_leverage_multiplier",
            hue="held_fib_786_support",
            style="is_graduated",
            s=110,
            ax=axes[1, 1],
            palette="viridis",
        )
        axes[1, 1].set_title(f"Master 4B: Cook First-5-Block Ignition {coin_symbol} vs Retail Leverage")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _build_overnight_summary_md(manifest: Dict[str, Any]) -> str:
    stats = manifest["dataset"]
    m1 = manifest["master1"]
    m2 = manifest["master2"]
    pb = manifest["playbooks"]
    timings = manifest["timings_sec"]
    chain_display = manifest.get("chain_display_name", "Solana")
    dashboard_file = manifest.get("dashboard_filename", "solana_inner_pool_quant_dashboard.png")

    lines = [
        f"# {chain_display} 内盘全自动隔夜批处理报告 (`{manifest['run_id']}`)",
        "",
        f"- **链 / 计价资产**：`{manifest.get('chain', 'sol').upper()}` (`{manifest.get('coin_symbol', 'SOL')}`)",
        f"- **完成时间 (UTC)**：{manifest['completed_at_utc']}",
        f"- **计算设备**：`{manifest['device']}`",
        f"- **总耗时**：`{timings['total']:.1f}s`（ETL `{timings['stage01_etl']:.1f}s` / 母表 `{timings['stage02_masters']:.1f}s` / 战法 `{timings['stage03_playbooks']:.1f}s`）",
        "",
        "## 1. 数据集全景",
        f"- 去重后代币数：**{stats['unique_tokens']}**（毕业 **{stats['graduated_tokens']}** / 未毕业 **{stats['ungraduated_tokens']}**）",
        f"- 清洗后总事件数：**{stats['total_events']:,}**（纯内盘 **{stats['inner_events']:,}** / 毕业后外盘隔离 **{stats['outer_events']:,}**）",
        f"- 早期防泄露基线：`{manifest['baseline'].get('model_backend', 'LightGBM/RF')}` | CV AUC = `{manifest['baseline'].get('cv_auc')}`",
    ]
    lp_bd = stats.get("launchpad_breakdown")
    if lp_bd:
        lines.extend(
            [
                "",
                "### 内盘发射台分布 (`Launchpad Breakdown`)",
                "| 发射台 | 币数 | 毕业数 | 毕业率 | 总事件数 |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for lp_k, lp_v in lp_bd.items():
            lines.append(
                f"| `{lp_k}` | {lp_v['unique_tokens']} | {lp_v['graduated_tokens']} | "
                f"`{lp_v['grad_rate']*100:.2f}%` | {lp_v['total_events']:,} |"
            )
    lines.extend(
        [
            "",
            "## 2. 五大母表摘要",
            f"- **母表 1（跨币同块精准 Gas 庄家团伙）**：识别 **{m1['cabal_clusters']}** 个团伙，覆盖 **{m1['cabal_wallets']}** 个钱包",
            f"- **母表 2（真换手纯度）**：中位数纯度分 **{m2['median_purity_score']:.2f}**，中位数同区块对倒率 **{m2['median_wash_ratio']:.3f}**",
            f"- **母表 5（换壳烧录 Dev & 私有桥接号图谱）**：识破 **{manifest.get('master5', {}).get('total_syndicates', 0)}** 个换壳集团（黑名单集团 **{manifest.get('master5', {}).get('blacklist_syndicates', 0)}** 个 / 高胜率做市白名单集团 **{manifest.get('master5', {}).get('conditional_mm_syndicates', 0)}** 个），入库监控钱包 **{manifest.get('master5', {}).get('indexed_wallets', 0)}** 个",
            "",
            "## 3. 三段式双延迟战法结论",
        ]
    )
    for key, block in pb.items():
        if key.startswith("playbook_") and isinstance(block, dict):
            lines.append(f"### `{key}`")
            lines.append("```json")
            lines.append(json.dumps(block, ensure_ascii=False, indent=2))
            lines.append("```")
            lines.append("")

    disc = manifest.get("discovery", {})
    if disc:
        lines.extend(
            [
                "## 4. 自动微观结构探索与规律发现 (`Alpha Discovery`)",
                f"- 候选信号扫描点：`{disc.get('evaluated_candidate_signals', 0):,}`",
                f"- 样本外验证 +EV 特殊子结构：**{len(disc.get('discovered_alpha_structures', []))}** 条",
                f"- 样本外验证高致死陷阱规则：**{len(disc.get('discovered_lethal_structures', []))}** 条",
                f"- 无监督庄家操盘聚类流派：**{len(disc.get('unsupervised_pool_archetypes', []))}** 类 | 识破换壳烧录 Dev 集团：**{len(disc.get('burner_dev_rotation_syndicates', []))}** 个",
                "",
            ]
        )

    lines.extend(
        [
            "## 5. 交付产物清单",
            "- `parquet_clean/trades_part_*.parquet`",
            "- `master_tables/master_1_wallet_cabal_tags.parquet`",
            "- `master_tables/master_2_token_script_purity.parquet`",
            "- `master_tables/master_3_entry_ev_matrix.parquet`",
            "- `master_tables/master_4_exit_calibration.parquet`",
            "- `master_tables/master_4_cook_ignition_recipes.parquet`",
            "- `master_tables/master_5_burner_syndicate_registry.parquet`",
            "- `playbook_outputs/burner_syndicate_watchlist.json`",
            "- `playbook_outputs/auto_bot_rules.json`",
            "- `playbook_outputs/manual_trader_checklist.md`",
            "- `playbook_outputs/discovered_patterns.json`",
            "- `playbook_outputs/discovery_report.md`",
            "- `playbook_outputs/stage01_etl_and_lgbm_baseline.png`",
            f"- `playbook_outputs/{dashboard_file}`",
            "- `playbook_outputs/run_manifest.json`",
        ]
    )
    return "\n".join(lines) + "\n"


def run_full_pipeline(
    data_root: str | Path | None = None,
    raw_input: str | Path | None = None,
    epochs: int = 30,
    files_per_shard: int = 50,
    run_id: str | None = None,
    chain: str = "sol",
    skip_etl: bool = False,
) -> Dict[str, Any]:
    """Execute Stage 01 -> 02 -> 03 end-to-end headlessly for Solana or BSC and return the run manifest."""
    cfg = get_chain_config(chain)
    t_start = time.time()
    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    paths = StoragePaths.resolve(base_dir=data_root, chain=cfg.chain)
    paths.ensure_dirs()
    logger = _setup_logger(paths.playbook_outputs_dir / "pipeline.log")

    try:
        import torch

        device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:
        device_name = "CPU"

    logger.info(
        "=== Overnight Unattended Pipeline Start | chain=%s (%s) | run_id=%s | device=%s | skip_etl=%s ===",
        cfg.chain,
        cfg.coin_symbol,
        resolved_run_id,
        device_name,
        skip_etl,
    )
    logger.info("Storage base_dir=%s", paths.base_dir)

    # ---------------- Stage 01: ETL & Baseline ----------------
    t0 = time.time()
    existing_shards = sorted(paths.parquet_clean_dir.glob("trades_part_*.parquet"))
    has_raw_candidate = (
        raw_input is not None
        or ((paths.base_dir / "raw_inbox").exists() and any((paths.base_dir / "raw_inbox").glob("*.json")) or any((paths.base_dir / "raw_inbox").glob("*.zip")))
        or paths.raw_archive_path.exists()
    )
    use_precleaned_parquet = skip_etl or (bool(existing_shards) and not has_raw_candidate)
    if use_precleaned_parquet:
        if not existing_shards:
            raise FileNotFoundError(
                f"skip_etl=True but no parquet shards found in {paths.parquet_clean_dir}"
            )
        logger.info("Loading %d pre-cleaned ZSTD Parquet shard(s) directly from %s ...", len(existing_shards), paths.parquet_clean_dir)
        trades_df = pl.read_parquet(str(paths.parquet_clean_dir / "trades_part_*.parquet"))
    else:
        raw_dir = _prepare_raw_json_dir(paths, Path(raw_input) if raw_input else None, logger)
        # Clear stale shards before rewriting to avoid mixing runs
        for old_shard in existing_shards:
            old_shard.unlink()

        trades_df = convert_json_dir_to_parquet(
            raw_json_dir=raw_dir,
            parquet_out_dir=paths.parquet_clean_dir,
            files_per_shard=files_per_shard,
            chain=cfg.chain,
        )
    assert "launch_time" not in trades_df.columns, "FATAL: launch_time leaked!"

    token_overview = trades_df.group_by("token_id").agg(
        [
            pl.col("launchpad").first().alias("launchpad") if "launchpad" in trades_df.columns else pl.lit("pumpfun").alias("launchpad"),
            pl.col("is_graduated").max().alias("is_graduated"),
            pl.col("has_genesis_mint").first().alias("has_genesis_mint"),
            pl.len().alias("total_events"),
            (pl.col("trade_type") == 1).sum().alias("buy_txs"),
            (pl.col("trade_type") == 2).sum().alias("sell_txs"),
            pl.when(pl.col("trade_type") == 1)
            .then(pl.col("sol_amount"))
            .otherwise(0.0)
            .sum()
            .round(4)
            .alias("gross_buy_sol"),
            pl.col("curve_pct").max().round(2).alias("peak_curve_pct"),
            pl.col("elapsed_sec").max().alias("duration_sec"),
        ]
    )
    baseline_report = train_lightgbm_early_baseline(trades_df)
    _save_stage01_chart(
        token_overview,
        baseline_report,
        paths.playbook_outputs_dir / "stage01_etl_and_lgbm_baseline.png",
        coin_symbol=cfg.coin_symbol,
    )
    t_stage01 = time.time() - t0
    logger.info(
        "[Stage 01 Done] %.2fs | events=%d | unique_tokens=%d | cv_auc=%s",
        t_stage01,
        trades_df.height,
        trades_df["token_id"].n_unique(),
        baseline_report.get("cv_auc"),
    )

    # ---------------- Stage 02: Master Tables 1-5 ----------------
    t1 = time.time()
    m1_df = build_master1_cabal_tags(
        trades_df,
        output_path=paths.master_tables_dir / "master_1_wallet_cabal_tags.parquet",
        chain=cfg.chain,
    )
    m2_df = build_master2_script_purity(
        trades_df,
        master1_df=m1_df,
        output_path=paths.master_tables_dir / "master_2_token_script_purity.parquet",
        epochs=epochs,
        chain=cfg.chain,
    )
    m3_df = build_master3_entry_ev_matrix(
        trades_df,
        output_path=paths.master_tables_dir / "master_3_entry_ev_matrix.parquet",
        chain=cfg.chain,
    )
    m4_exit_df, m4_cook_df = build_master4_all(
        trades_df,
        master_tables_dir=paths.master_tables_dir,
        chain=cfg.chain,
    )
    m5_df, m5_watchlist = build_master5_burner_syndicates(
        trades_df,
        output_parquet_path=paths.master_tables_dir / "master_5_burner_syndicate_registry.parquet",
        watchlist_json_path=paths.playbook_outputs_dir / "burner_syndicate_watchlist.json",
        chain=cfg.chain,
    )
    t_stage02 = time.time() - t1
    logger.info(
        "[Stage 02 Done] %.2fs | m1_wallets=%d | m2_tokens=%d | m3_rows=%d | m4_exit=%d | m4_cook=%d | m5_wallets=%d",
        t_stage02,
        m1_df.height,
        m2_df.height,
        m3_df.height,
        m4_exit_df.height,
        m4_cook_df.height,
        m5_df.height,
    )

    # ---------------- Stage 03: Playbook Lab & Dashboard ----------------
    t2 = time.time()
    lab_results = run_playbook_lab(
        trades_df=trades_df,
        master1_df=m1_df,
        master2_df=m2_df,
        master5_df=m5_df,
        output_dir=paths.playbook_outputs_dir,
        chain=cfg.chain,
    )
    discovery_results = run_alpha_discovery(
        trades_df=trades_df,
        output_dir=paths.playbook_outputs_dir,
        chain=cfg.chain,
    )
    _save_dashboard_chart(
        m2_df=m2_df,
        m3_df=m3_df,
        m4_exit_df=m4_exit_df,
        m4_cook_df=m4_cook_df,
        out_path=paths.playbook_outputs_dir / cfg.dashboard_filename,
        coin_symbol=cfg.coin_symbol,
    )
    t_stage03 = time.time() - t2
    t_total = time.time() - t_start

    outer_events = int(trades_df["is_outer_pool"].sum()) if "is_outer_pool" in trades_df.columns else 0
    grad_tokens = int(token_overview["is_graduated"].sum()) if token_overview.height > 0 else 0
    unique_tokens = int(token_overview.height)

    lp_breakdown: Dict[str, Dict[str, Any]] = {}
    if token_overview.height > 0 and "launchpad" in token_overview.columns:
        lp_agg = (
            token_overview.group_by("launchpad")
            .agg(
                [
                    pl.len().alias("unique_tokens"),
                    pl.col("is_graduated").sum().alias("graduated_tokens"),
                    pl.col("total_events").sum().alias("total_events"),
                ]
            )
            .sort("unique_tokens", descending=True)
        )
        for r in lp_agg.iter_rows(named=True):
            ut = int(r["unique_tokens"])
            gt = int(r["graduated_tokens"])
            lp_breakdown[str(r["launchpad"])] = {
                "unique_tokens": ut,
                "graduated_tokens": gt,
                "grad_rate": round(gt / max(1, ut), 4),
                "total_events": int(r["total_events"]),
            }

    manifest: Dict[str, Any] = {
        "run_id": resolved_run_id,
        "chain": cfg.chain,
        "chain_display_name": cfg.chain_display_name,
        "coin_symbol": cfg.coin_symbol,
        "dashboard_filename": cfg.dashboard_filename,
        "status": "SUCCESS",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device_name,
        "data_root": str(paths.base_dir),
        "timings_sec": {
            "stage01_etl": round(t_stage01, 2),
            "stage02_masters": round(t_stage02, 2),
            "stage03_playbooks": round(t_stage03, 2),
            "total": round(t_total, 2),
        },
        "dataset": {
            "unique_tokens": unique_tokens,
            "graduated_tokens": grad_tokens,
            "ungraduated_tokens": unique_tokens - grad_tokens,
            "total_events": int(trades_df.height),
            "inner_events": int(trades_df.height - outer_events),
            "outer_events": outer_events,
            "launchpad_breakdown": lp_breakdown,
        },
        "baseline": baseline_report,
        "master1": {
            "cabal_clusters": int(m1_df["cabal_id"].n_unique()) if m1_df.height > 0 else 0,
            "cabal_wallets": int(m1_df.height),
        },
        "master2": {
            "median_purity_score": float(m2_df["true_turnover_purity_score"].median() or 0.0) if m2_df.height > 0 else 0.0,
            "median_wash_ratio": float(m2_df["same_slot_wash_ratio"].median() or 0.0) if m2_df.height > 0 else 0.0,
        },
        "master5": m5_watchlist["summary"],
        "playbooks": lab_results["auto_bot_rules"],
        "discovery": discovery_results,
    }

    manifest_path = paths.playbook_outputs_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_md = _build_overnight_summary_md(manifest)
    (paths.playbook_outputs_dir / "overnight_summary.md").write_text(summary_md, encoding="utf-8")

    logger.info("=== Overnight Unattended Pipeline SUCCESS in %.2fs ===", t_total)
    return manifest


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Solana / BSC inner-pool full quant pipeline (Stage 01 -> 02 -> 03) headlessly."
    )
    parser.add_argument("--chain", type=str, default="sol", choices=["sol", "bsc"], help="Target blockchain ('sol' or 'bsc').")
    parser.add_argument("--data-root", type=str, default=None, help="Base working directory for outputs.")
    parser.add_argument("--raw-input", type=str, default=None, help="Directory of raw JSON/ZIP files or single .zip path.")
    parser.add_argument("--epochs", type=int, default=30, help="PyTorch ScriptFingerprintTransformer epochs.")
    parser.add_argument("--files-per-shard", type=int, default=50, help="JSON files per ZSTD Parquet shard.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional custom run identifier.")
    parser.add_argument("--skip-etl", action="store_true", help="Reuse existing parquet_clean/ shards without re-running JSON ETL.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    run_full_pipeline(
        data_root=args.data_root,
        raw_input=args.raw_input,
        epochs=args.epochs,
        files_per_shard=args.files_per_shard,
        run_id=args.run_id,
        chain=args.chain,
        skip_etl=args.skip_etl,
    )


if __name__ == "__main__":
    main()
