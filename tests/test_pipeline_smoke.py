"""Automated End-to-End Smoke & Anti-Leakage Verification Suite (Spec Section 5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import nbformat
import pytest

from src.alpha_discovery import DISCOVERY_FEATURE_COLUMNS, run_alpha_discovery
from src.config import FORBIDDEN_FEATURE_COLUMNS
from src.etl_parquet import (
    EARLY_WINDOW_FEATURE_COLUMNS,
    convert_json_dir_to_parquet,
    extract_early_window_features,
)
from src.master1_cabal_graph import build_master1_cabal_tags
from src.master2_script_purity import SEQ_RAW_INPUT_COLS, build_master2_script_purity
from src.master3_entry_ev import build_master3_entry_ev_matrix, train_lightgbm_early_baseline
from src.master4_exit_and_cook import build_master4_all
from src.master5_burner_syndicates import (
    MASTER5_SCHEMA,
    build_master5_burner_syndicates,
    compute_oos_burner_empire_bridges_by_token,
)
from src.playbook_backtester import run_playbook_lab


def _make_row(
    trade_type: str,
    block_id: int,
    block_time: int,
    sol_lamports: int,
    token_raw: int,
    gas: int,
    ori_sender: str,
    caller: str | None = None,
    receiver: str | None = None,
    launch_time: str | None = "1,796,450,999",
) -> Dict[str, Any]:
    caller_val = caller if caller is not None else ori_sender
    receiver_val = receiver if receiver is not None else ori_sender
    return {
        "launch_time": launch_time,
        "caller": caller_val,
        "receiver": receiver_val,
        "amount_token": str(token_raw),
        "amount_coin": str(sol_lamports),
        "trade_type": trade_type,
        "block_id": f"{block_id:,}",
        "block_time": f"{block_time:,}",
        "gas": str(gas),
        "ori_sender": ori_sender,
    }


def _build_synthetic_token_file(
    path: Path,
    token_ca: str,
    dev_wallet: str,
    cabal_wallets: List[str],
    cabal_gas: int,
    graduated: bool,
) -> None:
    """Create reverse-chronological synthetic Pump.fun inner-pool JSON with cabal, MEV, and transfers."""
    chronological: List[Dict[str, Any]] = []
    b0 = 477_500_000
    t0 = 1_796_450_000
    lt_str = f"{t0 + 180:,}" if graduated else None

    # 0. Genesis Mint (trade_type == 8, 1B tokens * 1e6)
    chronological.append(
        _make_row(
            trade_type="8",
            block_id=b0,
            block_time=t0,
            sol_lamports=0,
            token_raw=1_000_000_000_000_000,
            gas=10000,
            ori_sender=dev_wallet,
            caller="0x0",
            receiver=token_ca,
            launch_time=lt_str,
        )
    )

    # 1. Dev initial buy at slot b0+1 (4 SOL -> 110M tokens)
    chronological.append(
        _make_row("1", b0 + 1, t0 + 1, 4_000_000_000, 110_000_000_000_000, 20000, dev_wallet, launch_time=lt_str)
    )

    # 2. Synchronous non-default Gas Cabal buy in exact same slot b0+2 with non-standard gas (e.g. 5450)
    for cw in cabal_wallets:
        chronological.append(
            _make_row("1", b0 + 2, t0 + 2, 3_500_000_000, 80_000_000_000_000, cabal_gas, cw, launch_time=lt_str)
        )

    # 3. Vanity MEV bot sandwich in same slot b0+2 with same gas (MUST be filtered out by prefix!)
    chronological.append(
        _make_row(
            "1",
            b0 + 2,
            t0 + 2,
            2_000_000_000,
            45_000_000_000_000,
            cabal_gas,
            "sssssMEVBot Sandwich1111111111111111111111".replace(" ", ""),
            launch_time=lt_str,
        )
    )
    chronological.append(
        _make_row(
            "2",
            b0 + 3,
            t0 + 3,
            2_100_000_000,
            45_000_000_000_000,
            cabal_gas,
            "sssssMEVBotSandwich1111111111111111111111",
            launch_time=lt_str,
        )
    )

    # 4. Mid-curve ordinary wallet-to-wallet SPL transfer (trade_type == 3 noise, NOT graduation!)
    chronological.append(
        _make_row(
            "3",
            b0 + 4,
            t0 + 4,
            0,
            250_000_000_000,
            10001,
            "RetailHolderTransferWallet11111111111111111",
            caller="RetailHolderTransferWallet11111111111111111",
            receiver="8psNvWTrdNTiVRNzAgsou9kETXNJm2SXZyaKuJraVRtf",
            launch_time=lt_str,
        )
    )

    # 5. Dev & early cabal offload at b0+5..b0+6 (creating pullback for Playbook 01)
    chronological.append(
        _make_row("2", b0 + 5, t0 + 6, 3_800_000_000, 99_000_000_000_000, 15000, dev_wallet, launch_time=lt_str)
    )
    if not graduated:
        # Cabal dumps >90% in dead pool
        for cw in cabal_wallets:
            chronological.append(
                _make_row("2", b0 + 6, t0 + 8, 3_200_000_000, 76_000_000_000_000, 5045, cw, launch_time=lt_str)
            )
    else:
        # Healthy offload of 70% early snipe, followed by dispersed organic retail buyers pushing curve to 85 SOL
        for cw in cabal_wallets[:2]:
            chronological.append(
                _make_row("2", b0 + 6, t0 + 8, 3_000_000_000, 68_000_000_000_000, 5045, cw, launch_time=lt_str)
            )

    n_retail_steps = 28 if graduated else 10
    for step in range(n_retail_steps):
        slot = b0 + 8 + step * 2
        ts = t0 + 12 + step * 3
        sol_in = 3_400_000_000 if graduated else 800_000_000
        # Rising price along curve (fewer tokens per SOL as curve progresses)
        tok_out = int((sol_in / 1e9) / (0.04 + 0.012 * step) * 1e6 * 1e6)
        buyer = f"OrganicRetailBuyer_{step:02d}_{token_ca[:8]}11111111111"
        chronological.append(
            _make_row("1", slot, ts, sol_in, tok_out, 12000 + step * 11, buyer, launch_time=lt_str)
        )

    if graduated:
        # True Bonding Curve Graduation Migration Event (trade_type == 3, ~200M tokens to AMM pool)
        chronological.append(
            _make_row(
                trade_type="3",
                block_id=b0 + 90,
                block_time=t0 + 180,
                sol_lamports=0,
                token_raw=200_000_000_000_000,
                gas=1180000,
                ori_sender="9C4nRvhhVquCKATjDCx5FKvNS9PNgNqgyWy9AcoDjYv5",
                caller=f"BondingCurvePDA_{token_ca[:12]}",
                receiver=f"RaydiumAmmPool_{token_ca[:12]}",
                launch_time=lt_str,
            )
        )
        # Post-graduation outer-pool AMM trade (MUST be isolated as is_outer_pool == True!)
        chronological.append(
            _make_row(
                trade_type="1",
                block_id=b0 + 95,
                block_time=t0 + 190,
                sol_lamports=5_000_000_000,
                token_raw=7_000_000_000_000,
                gas=555000,
                ori_sender=f"OuterPoolBuyer_{token_ca[:8]}111111111111111",
                launch_time=lt_str,
            )
        )

    # Export in reverse-chronological order just like raw Solana indexer JSON dumps
    raw_reverse = list(reversed(chronological))
    path.write_text(json.dumps(raw_reverse, ensure_ascii=False, indent=2), encoding="utf-8")


def test_end_to_end_pipeline_and_zero_leakage(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_json"
    pq_dir = tmp_path / "parquet_clean"
    m_dir = tmp_path / "master_tables"
    pb_dir = tmp_path / "playbook_outputs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    cabal_alpha = [
        "CabalAlphaWalletA11111111111111111111111111",
        "CabalAlphaWalletB22222222222222222222222222",
        "CabalAlphaWalletC33333333333333333333333333",
        "CabalAlphaWalletD44444444444444444444444444",
    ]
    cabal_rugger = [
        "RuggerSybilWalletX1111111111111111111111111",
        "RuggerSybilWalletY2222222222222222222222222",
        "RuggerSybilWalletZ3333333333333333333333333",
    ]

    # Create 3 graduated tokens (with Cabal Alpha using gas=5450) & 3 dead/rug tokens (with Cabal Rugger using gas=5045)
    for idx in range(3):
        _build_synthetic_token_file(
            raw_dir / f"grad_token_{idx}.json",
            token_ca=f"GradTokenCA_{idx:02d}_999999999999999999999999",
            dev_wallet=f"GoodDevWallet_{idx:02d}_1111111111111111111111",
            cabal_wallets=cabal_alpha,
            cabal_gas=5450,
            graduated=True,
        )
        _build_synthetic_token_file(
            raw_dir / f"dead_token_{idx}.json",
            token_ca=f"DeadTokenCA_{idx:02d}_000000000000000000000000",
            dev_wallet=f"RugDevWallet_{idx:02d}_11111111111111111111111",
            cabal_wallets=cabal_rugger,
            cabal_gas=5045,
            graduated=False,
        )

    # 1. Stage 1 ETL & Anti-Leakage Checks
    trades_df = convert_json_dir_to_parquet(raw_dir, pq_dir, files_per_shard=3, max_workers=1)
    assert trades_df.height > 100
    assert "launch_time" not in trades_df.columns, "launch_time must never persist in Parquet!"
    assert "grad_time_label" in trades_df.columns

    # Verify genesis mint is placed at tx_idx == 0 for every token
    mint_rows = trades_df.filter(trades_df["trade_type"] == 8)
    assert mint_rows.height == 6
    assert set(mint_rows["tx_idx"].to_list()) == {0}

    # Verify graduation label separates true pool migration from mid-curve SPL transfers
    import polars as pl
    tok_labels = dict(trades_df.group_by("token_id").agg(pl.col("is_graduated").max()).iter_rows())
    for tid, lbl in tok_labels.items():
        if tid.startswith("GradTokenCA_"):
            assert lbl == 1
        else:
            assert lbl == 0

    feat_df, feat_cols = extract_early_window_features(trades_df)
    assert "launch_time" not in feat_cols
    assert "grad_time_label" not in feat_cols
    assert FORBIDDEN_FEATURE_COLUMNS.isdisjoint(feat_cols)
    assert FORBIDDEN_FEATURE_COLUMNS.isdisjoint(EARLY_WINDOW_FEATURE_COLUMNS)
    assert FORBIDDEN_FEATURE_COLUMNS.isdisjoint(SEQ_RAW_INPUT_COLS)
    assert FORBIDDEN_FEATURE_COLUMNS.isdisjoint(DISCOVERY_FEATURE_COLUMNS)
    assert FORBIDDEN_FEATURE_COLUMNS.isdisjoint(MASTER5_SCHEMA.keys())

    lgb_res = train_lightgbm_early_baseline(trades_df)
    assert lgb_res["n_tokens"] == 6
    assert "launch_time" not in lgb_res["feature_columns"]

    # 2. Master Table 1: Synchronous Non-Default Gas Cabal Clustering
    m1_df = build_master1_cabal_tags(trades_df, output_path=m_dir / "master_1_wallet_cabal_tags.parquet")
    assert m1_df.height >= 7
    wallet_to_cabal = dict(zip(m1_df["wallet"].to_list(), m1_df["cabal_id"].to_list()))
    wallet_to_tag = dict(zip(m1_df["wallet"].to_list(), m1_df["cabal_tag"].to_list()))

    # All 4 Cabal Alpha wallets (gas=5450) MUST share the exact same cabal_id
    alpha_cids = {wallet_to_cabal[w] for w in cabal_alpha}
    assert len(alpha_cids) == 1, f"Expected Cabal Alpha in 1 cluster, got {alpha_cids}"
    assert wallet_to_tag[cabal_alpha[0]] == "STRONG_MM_CABAL"

    # All 3 Rugger wallets (gas=5045) MUST share the exact same cabal_id & be flagged SERIAL_RUGGER
    rugger_cids = {wallet_to_cabal[w] for w in cabal_rugger}
    assert len(rugger_cids) == 1, f"Expected Cabal Rugger in 1 cluster, got {rugger_cids}"
    assert alpha_cids != rugger_cids
    assert wallet_to_tag[cabal_rugger[0]] == "SERIAL_RUGGER"

    # Vanity MEV prefix sssss* MUST NOT enter Master Table 1
    assert not any(w.startswith("sssss") for w in wallet_to_cabal)

    # 3. Master Table 2: Transformer Sequence Fingerprints & 0-100 Purity Score
    m2_df = build_master2_script_purity(
        trades_df,
        master1_df=m1_df,
        output_path=m_dir / "master_2_token_script_purity.parquet",
        epochs=4,
    )
    assert m2_df.height == 6
    for i in range(16):
        assert f"script_emb_{i:02d}" in m2_df.columns
    purities = m2_df["true_turnover_purity_score"].to_list()
    assert all(0.0 <= p <= 100.0 for p in purities)

    # 4. Master Table 3: Dual-Mode (Auto 1-2 Slots & Manual 5-8 Slots) Entry EV Matrix
    m3_df = build_master3_entry_ev_matrix(
        trades_df, output_path=m_dir / "master_3_entry_ev_matrix.parquet"
    )
    assert m3_df.height > 0
    modes_m3 = set(m3_df["exec_mode"].to_list())
    assert "auto_1_2_slots" in modes_m3
    assert "manual_5_8_slots" in modes_m3
    assert all(-100.0 <= v <= 1500.0 for v in m3_df["mean_net_ev_pct"].to_list())
    assert trades_df.filter(trades_df["is_outer_pool"]).height == 3
    assert all(c >= 2 for c in m1_df["co_tokens_max"].to_list())

    # 5. Master Table 4: Dynamic Exit Calibration & Cook Ignition Recipes
    m4_exit, m4_cook = build_master4_all(trades_df, master_tables_dir=m_dir)
    assert m4_exit.height > 0
    assert m4_cook.height == 6
    assert (m_dir / "master_4_exit_calibration.parquet").exists()
    assert (m_dir / "master_4_cook_ignition_recipes.parquet").exists()

    # 5b. Master Table 5: Burner-Dev Rotation Syndicate & Bridge-Wallet Registry + Causal OOS Lookup
    m5_df, m5_wl = build_master5_burner_syndicates(
        trades_df,
        output_parquet_path=m_dir / "master_5_burner_syndicate_registry.parquet",
        watchlist_json_path=pb_dir / "burner_syndicate_watchlist.json",
    )
    assert (m_dir / "master_5_burner_syndicate_registry.parquet").exists()
    assert (pb_dir / "burner_syndicate_watchlist.json").exists()
    assert m5_df.height >= 13
    m5_tag_by_wallet = dict(zip(m5_df["wallet"].to_list(), m5_df["syndicate_tag"].to_list()))
    m5_role_by_wallet = dict(zip(m5_df["wallet"].to_list(), m5_df["wallet_role"].to_list()))
    for aw in cabal_alpha:
        assert m5_role_by_wallet[aw] == "BUNDLER_BRIDGE"
        assert m5_tag_by_wallet[aw] == "CONDITIONAL_WHITELIST_MM_SYNDICATE"
    for rw in cabal_rugger:
        assert m5_role_by_wallet[rw] == "BUNDLER_BRIDGE"
        assert m5_tag_by_wallet[rw] == "BLACKLIST_BURNER_RUG_EMPIRE"

    oos_bridges = compute_oos_burner_empire_bridges_by_token(trades_df)
    for tid_k, bset in oos_bridges.items():
        assert set(cabal_rugger).issubset(bset), f"Expected rugger bridge wallets flagged in OOS for {tid_k}"
        assert set(cabal_alpha).isdisjoint(bset), "High-grad MM bridge wallets must never be blacklisted!"

    # 6. Dual-Mode Playbook Backtester
    pb_res = run_playbook_lab(
        trades_df, master1_df=m1_df, master2_df=m2_df, master5_df=m5_df, output_dir=pb_dir
    )
    rules_path = pb_dir / "auto_bot_rules.json"
    checklist_path = pb_dir / "manual_trader_checklist.md"
    assert rules_path.exists()
    assert checklist_path.exists()

    rules_json = json.loads(rules_path.read_text(encoding="utf-8"))
    assert rules_json["schema_version"] == "2.1.0"
    assert "global_lethal_gates_v2" in rules_json
    assert "blocked_L1b_burner_empire_bridge" in rules_json["global_lethal_gates_v2"]
    assert "unmasked_fresh_burner_devs_prior0" in rules_json["global_lethal_gates_v2"]
    assert "backtest_metrics_auto_1_2_slots" in rules_json["playbook_01_early_absorption"]
    assert "shadow_metrics_manual_5_8_slots" in rules_json["playbook_01_early_absorption"]
    assert "backtest_metrics_auto_1_2_slots" in rules_json["playbook_02_final_sprint"]
    assert "shadow_metrics_manual_5_8_slots" in rules_json["playbook_02_final_sprint"]
    assert pb_res["pb1_grid"][0]["auto_1_2_slots"] is not None
    assert pb_res["pb1_grid"][0]["manual_5_8_slots"] is not None

    # 7. Automated Alpha & Lethal Pattern Discovery Engine
    disc_res = run_alpha_discovery(trades_df, output_dir=pb_dir)
    assert (pb_dir / "discovered_patterns.json").exists()
    assert (pb_dir / "discovery_report.md").exists()
    assert "discovered_alpha_structures" in disc_res
    assert "discovered_lethal_structures" in disc_res
    assert "unsupervised_pool_archetypes" in disc_res
    assert "burner_dev_rotation_syndicates" in disc_res


def test_colab_notebooks_valid_structure() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    expected_notebooks = [
        "notebooks/01_CPU_HighRAM_ETL_and_Baseline.ipynb",
        "notebooks/02_A100_GPU_Master_Tables_Pipeline.ipynb",
        "notebooks/03_Inner_Pool_Playbook_Lab.ipynb",
    ]
    for rel_path in expected_notebooks:
        nb_path = repo_root / rel_path
        assert nb_path.exists(), f"Missing Colab notebook: {rel_path}"
        nb = nbformat.read(nb_path, as_version=4)
        assert len(nb.cells) >= 4, f"Notebook {rel_path} has too few cells"
        code_cells = [c.source for c in nb.cells if c.cell_type == "code"]
        assert code_cells, f"Notebook {rel_path} has no code cells"
        first_code = code_cells[0]
        assert "drive.mount" in first_code, f"First code cell in {rel_path} must mount Google Drive"
        assert "git clone" in first_code and "git" in first_code and "pull" in first_code, (
            f"First code cell in {rel_path} must include git clone / pull sync logic"
        )

    # Zero-popup unattended overnight notebook must use pure official Google Drive API v3
    nb00_path = repo_root / "notebooks/00_All_In_One_Unattended_Pipeline.ipynb"
    assert nb00_path.exists(), "Missing 0-popup unattended Colab notebook"
    nb00 = nbformat.read(nb00_path, as_version=4)
    nb00_code = "\n".join(c.source for c in nb00.cells if c.cell_type == "code")
    assert "drive.mount" not in nb00_code, "Unattended notebook must not call interactive drive.mount"
    assert "rclone" not in nb00_code.lower(), "Unattended notebook must not reference rclone"
    assert "curl " not in nb00_code.lower(), "Unattended notebook must not run curl|bash"
    assert "DriveSyncClient" in nb00_code and "run_full_pipeline" in nb00_code


def test_headless_run_all_end_to_end(tmp_path: Path) -> None:
    from src.run_all import run_full_pipeline

    raw_dir = tmp_path / "raw_inbox"
    raw_dir.mkdir(parents=True)
    cabal_alpha = [f"CabalAlphaWallet_{i:02d}111111111111111111111" for i in range(3)]
    for idx in range(4):
        _build_synthetic_token_file(
            raw_dir / f"tok_{idx}.json",
            token_ca=f"TokenHeadless{idx}11111111111111111111111111",
            dev_wallet=f"DevHeadless{idx}111111111111111111111111111",
            cabal_wallets=cabal_alpha,
            cabal_gas=5450,
            graduated=(idx < 2),
        )

    out_root = tmp_path / "work_root"
    manifest = run_full_pipeline(data_root=out_root, raw_input=raw_dir, epochs=2, run_id="smoke_test")
    assert manifest["status"] == "SUCCESS"
    assert manifest["dataset"]["unique_tokens"] == 4
    pb_dir = out_root / "playbook_outputs"
    assert (out_root / "master_tables" / "master_5_burner_syndicate_registry.parquet").exists()
    assert (pb_dir / "burner_syndicate_watchlist.json").exists()
    assert "master5" in manifest
    assert (pb_dir / "overnight_summary.md").exists()
    assert (pb_dir / "run_manifest.json").exists()
    assert (pb_dir / "discovered_patterns.json").exists()
    assert (pb_dir / "discovery_report.md").exists()
    assert (pb_dir / "stage01_etl_and_lgbm_baseline.png").exists()
    assert (pb_dir / "solana_inner_pool_quant_dashboard.png").exists()


def test_multi_token_query_result_streaming_etl(tmp_path: Path) -> None:
    raw_dir = tmp_path / "multi_raw"
    raw_dir.mkdir(parents=True)
    out_dir = tmp_path / "multi_parquet"

    row_a1 = _make_row("8", 500_000, 1_796_494_000, 0, 1_000_000_000_000_000, 10000, "DevA1111111111111111", "0x0", "TokA1111pump")
    row_a1["token_address"] = "TokA1111pump"
    row_a1["launch_datetime"] = "2026-12-6, 02:30"
    row_a2 = _make_row("1", 500_001, 1_796_494_002, 2_000_000_000, 50_000_000_000_000, 5450, "BuyerA111111111111")
    row_a2["token_address"] = "TokA1111pump"
    row_a2["launch_datetime"] = ""

    row_b1 = _make_row("1", 500_002, 1_796_494_004, 1_500_000_000, 40_000_000_000_000, 7121, "BuyerB111111111111", launch_time=None)
    row_b1["token_address"] = "TokB2222pump"
    row_b1["launch_datetime"] = ""

    # Contamination rows that MUST be filtered out: non-pump token + old outer-pool AMM pump token (p0 = 5.0 SOL/M)
    row_non_pump = _make_row("1", 500_003, 1_796_494_005, 500_000_000_000, 10_000_000_000, 5000, "WhaleJupSOL1111")
    row_non_pump["token_address"] = "jupSoLaHXQiZZTSfEWMTRRgpnyFm8f6sZdosWBjx93v"
    row_old_amm = _make_row("1", 500_004, 1_796_494_006, 5_000_000_000, 1_000_000_000_000, 5000, "OuterTrader1111")
    row_old_amm["token_address"] = "OldGraduatedOuterPoolpump"

    # Write as line-delimited JSON array split across 2 files with an overlapping duplicate row
    (raw_dir / "query_result_part1.json").write_text(
        "[\n" + json.dumps(row_a2) + ",\n" + json.dumps(row_a1) + ",\n" + json.dumps(row_non_pump) + "\n]\n",
        encoding="utf-8",
    )
    (raw_dir / "query_result_part2.json").write_text(
        "[\n" + json.dumps(row_b1) + ",\n" + json.dumps(row_a2) + ",\n" + json.dumps(row_old_amm) + "\n]\n",
        encoding="utf-8",
    )

    df = convert_json_dir_to_parquet(raw_dir, out_dir)
    assert "launch_time" not in df.columns
    assert "launch_datetime" not in df.columns
    assert df["token_id"].n_unique() == 2
    # Duplicate row_a2 across part1 and part2 must be deduplicated -> 3 unique rows total
    assert df.height == 3
    tok_a = df.filter(df["token_id"] == "TokA1111pump").sort("tx_idx")
    assert tok_a["trade_type"].to_list() == [8, 1]
    assert tok_a["has_genesis_mint"][0] is True
