"""Global constants, precision rules, MEV/Gas filters, latency configs, and storage paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import FrozenSet, Tuple

# ==============================================================================
# 1. On-Chain Precision & Bonding Curve Constants
# ==============================================================================
LAMPORTS_PER_SOL: float = 1_000_000_000.0  # 10^9 lamports per SOL
TOKEN_DECIMALS_FACTOR: float = 1_000_000.0  # 10^6 raw units per UI token
STANDARD_MINT_SUPPLY_UI: float = 1_000_000_000.0  # 1 Billion standard Pump.fun supply

# Pump.fun constant-product curve reference parameters
PUMPFUN_VIRTUAL_SOL_INIT: float = 30.0
PUMPFUN_VIRTUAL_TOKENS_INIT_M: float = 1_073.0  # in Millions of UI tokens
PUMPFUN_REAL_CURVE_TOKENS_M: float = 793.1      # ~793.1M UI tokens sold on curve
GRADUATION_SOL_BENCHMARK: float = 85.0          # ~85 SOL net inflow for 100% graduation
PUMPFUN_SWAP_FEE_RATE: float = 0.01             # ~1% protocol swap fee on SOL leg

# Pure Pump.fun Inner-Pool Ingestion Guards (purges non-Pump tokens & old outer-pool AMM tokens)
PUMPFUN_ADDRESS_SUFFIX: str = "pump"
PUMPFUN_MIN_MINT_SUPPLY_UI: float = 900_000_000.0
PUMPFUN_MAX_MINT_SUPPLY_UI: float = 1_100_000_000.0
PUMPFUN_INNER_MIN_PRICE_SOL_PER_M: float = 0.020   # theoretical curve floor ~0.0279 SOL/M
PUMPFUN_INNER_MAX_PRICE_SOL_PER_M: float = 0.550   # theoretical graduation ceiling ~0.41 SOL/M
PUMPFUN_MAX_SINGLE_SWAP_SOL: float = 120.0         # rejects non-SOL/USDC decimal-mismatched rows

# Trade Type Enum Definitions
TRADE_TYPE_BUY: int = 1
TRADE_TYPE_SELL: int = 2
TRADE_TYPE_GRAD_OR_TRANSFER: int = 3
TRADE_TYPE_MINT: int = 8

# Migration recognition thresholds (distinguishing pool graduation from SPL transfers)
MIGRATION_MIN_TOKENS_UI: float = 50_000_000.0  # >=50M UI tokens moved from curve PDA to AMM
KNOWN_MIGRATION_AUTHORITIES: FrozenSet[str] = frozenset(
    {
        "9C4nRvhhVquCKATjDCx5FKvNS9PNgNqgyWy9AcoDjYv5",
        "39azUYFWPz3VHgKCf3VChUwbpURdCHRxjWVowf5jUJjg",
    }
)
KNOWN_NON_MIGRATION_RECEIVERS: FrozenSet[str] = frozenset(
    {
        "0x0",
        "1nc1nerator11111111111111111111111111111111",
        "8psNvWTrdNTiVRNzAgsou9kETXNJm2SXZyaKuJraVRtf",
    }
)

# ==============================================================================
# 2. Vanity MEV Sandwich Prefixes & Default Gas Filter Table (Spec 3.1)
# ==============================================================================
VANITY_MEV_PREFIXES: Tuple[str, ...] = (
    "sssss",
    "nnn",
    "cash",
    "BLACK",
    "Brrrr",
    "6666",
    "8888",
    "9999",
    "haqq",
)

DEFAULT_GAS_LAMPORTS: FrozenSet[int] = frozenset(
    {
        5000,
        9000,
        10000,
        15000,
        20000,
        25000,
        105000,
        155000,
        305000,
        505000,
        555000,
        1005000,
        3005000,
        5005000,
    }
)

# Minimum swap size to update market price (prevents 1-2 atomic-unit residual dust spikes)
MIN_PRICE_UPDATE_SOL: float = 0.001
MIN_PRICE_UPDATE_TOKENS_UI: float = 100.0
MAX_INNER_RETURN_CLIP_PCT: float = 1500.0


def is_default_or_preset_gas(gas_lamports: int) -> bool:
    """Return True if gas matches default base fees or round 5,000-lamport trading terminal presets."""
    if gas_lamports <= 5000 or gas_lamports in DEFAULT_GAS_LAMPORTS:
        return True
    # Trading terminals (GMGN/BullX/Photon/Axiom) add round priority/Jito tips in multiples of 5,000 lamports
    if gas_lamports % 5000 == 0 or (gas_lamports - 5000) % 5000 == 0:
        return True
    return False

# ==============================================================================
# 3. Dual-Mode Execution Latency & Slippage Calibration Parameters (Spec 3.3)
# ==============================================================================
# Auto-Bot mode: 1-2 slots delay OR at least +3 subsequent trades
AUTO_BOT_SLOT_DELAY_RANGE: Tuple[int, int] = (1, 2)
AUTO_BOT_MIN_TRADE_OFFSET: int = 3

# Manual Trader mode: 5-8 slots human chart-reading + signing latency (~2-3.2s)
MANUAL_TRADER_SLOT_DELAY_RANGE: Tuple[int, int] = (5, 8)

# ==============================================================================
# 4. Anti-Leakage Redline Registry (Spec Section 2)
# ==============================================================================
FORBIDDEN_FEATURE_COLUMNS: FrozenSet[str] = frozenset(
    {
        "launch_time",
        "launch_datetime",
        "grad_time_label",
        "is_graduated",
        "grad_slot",
        "grad_tx_idx",
        "future_max_price",
        "future_final_price",
    }
)


def is_vanity_mev_wallet(address: str | None) -> bool:
    """Return True if wallet matches known vanity MEV / sandwich bot prefixes."""
    if not address:
        return False
    return address.startswith(VANITY_MEV_PREFIXES)


def assert_no_leakage_columns(columns: list[str] | Tuple[str, ...]) -> None:
    """Raise ValueError immediately if any forbidden future/label column leaks into features."""
    leaked = FORBIDDEN_FEATURE_COLUMNS.intersection(columns)
    if leaked:
        raise ValueError(
            f"[CRITICAL ANTI-LEAKAGE VIOLATION] Forbidden columns found in feature matrix: {sorted(leaked)}"
        )


# ==============================================================================
# 5. Unified Cloud (Colab + Google Drive) & Local Storage Path Configuration
# ==============================================================================
COLAB_DRIVE_DEFAULT_ROOT = Path("/content/drive/MyDrive/sol_meme_data")
COLAB_NVME_RAW_JSON_DIR = Path("/content/raw_json")


@dataclass(frozen=True)
class StoragePaths:
    """Standardized directory layout across Colab Google Drive and local runs."""

    base_dir: Path
    raw_archive_path: Path
    local_nvme_json_dir: Path
    parquet_clean_dir: Path
    master_tables_dir: Path
    playbook_outputs_dir: Path

    @classmethod
    def resolve(cls, base_dir: str | Path | None = None, raw_json_dir: str | Path | None = None) -> "StoragePaths":
        if base_dir is not None:
            root = Path(base_dir)
        elif Path("/content/drive/MyDrive").exists():
            root = COLAB_DRIVE_DEFAULT_ROOT
        else:
            env_root = os.environ.get("SOL_MEME_DATA_ROOT")
            root = Path(env_root) if env_root else Path.cwd() / "data" / "sol_meme_data"

        nvme_dir = Path(raw_json_dir) if raw_json_dir is not None else (
            COLAB_NVME_RAW_JSON_DIR if Path("/content").exists() else root / "raw_json"
        )

        return cls(
            base_dir=root,
            raw_archive_path=root / "raw_trades.zip",
            local_nvme_json_dir=nvme_dir,
            parquet_clean_dir=root / "parquet_clean",
            master_tables_dir=root / "master_tables",
            playbook_outputs_dir=root / "playbook_outputs",
        )

    def ensure_dirs(self) -> None:
        self.parquet_clean_dir.mkdir(parents=True, exist_ok=True)
        self.master_tables_dir.mkdir(parents=True, exist_ok=True)
        self.playbook_outputs_dir.mkdir(parents=True, exist_ok=True)
