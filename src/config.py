"""Global constants, precision rules, MEV/Gas filters, latency configs, and storage paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Tuple

# ==============================================================================
# 1. On-Chain Precision & Bonding Curve Constants (Solana Default + Multi-Chain)
# ==============================================================================
LAMPORTS_PER_SOL: float = 1_000_000_000.0  # 10^9 lamports per SOL
TOKEN_DECIMALS_FACTOR: float = 1_000_000.0  # 10^6 raw units per UI token
STANDARD_MINT_SUPPLY_UI: float = 1_000_000_000.0  # 1 Billion standard launchpad supply

# BSC (EVM) 18-decimal precision & multi-launchpad constants
WEI_PER_BNB: float = 1_000_000_000_000_000_000.0  # 10^18 wei per BNB
BSC_TOKEN_DECIMALS_FACTOR: float = 1_000_000_000_000_000_000.0  # 10^18 raw units per ERC-20 UI token
BSC_VIRTUAL_BNB_INIT: float = 4.5
BSC_GRADUATION_BNB_BENCHMARK: float = 18.0       # Standard Four.meme / Flap ~18 BNB bonding curve
BSC_FLAP_SMALL_GRAD_BNB: float = 6.3             # Flap.sh micro bonding curve (~6.17 BNB net LP)
BSC_FOUR_LARGE_GRAD_BNB: float = 24.0            # Legacy Four.meme 24 BNB curve
BSC_SWAP_FEE_RATE: float = 0.01                  # ~1% protocol swap fee on inner bonding curve
BSC_INNER_MIN_PRICE_BNB_PER_M: float = 0.0005    # Covers 6 BNB Flap (~0.0014) & 18 BNB Four (~0.0045)
BSC_INNER_MAX_PRICE_BNB_PER_M: float = 0.350     # Excludes already-graduated PancakeSwap & USD-quoted pools
BSC_MAX_SINGLE_SWAP_BNB: float = 30.0            # Rejects outer AMM whale swaps & USD/decimal-mismatched rows
BSC_GRAD_MIN_TOKENS_UI: float = 50_000_000.0     # ~200M UI tokens migrated on graduation (trade_type == 5)
BSC_GRAD_MAX_TOKENS_UI: float = 400_000_000.0
BSC_GRAD_MIN_BNB: float = 3.0                    # Filters dust LP adds (e.g. 0.008 BNB) while keeping 6.17 & 17.64 BNB
BSC_GRAD_MAX_BNB: float = 30.0                   # Rejects 10,000+ USDT pools & 40-50 BNB direct PancakeSwap launches

# Known BSC Inner-Pool Launchpad Suffixes & Contracts
BSC_FOUR_MEME_SUFFIXES: Tuple[str, ...] = ("4444", "ffff")
BSC_FLAP_SUFFIXES: Tuple[str, ...] = ("7777", "8888")
BSC_KNOWN_LAUNCHPAD_SUFFIXES: Tuple[str, ...] = BSC_FOUR_MEME_SUFFIXES + BSC_FLAP_SUFFIXES

BSC_FOUR_MEME_CONTRACTS: FrozenSet[str] = frozenset(
    {
        "0x5c952063c7fc8610ffdb798152d69f0b9550762b",  # Four.meme TokenManager2
        "0xec4549cadce5da21df6e6422d448034b5233bfbc",  # Four.meme TokenManager1
    }
)
BSC_FLAP_CONTRACTS: FrozenSet[str] = frozenset(
    {
        "0xe2ce6ab80874fa9fa2aae65d277dd6b8e65c9de0",  # Flap.sh Portal
    }
)
BSC_KNOWN_LAUNCHPAD_CONTRACTS: FrozenSet[str] = BSC_FOUR_MEME_CONTRACTS | BSC_FLAP_CONTRACTS

BSC_ZERO_AND_DEAD_ADDRESSES: FrozenSet[str] = frozenset(
    {
        "0x0",
        "0x0000000000000000000000000000000000000000",
        "0x000000000000000000000000000000000000dead",
        "0x0000000000000000000000000000000000000001",
    }
)

# Major BSC blue-chip / stablecoin contracts to purge immediately during streaming ETL
BSC_EXCLUDED_BLUECHIP_TOKENS: FrozenSet[str] = frozenset(
    {
        "0x55d398326f99059ff775485246999027b3197955",  # BSC-USD (USDT)
        "0x8ac76a51cc950d9822d68b83fe1ad97b32cd580d",  # USDC
        "0xbb4cdb9cbd36b01bd1cbaebf2de08d9173bc095c",  # WBNB
        "0xe9e7cea3dedca5984780bafc599bd69add087d56",  # BUSD
        "0xc5f0f7b66764f6ec8c8dff7ba683102295e16409",  # FDUSD
        "0x8d0d000ee44948fc98c9b98a4fa4921476f08b0d",  # USD1
        "0x7130d2a12b9bcbfae4f2634d864a1ee1ce3ead9c",  # BTCB
        "0x2170ed0880ac9a755fd29b2688956bd959f933f8",  # WETH
        "0x0e09fabb73bd3ade0a17ecc321fd13a19e81ce82",  # CAKE
        "0xbf5140a22578168fd562dccf235e5d43a02ce9b1",  # UNI
        "0x1af3f329e8be154074d8769d1ffa4ee058b1dbc3",  # DAI
    }
)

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
TRADE_TYPE_ADD_LIQ: int = 5       # BSC graduation / PancakeSwap add liquidity migration
TRADE_TYPE_REMOVE_LIQ: int = 6    # BSC remove liquidity
TRADE_TYPE_BURN: int = 7          # Token burn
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


def is_default_or_preset_gas(gas_lamports: int, chain: str = "sol") -> bool:
    """Return True if gas matches default base fees or terminal presets (chain-aware)."""
    if chain.lower() == "bsc":
        # On BSC, `gas` is total EVM tx fee in wei (gas_used * gas_price), always a multiple of Gwei/5000.
        # Only zero/missing gas traces are excluded; identical exact wei fees in the same 0.5s block
        # across distinct wallets indicate identical script/bundler contract execution.
        return gas_lamports <= 0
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


def is_vanity_mev_wallet(address: str | None, chain: str = "sol") -> bool:
    """Return True if wallet matches known vanity MEV / sandwich bot patterns."""
    if not address:
        return False
    if chain.lower() == "bsc":
        addr = address.lower()
        if addr in BSC_ZERO_AND_DEAD_ADDRESSES or addr in BSC_KNOWN_LAUNCHPAD_CONTRACTS:
            return False
        # EVM gas-golfing MEV sandwich/arb contracts commonly mine >=6 leading or trailing zero nibbles
        if addr.startswith("0x000000") or addr.endswith("000000") or addr.startswith("0xffffff"):
            return True
        return False
    return address.startswith(VANITY_MEV_PREFIXES)


def classify_bsc_launchpad(
    token_address: str,
    mint_receivers: FrozenSet[str] | set[str] | Tuple[str, ...] = (),
    callers: FrozenSet[str] | set[str] | Tuple[str, ...] = (),
) -> str:
    """Classify a BSC inner-pool token by launchpad (`four_meme`, `flap`, or `other_bsc_launchpad`)."""
    ta = (token_address or "").lower()
    rcv_l = {str(x).lower() for x in mint_receivers if x}
    cal_l = {str(x).lower() for x in callers if x}
    if ta.endswith(BSC_FOUR_MEME_SUFFIXES) or (rcv_l & BSC_FOUR_MEME_CONTRACTS) or (cal_l & BSC_FOUR_MEME_CONTRACTS):
        return "four_meme"
    if ta.endswith(BSC_FLAP_SUFFIXES) or (rcv_l & BSC_FLAP_CONTRACTS) or (cal_l & BSC_FLAP_CONTRACTS):
        return "flap"
    return "other_bsc_launchpad"


def assert_no_leakage_columns(columns: list[str] | Tuple[str, ...]) -> None:
    """Raise ValueError immediately if any forbidden future/label column leaks into features."""
    leaked = FORBIDDEN_FEATURE_COLUMNS.intersection(columns)
    if leaked:
        raise ValueError(
            f"[CRITICAL ANTI-LEAKAGE VIOLATION] Forbidden columns found in feature matrix: {sorted(leaked)}"
        )


# ==============================================================================
# 4b. Multi-Chain Profile Registry (`sol` vs `bsc`)
# ==============================================================================
@dataclass(frozen=True)
class ChainConfig:
    """Chain-specific precision, bonding curve, latency, and native-coin threshold profile."""

    chain: str
    chain_display_name: str
    coin_symbol: str
    coin_decimals_factor: float
    token_decimals_factor: float
    standard_mint_supply_ui: float
    virtual_coin_init: float
    virtual_tokens_init_m: float
    graduation_coin_benchmark: float
    swap_fee_rate: float
    min_mint_supply_ui: float
    max_mint_supply_ui: float
    inner_min_price_coin_per_m: float
    inner_max_price_coin_per_m: float
    default_open_price_coin_per_m: float
    max_single_swap_coin: float
    min_price_update_coin: float
    min_price_update_tokens_ui: float
    auto_bot_slot_delay_range: Tuple[int, int]
    auto_bot_min_trade_offset: int
    manual_trader_slot_delay_range: Tuple[int, int]
    min_gas_for_cabal: int
    gas_log_norm_divisor: float
    insider_min_buy_coin: float
    insider_min_sell_coin: float
    insider_first_sell_min_coin: float
    s01_bundler_min_buy_coin: float
    rugger_min_buy_coin: float
    bump_bot_max_coin: float
    cook_denom_min_coin: float
    blacklist_net_profit_coin: float
    outer_min_swap_coin: float
    pb1_net10_min_coin: float
    pb2_net10_grid: Tuple[float, ...]
    pb3_net10_grid: Tuple[float, ...]
    discovery_net10_thresholds: Tuple[float, float]
    discovery_surge_net10_coin: float
    default_drive_folder: str
    dashboard_filename: str


CHAIN_CONFIGS: Dict[str, ChainConfig] = {
    "sol": ChainConfig(
        chain="sol",
        chain_display_name="Solana (Pure Pump.fun)",
        coin_symbol="SOL",
        coin_decimals_factor=LAMPORTS_PER_SOL,
        token_decimals_factor=TOKEN_DECIMALS_FACTOR,
        standard_mint_supply_ui=STANDARD_MINT_SUPPLY_UI,
        virtual_coin_init=PUMPFUN_VIRTUAL_SOL_INIT,
        virtual_tokens_init_m=PUMPFUN_VIRTUAL_TOKENS_INIT_M,
        graduation_coin_benchmark=GRADUATION_SOL_BENCHMARK,
        swap_fee_rate=PUMPFUN_SWAP_FEE_RATE,
        min_mint_supply_ui=PUMPFUN_MIN_MINT_SUPPLY_UI,
        max_mint_supply_ui=PUMPFUN_MAX_MINT_SUPPLY_UI,
        inner_min_price_coin_per_m=PUMPFUN_INNER_MIN_PRICE_SOL_PER_M,
        inner_max_price_coin_per_m=PUMPFUN_INNER_MAX_PRICE_SOL_PER_M,
        default_open_price_coin_per_m=0.028,
        max_single_swap_coin=PUMPFUN_MAX_SINGLE_SWAP_SOL,
        min_price_update_coin=MIN_PRICE_UPDATE_SOL,
        min_price_update_tokens_ui=MIN_PRICE_UPDATE_TOKENS_UI,
        auto_bot_slot_delay_range=AUTO_BOT_SLOT_DELAY_RANGE,
        auto_bot_min_trade_offset=AUTO_BOT_MIN_TRADE_OFFSET,
        manual_trader_slot_delay_range=MANUAL_TRADER_SLOT_DELAY_RANGE,
        min_gas_for_cabal=5000,
        gas_log_norm_divisor=10.0,
        insider_min_buy_coin=0.15,
        insider_min_sell_coin=0.25,
        insider_first_sell_min_coin=0.30,
        s01_bundler_min_buy_coin=0.10,
        rugger_min_buy_coin=0.20,
        bump_bot_max_coin=0.25,
        cook_denom_min_coin=0.50,
        blacklist_net_profit_coin=2.0,
        outer_min_swap_coin=0.01,
        pb1_net10_min_coin=2.5,
        pb2_net10_grid=(3.0, 4.0, 5.0),
        pb3_net10_grid=(3.0, 4.5, 6.0),
        discovery_net10_thresholds=(3.0, 4.0),
        discovery_surge_net10_coin=2.5,
        default_drive_folder="sol_meme_data",
        dashboard_filename="solana_inner_pool_quant_dashboard.png",
    ),
    "bsc": ChainConfig(
        chain="bsc",
        chain_display_name="BSC (All Inner-Pool Launchpads: Four.meme / Flap / Others)",
        coin_symbol="BNB",
        coin_decimals_factor=WEI_PER_BNB,
        token_decimals_factor=BSC_TOKEN_DECIMALS_FACTOR,
        standard_mint_supply_ui=STANDARD_MINT_SUPPLY_UI,
        virtual_coin_init=BSC_VIRTUAL_BNB_INIT,
        virtual_tokens_init_m=PUMPFUN_VIRTUAL_TOKENS_INIT_M,
        graduation_coin_benchmark=BSC_GRADUATION_BNB_BENCHMARK,
        swap_fee_rate=BSC_SWAP_FEE_RATE,
        min_mint_supply_ui=PUMPFUN_MIN_MINT_SUPPLY_UI,
        max_mint_supply_ui=PUMPFUN_MAX_MINT_SUPPLY_UI,
        inner_min_price_coin_per_m=BSC_INNER_MIN_PRICE_BNB_PER_M,
        inner_max_price_coin_per_m=BSC_INNER_MAX_PRICE_BNB_PER_M,
        default_open_price_coin_per_m=0.0045,
        max_single_swap_coin=BSC_MAX_SINGLE_SWAP_BNB,
        min_price_update_coin=0.0002,
        min_price_update_tokens_ui=MIN_PRICE_UPDATE_TOKENS_UI,
        auto_bot_slot_delay_range=(1, 2),      # 0.5-1.0s at 0.5s/block BSC cadence
        auto_bot_min_trade_offset=3,
        manual_trader_slot_delay_range=(4, 7), # 2.0-3.5s human latency at 0.5s/block
        min_gas_for_cabal=1,                   # Wei-level non-zero gas fee
        gas_log_norm_divisor=35.0,             # log1p(1e14) ~ 32.2 -> ~0.92 matching SOL [0.9..1.4]
        insider_min_buy_coin=0.03,
        insider_min_sell_coin=0.05,
        insider_first_sell_min_coin=0.06,
        s01_bundler_min_buy_coin=0.02,
        rugger_min_buy_coin=0.04,
        bump_bot_max_coin=0.05,
        cook_denom_min_coin=0.10,
        blacklist_net_profit_coin=0.40,
        outer_min_swap_coin=0.002,
        pb1_net10_min_coin=0.50,
        pb2_net10_grid=(0.6, 0.9, 1.2),
        pb3_net10_grid=(0.6, 1.0, 1.5),
        discovery_net10_thresholds=(0.6, 1.0),
        discovery_surge_net10_coin=0.50,
        default_drive_folder="bsc_meme_data",
        dashboard_filename="bsc_inner_pool_quant_dashboard.png",
    ),
}


def get_chain_config(chain: str = "sol") -> ChainConfig:
    """Return validated ChainConfig for 'sol' or 'bsc'."""
    key = (chain or "sol").strip().lower()
    if key not in CHAIN_CONFIGS:
        raise ValueError(f"Unsupported chain '{chain}'. Supported chains: {sorted(CHAIN_CONFIGS)}")
    return CHAIN_CONFIGS[key]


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
    def resolve(
        cls,
        base_dir: str | Path | None = None,
        raw_json_dir: str | Path | None = None,
        chain: str = "sol",
    ) -> "StoragePaths":
        cfg = get_chain_config(chain)
        if base_dir is not None:
            root = Path(base_dir)
        elif Path("/content/drive/MyDrive").exists():
            root = Path("/content/drive/MyDrive") / cfg.default_drive_folder
        else:
            env_key = "BSC_MEME_DATA_ROOT" if cfg.chain == "bsc" else "SOL_MEME_DATA_ROOT"
            env_root = os.environ.get(env_key)
            root = Path(env_root) if env_root else Path.cwd() / "data" / cfg.default_drive_folder

        nvme_dir = Path(raw_json_dir) if raw_json_dir is not None else (
            (Path("/content") / f"raw_json_{cfg.chain}" if cfg.chain != "sol" else COLAB_NVME_RAW_JSON_DIR)
            if Path("/content").exists()
            else root / "raw_json"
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
