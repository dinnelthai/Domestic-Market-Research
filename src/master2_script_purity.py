"""Master Table 2: PyTorch ScriptFingerprintTransformer & 0-100 True Turnover Purity Score."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if sys.platform == "darwin":
    torch.set_num_threads(1)

from src.config import TRADE_TYPE_BUY, TRADE_TYPE_SELL, assert_no_leakage_columns, get_chain_config

SEQ_MAX_LEN: int = 128
SEQ_FEAT_DIM: int = 5
EMBEDDING_DIM: int = 16

SEQ_RAW_INPUT_COLS: Tuple[str, ...] = (
    "trade_type",
    "sol_amount",
    "slot_delta",
    "gas_lamports",
    "is_mev_bot",
)


class ScriptFingerprintTransformer(nn.Module):
    """Lightweight Transformer sequence encoder over the first 128 inner-pool swaps."""

    def __init__(
        self,
        in_features: int = SEQ_FEAT_DIM,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        emb_dim: int = EMBEDDING_DIM,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_features, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_MAX_LEN, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.bottleneck = nn.Sequential(
            nn.Linear(d_model, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.Tanh(),
        )
        self.cls_head = nn.Linear(emb_dim, 1)
        self.recon_head = nn.Linear(emb_dim, in_features)

    def encode(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode padded sequence [B, L, 5] with valid mask [B, L] (True = valid token)."""
        B, L, _ = x.shape
        h = self.input_proj(x) + self.pos_emb[:, :L, :]
        pad_mask = ~mask
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        weights = mask.unsqueeze(-1).float()
        pooled = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.bottleneck(pooled)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encode(x, mask)
        logit = self.cls_head(emb).squeeze(-1)
        recon = self.recon_head(emb)
        return emb, logit, recon


def _build_sequence_tensors(
    swaps_df: pl.DataFrame,
    max_len: int = SEQ_MAX_LEN,
    gas_log_norm_divisor: float = 10.0,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Construct [N, max_len, 5] tensor strictly from causal opening swaps."""
    assert_no_leakage_columns(list(SEQ_RAW_INPUT_COLS))

    grouped = swaps_df.sort(["token_id", "tx_idx"]).with_columns(
        pl.int_range(0, pl.len()).over("token_id").alias("_rn")
    ).filter(pl.col("_rn") < max_len)

    token_ids: List[str] = []
    labels: List[float] = []
    parts = grouped.partition_by("token_id", maintain_order=True)
    n_tokens = len(parts)

    x_arr = np.zeros((n_tokens, max_len, SEQ_FEAT_DIM), dtype=np.float32)
    m_arr = np.zeros((n_tokens, max_len), dtype=bool)

    for idx, part in enumerate(parts):
        tid = str(part["token_id"][0])
        token_ids.append(tid)
        labels.append(float(part["is_graduated"][0]))
        L = min(max_len, part.height)

        tt = part["trade_type"].to_numpy()[:L]
        sol = part["sol_amount"].to_numpy()[:L]
        sdelta = part["slot_delta"].to_numpy()[:L]
        gas = part["gas_lamports"].to_numpy()[:L]
        mev = part["is_mev_bot"].to_numpy()[:L]

        direction = np.where(tt == TRADE_TYPE_BUY, 1.0, -1.0).astype(np.float32)
        x_arr[idx, :L, 0] = direction
        x_arr[idx, :L, 1] = np.log1p(np.maximum(0.0, sol)).astype(np.float32)
        x_arr[idx, :L, 2] = np.log1p(np.maximum(0.0, sdelta)).astype(np.float32)
        x_arr[idx, :L, 3] = (np.log1p(np.maximum(0.0, gas)) / gas_log_norm_divisor).astype(np.float32)
        x_arr[idx, :L, 4] = mev.astype(np.float32)
        m_arr[idx, :L] = True

    return token_ids, x_arr, m_arr, np.array(labels, dtype=np.float32)


def _np_to_tensor(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    try:
        return torch.from_numpy(arr).to(dtype=dtype)
    except RuntimeError:
        return torch.tensor(arr.tolist(), dtype=dtype)


def _fit_single_encoder(
    x_tr: np.ndarray,
    m_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[ScriptFingerprintTransformer, bool]:
    model = ScriptFingerprintTransformer().to(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    x_t = _np_to_tensor(x_tr, torch.float32)
    m_t = _np_to_tensor(m_tr, torch.bool)
    y_t = _np_to_tensor(y_tr, torch.float32)

    dataset = TensorDataset(x_t, m_t, y_t)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, max(1, len(x_tr))),
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )

    n_pos = float((y_tr > 0.5).sum())
    n_neg = float((y_tr <= 0.5).sum())
    has_two_classes = n_pos > 0 and n_neg > 0

    pos_weight = torch.tensor([max(0.2, min(10.0, n_neg / max(1.0, n_pos)))], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    mse = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    use_amp_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model.train()
    for _ in range(max(1, epochs)):
        for bx, bm, by in loader:
            bx = bx.to(device, non_blocking=True)
            bm = bm.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp_bf16):
                _, logits, recon = model(bx, bm)
                weights = bm.unsqueeze(-1).float()
                seq_mean_target = (bx * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
                loss_recon = mse(recon, seq_mean_target)
                loss = (bce(logits, by) + 0.25 * loss_recon) if has_two_classes else loss_recon
            loss.backward()
            optimizer.step()

    model.eval()
    return model, has_two_classes


def _train_and_extract_embeddings(
    x_arr: np.ndarray,
    m_arr: np.ndarray,
    y_arr: np.ndarray,
    epochs: int = 25,
    batch_size: int = 64,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract aligned 16D embeddings and strictly Out-of-Fold (OOF) graduation probabilities."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eff_batch_size = max(batch_size, 512) if device.type == "cuda" else batch_size
    n_samples = len(x_arr)
    y_int = (y_arr > 0.5).astype(np.int64)
    n_pos = int((y_int == 1).sum())
    n_neg = int((y_int == 0).sum())

    # 1. Out-of-Fold probability estimation to prevent in-sample memorization
    oof_probs = np.full(n_samples, float(y_arr.mean()) if n_samples > 0 else 0.5, dtype=np.float32)
    if n_samples >= 4 and n_pos >= 2 and n_neg >= 2:
        from sklearn.model_selection import StratifiedKFold

        n_splits = min(5, n_pos, n_neg)
        skf = StratifiedKFold(n_splits=max(2, n_splits), shuffle=True, random_state=seed)
        oof_epochs = max(4, epochs // 2)
        for tr_idx, va_idx in skf.split(x_arr, y_int):
            fold_model, fold_two_cls = _fit_single_encoder(
                x_arr[tr_idx], m_arr[tr_idx], y_arr[tr_idx], epochs=oof_epochs, batch_size=eff_batch_size, device=device
            )
            if fold_two_cls:
                val_ds = TensorDataset(
                    _np_to_tensor(x_arr[va_idx], torch.float32),
                    _np_to_tensor(m_arr[va_idx], torch.bool),
                )
                val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
                fold_preds: List[float] = []
                with torch.no_grad():
                    for vx, vm in val_loader:
                        vx = vx.to(device)
                        vm = vm.to(device)
                        _, vlogits, _ = fold_model(vx, vm)
                        fold_preds.extend(torch.sigmoid(vlogits).cpu().tolist())
                oof_probs[va_idx] = np.asarray(fold_preds, dtype=np.float32)

    # 2. Fit unified encoder for consistent 16D embedding coordinate space
    full_model, _ = _fit_single_encoder(x_arr, m_arr, y_arr, epochs=epochs, batch_size=eff_batch_size, device=device)
    embs: List[np.ndarray] = []
    infer_ds = TensorDataset(_np_to_tensor(x_arr, torch.float32), _np_to_tensor(m_arr, torch.bool))
    infer_loader = DataLoader(infer_ds, batch_size=256, shuffle=False)
    with torch.no_grad():
        for bx, bm in infer_loader:
            bx = bx.to(device)
            bm = bm.to(device)
            emb, _, _ = full_model(bx, bm)
            embs.append(np.asarray(emb.cpu().tolist(), dtype=np.float32))

    return np.vstack(embs), oof_probs


def build_master2_script_purity(
    trades_df: pl.DataFrame,
    master1_df: pl.DataFrame | None = None,
    output_path: str | Path | None = None,
    epochs: int = 25,
    chain: str = "sol",
) -> pl.DataFrame:
    """Generate Master Table 2: 16D Transformer Script Embeddings + 0-100 True Turnover Purity Score."""
    cfg = get_chain_config(chain)
    emb_cols = [f"script_emb_{i:02d}" for i in range(EMBEDDING_DIM)]
    base_cols = [
        "token_id",
        "is_graduated",
        "total_swap_sol",
        "same_slot_wash_ratio",
        "cabal_volume_share",
        "mev_volume_share",
        "buyer_dispersion_ratio",
        "true_turnover_purity_score",
        "seq_grad_prob",
        *emb_cols,
    ]

    inner_df = (
        trades_df.filter(~pl.col("is_outer_pool"))
        if "is_outer_pool" in trades_df.columns
        else trades_df
    )
    swaps = inner_df.filter(pl.col("trade_type").is_in([TRADE_TYPE_BUY, TRADE_TYPE_SELL]))
    if swaps.height == 0:
        empty = pl.DataFrame({c: [] for c in base_cols})
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            empty.write_parquet(output_path, compression="zstd")
        return empty

    # 1. Same-slot wash trading ratio per token
    slot_agg = (
        swaps.group_by(["token_id", "block_id"])
        .agg(
            [
                pl.when(pl.col("trade_type") == TRADE_TYPE_BUY)
                .then(pl.col("sol_amount"))
                .otherwise(0.0)
                .sum()
                .alias("slot_buy_sol"),
                pl.when(pl.col("trade_type") == TRADE_TYPE_SELL)
                .then(pl.col("sol_amount"))
                .otherwise(0.0)
                .sum()
                .alias("slot_sell_sol"),
            ]
        )
        .with_columns(
            (2.0 * pl.min_horizontal("slot_buy_sol", "slot_sell_sol")).alias("slot_matched_wash_sol"),
            (pl.col("slot_buy_sol") + pl.col("slot_sell_sol")).alias("slot_total_sol"),
        )
        .group_by("token_id")
        .agg(
            (pl.col("slot_matched_wash_sol").sum() / (pl.col("slot_total_sol").sum() + 1e-9))
            .clip(0.0, 1.0)
            .alias("same_slot_wash_ratio")
        )
    )

    # 2. Cabal buy volume share from Master Table 1
    if master1_df is not None and master1_df.height > 0:
        cabal_wallets = master1_df.select(pl.col("wallet").alias("trader_wallet")).unique().with_columns(
            pl.lit(True).alias("_is_cabal")
        )
        swaps_tagged = swaps.join(cabal_wallets, on="trader_wallet", how="left").with_columns(
            pl.col("_is_cabal").fill_null(False)
        )
    else:
        swaps_tagged = swaps.with_columns(pl.lit(False).alias("_is_cabal"))

    # Top-3 buyer concentration among non-MEV buyers
    buyer_vols = (
        swaps_tagged.filter((pl.col("trade_type") == TRADE_TYPE_BUY) & (~pl.col("is_mev_bot")))
        .group_by(["token_id", "trader_wallet"])
        .agg(pl.col("sol_amount").sum().alias("w_buy_sol"))
        .sort(["token_id", "w_buy_sol"], descending=[False, True])
        .group_by("token_id")
        .agg(
            (pl.col("w_buy_sol").head(3).sum() / (pl.col("w_buy_sol").sum() + 1e-9))
            .clip(0.0, 1.0)
            .alias("_top3_buyer_share")
        )
    )

    purity_agg = (
        swaps_tagged.group_by("token_id")
        .agg(
            [
                pl.col("is_graduated").max().cast(pl.Int8).alias("is_graduated"),
                pl.col("sol_amount").sum().alias("total_swap_sol"),
                (
                    pl.when((pl.col("trade_type") == TRADE_TYPE_BUY) & pl.col("_is_cabal"))
                    .then(pl.col("sol_amount"))
                    .otherwise(0.0)
                    .sum()
                    / (
                        pl.when(pl.col("trade_type") == TRADE_TYPE_BUY)
                        .then(pl.col("sol_amount"))
                        .otherwise(0.0)
                        .sum()
                        + 1e-9
                    )
                )
                .clip(0.0, 1.0)
                .alias("cabal_volume_share"),
                (
                    pl.when(pl.col("is_mev_bot")).then(pl.col("sol_amount")).otherwise(0.0).sum()
                    / (pl.col("sol_amount").sum() + 1e-9)
                )
                .clip(0.0, 1.0)
                .alias("mev_volume_share"),
                (
                    pl.when((pl.col("trade_type") == TRADE_TYPE_BUY) & (~pl.col("is_mev_bot")))
                    .then(pl.col("trader_wallet"))
                    .otherwise(None)
                    .drop_nulls()
                    .n_unique()
                    .cast(pl.Float64)
                    / (
                        ((pl.col("trade_type") == TRADE_TYPE_BUY) & (~pl.col("is_mev_bot")))
                        .sum()
                        .cast(pl.Float64)
                        + 1.0
                    )
                )
                .clip(0.0, 1.0)
                .alias("_raw_unique_buyer_ratio"),
            ]
        )
        .join(slot_agg, on="token_id", how="left")
        .join(buyer_vols, on="token_id", how="left")
        .with_columns(
            [
                pl.col("same_slot_wash_ratio").fill_null(0.0),
                pl.col("_top3_buyer_share").fill_null(1.0),
            ]
        )
        .with_columns(
            (0.55 * pl.col("_raw_unique_buyer_ratio") + 0.45 * (1.0 - pl.col("_top3_buyer_share")))
            .clip(0.0, 1.0)
            .alias("buyer_dispersion_ratio")
        )
        .with_columns(
            (
                100.0
                * (
                    0.35 * (1.0 - pl.col("same_slot_wash_ratio"))
                    + 0.30 * (1.0 - pl.col("cabal_volume_share"))
                    + 0.20 * pl.col("buyer_dispersion_ratio")
                    + 0.15 * (1.0 - pl.col("mev_volume_share"))
                )
            )
            .clip(0.0, 100.0)
            .round(2)
            .alias("true_turnover_purity_score")
        )
    )

    # 3. PyTorch Sequence Encoder
    token_ids, x_arr, m_arr, y_arr = _build_sequence_tensors(
        swaps, max_len=SEQ_MAX_LEN, gas_log_norm_divisor=cfg.gas_log_norm_divisor
    )
    embs, probs = _train_and_extract_embeddings(x_arr, m_arr, y_arr, epochs=epochs)

    emb_dict: Dict[str, object] = {
        "token_id": token_ids,
        "seq_grad_prob": np.round(probs.astype(np.float64), 4),
    }
    for i in range(EMBEDDING_DIM):
        emb_dict[f"script_emb_{i:02d}"] = np.round(embs[:, i].astype(np.float64), 5)
    emb_df = pl.DataFrame(emb_dict)

    result = purity_agg.join(emb_df, on="token_id", how="left").select(base_cols).sort("token_id")

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        result.write_parquet(out, compression="zstd")

    return result
