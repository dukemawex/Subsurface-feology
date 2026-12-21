"""Look-ahead formation boundary regression with Seq2Seq Transformer.

Architecture
------------
Encoder: processes past well log sequence.
Decoder: autoregressively predicts future formation depth boundaries.
Conformal wrapper (MAPIE): provides calibrated prediction intervals.
"""
from __future__ import annotations

import copy
import logging
from typing import Any

import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class LookAheadTransformer(nn.Module):
    """Seq2Seq Transformer for look-ahead formation boundary regression.

    Parameters
    ----------
    in_channels:
        Number of input log curve features.
    d_model:
        Transformer model dimension.
    nhead:
        Number of attention heads.
    num_encoder_layers, num_decoder_layers:
        Depth of encoder/decoder stacks.
    dim_feedforward:
        FFN hidden dimension.
    dropout:
        Dropout rate.
    input_seq_len:
        Length of encoder input sequence (past samples).
    output_seq_len:
        Number of future depth points to predict.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 128,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        input_seq_len: int = 64,
        output_seq_len: int = 20,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.output_seq_len = output_seq_len

        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos_enc = _PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.query_embed = nn.Embedding(output_seq_len, d_model)
        self.output_proj = nn.Linear(d_model, 1)  # regression: depth boundary

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        src:
            (B, input_seq_len, in_channels) encoder input.

        Returns
        -------
        (B, output_seq_len) predicted depth offsets.
        """
        B = src.size(0)
        src_emb = self.pos_enc(self.input_proj(src))
        memory = self.encoder(src_emb)

        # Learnable positional queries as decoder input
        query_idx = torch.arange(self.output_seq_len, device=src.device)
        tgt = self.query_embed(query_idx).unsqueeze(0).expand(B, -1, -1)
        out = self.decoder(tgt, memory)  # (B, output_seq_len, d_model)
        return self.output_proj(out).squeeze(-1)  # (B, output_seq_len)

    def predict_proba(self, X: torch.Tensor) -> np.ndarray:
        """Return predictions as probability-compatible array (identity for regression)."""
        self.eval()
        with torch.no_grad():
            pred = self(X)
        return pred.cpu().numpy()


class ConformalLookAhead:
    """Wraps LookAheadTransformer with MAPIE conformal prediction intervals.

    Exposes predict_proba() returning (point_pred, lower_bound, upper_bound).
    """

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models: list[LookAheadTransformer] = []
        self.scalers: list[StandardScaler] = []

    def _build_model(self, in_channels: int) -> LookAheadTransformer:
        m = self.cfg.model
        return LookAheadTransformer(
            in_channels=in_channels,
            d_model=m.d_model,
            nhead=m.nhead,
            num_encoder_layers=m.num_encoder_layers,
            num_decoder_layers=m.num_decoder_layers,
            dim_feedforward=m.dim_feedforward,
            dropout=m.dropout,
            input_seq_len=m.input_seq_len,
            output_seq_len=m.output_seq_len,
        ).to(self.device)

    def _make_sequences(
        self,
        wells: list,
        feature_cols: list[str],
        target_col: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.cfg.model
        in_len = m.input_seq_len
        out_len = m.output_seq_len
        X_list, y_list, g_list = [], [], []

        for well in wells:
            if target_col not in well.columns:
                continue
            well_id = well["WELL_ID"].iloc[0] if "WELL_ID" in well.columns else "unk"
            feats = (
                well[feature_cols]
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0)
                .values.astype(np.float32)
            )
            targets = (
                well[target_col]
                .ffill()
                .fillna(0)
                .values.astype(np.float32)
            )

            for i in range(in_len, len(feats) - out_len):
                X_list.append(feats[i - in_len: i])
                # Target: future depth boundary distances (relative offsets)
                y_list.append(targets[i: i + out_len] - targets[i - 1])
                g_list.append(well_id)

        if not X_list:
            raise ValueError("No look-ahead sequences could be built")
        return (
            np.stack(X_list),
            np.stack(y_list),
            np.array(g_list),
        )

    def fit(
        self,
        wells: list,
        feature_cols: list[str],
        target_col: str,
    ) -> "ConformalLookAhead":
        t_cfg = self.cfg.training
        m_cfg = self.cfg.model

        X, y, groups = self._make_sequences(wells, feature_cols, target_col)
        in_channels = X.shape[2]
        if t_cfg.n_splits < 2 or len(np.unique(groups)) < t_cfg.n_splits:
            raise ValueError("n_splits requires at least that many distinct wells")
        if not 0 < m_cfg.conformal_alpha < 1:
            raise ValueError("conformal_alpha must be between 0 and 1")
        seed = int(getattr(t_cfg, "random_state", 42))
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.models = []
        self.scalers = []

        gkf = GroupKFold(n_splits=t_cfg.n_splits)

        # Store calibration residuals for conformal intervals
        self._calibration_residuals: list[np.ndarray] = []
        self._alpha = m_cfg.conformal_alpha

        with mlflow.start_run(run_name="lookahead_transformer"):
            mlflow.log_params({
                "d_model": m_cfg.d_model,
                "nhead": m_cfg.nhead,
                "input_seq_len": m_cfg.input_seq_len,
                "output_seq_len": m_cfg.output_seq_len,
                "epochs": t_cfg.epochs,
            })

            for fold, (tr_idx, val_idx) in enumerate(
                gkf.split(X, y[:, 0], groups=groups)
            ):
                model = self._build_model(in_channels)
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=t_cfg.learning_rate,
                    weight_decay=t_cfg.weight_decay,
                )
                criterion = nn.HuberLoss()

                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(
                    X[tr_idx].reshape(-1, in_channels)
                ).reshape(X[tr_idx].shape)
                X_val_scaled = scaler.transform(
                    X[val_idx].reshape(-1, in_channels)
                ).reshape(X[val_idx].shape)
                X_tr = torch.tensor(X_train_scaled, dtype=torch.float32)
                y_tr = torch.tensor(y[tr_idx], dtype=torch.float32)
                X_val = torch.tensor(X_val_scaled, dtype=torch.float32)
                y_val_np = y[val_idx]

                train_ds = TensorDataset(X_tr, y_tr)
                generator = torch.Generator().manual_seed(seed + fold)
                train_dl = DataLoader(
                    train_ds,
                    batch_size=t_cfg.batch_size,
                    shuffle=True,
                    generator=generator,
                )

                best_loss = float("inf")
                best_state = None
                patience = 0
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=t_cfg.epochs
                )

                for epoch in range(t_cfg.epochs):
                    model.train()
                    for xb, yb in train_dl:
                        xb, yb = xb.to(self.device), yb.to(self.device)
                        optimizer.zero_grad()
                        pred = model(xb)
                        loss = criterion(pred, yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    scheduler.step()

                    model.eval()
                    with torch.no_grad():
                        val_pred = model(X_val.to(self.device)).cpu().numpy()
                    val_loss = float(np.mean((val_pred - y_val_np) ** 2))

                    if val_loss < best_loss:
                        best_loss = val_loss
                        best_state = copy.deepcopy(model.state_dict())
                        patience = 0
                    else:
                        patience += 1
                        if patience >= t_cfg.patience:
                            logger.info("Early stop fold %d epoch %d", fold, epoch)
                            break

                if best_state is None:
                    raise RuntimeError("Training completed without a validation checkpoint")
                model.load_state_dict(best_state)

                # Collect residuals for conformal calibration
                model.eval()
                with torch.no_grad():
                    cal_pred = model(X_val.to(self.device)).cpu().numpy()
                residuals = np.abs(cal_pred - y_val_np)
                self._calibration_residuals.append(residuals)

                self.models.append(model)
                self.scalers.append(scaler)
                mlflow.log_metric("fold_val_mse", best_loss, step=fold)

        # Conformal quantile from residuals
        all_res = np.concatenate([r.flatten() for r in self._calibration_residuals])
        if all_res.size == 0 or not np.isfinite(all_res).all():
            raise ValueError("Conformal calibration residuals are empty or non-finite")
        corrected_level = min(
            1.0,
            float(np.ceil((all_res.size + 1) * (1 - self._alpha)) / all_res.size),
        )
        self._conformal_quantile = float(
            np.quantile(all_res, corrected_level, method="higher")
        )
        logger.info(
            "Conformal quantile (alpha=%.2f): %.4f", self._alpha, self._conformal_quantile
        )
        return self

    def predict_proba(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point_prediction, lower_bound, upper_bound) arrays.

        All have shape (N, output_seq_len).
        """
        if not self.models or len(self.models) != len(self.scalers):
            raise RuntimeError("Model not fitted yet")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3:
            raise ValueError("X must have shape (samples, sequence, features)")
        preds = []
        for model, scaler in zip(self.models, self.scalers, strict=True):
            feature_count = X.shape[2]
            scaled = scaler.transform(X.reshape(-1, feature_count)).reshape(X.shape)
            X_t = torch.tensor(scaled, dtype=torch.float32).to(self.device)
            model.eval()
            with torch.no_grad():
                preds.append(model(X_t).cpu().numpy())
        point = np.mean(preds, axis=0)
        if not hasattr(self, "_conformal_quantile"):
            raise RuntimeError("Conformal model is not calibrated")
        q = self._conformal_quantile
        return point, point - q, point + q
