"""TCN (Temporal Convolutional Network) for sequential well log prediction.

Architecture
------------
Stacked dilated causal 1-D convolutions with residual connections,
followed by a linear output head. Strictly causal: receptive field
extends only into the past.
"""
from __future__ import annotations

import copy
import logging
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class _CausalConv1d(nn.Module):
    """1-D causal convolution (no future leakage)."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, dilation: int
    ) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=self.padding, dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        # Remove future padding
        return out[:, :, : -self.padding] if self.padding > 0 else out


class _ResidualBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int,
        dilation: int, dropout: float
    ) -> None:
        super().__init__()
        self.conv1 = _CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = _CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.norm1 = nn.LayerNorm(out_channels)
        self.norm2 = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        out = self.conv1(x)
        out = self.norm1(out.transpose(1, 2)).transpose(1, 2)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.norm2(out.transpose(1, 2)).transpose(1, 2)
        out = F.relu(out)
        out = self.dropout(out)
        res = x if self.downsample is None else self.downsample(x)
        return F.relu(out + res)


class TCN(nn.Module):
    """Temporal Convolutional Network for sequence classification.

    Parameters
    ----------
    in_channels:
        Number of input log curves / features.
    out_channels:
        Number of output classes.
    num_channels:
        List of hidden channel sizes for each TCN layer.
    kernel_size:
        Convolutional kernel size.
    dropout:
        Dropout rate.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_channels: list[int],
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_channels = in_channels
        for i, hidden in enumerate(num_channels):
            dilation = 2 ** i
            layers.append(
                _ResidualBlock(current_channels, hidden, kernel_size, dilation, dropout)
            )
            current_channels = hidden
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(current_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x:
            (B, L, C) — batch, sequence length, channels.

        Returns
        -------
        logits: (B, L, out_channels)
        """
        # Transpose to (B, C, L) for Conv1d
        x = x.transpose(1, 2)
        x = self.network(x)
        # Transpose back to (B, L, C)
        x = x.transpose(1, 2)
        return self.head(x)

    def predict_proba(self, x: torch.Tensor) -> np.ndarray:
        """Return softmax probabilities as numpy array."""
        self.eval()
        with torch.no_grad():
            logits = self(x)
            proba = torch.softmax(logits, dim=-1)
        return proba.cpu().numpy()


# ---------------------------------------------------------------------------
# Trainer wrapper
# ---------------------------------------------------------------------------


class TCNTrainer:
    """Train/evaluate TCN with GroupKFold and MLflow logging."""

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: TCN | None = None
        self.models: list[TCN] = []
        self.scalers: list[StandardScaler] = []
        self.label_encoder = None

    def _build_sequences(
        self,
        wells: list,
        feature_cols: list[str],
        label_col: str,
        seq_len: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build fixed-length sequences for training."""
        from sklearn.preprocessing import LabelEncoder

        X_list, y_list, g_list = [], [], []

        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        labeled = [w[label_col].dropna().values for w in wells if label_col in w.columns]
        if not labeled:
            raise ValueError(f"No wells contain label column {label_col}")
        all_labels = np.concatenate(labeled)
        if all_labels.size == 0:
            raise ValueError("No non-null labels are available")
        le = LabelEncoder().fit(all_labels)
        self.label_encoder = le

        for well in wells:
            if label_col not in well.columns:
                continue
            well_id = well["WELL_ID"].iloc[0] if "WELL_ID" in well.columns else "unk"
            feats = (
                well[feature_cols]
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0)
                .values.astype(np.float32)
            )
            labels = well[label_col].values
            valid = ~pd.isnull(labels)
            feats = feats[valid]
            labels = le.transform(labels[valid])

            for i in range(seq_len, len(feats)):
                X_list.append(feats[i - seq_len: i])
                y_list.append(labels[i - seq_len: i])
                g_list.append(well_id)

        if not X_list:
            raise ValueError("No sequences could be built; check sequence_length and labels")
        X = np.stack(X_list)  # (N, seq_len, features)
        y = np.stack(y_list)  # (N, seq_len)
        g = np.array(g_list)  # (N,)
        return X, y, g

    def fit(
        self,
        wells: list,
        feature_cols: list[str],
        label_col: str,
    ) -> "TCNTrainer":
        m_cfg = self.cfg.model
        t_cfg = self.cfg.training
        seq_len = m_cfg.sequence_length

        X, y, groups = self._build_sequences(wells, feature_cols, label_col, seq_len)
        n_classes = len(self.label_encoder.classes_)
        if t_cfg.n_splits < 2 or len(np.unique(groups)) < t_cfg.n_splits:
            raise ValueError("n_splits requires at least that many distinct wells")
        seed = int(getattr(t_cfg, "random_state", 42))
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.models = []
        self.scalers = []

        gkf = GroupKFold(n_splits=t_cfg.n_splits)
        best_models: list[TCN] = []

        with mlflow.start_run(run_name="tcn"):
            mlflow.log_params({
                "seq_len": seq_len,
                "epochs": t_cfg.epochs,
                "lr": t_cfg.learning_rate,
                "n_splits": t_cfg.n_splits,
            })

            for fold, (tr_idx, val_idx) in enumerate(
                gkf.split(X, y[:, -1], groups=groups)
            ):
                model = TCN(
                    in_channels=len(feature_cols),
                    out_channels=n_classes,
                    num_channels=list(m_cfg.num_channels),
                    kernel_size=m_cfg.kernel_size,
                    dropout=m_cfg.dropout,
                ).to(self.device)

                optimizer = torch.optim.Adam(
                    model.parameters(),
                    lr=t_cfg.learning_rate,
                    weight_decay=t_cfg.weight_decay,
                )
                criterion = nn.CrossEntropyLoss()

                scaler = StandardScaler()
                feature_count = X.shape[2]
                X_train_scaled = scaler.fit_transform(
                    X[tr_idx].reshape(-1, feature_count)
                ).reshape(X[tr_idx].shape)
                X_val_scaled = scaler.transform(
                    X[val_idx].reshape(-1, feature_count)
                ).reshape(X[val_idx].shape)
                X_tr = torch.tensor(X_train_scaled, dtype=torch.float32)
                y_tr = torch.tensor(y[tr_idx], dtype=torch.long)
                X_val = torch.tensor(X_val_scaled, dtype=torch.float32)
                y_val = torch.tensor(y[val_idx], dtype=torch.long)

                train_ds = TensorDataset(X_tr, y_tr)
                generator = torch.Generator().manual_seed(seed + fold)
                train_dl = DataLoader(
                    train_ds,
                    batch_size=t_cfg.batch_size,
                    shuffle=True,
                    generator=generator,
                )

                best_val_loss = float("inf")
                best_state = None
                patience_counter = 0

                for epoch in range(t_cfg.epochs):
                    model.train()
                    for xb, yb in train_dl:
                        xb, yb = xb.to(self.device), yb.to(self.device)
                        optimizer.zero_grad()
                        logits = model(xb)  # (B, L, C)
                        # Reshape for cross-entropy: (B*L, C) vs (B*L,)
                        loss = criterion(
                            logits.reshape(-1, n_classes),
                            yb.reshape(-1),
                        )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        val_logits = model(X_val.to(self.device))
                        val_loss = criterion(
                            val_logits.reshape(-1, n_classes),
                            y_val.to(self.device).reshape(-1),
                        ).item()

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_state = copy.deepcopy(model.state_dict())
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= t_cfg.patience:
                            logger.info(
                                "Early stopping at epoch %d (fold %d)", epoch, fold
                            )
                            break

                if best_state is None:
                    raise RuntimeError("Training completed without a validation checkpoint")
                model.load_state_dict(best_state)
                mlflow.log_metric("fold_val_loss", best_val_loss, step=fold)
                best_models.append(model)
                self.scalers.append(scaler)

        self.models = best_models
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Ensemble probabilities with the scaler fitted for each fold."""
        if not self.models or len(self.models) != len(self.scalers):
            raise RuntimeError("Model not fitted yet")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3:
            raise ValueError("X must have shape (samples, sequence, features)")
        probas = []
        for model, scaler in zip(self.models, self.scalers, strict=True):
            feature_count = X.shape[2]
            scaled = scaler.transform(X.reshape(-1, feature_count)).reshape(X.shape)
            X_t = torch.tensor(scaled, dtype=torch.float32).to(self.device)
            model.eval()
            with torch.no_grad():
                logits = model(X_t)
                probas.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.mean(probas, axis=0)
