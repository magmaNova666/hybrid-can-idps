"""
PyTorch Deep Learning CAN Intrusion Detection Model -- October milestone.

Architecture (`HybridCANNet`):
  1. Learned CAN-ID embedding over canonical 11-bit/hashed IDs (captures
     per-ECU semantics without blowing up dimensionality).
  2. 1D Convolutional encoder over the 8 payload bytes (`data0..data7`,
     normalized to [0, 1] with missing-byte mask) to learn local multi-byte
     field patterns (e.g. 16-bit RPM/gear signals).
  3. Residual MLP over standardized causal timing, sequence, and payload-delta
     features (`inter_arrival`, `id_inter_arrival`, `payload_l1_delta`, etc.).

Provides `DeepCANClassifier` with the exact same inference & persistence API
as `ClassicalCANClassifier` (`fit`, `predict`, `predict_proba`,
`predict_attack_proba`, `predict_frame_vector`, `save`, `load`), so the
Hybrid IDS can swap classical ML and PyTorch DL seamlessly.
"""

from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .features import CAUSAL_FEATURE_COLUMNS

# Indices into CAUSAL_FEATURE_COLUMNS so both batch and single-frame paths
# stay aligned without hardcoding fragile offsets elsewhere.
_IDX_CAN_ID = CAUSAL_FEATURE_COLUMNS.index("can_id_num")
_IDX_BYTES_START = CAUSAL_FEATURE_COLUMNS.index("data0_num")
_IDX_BYTES_END = CAUSAL_FEATURE_COLUMNS.index("data7_num") + 1
_NUMERIC_INDICES = [
    i for i in range(len(CAUSAL_FEATURE_COLUMNS))
    if i != _IDX_CAN_ID and not (_IDX_BYTES_START <= i < _IDX_BYTES_END)
]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class HybridCANNet(nn.Module):
    """
    Compact multi-branch PyTorch network for CAN frame classification:
      - CAN ID embedding branch (hash-bucketed to 2048 slots)
      - 1D-CNN branch over the 8-byte payload + presence channel
      - Dense/Residual branch over causal timing & payload-delta features
    """

    def __init__(
        self,
        num_numeric: int,
        num_classes: int,
        id_buckets: int = 2048,
        id_embed_dim: int = 16,
        hidden_dim: int = 96,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.id_buckets = id_buckets
        self.id_embedding = nn.Embedding(id_buckets, id_embed_dim)

        # Input shape: (B, 2, 8) -> channel 0: normalized byte [0, 1], channel 1: valid mask {0, 1}
        self.byte_cnn = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(24, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(2),
            nn.Flatten(),
        )
        cnn_out_dim = 32 * 2

        self.numeric_proj = nn.Sequential(
            nn.Linear(num_numeric, 48),
            nn.BatchNorm1d(48),
            nn.GELU(),
        )

        fused_dim = id_embed_dim + cnn_out_dim + 48
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = _ResidualBlock(hidden_dim, dropout=dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
        self,
        id_tokens: torch.Tensor,
        byte_seq: torch.Tensor,
        numeric_feats: torch.Tensor,
    ) -> torch.Tensor:
        id_vec = self.id_embedding(id_tokens)
        byte_vec = self.byte_cnn(byte_seq)
        num_vec = self.numeric_proj(numeric_feats)
        fused = self.fusion(torch.cat([id_vec, byte_vec, num_vec], dim=1))
        out = self.res_block(fused)
        return self.classifier(out)


class DeepCANClassifier:
    """
    PyTorch Deep Learning CAN classifier with sklearn-compatible API and
    O(1) single-frame inference (`predict_frame_vector`).
    """

    def __init__(
        self,
        normal_label: str = "normal",
        hidden_dim: int = 96,
        epochs: int = 20,
        batch_size: int = 512,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 5,
        id_buckets: int = 2048,
        random_state: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.normal_label = normal_label
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.id_buckets = id_buckets
        self.random_state = random_state

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.feature_columns = list(CAUSAL_FEATURE_COLUMNS)
        self.scaler = StandardScaler()
        self.classes_: List[str] = []
        self.normal_class_idx: Optional[int] = None
        self.model: Optional[HybridCANNet] = None
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    def _split_inputs(
        self,
        X_arr: np.ndarray,
        fit_scaler: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        id_tokens = np.mod(np.maximum(0, X_arr[:, _IDX_CAN_ID].astype(np.int64)), self.id_buckets)

        raw_bytes = X_arr[:, _IDX_BYTES_START:_IDX_BYTES_END]
        valid_mask = (raw_bytes >= 0).astype(np.float32)
        norm_bytes = np.where(raw_bytes >= 0, raw_bytes / 255.0, 0.0).astype(np.float32)
        byte_seq = np.stack([norm_bytes, valid_mask], axis=1)  # (N, 2, 8)

        numeric_raw = X_arr[:, _NUMERIC_INDICES].astype(np.float32)
        if fit_scaler:
            numeric_scaled = self.scaler.fit_transform(numeric_raw).astype(np.float32)
        else:
            numeric_scaled = self.scaler.transform(numeric_raw).astype(np.float32)

        return id_tokens, byte_seq, numeric_scaled

    def _to_array(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X[self.feature_columns].to_numpy(dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Sequence[str],
        val_X: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        val_y: Optional[Sequence[str]] = None,
    ) -> "DeepCANClassifier":
        _set_seed(self.random_state)
        X_arr = self._to_array(X)
        y_str = np.asarray([str(lbl) for lbl in y])

        self.classes_ = sorted(np.unique(y_str).tolist())
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        self.normal_class_idx = (
            class_to_idx[self.normal_label] if self.normal_label in class_to_idx else None
        )
        y_idx = np.array([class_to_idx[c] for c in y_str], dtype=np.int64)

        if val_X is not None and val_y is not None:
            X_tr, y_tr = X_arr, y_idx
            X_va = self._to_array(val_X)
            y_va = np.array([class_to_idx[str(c)] for c in val_y], dtype=np.int64)
        elif len(X_arr) >= 50:
            _, counts = np.unique(y_idx, return_counts=True)
            strat = y_idx if np.min(counts) >= 2 else None
            X_tr, X_va, y_tr, y_va = train_test_split(
                X_arr, y_idx, test_size=0.1, random_state=self.random_state, stratify=strat
            )
        else:
            X_tr, y_tr = X_arr, y_idx
            X_va, y_va = X_arr, y_idx

        tr_ids, tr_bytes, tr_num = self._split_inputs(X_tr, fit_scaler=True)
        va_ids, va_bytes, va_num = self._split_inputs(X_va, fit_scaler=False)

        # Class weights (inverse sqrt frequency to prevent rare-class collapse without exploding gradients)
        counts = np.bincount(y_tr, minlength=len(self.classes_)).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        weights = np.sqrt(counts.sum() / (len(self.classes_) * counts))
        weight_tensor = torch.tensor(weights, dtype=torch.float32, device=self.device)

        self.model = HybridCANNet(
            num_numeric=len(_NUMERIC_INDICES),
            num_classes=len(self.classes_),
            id_buckets=self.id_buckets,
            hidden_dim=self.hidden_dim,
        ).to(self.device)

        train_ds = TensorDataset(
            torch.from_numpy(tr_ids),
            torch.from_numpy(tr_bytes),
            torch.from_numpy(tr_num),
            torch.from_numpy(y_tr),
        )
        # drop_last=False unless a trailing batch has size 1 (BatchNorm1d needs >=2)
        drop_last = len(train_ds) > self.batch_size and (len(train_ds) % self.batch_size == 1)
        train_loader = DataLoader(
            train_ds, batch_size=min(self.batch_size, len(train_ds)), shuffle=True, drop_last=drop_last
        )

        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_val_loss = float("inf")
        best_state = None
        no_improve = 0
        self.history = {"train_loss": [], "val_loss": []}

        va_ids_t = torch.from_numpy(va_ids).to(self.device)
        va_bytes_t = torch.from_numpy(va_bytes).to(self.device)
        va_num_t = torch.from_numpy(va_num).to(self.device)
        va_y_t = torch.from_numpy(y_va).to(self.device)

        for _epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0
            for b_ids, b_bytes, b_num, b_y in train_loader:
                b_ids = b_ids.to(self.device)
                b_bytes = b_bytes.to(self.device)
                b_num = b_num.to(self.device)
                b_y = b_y.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(b_ids, b_bytes, b_num)
                loss = criterion(logits, b_y)
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1

            train_loss = epoch_loss / max(1, n_batches)

            self.model.eval()
            with torch.inference_mode():
                val_logits = self.model(va_ids_t, va_bytes_t, va_num_t)
                val_loss = float(criterion(val_logits, va_y_t).item())

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray], batch_size: int = 4096) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("DeepCANClassifier is not fitted yet.")
        X_arr = self._to_array(X)
        ids, bytes_seq, num = self._split_inputs(X_arr, fit_scaler=False)

        self.model.eval()
        probs_list = []
        with torch.inference_mode():
            for start in range(0, len(X_arr), batch_size):
                end = start + batch_size
                t_ids = torch.from_numpy(ids[start:end]).to(self.device)
                t_bytes = torch.from_numpy(bytes_seq[start:end]).to(self.device)
                t_num = torch.from_numpy(num[start:end]).to(self.device)
                logits = self.model(t_ids, t_bytes, t_num)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                probs_list.append(probs)

        return np.vstack(probs_list) if probs_list else np.empty((0, len(self.classes_)), dtype=np.float32)

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return np.array([self.classes_[i] for i in idx])

    def predict_attack_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        probs = self.predict_proba(X)
        if self.normal_class_idx is not None:
            return 1.0 - probs[:, self.normal_class_idx]
        return np.max(probs, axis=1)

    def predict_frame_vector(self, feat_vec: Sequence[float]) -> Tuple[str, float, int]:
        """
        Single-frame inference returning `(predicted_label, attack_probability, latency_ns)`.
        """
        if self.model is None:
            raise RuntimeError("DeepCANClassifier is not fitted yet.")

        t0 = time.perf_counter_ns()
        arr = np.asarray(feat_vec, dtype=np.float32).reshape(1, -1)
        ids, bytes_seq, num = self._split_inputs(arr, fit_scaler=False)

        with torch.inference_mode():
            logits = self.model(
                torch.from_numpy(ids).to(self.device),
                torch.from_numpy(bytes_seq).to(self.device),
                torch.from_numpy(num).to(self.device),
            )
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        best_idx = int(np.argmax(probs))
        pred_label = self.classes_[best_idx]
        attack_prob = float(1.0 - probs[self.normal_class_idx]) if self.normal_class_idx is not None else 1.0
        latency_ns = time.perf_counter_ns() - t0
        return pred_label, attack_prob, latency_ns

    def save(self, path: Union[str, Path]) -> Path:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted DeepCANClassifier.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "normal_label": self.normal_label,
                "hidden_dim": self.hidden_dim,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "patience": self.patience,
                "id_buckets": self.id_buckets,
                "random_state": self.random_state,
                "classes_": self.classes_,
                "normal_class_idx": self.normal_class_idx,
                "scaler_mean": self.scaler.mean_,
                "scaler_scale": self.scaler.scale_,
                "scaler_var": self.scaler.var_,
                "scaler_n_samples": self.scaler.n_samples_seen_,
                "state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                "history": self.history,
            },
            out_path,
        )
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path], device: Optional[str] = None) -> "DeepCANClassifier":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        obj = cls(
            normal_label=ckpt["normal_label"],
            hidden_dim=ckpt["hidden_dim"],
            epochs=ckpt["epochs"],
            batch_size=ckpt["batch_size"],
            lr=ckpt["lr"],
            weight_decay=ckpt["weight_decay"],
            patience=ckpt["patience"],
            id_buckets=ckpt["id_buckets"],
            random_state=ckpt["random_state"],
            device=device,
        )
        obj.classes_ = ckpt["classes_"]
        obj.normal_class_idx = ckpt["normal_class_idx"]
        obj.history = ckpt.get("history", {"train_loss": [], "val_loss": []})

        obj.scaler = StandardScaler()
        obj.scaler.mean_ = ckpt["scaler_mean"]
        obj.scaler.scale_ = ckpt["scaler_scale"]
        obj.scaler.var_ = ckpt["scaler_var"]
        obj.scaler.n_samples_seen_ = ckpt["scaler_n_samples"]

        obj.model = HybridCANNet(
            num_numeric=len(_NUMERIC_INDICES),
            num_classes=len(obj.classes_),
            id_buckets=obj.id_buckets,
            hidden_dim=obj.hidden_dim,
        ).to(obj.device)
        obj.model.load_state_dict(ckpt["state_dict"])
        obj.model.eval()
        return obj
