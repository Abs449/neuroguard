"""PyTorch training loop with mixed precision, focal loss and early stopping."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from neuroguard.models import build_model
from neuroguard.training.data import PatientWindows


class MultiPatientDataset(Dataset):
    """Indexes several patients' window arrays without concatenating them (saves RAM)."""

    def __init__(self, parts: list[PatientWindows], augment: bool = False):
        self.parts = parts
        self.offsets = np.cumsum([0] + [len(p.y) for p in parts])
        self.augment = augment

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, i: int):
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        j = i - self.offsets[k]
        x = self.parts[k].x[j].astype(np.float32)
        if self.augment:  # amplitude scaling + small time shift: cheap, label-preserving
            x = x * np.float32(np.random.uniform(0.8, 1.2))
            x = np.roll(x, np.random.randint(-16, 17), axis=-1)
        return torch.from_numpy(x), torch.tensor(self.parts[k].y[j])

    @property
    def labels(self) -> np.ndarray:
        return np.concatenate([p.y for p in self.parts])


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * y + (1 - p) * (1 - y)
        a = self.alpha * y + (1 - self.alpha) * (1 - y)
        return (a * (1 - pt) ** self.gamma * bce).mean()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_probs(model: nn.Module, x: np.ndarray, device: torch.device, batch: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(np.asarray(x[i : i + batch], dtype=np.float32)).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def torch_predict_fn(model: nn.Module, device: torch.device):
    return lambda xb: predict_probs(model, xb, device)


def train_deep(name: str, train: list[PatientWindows], val: list[PatientWindows], cfg: dict, fs: int,
               log=print) -> nn.Module:
    t = cfg["train"]
    torch.manual_seed(t["seed"])
    np.random.seed(t["seed"])
    device = get_device()
    n_ch, n_samp = train[0].x.shape[1:]
    model = build_model(name, n_ch, n_samp, fs).to(device)
    ds = MultiPatientDataset(train, augment=True)
    y = ds.labels
    # Balanced-ish batches: weight samples so each batch sees roughly 1 ictal : 3 interictal.
    w = np.where(y == 1, 0.25 / max(y.mean(), 1e-6), 0.75 / max(1 - y.mean(), 1e-6))
    sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(ds))
    loader = DataLoader(ds, batch_size=t["batch_size"], sampler=sampler, num_workers=t["num_workers"],
                        pin_memory=device.type == "cuda", drop_last=len(ds) > t["batch_size"])
    loss_fn = FocalLoss() if t["loss"] == "focal" else nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=t["amp"] and device.type == "cuda")
    val_x = np.concatenate([v.x for v in val]) if val else None
    val_y = np.concatenate([v.y for v in val]) if val else None
    best, best_state, bad = -1.0, copy.deepcopy(model.state_dict()), 0
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        t0, total = time.time(), 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=t["amp"] and device.type == "cuda"):
                loss = loss_fn(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(xb)
        sched.step()
        score = float("nan")
        if val_x is not None and 0 < val_y.sum() < len(val_y):
            score = average_precision_score(val_y, predict_probs(model, val_x, device))
        log(f"  epoch {epoch:02d} loss {total / len(ds):.4f} val AUPRC {score:.3f} ({time.time() - t0:.0f}s)")
        if np.isnan(score):
            best_state = copy.deepcopy(model.state_dict())
            continue
        if score > best:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= t["patience"]:
                log(f"  early stop at epoch {epoch}, best val AUPRC {best:.3f}")
                break
    model.load_state_dict(best_state)
    return model.eval()
