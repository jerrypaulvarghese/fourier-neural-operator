"""Dataset utilities for the synthetic crystal-plasticity problem."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import Dataset


@dataclass
class NormalizationStats:
    input_mean: torch.Tensor
    input_std: torch.Tensor
    target_mean: torch.Tensor
    target_std: torch.Tensor


class CrystalPlasticityDataset(Dataset):
    """PyTorch dataset wrapper for the synthetic crystal-plasticity tensors."""

    def __init__(
        self,
        npz_path: Path,
        split: str = "train",
        normalize: bool = True,
        stats: Optional[NormalizationStats] = None,
    ) -> None:
        super().__init__()
        npz_path = Path(npz_path)
        if not npz_path.exists():
            raise FileNotFoundError(f"Dataset not found: {npz_path}")

        data = torch.load(npz_path)
        self.inputs = data["inputs"].float()
        self.targets = data["targets"].float()
        split_indices: Dict[str, torch.Tensor] = data["split_indices"]
        if split not in split_indices:
            raise ValueError(f"Split '{split}' not in dataset. Available: {list(split_indices)}")
        self.indices = split_indices[split]
        self.normalize = normalize

        if stats is None:
            stats = NormalizationStats(
                data["input_mean"].float(),
                data["input_std"].float(),
                data["target_mean"].float(),
                data["target_std"].float(),
            )
        self.stats = stats

    def __len__(self) -> int:
        return self.indices.numel()

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        real_idx = self.indices[idx]
        x = self.inputs[real_idx]
        y = self.targets[real_idx]
        if self.normalize:
            input_mean = self.stats.input_mean[0]
            input_std = self.stats.input_std[0]
            target_mean = self.stats.target_mean[0]
            target_std = self.stats.target_std[0]
            x = (x - input_mean) / input_std
            y = (y - target_mean) / target_std
        # match training script expectation: (H, W, C)
        x = x.permute(1, 2, 0)
        return x, y


def load_crystal_plasticity_dataset(
    npz_path: Path,
    batch_size: int = 8,
    num_workers: int = 0,
    normalize: bool = True,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, NormalizationStats]:
    stats = None
    train_dataset = CrystalPlasticityDataset(npz_path, split="train", normalize=normalize, stats=stats)
    stats = train_dataset.stats
    val_dataset = CrystalPlasticityDataset(npz_path, split="val", normalize=normalize, stats=stats)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, stats
