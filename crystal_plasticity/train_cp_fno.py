"""Train an FNO on the synthetic 2D crystal-plasticity dataset."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from .data import CrystalPlasticityDataset, NormalizationStats
from .generate_synthetic_cp_data import generate_dataset
from .model import CrystalPlasticityFNO


def _prepare_dataloaders(args, dataset_path: Path) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, NormalizationStats]:
    train_dataset = CrystalPlasticityDataset(dataset_path, split="train")
    stats = train_dataset.stats
    val_dataset = CrystalPlasticityDataset(dataset_path, split="val", stats=stats)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    return train_loader, val_loader, stats


def _evaluate(model: torch.nn.Module, data_loader, device: torch.device) -> torch.Tensor:
    model.eval()
    losses = []
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            preds = model(inputs)
            loss = F.mse_loss(preds, targets)
            losses.append(loss.item())
    model.train()
    return torch.tensor(losses).mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("crystal_plasticity/data/synthetic_cp_dataset.pt"))
    parser.add_argument("--regenerate", action="store_true", help="Force regeneration of the synthetic dataset")
    parser.add_argument("--samples", type=int, default=512, help="Number of samples when regenerating the dataset")
    parser.add_argument("--grid", type=int, nargs=2, default=(64, 64))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dataset_path = args.dataset
    if args.regenerate or not dataset_path.exists():
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        generate_dataset(dataset_path, num_samples=args.samples, grid_shape=tuple(args.grid), seed=args.seed)

    train_loader, val_loader, stats = _prepare_dataloaders(args, dataset_path)
    input_channels = train_loader.dataset.inputs.shape[1]

    device = torch.device(args.device)
    model = CrystalPlasticityFNO(args.modes, args.modes, args.width, input_channels=input_channels).to(device)
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = StepLR(optimizer, step_size=max(args.epochs // 3, 1), gamma=0.5)

    best_val = float("inf")
    save_path = Path("crystal_plasticity/checkpoints")
    save_path.mkdir(parents=True, exist_ok=True)
    checkpoint = save_path / "cp_fno.pt"

    for epoch in range(1, args.epochs + 1):
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for inputs, targets in progress:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            preds = model(inputs)
            loss = F.mse_loss(preds, targets)
            loss.backward()
            optimizer.step()
            progress.set_postfix(train_loss=loss.item())

        val_loss = _evaluate(model, val_loader, device)
        scheduler.step()
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state_dict": model.state_dict(), "stats": stats}, checkpoint)
        print(f"Epoch {epoch}: val_loss={val_loss:.4f}")

    print(f"Training complete. Best validation loss: {best_val:.4f}. Checkpoint saved to {checkpoint}")


if __name__ == "__main__":
    main()
