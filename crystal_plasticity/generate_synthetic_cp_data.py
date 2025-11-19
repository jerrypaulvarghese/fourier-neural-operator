"""Generate a synthetic crystal-plasticity dataset for the Fourier Neural Operator."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def _smooth_random_field(shape: Tuple[int, int], kernel_size: int = 7) -> torch.Tensor:
    noise = torch.randn(1, 1, *shape)
    padding = kernel_size // 2
    kernel = torch.ones(1, 1, kernel_size, kernel_size)
    kernel = kernel / kernel.sum()
    field = F.conv2d(noise, kernel, padding=padding)
    return field[0, 0]


def _make_boundary_field(shape: Tuple[int, int], kind: str) -> torch.Tensor:
    nx, ny = shape
    field = torch.zeros(nx, ny)
    if kind == "dirichlet":
        field[0, :] = 1.0
        field[-1, :] = -0.5
        field[:, 0] += torch.linspace(0.0, 0.5, nx)
    elif kind == "neumann":
        field[:, -1] = 0.75
        field[:, 0] = -0.25
        field[0, :] += torch.linspace(-0.25, 0.25, ny)
    else:
        raise ValueError(f"Unknown boundary kind: {kind}")
    # diffuse boundary values slightly into the interior
    for _ in range(3):
        field = 0.5 * field + 0.5 * F.avg_pool2d(field.unsqueeze(0).unsqueeze(0), 5, stride=1, padding=2)[0, 0]
    return field


def _central_gradient(field: torch.Tensor, dim: int) -> torch.Tensor:
    forward = torch.roll(field, shifts=-1, dims=dim)
    backward = torch.roll(field, shifts=1, dims=dim)
    return 0.5 * (forward - backward)


def _sample_fields(nx: int, ny: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)

    # Euler orientation fields
    phi1 = math.pi * _smooth_random_field((nx, ny))
    Phi = (math.pi / 2) * _smooth_random_field((nx, ny))
    phi2 = math.pi * _smooth_random_field((nx, ny))

    # Boundary condition fields
    dirichlet = _make_boundary_field((nx, ny), "dirichlet")
    neumann = _make_boundary_field((nx, ny), "neumann")

    # Elasticity parameters per grain
    youngs = 120.0 + 20.0 * _smooth_random_field((nx, ny))
    poissons = 0.2 + 0.05 * _smooth_random_field((nx, ny))

    # Build synthetic stress components
    slip = 0.6 * torch.sin(phi1) + 0.3 * torch.cos(phi2) + 0.1 * torch.sin(2 * Phi)
    anisotropy = torch.sin(2 * phi1 - phi2)
    grad_dir_x = _central_gradient(dirichlet, 0)
    grad_dir_y = _central_gradient(dirichlet, 1)
    grad_neu_x = _central_gradient(neumann, 0)
    grad_neu_y = _central_gradient(neumann, 1)

    sigma_xx = youngs * (slip + 0.15 * grad_dir_x - 0.05 * grad_neu_y)
    sigma_yy = youngs * (0.8 * slip - 0.1 * grad_dir_y + 0.1 * grad_neu_x)
    sigma_xy = 0.5 * youngs * (anisotropy + 0.2 * grad_neu_x - 0.1 * grad_neu_y)

    von_mises = torch.sqrt(torch.clamp(sigma_xx ** 2 - sigma_xx * sigma_yy + sigma_yy ** 2 + 3.0 * sigma_xy ** 2, min=1e-4))
    von_mises = von_mises + 2.0 * torch.randn_like(von_mises)

    inputs = torch.stack([phi1, Phi, phi2, dirichlet, neumann, youngs, poissons], dim=0)
    return inputs, von_mises


@dataclass
class DatasetMeta:
    num_samples: int
    grid_shape: Tuple[int, int]
    input_channels: int
    description: str
    splits: Dict[str, int]


def generate_dataset(
    output_path: Path,
    num_samples: int = 512,
    grid_shape: Tuple[int, int] = (64, 64),
    seed: int = 0,
) -> None:
    torch.manual_seed(seed)
    nx, ny = grid_shape
    channels = 7
    inputs = torch.zeros(num_samples, channels, nx, ny, dtype=torch.float32)
    targets = torch.zeros(num_samples, nx, ny, 1, dtype=torch.float32)

    for idx in range(num_samples):
        sample_inputs, sample_target = _sample_fields(nx, ny, seed + idx)
        inputs[idx] = sample_inputs
        targets[idx, ..., 0] = sample_target

    indices = torch.randperm(num_samples)
    train_end = int(0.7 * num_samples)
    val_end = int(0.85 * num_samples)
    split_indices = {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:],
    }

    train_inputs = inputs[split_indices["train"]]
    train_targets = targets[split_indices["train"]]
    input_mean = train_inputs.mean(dim=(0, 2, 3), keepdim=True)
    input_std = train_inputs.std(dim=(0, 2, 3), keepdim=True) + 1e-6
    target_mean = train_targets.mean(dim=(0, 1, 2), keepdim=True)
    target_std = train_targets.std(dim=(0, 1, 2), keepdim=True) + 1e-6

    meta = DatasetMeta(
        num_samples=num_samples,
        grid_shape=grid_shape,
        input_channels=inputs.shape[1],
        description="Synthetic crystal plasticity dataset with Euler orientations, boundary conditions, and elasticity parameters.",
        splits={k: len(v) for k, v in split_indices.items()},
    )

    torch.save(
        {
            "inputs": inputs,
            "targets": targets,
            "split_indices": {k: v.clone() for k, v in split_indices.items()},
            "input_mean": input_mean,
            "input_std": input_std,
            "target_mean": target_mean,
            "target_std": target_std,
            "metadata": json.dumps(asdict(meta)),
        },
        output_path,
    )
    print(f"Saved dataset with {num_samples} samples to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("crystal_plasticity/data/synthetic_cp_dataset.pt"))
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--grid", type=int, nargs=2, default=(64, 64))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate_dataset(args.output, num_samples=args.samples, grid_shape=tuple(args.grid), seed=args.seed)


if __name__ == "__main__":
    main()
