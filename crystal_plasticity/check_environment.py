"""Utilities for verifying that the crystal-plasticity example can run."""

from __future__ import annotations

import argparse
from typing import Tuple


def _version_tuple(raw: str) -> Tuple[int, ...]:
    """Convert a version string (e.g., ``"2.1.2+cpu"``) to a tuple of ints."""
    normalized = raw.split("+", 1)[0].split("-", 1)[0]
    parts = []
    for piece in normalized.split('.'):
        if not piece:
            continue
        digits = ''.join(ch for ch in piece if ch.isdigit()) or '0'
        parts.append(int(digits))
    return tuple(parts)


def check_torch(min_version: str) -> bool:
    """Return ``True`` if torch is importable and meets the version requirement."""
    try:
        import torch  # type: ignore
    except Exception as exc:  # pragma: no cover - import failure path
        print("[crystal_plasticity] PyTorch is not available:")
        print(f"    {exc}")
        print("Install torch>=1.8.0 to run the Fourier Neural Operator example.")
        return False

    version = getattr(torch, "__version__", "0.0.0")
    meets_requirement = _version_tuple(version) >= _version_tuple(min_version)
    print(f"[crystal_plasticity] Found torch {version} (required >= {min_version}).")

    if not meets_requirement:
        print("[crystal_plasticity] Please upgrade torch to satisfy the minimum version.")
        return False

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _ = torch.randn(1, 2, 4, 4, device=device)
        print(f"[crystal_plasticity] Successfully created a test tensor on {device}.")
    except Exception as exc:  # pragma: no cover - runtime failure path
        print("[crystal_plasticity] Torch is installed but unusable:")
        print(f"    {exc}")
        return False

    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Check whether the dependencies required for the synthetic crystal-"
            "plasticity workflow are available."
        )
    )
    parser.add_argument(
        "--min-version",
        default="1.8.0",
        help="Minimum acceptable torch version (default: 1.8.0).",
    )
    args = parser.parse_args(argv)

    ok = check_torch(args.min_version)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
