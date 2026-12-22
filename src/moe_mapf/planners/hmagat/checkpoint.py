"""Safe strict loading for official HMAGAT state-dict checkpoints."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

from moe_mapf.planners.hmagat.model import OfficialHMAGATNet
from moe_mapf.planners.hmagat.temperature import (
    HMAGAT_TEMPERATURE_EMBEDDING,
    HMAGATTemperatureActor,
)


def load_official_hmagat_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device,
) -> OfficialHMAGATNet:
    """Load an official HMAGAT ``best.pt`` state dict without pickle execution."""
    return _load(
        path,
        device=device,
        factory=OfficialHMAGATNet,
        label="HMAGAT",
        contract="proroklab/hmagat checkpoints/hmagat/best.pt",
    )


def load_hmagat_temperature_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device,
    embedding_size: int = HMAGAT_TEMPERATURE_EMBEDDING,
    min_value: float = 0.5,
    max_value: float = 0.9,
) -> HMAGATTemperatureActor:
    """Load an official HMAGAT temperature-module ``epoch_43.pt`` state dict."""
    return _load(
        path,
        device=device,
        factory=lambda: HMAGATTemperatureActor(
            embedding_size=embedding_size,
            min_value=min_value,
            max_value=max_value,
        ),
        label="HMAGAT temperature module",
        contract=("proroklab/hmagat checkpoints/hmagat_temperature_module/epoch_43.pt"),
    )


def _load(
    path: str | Path,
    *,
    device: str | torch.device,
    factory,
    label: str,
    contract: str,
) -> nn.Module:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"Official {label} checkpoint not found at {resolved}. "
            "Download it from the pinned proroklab/hmagat commit and place it "
            "at this path; weights are not redistributed with this repository."
        )
    if not resolved.is_file():
        raise ValueError(
            f"Official {label} checkpoint must be a regular file: {resolved}"
        )

    resolved_device = _validate_available_device(device, label)
    with torch.random.fork_rng(devices=[]):
        model = factory()
    try:
        payload = torch.load(
            resolved,
            map_location=resolved_device,
            weights_only=True,
        )
    except Exception as error:
        raise ValueError(
            f"Failed to load official {label} checkpoint at "
            f"{resolved} with weights_only=True: {error}"
        ) from error
    state = _validate_state_dict(payload, resolved, label)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(
            f"Incompatible official {label} checkpoint at "
            f"{resolved}; expected {contract} contract: {error}"
        ) from error
    return model.to(resolved_device).eval()


def _validate_available_device(device: str | torch.device, label: str) -> torch.device:
    try:
        resolved_device = torch.device(device)
    except (RuntimeError, TypeError) as error:
        raise ValueError(
            f"invalid {label} checkpoint device {device!r}: {error}"
        ) from error

    if resolved_device.type == "cpu":
        return resolved_device
    if resolved_device.type == "cuda":
        if not torch.cuda.is_available() or (
            resolved_device.index is not None
            and resolved_device.index >= torch.cuda.device_count()
        ):
            raise ValueError(f"CUDA device is unavailable: {resolved_device}")
        return resolved_device
    if resolved_device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if (
            mps_backend is None
            or not mps_backend.is_available()
            or resolved_device.index not in (None, 0)
        ):
            raise ValueError(f"MPS device is unavailable: {resolved_device}")
        return resolved_device
    raise ValueError(f"unsupported {label} checkpoint device: {resolved_device}")


def _validate_state_dict(
    payload: object, path: Path, label: str
) -> Mapping[str, torch.Tensor]:
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError(
            f"Official {label} checkpoint at {path} must be a non-empty state dict"
        )
    if any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor)
        for key, value in payload.items()
    ):
        raise ValueError(
            f"Official {label} checkpoint at "
            f"{path} must contain string keys and torch.Tensor values"
        )
    return payload
