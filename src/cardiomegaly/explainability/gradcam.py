"""Binary-class Grad-CAM using architecture-specific spatial feature blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from cardiomegaly.models.base import TransferLearningModel

TARGET_LAYER_PATHS = {
    "resnet18": "layer4.1",
    "efficientnet_b0": "features.8",
    "mobilenet_v2": "features.18",
}


@dataclass(frozen=True)
class GradCAMResult:
    """Raw and normalized single-image Grad-CAM plus prediction provenance."""

    raw_map: Tensor
    normalized_map: Tensor
    predicted_class: int
    target_class: int
    logit: float
    predicted_probability: float
    target_layer_name: str
    checkpoint_identifier: str | None
    checkpoint_sha256: str | None


def resolve_target_layer(model: TransferLearningModel) -> nn.Module:
    """Resolve the architecture's final spatial feature block."""
    try:
        target_path = TARGET_LAYER_PATHS[model.architecture]
    except KeyError as error:
        supported = ", ".join(sorted(TARGET_LAYER_PATHS))
        raise ValueError(
            f"Unsupported Grad-CAM architecture {model.architecture!r}; "
            f"supported architectures: {supported}"
        ) from error
    try:
        layer = model.backbone.get_submodule(target_path)
    except AttributeError as error:
        raise ValueError(
            f"Grad-CAM target module {target_path!r} is missing for "
            f"{model.architecture}"
        ) from error
    if not isinstance(layer, nn.Module):
        raise TypeError(f"Grad-CAM target {target_path!r} is not a module")
    return layer


def generate_gradcam(
    model: TransferLearningModel,
    inputs: Tensor,
    *,
    target_class: int | None = None,
    checkpoint_identifier: str | None = None,
    checkpoint_sha256: str | None = None,
) -> GradCAMResult:
    """Generate a 128-or-input-sized, nonnegative Grad-CAM for a one-logit model."""
    if not isinstance(inputs, Tensor) or inputs.ndim != 4 or inputs.shape[0] != 1:
        raise ValueError("inputs must have shape (1, channels, height, width)")
    if inputs.shape[1] != 3 or inputs.shape[2] <= 0 or inputs.shape[3] <= 0:
        raise ValueError("inputs must contain three channels and positive dimensions")
    if not torch.isfinite(inputs).all():
        raise ValueError("inputs must contain only finite values")
    if target_class not in (None, 0, 1):
        raise ValueError("target_class must be 0, 1, or None")

    target_path = TARGET_LAYER_PATHS.get(model.architecture)
    target_layer = resolve_target_layer(model)
    activations: list[Tensor] = []

    def capture(_module: nn.Module, _arguments: tuple[Any, ...], output: Any) -> None:
        if not isinstance(output, Tensor) or output.ndim != 4:
            raise ValueError("Grad-CAM target must return a 4D spatial tensor")
        activations.append(output)

    handle = target_layer.register_forward_hook(capture)
    model.eval()
    try:
        gradient_inputs = (
            inputs.detach()
            .to(device=next(model.parameters()).device)
            .requires_grad_(True)
        )
        logits = model(gradient_inputs)
        if logits.shape != (1, 1):
            raise ValueError("Grad-CAM requires exactly one output logit per image")
        if not torch.isfinite(logits).all():
            raise ValueError("model produced a non-finite logit")
        if len(activations) != 1:
            raise RuntimeError("Grad-CAM target hook must run exactly once")
        activation = activations[0]
        if not activation.requires_grad:
            raise RuntimeError("Grad-CAM target activation is not differentiable")

        logit = logits[0, 0]
        predicted_class = int((logit >= 0).item())
        resolved_target_class = (
            predicted_class if target_class is None else target_class
        )
        target_score = logit if resolved_target_class == 1 else -logit
        gradients = torch.autograd.grad(
            target_score,
            activation,
            retain_graph=False,
            create_graph=False,
        )[0]
        channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((channel_weights * activation).sum(dim=1, keepdim=True))
        raw_map = functional.interpolate(
            cam,
            size=inputs.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0].detach()
        normalized_map = normalize_activation_map(raw_map)
        probability = float(torch.sigmoid(logit.detach()).item())
        return GradCAMResult(
            raw_map=raw_map.cpu(),
            normalized_map=normalized_map.cpu(),
            predicted_class=predicted_class,
            target_class=resolved_target_class,
            logit=float(logit.detach().item()),
            predicted_probability=probability,
            target_layer_name=str(target_path),
            checkpoint_identifier=checkpoint_identifier,
            checkpoint_sha256=checkpoint_sha256,
        )
    finally:
        handle.remove()


def normalize_activation_map(activation_map: Tensor) -> Tensor:
    """Normalize a finite nonnegative map by its maximum; zero maps stay zero."""
    if not isinstance(activation_map, Tensor) or activation_map.numel() == 0:
        raise ValueError("activation_map must be a non-empty tensor")
    if not torch.isfinite(activation_map).all():
        raise ValueError("activation_map must contain only finite values")
    if torch.any(activation_map < 0):
        raise ValueError("activation_map must be nonnegative")
    maximum = activation_map.max()
    if maximum.item() == 0:
        return torch.zeros_like(activation_map)
    return (activation_map / maximum).clamp(0, 1)
