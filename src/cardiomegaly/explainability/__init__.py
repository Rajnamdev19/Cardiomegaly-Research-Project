"""Grad-CAM, cardiac ROI review, and cardiac-attention analysis."""

from cardiomegaly.explainability.car import calculate_cardiac_attention_ratio
from cardiomegaly.explainability.gradcam import (
    GradCAMResult,
    generate_gradcam,
    normalize_activation_map,
    resolve_target_layer,
)
from cardiomegaly.explainability.roi import (
    EllipseParameters,
    ROIConfiguration,
    create_ellipse_mask,
    freeze_roi_configuration,
)

__all__ = [
    "EllipseParameters",
    "GradCAMResult",
    "ROIConfiguration",
    "calculate_cardiac_attention_ratio",
    "create_ellipse_mask",
    "freeze_roi_configuration",
    "generate_gradcam",
    "normalize_activation_map",
    "resolve_target_layer",
]
