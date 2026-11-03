"""Normalized elliptical cardiac ROI geometry and explicit freeze control."""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import torch
from torch import Tensor

_ROI_FREEZE_TOKEN = object()


@dataclass(frozen=True)
class EllipseParameters:
    """Ellipse coordinates normalized to image extents in [0, 1]."""

    center_x: float
    center_y: float
    radius_x: float
    radius_y: float

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        values = (self.center_x, self.center_y, self.radius_x, self.radius_y)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("ellipse parameters must be finite")
        if not (0 <= self.center_x <= 1 and 0 <= self.center_y <= 1):
            raise ValueError("ellipse center coordinates must be within [0, 1]")
        if not (0 < self.radius_x <= 1 and 0 < self.radius_y <= 1):
            raise ValueError("ellipse radii must be positive and at most 1")
        if (
            self.center_x - self.radius_x < 0
            or self.center_x + self.radius_x > 1
            or self.center_y - self.radius_y < 0
            or self.center_y + self.radius_y > 1
        ):
            raise ValueError("ellipse must fit within normalized image boundaries")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ROIConfiguration:
    """Ellipse, image geometry, numerical stabilizer, and review state."""

    ellipse: EllipseParameters
    image_width: int
    image_height: int
    epsilon: float
    status: str = "PROVISIONAL"
    review_image_ids: tuple[str, ...] = ()
    review_date: str | None = None
    approval_status: bool = False
    _freeze_token: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("ROI image dimensions must be positive")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("ROI epsilon must be finite and positive")
        if self.status not in {"PROVISIONAL", "FROZEN"}:
            raise ValueError("ROI status must be PROVISIONAL or FROZEN")
        if self.status == "PROVISIONAL" and self.approval_status:
            raise ValueError("A provisional ROI cannot have approval status")
        if self.status == "FROZEN":
            if self._freeze_token is not _ROI_FREEZE_TOKEN:
                raise ValueError(
                    "A frozen ROI must be created by explicit ROI approval"
                )
            if (
                not self.approval_status
                or not self.review_image_ids
                or not self.review_date
            ):
                raise ValueError("A frozen ROI requires explicit approval and review")
            try:
                date.fromisoformat(self.review_date)
            except ValueError as error:
                raise ValueError("review_date must be an ISO date") from error

    @property
    def configuration_sha256(self) -> str:
        payload = {
            "ellipse": self.ellipse.to_dict(),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "coordinate_convention": "normalized x/(width-1), y/(height-1)",
            "epsilon": self.epsilon,
            "status": self.status,
            "review_image_ids": list(self.review_image_ids),
            "review_date": self.review_date,
            "approval_status": self.approval_status,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {
            "ellipse": self.ellipse.to_dict(),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "coordinate_convention": "normalized x/(width-1), y/(height-1)",
            "epsilon": self.epsilon,
            "status": self.status,
            "review_image_ids": list(self.review_image_ids),
            "review_date": self.review_date,
            "approval_status": self.approval_status,
            "configuration_sha256": self.configuration_sha256,
        }


def create_ellipse_mask(
    image_height: int,
    image_width: int,
    ellipse: EllipseParameters,
) -> Tensor:
    """Create a binary mask using pixel-center normalized coordinates."""
    if image_height <= 0 or image_width <= 0:
        raise ValueError("image dimensions must be positive")
    ellipse.validate()
    x_coordinates = (
        torch.full((image_width,), 0.5, dtype=torch.float64)
        if image_width == 1
        else torch.linspace(0, 1, image_width, dtype=torch.float64)
    )
    y_coordinates = (
        torch.full((image_height,), 0.5, dtype=torch.float64)
        if image_height == 1
        else torch.linspace(0, 1, image_height, dtype=torch.float64)
    )
    x_distance = (
        (x_coordinates.unsqueeze(0) - ellipse.center_x) / ellipse.radius_x
    ).square()
    y_distance = (
        (y_coordinates.unsqueeze(1) - ellipse.center_y) / ellipse.radius_y
    ).square()
    normalized_distance: Tensor = x_distance + y_distance
    mask: Tensor = (normalized_distance <= 1).to(dtype=torch.uint8)
    return mask


def freeze_roi_configuration(
    configuration: ROIConfiguration,
    *,
    reviewed_image_ids: tuple[str, ...],
    review_date: str,
    approved: bool,
) -> ROIConfiguration:
    """Return a frozen ROI only after explicit human approval and review."""
    if configuration.status != "PROVISIONAL":
        raise ValueError("Only a provisional ROI may be frozen")
    if not approved:
        raise ValueError("ROI freeze requires explicit approval")
    if not reviewed_image_ids or any(not image_id for image_id in reviewed_image_ids):
        raise ValueError("reviewed_image_ids must contain reviewed image identifiers")
    if len(set(reviewed_image_ids)) != len(reviewed_image_ids):
        raise ValueError("reviewed_image_ids must be unique")
    try:
        date.fromisoformat(review_date)
    except ValueError as error:
        raise ValueError("review_date must be an ISO date") from error
    return ROIConfiguration(
        ellipse=configuration.ellipse,
        image_width=configuration.image_width,
        image_height=configuration.image_height,
        epsilon=configuration.epsilon,
        status="FROZEN",
        review_image_ids=reviewed_image_ids,
        review_date=review_date,
        approval_status=True,
        _freeze_token=_ROI_FREEZE_TOKEN,
    )


def save_roi_configuration(
    configuration: ROIConfiguration,
    output_path: Path,
) -> Path:
    """Save an ROI JSON artifact without overwriting an earlier decision."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(configuration.to_dict(), stream, indent=2, allow_nan=False)
            stream.write("\n")
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite ROI configuration: {path}"
        ) from None
    return path


def load_roi_configuration(path: Path) -> ROIConfiguration:
    """Load a persisted ROI and verify its canonical configuration hash."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        ellipse = EllipseParameters(**payload["ellipse"])
        configuration = ROIConfiguration(
            ellipse=ellipse,
            image_width=int(payload["image_width"]),
            image_height=int(payload["image_height"]),
            epsilon=float(payload["epsilon"]),
            status=str(payload["status"]),
            review_image_ids=tuple(payload.get("review_image_ids", ())),
            review_date=payload.get("review_date"),
            approval_status=bool(payload.get("approval_status", False)),
            _freeze_token=(
                _ROI_FREEZE_TOKEN if payload.get("status") == "FROZEN" else None
            ),
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid ROI configuration {path}: {error}") from error
    if payload.get("configuration_sha256") != configuration.configuration_sha256:
        raise ValueError("ROI configuration hash does not match its contents")
    return configuration


def load_configured_roi(config_path: Path) -> ROIConfiguration:
    """Read the explicit candidate ellipse and CAR epsilon from TOML."""
    try:
        with Path(config_path).open("rb") as stream:
            payload = tomllib.load(stream)["explainability"]["roi"]
        ellipse = EllipseParameters(
            center_x=float(payload["center_x"]),
            center_y=float(payload["center_y"]),
            radius_x=float(payload["radius_x"]),
            radius_y=float(payload["radius_y"]),
        )
        return ROIConfiguration(
            ellipse=ellipse,
            image_width=int(payload["image_width"]),
            image_height=int(payload["image_height"]),
            epsilon=float(payload["epsilon"]),
            status=str(payload["status"]),
        )
    except (OSError, KeyError, TypeError, ValueError, tomllib.TOMLDecodeError) as error:
        raise ValueError(
            f"Cannot load configured ROI from {config_path}: {error}"
        ) from error
