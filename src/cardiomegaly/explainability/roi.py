"""Normalized elliptical cardiac ROI geometry and explicit freeze control."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

_ROI_FREEZE_TOKEN = object()
_COORDINATE_CONVENTION = "normalized x/(width-1), y/(height-1)"
_CAR_FORMULA = "sum(A_i * M_i) / (sum(A_i) + epsilon)"
_HASH_RE = re.compile(r"[0-9a-f]{64}")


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
class ROIApprovalRecord:
    """Approval evidence kept separate from immutable ROI identity."""

    approved_geometry_sha256: str
    approved_configuration_sha256: str
    approval_scope: str
    record_entry_date: str
    reviewer_name: str | None = None
    reviewer_qualifications: str | None = None
    reviewer_affiliation: str | None = None
    review_date: str | None = None
    written_signature: str | None = None
    reviewed_image_ids: tuple[str, ...] = ()
    schema_version: int = 1
    status: str = "APPROVED"
    evidence_type: str = "verbal_confirmation"
    approval_provenance: str = "researcher_attestation"
    evidence_limitations: tuple[str, ...] = (
        "The approval is recorded as reported by the researcher and is not "
        "independently corroborated.",
        "Reviewer identity, qualifications, affiliation, review date, and "
        "written signature were not supplied.",
        "No reviewed-image identifiers were supplied; this record does not "
        "claim that any specified number of images were individually reviewed.",
    )

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("Unsupported ROI approval-record schema version")
        if self.status != "APPROVED":
            raise ValueError("ROI approval record status must be APPROVED")
        if self.evidence_type != "verbal_confirmation":
            raise ValueError("This approval workflow requires verbal confirmation")
        if self.approval_provenance != "researcher_attestation":
            raise ValueError("Approval provenance must be researcher_attestation")
        if not _HASH_RE.fullmatch(self.approved_geometry_sha256):
            raise ValueError("Approved geometry SHA-256 is invalid")
        if not _HASH_RE.fullmatch(self.approved_configuration_sha256):
            raise ValueError("Approved configuration SHA-256 is invalid")
        if not self.approval_scope.strip():
            raise ValueError("Approval scope must be explicit")
        try:
            date.fromisoformat(self.record_entry_date)
            if self.review_date is not None:
                date.fromisoformat(self.review_date)
        except ValueError as error:
            raise ValueError("Approval record dates must use ISO format") from error
        if len(set(self.reviewed_image_ids)) != len(self.reviewed_image_ids):
            raise ValueError("Reviewed image identifiers must be unique")
        if not self.evidence_limitations or any(
            not limitation.strip() for limitation in self.evidence_limitations
        ):
            raise ValueError("Approval evidence limitations must be recorded")

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "evidence_type": self.evidence_type,
            "approval_provenance": self.approval_provenance,
            "approved_geometry_sha256": self.approved_geometry_sha256,
            "approved_configuration_sha256": self.approved_configuration_sha256,
            "approval_scope": self.approval_scope,
            "reviewer": {
                "name": self.reviewer_name,
                "qualifications": self.reviewer_qualifications,
                "affiliation": self.reviewer_affiliation,
            },
            "review_date": self.review_date,
            "written_signature": self.written_signature,
            "reviewed_image_ids": list(self.reviewed_image_ids),
            "record_entry_date": self.record_entry_date,
            "evidence_limitations": list(self.evidence_limitations),
        }

    @property
    def approval_record_sha256(self) -> str:
        return _canonical_sha256(self.payload())

    def to_dict(self) -> dict[str, object]:
        return {
            **self.payload(),
            "approval_record_sha256": self.approval_record_sha256,
        }


@dataclass(frozen=True)
class ROIConfiguration:
    """Ellipse, image geometry, numerical stabilizer, and approval reference."""

    ellipse: EllipseParameters
    image_width: int
    image_height: int
    epsilon: float
    status: str = "PROVISIONAL"
    review_image_ids: tuple[str, ...] = ()
    review_date: str | None = None
    approval_status: bool = False
    approval_record_sha256: str | None = None
    approval_record_reference: str | None = None
    approval_record: ROIApprovalRecord | None = None
    schema_version: int = 2
    legacy_configuration_sha256: str | None = field(
        default=None, repr=False, compare=False
    )
    _freeze_token: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("ROI image dimensions must be positive")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("ROI epsilon must be finite and positive")
        if self.schema_version not in {1, 2}:
            raise ValueError("Unsupported ROI configuration schema version")
        if self.status not in {"PROVISIONAL", "FROZEN"}:
            raise ValueError("ROI status must be PROVISIONAL or FROZEN")
        if self.status == "PROVISIONAL" and self.approval_status:
            raise ValueError("A provisional ROI cannot have approval status")
        if self.status == "FROZEN":
            if self._freeze_token is not _ROI_FREEZE_TOKEN:
                raise ValueError(
                    "A frozen ROI must be created by explicit ROI approval"
                )
            if not self.approval_status:
                raise ValueError("A frozen ROI requires explicit approval")
            if self.schema_version == 1:
                if not self.review_image_ids or not self.review_date:
                    raise ValueError(
                        "A legacy frozen ROI requires its historical review fields"
                    )
                try:
                    date.fromisoformat(self.review_date)
                except ValueError as error:
                    raise ValueError("review_date must be an ISO date") from error
            elif (
                not self.approval_record_sha256
                or not self.approval_record_reference
                or self.approval_record is None
            ):
                raise ValueError(
                    "A frozen ROI requires a bound, reproducible approval record"
                )
            elif (
                self.approval_record.approval_record_sha256
                != self.approval_record_sha256
            ):
                raise ValueError("ROI approval-record hash mismatch")
            elif (
                self.approval_record.approved_geometry_sha256
                != self.geometry_sha256
                or self.approval_record.approved_configuration_sha256
                != self.immutable_configuration_sha256
            ):
                raise ValueError("ROI approval record is bound to another geometry")
        elif any(
            (
                self.approval_record_sha256,
                self.approval_record_reference,
                self.approval_record,
            )
        ):
            raise ValueError("A provisional ROI cannot contain approval metadata")

    @property
    def geometry_payload(self) -> dict[str, object]:
        mask = create_ellipse_mask(
            self.image_height,
            self.image_width,
            self.ellipse,
        )
        y_coordinates, x_coordinates = torch.where(mask != 0)
        if not x_coordinates.numel():
            bounds: dict[str, int] | None = None
        else:
            bounds = {
                "x_min": int(x_coordinates.min().item()),
                "x_max": int(x_coordinates.max().item()),
                "y_min": int(y_coordinates.min().item()),
                "y_max": int(y_coordinates.max().item()),
            }
        mask_pixels = int(mask.sum().item())
        total_pixels = self.image_width * self.image_height
        return {
            "ellipse": self.ellipse.to_dict(),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "coordinate_convention": _COORDINATE_CONVENTION,
            "mask_pixels": mask_pixels,
            "geometric_coverage_fraction": mask_pixels / total_pixels,
            "geometric_coverage_percent": 100 * mask_pixels / total_pixels,
            "bounds": bounds,
        }

    @property
    def geometry_sha256(self) -> str:
        return _canonical_sha256(
            {
                "geometry_schema_version": 1,
                **self.geometry_payload,
            }
        )

    @property
    def configuration_payload(self) -> dict[str, object]:
        return {
            "configuration_schema_version": 2,
            "geometry_sha256": self.geometry_sha256,
            "epsilon": self.epsilon,
            "car_formula": _CAR_FORMULA,
        }

    @property
    def immutable_configuration_sha256(self) -> str:
        """Hash the geometry and CAR calculation settings, excluding approval."""
        return _canonical_sha256(self.configuration_payload)

    @property
    def configuration_sha256(self) -> str:
        if self.schema_version == 1 and self.legacy_configuration_sha256:
            return self.legacy_configuration_sha256
        return self.immutable_configuration_sha256

    def to_dict(self) -> dict[str, object]:
        if self.schema_version == 1:
            return {
                "ellipse": self.ellipse.to_dict(),
                "image_width": self.image_width,
                "image_height": self.image_height,
                "coordinate_convention": _COORDINATE_CONVENTION,
                "epsilon": self.epsilon,
                "status": self.status,
                "review_image_ids": list(self.review_image_ids),
                "review_date": self.review_date,
                "approval_status": self.approval_status,
                "configuration_sha256": self.configuration_sha256,
            }
        return {
            "schema_version": 2,
            "ellipse": self.ellipse.to_dict(),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "coordinate_convention": _COORDINATE_CONVENTION,
            "epsilon": self.epsilon,
            "geometry": self.geometry_payload,
            "configuration": self.configuration_payload,
            "geometry_sha256": self.geometry_sha256,
            "configuration_sha256": self.configuration_sha256,
            "status": self.status,
            "approval_status": self.approval_status,
            "review_image_ids": list(self.review_image_ids),
            "review_date": self.review_date,
            "approval_record_sha256": self.approval_record_sha256,
            "approval_record_reference": self.approval_record_reference,
            "approval_record": (
                None
                if self.approval_record is None
                else self.approval_record.to_dict()
            ),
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
    return (normalized_distance <= 1).to(dtype=torch.uint8)


def assert_narrow_candidate_1(configuration: ROIConfiguration) -> None:
    """Require the exact retained Narrow Candidate 1 geometry."""
    expected_ellipse = EllipseParameters(0.50, 0.58, 0.28, 0.32)
    if (
        configuration.image_width != 128
        or configuration.image_height != 128
        or configuration.ellipse != expected_ellipse
    ):
        raise ValueError("ROI geometry is not the approved Narrow Candidate 1")
    metrics = configuration.geometry_payload
    if (
        metrics["mask_pixels"] != 4540
        or metrics["geometric_coverage_percent"] != 27.7099609375
        or metrics["bounds"]
        != {"x_min": 28, "x_max": 99, "y_min": 34, "y_max": 114}
    ):
        raise ValueError("Narrow Candidate 1 derived geometry metrics do not match")


def create_researcher_reported_verbal_approval(
    configuration: ROIConfiguration,
    *,
    record_entry_date: str,
) -> ROIApprovalRecord:
    """Create an approval record without inventing reviewer details or date."""
    return ROIApprovalRecord(
        approved_geometry_sha256=configuration.geometry_sha256,
        approved_configuration_sha256=configuration.immutable_configuration_sha256,
        approval_scope="Narrow Candidate 1 for exploratory CAR analysis",
        record_entry_date=record_entry_date,
    )


def freeze_roi_configuration(
    configuration: ROIConfiguration,
    *,
    approval_record: ROIApprovalRecord,
    approval_record_reference: str,
    expected_geometry_sha256: str,
    expected_configuration_sha256: str,
) -> ROIConfiguration:
    """Freeze a provisional ROI after verifying immutable identity and approval."""
    if configuration.status != "PROVISIONAL":
        raise ValueError("Only a provisional ROI may be frozen")
    if not approval_record_reference.strip():
        raise ValueError("Approval-record reference must be explicit")
    if configuration.geometry_sha256 != expected_geometry_sha256:
        raise ValueError("ROI geometry SHA-256 does not match the expected value")
    if (
        configuration.immutable_configuration_sha256
        != expected_configuration_sha256
    ):
        raise ValueError("ROI configuration SHA-256 does not match the expected value")
    if (
        approval_record.approved_geometry_sha256 != configuration.geometry_sha256
        or approval_record.approved_configuration_sha256
        != configuration.immutable_configuration_sha256
    ):
        raise ValueError("Approval record is not bound to this ROI geometry/config")
    if approval_record.approval_scope != (
        "Narrow Candidate 1 for exploratory CAR analysis"
    ):
        raise ValueError("Approval record scope does not match this CAR analysis")
    return ROIConfiguration(
        ellipse=configuration.ellipse,
        image_width=configuration.image_width,
        image_height=configuration.image_height,
        epsilon=configuration.epsilon,
        status="FROZEN",
        approval_status=True,
        approval_record_sha256=approval_record.approval_record_sha256,
        approval_record_reference=approval_record_reference,
        approval_record=approval_record,
        schema_version=2,
        _freeze_token=_ROI_FREEZE_TOKEN,
    )


def save_roi_approval_record(
    approval_record: ROIApprovalRecord,
    output_path: Path,
) -> Path:
    """Save an approval record without overwriting an earlier decision."""
    return _write_json_no_overwrite(approval_record.to_dict(), output_path)


def save_roi_configuration(
    configuration: ROIConfiguration,
    output_path: Path,
) -> Path:
    """Save an ROI JSON artifact without overwriting an earlier decision."""
    return _write_json_no_overwrite(configuration.to_dict(), output_path)


def load_roi_approval_record(path: Path) -> ROIApprovalRecord:
    """Load an approval record and verify its canonical content hash."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
        reviewer = payload["reviewer"]
        record = ROIApprovalRecord(
            approved_geometry_sha256=payload["approved_geometry_sha256"],
            approved_configuration_sha256=payload["approved_configuration_sha256"],
            approval_scope=payload["approval_scope"],
            record_entry_date=payload["record_entry_date"],
            reviewer_name=reviewer["name"],
            reviewer_qualifications=reviewer["qualifications"],
            reviewer_affiliation=reviewer["affiliation"],
            review_date=payload["review_date"],
            written_signature=payload["written_signature"],
            reviewed_image_ids=tuple(payload["reviewed_image_ids"]),
            schema_version=int(payload["schema_version"]),
            status=payload["status"],
            evidence_type=payload["evidence_type"],
            approval_provenance=payload["approval_provenance"],
            evidence_limitations=tuple(payload["evidence_limitations"]),
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid ROI approval record {source}: {error}") from error
    if payload.get("approval_record_sha256") != record.approval_record_sha256:
        raise ValueError("ROI approval-record hash does not match its contents")
    return record


def load_roi_configuration(path: Path) -> ROIConfiguration:
    """Load legacy or current ROI JSON and verify all stored identities."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
        if payload.get("schema_version") == 2:
            geometry = payload["geometry"]
            ellipse = EllipseParameters(**geometry["ellipse"])
            approval_payload = payload.get("approval_record")
            approval_record = (
                None
                if approval_payload is None
                else _approval_record_from_payload(approval_payload)
            )
            configuration = ROIConfiguration(
                ellipse=ellipse,
                image_width=int(geometry["image_width"]),
                image_height=int(geometry["image_height"]),
                epsilon=float(payload["configuration"]["epsilon"]),
                status=str(payload["status"]),
                review_image_ids=tuple(payload.get("review_image_ids", ())),
                review_date=payload.get("review_date"),
                approval_status=bool(payload.get("approval_status", False)),
                approval_record_sha256=payload.get("approval_record_sha256"),
                approval_record_reference=payload.get("approval_record_reference"),
                approval_record=approval_record,
                schema_version=2,
                _freeze_token=(
                    _ROI_FREEZE_TOKEN if payload.get("status") == "FROZEN" else None
                ),
            )
            if payload.get("geometry_sha256") != configuration.geometry_sha256:
                raise ValueError("ROI geometry hash does not match its contents")
            if (
                payload.get("configuration_sha256")
                != configuration.configuration_sha256
            ):
                raise ValueError("ROI configuration hash does not match its contents")
            if geometry != configuration.geometry_payload:
                raise ValueError("Stored ROI geometry metrics do not match its mask")
            compatibility_fields = {
                "ellipse": configuration.ellipse.to_dict(),
                "image_width": configuration.image_width,
                "image_height": configuration.image_height,
                "coordinate_convention": _COORDINATE_CONVENTION,
                "epsilon": configuration.epsilon,
            }
            if any(
                payload.get(key) != value
                for key, value in compatibility_fields.items()
            ):
                raise ValueError("Legacy-compatible ROI fields are inconsistent")
            if payload.get("configuration") != configuration.configuration_payload:
                raise ValueError("Stored ROI configuration payload is inconsistent")
            return configuration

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
            schema_version=1,
            legacy_configuration_sha256=payload.get("configuration_sha256"),
            _freeze_token=(
                _ROI_FREEZE_TOKEN if payload.get("status") == "FROZEN" else None
            ),
        )
        if payload.get("configuration_sha256") != _legacy_configuration_sha256(
            configuration
        ):
            raise ValueError("Legacy ROI configuration hash does not match contents")
        return configuration
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid ROI configuration {source}: {error}") from error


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


def _approval_record_from_payload(payload: dict[str, Any]) -> ROIApprovalRecord:
    try:
        reviewer = payload["reviewer"]
        record = ROIApprovalRecord(
            approved_geometry_sha256=payload["approved_geometry_sha256"],
            approved_configuration_sha256=payload["approved_configuration_sha256"],
            approval_scope=payload["approval_scope"],
            record_entry_date=payload["record_entry_date"],
            reviewer_name=reviewer["name"],
            reviewer_qualifications=reviewer["qualifications"],
            reviewer_affiliation=reviewer["affiliation"],
            review_date=payload["review_date"],
            written_signature=payload["written_signature"],
            reviewed_image_ids=tuple(payload["reviewed_image_ids"]),
            schema_version=int(payload["schema_version"]),
            status=payload["status"],
            evidence_type=payload["evidence_type"],
            approval_provenance=payload["approval_provenance"],
            evidence_limitations=tuple(payload["evidence_limitations"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid embedded ROI approval record: {error}") from error
    if payload.get("approval_record_sha256") != record.approval_record_sha256:
        raise ValueError("Embedded ROI approval-record hash mismatch")
    return record


def _legacy_configuration_sha256(configuration: ROIConfiguration) -> str:
    payload = {
        "ellipse": configuration.ellipse.to_dict(),
        "image_width": configuration.image_width,
        "image_height": configuration.image_height,
        "coordinate_convention": _COORDINATE_CONVENTION,
        "epsilon": configuration.epsilon,
        "status": configuration.status,
        "review_image_ids": list(configuration.review_image_ids),
        "review_date": configuration.review_date,
        "approval_status": configuration.approval_status,
    }
    return _canonical_sha256(payload)


def _canonical_sha256(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_json_no_overwrite(payload: dict[str, object], output_path: Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except FileExistsError:
        raise FileExistsError(f"Refusing to overwrite ROI artifact: {path}") from None
    return path
