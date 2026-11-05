"""Authorization-gated final test evaluation for completed frozen experiments."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cardiomegaly.evaluation.metrics import (
    ClassificationMetrics,
    calculate_metrics,
)
from cardiomegaly.evaluation.predictions import (
    EvaluationMetadata,
    PredictionRecord,
    _partition_predictions,
    evaluation_metadata,
    export_evaluation_metadata,
    export_predictions_csv,
)
from cardiomegaly.evaluation.provenance import (
    VerifiedTestDataset,
    load_verified_experiment_lock,
    verify_authorization,
    verify_test_dataset,
)
from cardiomegaly.models.base import TransferLearningModel
from cardiomegaly.training.checkpoint import CheckpointManager


@dataclass(frozen=True)
class TestEvaluationResult:
    """Artifacts and test metrics produced after explicit authorization."""

    predictions: list[PredictionRecord]
    metrics: ClassificationMetrics
    metadata: EvaluationMetadata
    prediction_path: Path
    metadata_path: Path
    missing_state_dict_keys: tuple[str, ...]
    unexpected_state_dict_keys: tuple[str, ...]


class TestEvaluator:
    """Run test inference only for an authorized, complete, frozen experiment."""

    __test__ = False

    def evaluate(
        self,
        *,
        model: TransferLearningModel,
        dataset: VerifiedTestDataset,
        experiment_lock_path: Path,
        authorization_path: Path,
        experiment_id: str,
        output_path: Path,
        batch_size: int = 32,
        device: str | torch.device = "cpu",
        additional_metadata: Mapping[str, str | int | float | bool] | None = None,
        frozen_checkpoint_sha256: str | None = None,
    ) -> TestEvaluationResult:
        """Validate provenance/approval, load the locked checkpoint, then infer."""
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("Inference model must be frozen before evaluation")

        lock_path = Path(experiment_lock_path).resolve()
        lock = load_verified_experiment_lock(lock_path)
        threshold, threshold_provenance = verify_authorization(
            lock_path=lock_path,
            authorization_path=Path(authorization_path),
            lock=lock,
        )
        provenance = verify_test_dataset(dataset, locked_provenance=lock)
        if provenance.partition != "test":
            raise ValueError("Verified dataset is not the final test partition")
        experiment_records = lock.get("experiments")
        if not isinstance(experiment_records, list):
            raise ValueError("Experiment lock has no completed experiment records")
        experiment_record = next(
            (
                record
                for record in experiment_records
                if record.get("experiment_id") == experiment_id
            ),
            None,
        )
        if experiment_record is None:
            raise ValueError("Experiment ID is not included in the experiment lock")
        if experiment_record.get("completion_status") != "completed_successfully":
            raise ValueError("Experiment is not complete")
        if model.architecture != experiment_record.get("architecture"):
            raise ValueError("Inference model architecture does not match lock")
        experiment = Path(experiment_record["experiment_directory"]).resolve()
        checkpoint = Path(experiment_record["best_checkpoint_path"]).resolve()
        completion_marker = experiment / "test_evaluation_completed.json"
        if completion_marker.exists():
            raise ValueError("Final test evaluation has already been completed")
        manager = CheckpointManager()
        expected_checkpoint_sha256 = str(
            experiment_record["best_checkpoint_sha256"]
        )
        if (
            frozen_checkpoint_sha256 is not None
            and frozen_checkpoint_sha256 != expected_checkpoint_sha256
        ):
            raise ValueError("Frozen checkpoint SHA-256 does not match experiment lock")
        actual_checkpoint_sha256 = _sha256_file(checkpoint)
        if (
            actual_checkpoint_sha256 != expected_checkpoint_sha256
            or (
                frozen_checkpoint_sha256 is not None
                and actual_checkpoint_sha256 != frozen_checkpoint_sha256
            )
        ):
            raise ValueError(
                "Selected checkpoint SHA-256 does not match frozen decision and lock"
            )
        payload = manager.load(checkpoint, map_location="cpu")
        if (
            payload.get("phase") != experiment_record["selected_checkpoint_phase"]
            or payload.get("epoch") != experiment_record["selected_checkpoint_epoch"]
            or payload.get("best_validation_roc_auc")
            != experiment_record["best_validation_roc_auc"]
            or payload.get("validation_loss")
            != experiment_record["best_validation_loss"]
        ):
            raise ValueError("Selected checkpoint metadata does not match lock")
        incompatible_keys = model.load_state_dict(
            payload["model_state_dict"], strict=True
        )
        missing_state_dict_keys = tuple(incompatible_keys.missing_keys)
        unexpected_state_dict_keys = tuple(incompatible_keys.unexpected_keys)
        if missing_state_dict_keys or unexpected_state_dict_keys:
            raise RuntimeError("Strict checkpoint loading reported incompatible keys")
        model.requires_grad_(False)
        model.to(torch.device(device))
        model.eval()
        data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
        )
        predictions = _partition_predictions(
            model,
            data_loader,
            expected_partition="test",
            threshold=threshold,
            threshold_provenance=str(threshold_provenance),
            device=device,
        )
        labels = torch.tensor([record.true_label for record in predictions])
        probabilities = torch.tensor(
            [record.predicted_probability for record in predictions]
        )
        metrics = calculate_metrics(labels, probabilities, threshold=threshold)
        metadata = evaluation_metadata(
            threshold=threshold,
            threshold_provenance=str(threshold_provenance),
        )
        prediction_path = export_predictions_csv(predictions, output_path)
        metadata_path = Path(output_path).with_suffix(".metadata.json")
        metadata_fields: dict[str, str | int | float | bool] = {
            "training_phase": int(experiment_record["selected_checkpoint_phase"]),
            "selected_epoch": int(experiment_record["selected_checkpoint_epoch"]),
            "validation_roc_auc": float(
                experiment_record["best_validation_roc_auc"]
            ),
            "validation_loss": float(experiment_record["best_validation_loss"]),
            "horizontal_flip_enabled": bool(
                experiment_record["horizontal_flip_enabled"]
            ),
            "checkpoint_sha256": expected_checkpoint_sha256,
            "strict_state_dict_loading": True,
            "missing_state_dict_keys": json.dumps(missing_state_dict_keys),
            "unexpected_state_dict_keys": json.dumps(unexpected_state_dict_keys),
        }
        if additional_metadata:
            overlap = metadata_fields.keys() & additional_metadata.keys()
            if overlap:
                raise ValueError(
                    "Additional metadata cannot replace experiment fields: "
                    + ", ".join(sorted(overlap))
                )
            metadata_fields.update(additional_metadata)
        export_evaluation_metadata(
            metadata,
            metadata_path,
            partition="test",
            test_evaluation_authorized=True,
            experiment_id=experiment_id,
            architecture=model.architecture,
            experiment_metadata=metadata_fields,
        )
        with completion_marker.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(
                {
                    "experiment_id": experiment_id,
                    "checkpoint_sha256": experiment_record["best_checkpoint_sha256"],
                    "prediction_path": str(prediction_path.resolve()),
                    "metadata_path": str(metadata_path.resolve()),
                },
                output,
                indent=2,
                allow_nan=False,
            )
            output.write("\n")
        return TestEvaluationResult(
            predictions=predictions,
            metrics=metrics,
            metadata=metadata,
            prediction_path=prediction_path,
            metadata_path=metadata_path,
            missing_state_dict_keys=missing_state_dict_keys,
            unexpected_state_dict_keys=unexpected_state_dict_keys,
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
