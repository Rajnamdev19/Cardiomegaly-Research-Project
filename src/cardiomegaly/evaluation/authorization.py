"""Authorization-gated final test evaluation for completed frozen experiments."""

from __future__ import annotations

import json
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
        model.load_state_dict(payload["model_state_dict"], strict=True)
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
        export_evaluation_metadata(
            metadata,
            metadata_path,
            partition="test",
            test_evaluation_authorized=True,
            experiment_id=experiment_id,
            architecture=model.architecture,
            experiment_metadata={
                "training_phase": int(experiment_record["selected_checkpoint_phase"]),
                "selected_epoch": int(experiment_record["selected_checkpoint_epoch"]),
                "validation_roc_auc": float(
                    experiment_record["best_validation_roc_auc"]
                ),
                "validation_loss": float(experiment_record["best_validation_loss"]),
                "horizontal_flip_enabled": bool(
                    experiment_record["horizontal_flip_enabled"]
                ),
                "checkpoint_sha256": str(experiment_record["best_checkpoint_sha256"]),
            },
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
        )
