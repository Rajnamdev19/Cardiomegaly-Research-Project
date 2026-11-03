"""Synthetic integration tests for the manifest-to-tensor pipeline."""

import csv
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from cardiomegaly.data.configuration import (
    load_data_pipeline_config,
    save_effective_configuration,
)
from cardiomegaly.data.dataset import (
    ManifestImageDataset,
    _seed_worker,
    build_data_loader,
    create_dataset,
    seed_data_pipeline,
)
from cardiomegaly.data.preprocessing import build_image_transform

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.toml"


class ManifestDatasetIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.config = load_data_pipeline_config(CONFIG_PATH)
        self.manifest_path = self.root / "split_manifest.csv"
        self.records: list[dict[str, str]] = []
        self._write_synthetic_manifest()

    def _write_synthetic_manifest(self) -> None:
        for partition in ("train", "validation", "test"):
            for index in range(6 if partition == "train" else 2):
                directory_label = "true" if index % 2 else "false"
                relative_path = (
                    Path("images") / partition / directory_label / f"{index}.png"
                )
                image_path = self.root / relative_path
                image_path.parent.mkdir(parents=True, exist_ok=True)
                pixels = bytes(
                    (x * 3 + y * 5 + index * 19) % 256
                    for y in range(128)
                    for x in range(128)
                )
                Image.frombytes("L", (128, 128), pixels).save(image_path)
                self.records.append(
                    {
                        "relative_path": relative_path.as_posix(),
                        "directory_label": directory_label,
                        "final_partition": partition,
                    }
                )

        with self.manifest_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=(
                    "relative_path",
                    "directory_label",
                    "final_partition",
                ),
            )
            writer.writeheader()
            writer.writerows(self.records)

    def _dataset(
        self, partition: str, horizontal_flip: bool = False
    ) -> ManifestImageDataset:
        return ManifestImageDataset(
            manifest_path=self.manifest_path,
            dataset_root=self.root,
            partition=partition,
            label_mapping=self.config.label_mapping,
            transform=build_image_transform(
                self.config.preprocessing,
                training=partition == "train",
                horizontal_flip_enabled=horizontal_flip,
            ),
            image_size=self.config.preprocessing.image_size,
        )

    def test_manifest_filtering_labels_and_tensor_shapes(self) -> None:
        dataset = self._dataset("validation")

        self.assertEqual(len(dataset), 2)
        for image, label in dataset:
            self.assertEqual(tuple(image.shape), (3, 128, 128))
            self.assertEqual(image.dtype, torch.float32)
            self.assertIn(label.item(), (0.0, 1.0))

    def test_label_mapping_is_explicit_and_uses_configured_positive_value(self) -> None:
        dataset = self._dataset("validation")

        for index, row in enumerate(
            record
            for record in self.records
            if record["final_partition"] == "validation"
        ):
            _, label = dataset[index]
            expected = self.config.label_mapping[row["directory_label"]]
            self.assertEqual(label.item(), float(expected))

    def test_training_augmentation_returns_normalized_tensors(self) -> None:
        dataset = self._dataset("train", horizontal_flip=True)
        image, label = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 128, 128))
        self.assertTrue(torch.isfinite(image).all())
        self.assertIn(label.item(), (0.0, 1.0))

    def test_validation_and_test_modes_produce_identical_deterministic_samples(
        self,
    ) -> None:
        validation = self._dataset("validation")
        testing = self._dataset("test")

        validation_tensor, validation_label = validation[0]
        testing_tensor, testing_label = testing[0]
        self.assertTrue(torch.equal(validation_tensor, testing_tensor))
        self.assertEqual(validation_label.item(), testing_label.item())

    def test_dataloader_batches_and_training_shuffle_are_reproducible(self) -> None:
        first = build_data_loader(
            self._dataset("train"), config=self.config, batch_size=2, seed=42
        )
        second = build_data_loader(
            self._dataset("train"), config=self.config, batch_size=2, seed=42
        )
        third = build_data_loader(
            self._dataset("train"), config=self.config, batch_size=2, seed=43
        )
        first_order = list(first.sampler)
        second_order = list(second.sampler)
        third_order = list(third.sampler)

        self.assertEqual(len(first_order), 6)
        self.assertEqual(first_order, second_order)
        self.assertNotEqual(first_order, third_order)
        batch, labels = next(iter(first))
        self.assertEqual(tuple(batch.shape), (2, 3, 128, 128))
        self.assertEqual(tuple(labels.shape), (2,))

    def test_seed_function_reproduces_python_numpy_and_torch_random_values(
        self,
    ) -> None:
        seed_data_pipeline(42)
        first_values = (
            random.random(),
            float(np.random.rand()),
            float(torch.rand(1).item()),
        )
        seed_data_pipeline(42)
        second_values = (
            random.random(),
            float(np.random.rand()),
            float(torch.rand(1).item()),
        )

        self.assertEqual(first_values, second_values)

    def test_validation_and_testing_loaders_do_not_shuffle(self) -> None:
        validation = self._dataset("validation")
        testing = self._dataset("test")

        validation_loader = build_data_loader(
            validation, config=self.config, batch_size=1
        )
        testing_loader = build_data_loader(testing, config=self.config, batch_size=1)
        expected = [validation[index][1].item() for index in range(len(validation))]

        self.assertEqual([labels.item() for _, labels in validation_loader], expected)
        self.assertEqual(
            [labels.item() for _, labels in testing_loader],
            [testing[index][1].item() for index in range(len(testing))],
        )

    def test_config_factory_uses_existing_split_manifest_and_preserves_partitions(
        self,
    ) -> None:
        configured = create_dataset(
            self.config,
            partition="test",
            manifest_path=self.manifest_path,
            dataset_root=self.root,
        )

        self.assertEqual(len(configured), 2)
        self.assertEqual(configured.partition, "test")
        training = create_dataset(
            self.config,
            partition="train",
            horizontal_flip_enabled=True,
            manifest_path=self.manifest_path,
            dataset_root=self.root,
        )
        self.assertEqual(len(training), 6)
        self.assertEqual(training.partition, "train")

    def test_effective_configuration_records_selected_augmentation_condition(
        self,
    ) -> None:
        experiment_directory = self.root / "experiment"
        snapshot_path = save_effective_configuration(
            CONFIG_PATH,
            experiment_directory,
            horizontal_flip_enabled=True,
            batch_size=4,
            seed=1337,
            architecture="resnet18",
            initialization="imagenet",
        )
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))

        self.assertEqual(snapshot["effective_run"]["horizontal_flip_enabled"], True)
        self.assertEqual(snapshot["effective_run"]["seed"], 1337)
        self.assertEqual(snapshot["effective_run"]["batch_size"], 4)
        self.assertEqual(snapshot["effective_run"]["architecture"], "resnet18")
        self.assertEqual(snapshot["effective_run"]["initialization"], "imagenet")
        self.assertEqual(len(snapshot["source_config_sha256"]), 64)
        with self.assertRaises(FileExistsError):
            save_effective_configuration(
                CONFIG_PATH,
                experiment_directory,
                horizontal_flip_enabled=True,
            )

    def test_invalid_loader_arguments_are_reported(self) -> None:
        dataset = self._dataset("train")

        with self.assertRaisesRegex(ValueError, "batch_size"):
            build_data_loader(dataset, config=self.config, batch_size=0)
        with self.assertRaisesRegex(ValueError, "num_workers"):
            build_data_loader(dataset, config=self.config, num_workers=-1)

    def test_manifest_validation_rejects_malformed_and_unsafe_records(self) -> None:
        valid_record = {
            "relative_path": "images/train/false/0.png",
            "directory_label": "false",
            "final_partition": "train",
        }
        cases = (
            ([], ("relative_path",), "missing columns"),
            ([valid_record | {"relative_path": ""}], None, "Empty relative_path"),
            ([valid_record | {"directory_label": "other"}], None, "Unmapped"),
            (
                [valid_record | {"relative_path": str(self.manifest_path.resolve())}],
                None,
                "Absolute image path",
            ),
            (
                [valid_record | {"relative_path": "../outside.png"}],
                None,
                "escapes dataset root",
            ),
            ([], None, "No images found"),
        )
        for index, (records, fieldnames, message) in enumerate(cases):
            with self.subTest(message=message):
                manifest_path = self.root / f"invalid-manifest-{index}.csv"
                columns = fieldnames or (
                    "relative_path",
                    "directory_label",
                    "final_partition",
                )
                with manifest_path.open(
                    "w", encoding="utf-8", newline=""
                ) as manifest_file:
                    writer = csv.DictWriter(manifest_file, fieldnames=columns)
                    writer.writeheader()
                    writer.writerows(records)
                with self.assertRaisesRegex(ValueError, message):
                    ManifestImageDataset(
                        manifest_path=manifest_path,
                        dataset_root=self.root,
                        partition="train",
                        label_mapping=self.config.label_mapping,
                        transform=build_image_transform(
                            self.config.preprocessing, training=False
                        ),
                        image_size=self.config.preprocessing.image_size,
                    )

        with self.assertRaisesRegex(ValueError, "0 and 1"):
            ManifestImageDataset(
                manifest_path=self.manifest_path,
                dataset_root=self.root,
                partition="train",
                label_mapping={"false": 0, "true": 2},
                transform=build_image_transform(
                    self.config.preprocessing, training=False
                ),
                image_size=self.config.preprocessing.image_size,
            )
        with self.assertRaisesRegex(ValueError, "Unsupported partition"):
            ManifestImageDataset(
                manifest_path=self.manifest_path,
                dataset_root=self.root,
                partition="holdout",  # type: ignore[arg-type]
                label_mapping=self.config.label_mapping,
                transform=build_image_transform(
                    self.config.preprocessing, training=False
                ),
                image_size=self.config.preprocessing.image_size,
            )

    def test_missing_manifest_and_worker_seed_errors_are_explicit(self) -> None:
        with self.assertRaisesRegex(OSError, "Cannot read split manifest"):
            ManifestImageDataset(
                manifest_path=self.root / "missing.csv",
                dataset_root=self.root,
                partition="train",
                label_mapping=self.config.label_mapping,
                transform=build_image_transform(
                    self.config.preprocessing, training=False
                ),
                image_size=self.config.preprocessing.image_size,
            )

        def worker_values() -> tuple[float, float]:
            torch.manual_seed(921)
            _seed_worker(0)
            return random.random(), float(np.random.rand())

        self.assertEqual(worker_values(), worker_values())


if __name__ == "__main__":
    unittest.main()
