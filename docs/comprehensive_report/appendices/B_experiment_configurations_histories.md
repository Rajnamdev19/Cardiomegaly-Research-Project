# Appendix B. Six-Run Configurations and Full Epoch Histories

## B.1 Shared configuration

Exact project configuration is `configs/experiment.toml`. All six runs use the same common values unless noted in the condition column.

| Field | Recorded value |
|---|---|
| Architectures | ResNet18, EfficientNet-B0, MobileNetV2 |
| Initialization | Torchvision ImageNet default weights |
| Seed / batch size | 42 / 32 |
| Image size / channels | 128×128 grayscale, replicated to 3 channels |
| Normalization | ImageNet mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` |
| Training transforms | Rotation ±10°; brightness delta 0.1; contrast delta 0.1 |
| Optional transform | Horizontal flip p=0.5 in the flip condition only |
| Prohibited/disabled transforms | Vertical flip and hue |
| Loss / output | Unweighted BCE-with-logits; one raw logit |
| Phase 1 | Head only, Adam 0.001, 3 epochs |
| Phase 2 | Head + architecture-specific final feature modules; fresh Adam 0.0001, 12 epochs |
| Scheduler | ReduceLROnPlateau on validation loss; min mode; factor .5; patience 3; relative threshold .0001; cooldown 0; min LR 1e-7; eps 1e-8 |
| Selection | Highest validation ROC-AUC; lower validation loss breaks exact ties |
| Evaluation threshold | 0.5 |
| Validation/test transforms | Deterministic, no training augmentation |

## B.2 Run-level record

| Experiment ID | Architecture | Flip | History rows | Best validation ROC-AUC | Best validation loss | Best epoch | Best checkpoint SHA-256 |
|---|---|---:|---:|---:|---:|---|---|
| `resnet18_no_flip_84379f5ec71e` | ResNet18 | No | 15 | 0.82406054703352 | 0.8073763933267679 | P2/12 | `0994f13ff50e230ed0f042b0fe5f67394b33d58b926e45b8737d9bfe189f1c48` |
| `resnet18_horizontal_flip_06a436565256` | ResNet18 | Yes | 15 | 0.8054946838730622 | 0.7139675821269955 | P2/12 | `fc6a34320c80f21daf35565530101efeed9b5267f6e7a9ea8e37e56aee518998` |
| `efficientnet_b0_no_flip_172a343a928e` | EfficientNet-B0 | No | 15 | 0.7964856748640532 | 0.5531080123540517 | P2/8 | `1b0a46b4db8eda4b01619215baa4ef8cfd6f75c211e1ea203cb8f2eec8e2071d` |
| `efficientnet_b0_horizontal_flip_6a975bd7d674` | EfficientNet-B0 | Yes | 15 | 0.7977842707572438 | 0.5600457191467285 | P2/10 | `b2e48ada981ee95a57c69093036e6ba72d19a80a09e388bfc3c2bc8bba57d3e6` |
| `mobilenet_v2_no_flip_42c7dd238088` | MobileNetV2 | No | 15 | 0.792427562697833 | 0.5594673403748521 | P2/10 | `dee7bf8508e7fe67824e4c74b100cbd5e9b9242dc586a8d61dcd743209e97a96` |
| `mobilenet_v2_horizontal_flip_98e1f9823674` | MobileNetV2 | Yes | 15 | 0.7856505153802451 | 0.5601450478708422 | P2/6 | `aaae3fee9efdd06caa197f26bc85a475f1e99f67608c5b365c85f4654de3a168` |

## B.3 Full epoch records

The report copy [all_training_history.csv](../tables/all_training_history.csv) contains all 90 consolidated rows with experiment identity, phase, local/global epoch, training/validation loss, validation ROC-AUC, learning rate, duration and status. Original individual histories are in each run ZIP at `training_history.csv`; the archive copy is authoritative for that run. `consolidated_experiment_results.csv` and `training_curve_diagnostics.csv` are additional derived summaries.

Run archive paths:

1. `cloud/kaggle/experiment_exports/resnet18_no_flip_84379f5ec71e.zip`
2. `cloud/kaggle/experiment_exports/resnet18_horizontal_flip_06a436565256.zip`
3. `cloud/kaggle/experiment_exports/efficientnet_b0_no_flip_172a343a928e.zip`
4. `cloud/kaggle/experiment_exports/efficientnet_b0_horizontal_flip_6a975bd7d674.zip`
5. `cloud/kaggle/experiment_exports/mobilenet_v2_no_flip_42c7dd238088.zip`
6. `cloud/kaggle/experiment_exports/mobilenet_v2_horizontal_flip_98e1f9823674.zip`

Each also contains `effective_config.json`, `environment.json`, `experiment_summary.json`, and `artifact_provenance.json`. Checkpoint payloads remain in the archives and are deliberately not copied into the report. The SHA-256 values above are recorded identifiers, not newly computed hashes.
