# 9. Complete Records of All Six Experiments

## 9.1 Experiment set and common protocol

All six runs use the shared protocol in Chapter 8. Each has 15 recorded epochs, seed 42, batch size 32, ImageNet initialization, and a `best_overall.pth` selected by validation ROC-AUC. The full 90-row consolidated epoch history is included as [all_training_history.csv](../tables/all_training_history.csv); the original per-run `training_history.csv`, effective configuration, environment, provenance, and checkpoint artifact are inside each named ZIP archive. The consolidated table is derived and should not replace the per-run original.

**Figures 4–6.** [ResNet18 training histories](../figures/training/resnet18_training_curves.png), [EfficientNet-B0 histories](../figures/training/efficientnet_b0_training_curves.png), and [MobileNetV2 histories](../figures/training/mobilenet_v2_training_curves.png). Each plot compares training and validation loss for flip and no-flip. Curves are visual summaries; the original row-level history is the CSV in the archive.

## 9.2 Six run identities and selected records

| ID / source archive | Condition | Best recorded validation ROC-AUC | Best validation loss | Selected best-record epoch | Checkpoint SHA-256 recorded in provenance |
|---|---|---:|---:|---:|---|
| `resnet18_no_flip_84379f5ec71e` / `resnet18_no_flip_84379f5ec71e.zip` | ResNet18, no flip | 0.8240605470 | 0.8073763933 | Phase 2, epoch 12 | `0994f13ff50e230ed0f042b0fe5f67394b33d58b926e45b8737d9bfe189f1c48` |
| `resnet18_horizontal_flip_06a436565256` / `resnet18_horizontal_flip_06a436565256.zip` | ResNet18, flip | 0.8054946839 | 0.7139675821 | Phase 2, epoch 12 | `fc6a34320c80f21daf35565530101efeed9b5267f6e7a9ea8e37e56aee518998` |
| `efficientnet_b0_no_flip_172a343a928e` / `efficientnet_b0_no_flip_172a343a928e.zip` | EfficientNet-B0, no flip | 0.7964856749 | 0.5531080124 | Phase 2, epoch 8 | `1b0a46b4db8eda4b01619215baa4ef8cfd6f75c211e1ea203cb8f2eec8e2071d` |
| `efficientnet_b0_horizontal_flip_6a975bd7d674` / `efficientnet_b0_horizontal_flip_6a975bd7d674.zip` | EfficientNet-B0, flip | 0.7977842708 | 0.5600457191 | Phase 2, epoch 10 | `b2e48ada981ee95a57c69093036e6ba72d19a80a09e388bfc3c2bc8bba57d3e6` |
| `mobilenet_v2_no_flip_42c7dd238088` / `mobilenet_v2_no_flip_42c7dd238088.zip` | MobileNetV2, no flip | 0.7924275627 | 0.5594673404 | Phase 2, epoch 10 | `dee7bf8508e7fe67824e4c74b100cbd5e9b9242dc586a8d61dcd743209e97a96` |
| `mobilenet_v2_horizontal_flip_98e1f9823674` / `mobilenet_v2_horizontal_flip_98e1f9823674.zip` | MobileNetV2, flip | 0.7856505154 | 0.5601450479 | Phase 2, epoch 6 | `aaae3fee9efdd06caa197f26bc85a475f1e99f67608c5b365c85f4654de3a168` |

“Selected best-record epoch” is the maximum validation ROC-AUC record in the archived history; lower validation loss resolves an exact tie. Hashes above are provenance-recorded checkpoint identities; the report did not recalculate them.

## 9.3 Run-specific interpretation

### Experiment 1 — ResNet18 without horizontal flip

Archive: `cloud/kaggle/experiment_exports/resnet18_no_flip_84379f5ec71e.zip`. It led validation ROC-AUC, AP, accuracy, and F1 among the six reported results. Its calibration measures were weaker than EfficientNet-B0 without flip. The best validation ROC-AUC record is Phase 2 epoch 12. It is the Stage 12 primary model by validation rationale, not test results.

### Experiment 2 — ResNet18 with horizontal flip

Archive: `cloud/kaggle/experiment_exports/resnet18_horizontal_flip_06a436565256.zip`. The best validation ROC-AUC record is Phase 2 epoch 12. On Stage 13 this condition later led fixed-threshold accuracy and F1; those later findings do not alter its Stage 12 role.

### Experiment 3 — EfficientNet-B0 without horizontal flip

Archive: `cloud/kaggle/experiment_exports/efficientnet_b0_no_flip_172a343a928e.zip`. The best validation ROC-AUC record is Phase 2 epoch 8. This condition had the best reported validation calibration profile and was approved as secondary calibration-focused model.

### Experiment 4 — EfficientNet-B0 with horizontal flip

Archive: `cloud/kaggle/experiment_exports/efficientnet_b0_horizontal_flip_6a975bd7d674.zip`. The best validation ROC-AUC record is Phase 2 epoch 10. It remains part of the full six-model comparison even though it was not chosen as a Stage 12 role.

### Experiment 5 — MobileNetV2 without horizontal flip

Archive: `cloud/kaggle/experiment_exports/mobilenet_v2_no_flip_42c7dd238088.zip`. The best validation ROC-AUC record is Phase 2 epoch 10. It contributes the no-flip architecture comparison and Stage 13 paired tests.

### Experiment 6 — MobileNetV2 with horizontal flip

Archive: `cloud/kaggle/experiment_exports/mobilenet_v2_horizontal_flip_98e1f9823674.zip`. The best validation ROC-AUC record is Phase 2 epoch 6. It was retained for the complete architecture-by-condition comparison and is not omitted because it was not selected.

## 9.4 Training-history interpretation

All six archives report 15 completed history entries. The training curves display training/validation loss, not an independent performance estimate. Validation histories were involved in checkpoint selection. The full consolidated epoch records in the linked CSV retain phase, local/global epoch, losses, validation ROC-AUC, learning rate, duration, and status; each archive remains the preferred original for its respective run.
