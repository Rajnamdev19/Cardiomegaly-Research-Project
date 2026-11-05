# Model Training and Six Experiments

The six conditions form a 3-architecture x 2-training-augmentation design.
The flip flag identifies only the additional horizontal-flip augmentation;
all conditions also use the configured rotation and brightness/contrast
jitter during training. Evaluation preprocessing is identical.

## Shared configuration

| Setting | Recorded value |
|---|---|
| Input | 128 x 128 native grayscale replicated to three channels; no resize |
| Normalization | ImageNet mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` |
| Initialization | Torchvision `Weights.DEFAULT` ImageNet pretrained weights |
| Batch size / seed | 32 / 42 |
| Objective | Binary `BCEWithLogitsLoss`, one logit, label 1 positive |
| Optimizer | Adam; phase 1 LR 0.001, phase 2 LR 0.0001 |
| Training schedule | Head-only phase 1: 3 epochs; partial fine-tuning phase 2: 12 epochs |
| Scheduler | `ReduceLROnPlateau`, validation loss, factor 0.5, patience 3, threshold 0.0001 relative, cooldown 0, min LR 1e-7, eps 1e-8 |
| Selection | Highest validation ROC-AUC; validation loss tie-break |
| Training augmentation | Rotation ±10°, brightness/contrast delta 0.1; optional horizontal flip p=0.5 |
| Validation/test | No augmentation; threshold 0.5 only at decision-metric evaluation |

These are configured and corroborated by the six archived run records. Each
run has 15 history entries (3 + 12 epochs). One random seed does not support
claims about run-to-run variance. Effective parameters and code are detailed
in [`02_methodology_and_implementation.md`](02_methodology_and_implementation.md)
and [`../../configs/experiment.toml`](../../configs/experiment.toml).

## Experiments and frozen checkpoint identities

Hashes below are the approved SHA-256 values recorded in experiment
provenance and bound by the lock; they are not recomputed in this
documentation task. See [`MODEL_SELECTION_DECISION.md`](../../MODEL_SELECTION_DECISION.md)
and [`../../results/experiment_lock.json`](../../results/experiment_lock.json).

| Experiment ID | Architecture | Horizontal flip | `best_overall.pth` SHA-256 |
|---|---|---:|---|
| `resnet18_no_flip_84379f5ec71e` | ResNet18 | No | `0994f13ff50e230ed0f042b0fe5f67394b33d58b926e45b8737d9bfe189f1c48` |
| `resnet18_horizontal_flip_06a436565256` | ResNet18 | Yes | `fc6a34320c80f21daf35565530101efeed9b5267f6e7a9ea8e37e56aee518998` |
| `efficientnet_b0_no_flip_172a343a928e` | EfficientNet-B0 | No | `1b0a46b4db8eda4b01619215baa4ef8cfd6f75c211e1ea203cb8f2eec8e2071d` |
| `efficientnet_b0_horizontal_flip_6a975bd7d674` | EfficientNet-B0 | Yes | `b2e48ada981ee95a57c69093036e6ba72d19a80a09e388bfc3c2bc8bba57d3e6` |
| `mobilenet_v2_no_flip_42c7dd238088` | MobileNetV2 | No | `dee7bf8508e7fe67824e4c74b100cbd5e9b9242dc586a8d61dcd743209e97a96` |
| `mobilenet_v2_horizontal_flip_98e1f9823674` | MobileNetV2 | Yes | `aaae3fee9efdd06caa197f26bc85a475f1e99f67608c5b365c85f4654de3a168` |

All six run provenance records bind the common source-package manifest hash
`60aae9e07cfd75a42bf6d176dc111735a50ee85a41dea3fe8492389a11550423`.
The 77-file package was the notebook-imported runtime source snapshot. It
records base commit `862b348bd0123006a8977fa732a9ef9b67d1b305`; this metadata
is not a byte-equivalence claim to that commit. The Kaggle execution metadata
reports Python 3.13.16, Torch 2.11.0+cu130, Torchvision 0.26.0+cu130,
NumPy 2.1.3, Pillow 13.0.0, CUDA 13.0 and Tesla T4.

## Provenance and interpretation

The archives include effective configuration, config hash, dataset and split
manifest bindings, runtime code directory, environment, training histories,
checkpoint metadata and artifact hashes. The preparation-time TOML hash is
`42bc40bbdfd24a33a13ed81b16327f26d452553195caeb090e280aaeab3297ed`;
the archived effective-configuration hash is
`ec17ec83cf7436cc3fe7202fcda052824bb902f5a82ca7862ee652005bd0bfa4`.
These hashes are not interchangeable. Prior provenance investigation
located the separate producers: preparation metadata hashes raw TOML bytes,
whereas archived execution hashes the normalized effective configuration
object. The values therefore describe different inputs and must not be
called accidental serialization variance.

No phase-2 best checkpoint was selected based on the test data. The approved
primary (ResNet18 no-flip) and secondary (EfficientNet-B0 no-flip) labels are
research roles, not evidence of statistically established superiority or
clinical utility.
