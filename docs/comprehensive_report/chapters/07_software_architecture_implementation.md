# 7. Software Architecture and Implementation

## 7.1 Package organization

The installable package uses a `src/` layout and central TOML configuration. Its data flow is: configuration and manifests → validated image discovery/loading → model construction → two-phase training with validation-only selection → prediction and metrics → authorized downstream statistics/reporting. The final-test route is separate from training and requires a verified dataset, experiment lock, and explicit authorization.

**Figure 2.** [Implemented software module map](../figures/diagrams/software_architecture.svg). This conceptual diagram summarizes the actual package boundaries; it is generated for this report, not a runtime trace.

## 7.2 Data pipeline

`src/cardiomegaly/data/discovery.py` discovers records and parses recognized filename formats without inferring patient identity from numeric filenames. `audit.py` validates PNG structure, checks CRC/decompression and decoded grayscale dimensions, and creates per-image integrity records and duplicate summaries. `patient_mapping.py` maps only verified metadata through exact normalized identifiers. `splitting.py` enforces partition and label invariants and produces manifest-backed split records. `dataset.py` constructs data samples/loaders from the manifest, while `preprocessing.py` implements grayscale channel replication, native-dimension checks, tensor conversion, normalization, deterministic evaluation transforms, and configured training augmentation. Configuration is validated in `data/configuration.py`.

The pipeline intentionally rejects missing or mismatched manifests/dimensions rather than silently guessing. Patient mapping coverage was zero; the implemented split is image-level.

## 7.3 Model implementations

`models/factory.py` maps the three supported architecture names to dedicated builders. `resnet18.py`, `efficientnet.py`, and `mobilenet.py` construct Torchvision architectures with pretrained weight enums when configured and replace the classification head with a single-logit linear layer. `base.py` wraps the backbone and preserves frozen BatchNorm evaluation mode during training. `trainability.py` configures Phase 1 and Phase 2 parameter freezing; `information.py` reports architecture/model counts; model settings are validated in `configuration.py`.

| Architecture | Replaced head | Phase 2 trainable feature modules | Total parameters | Phase 1 trainable | Phase 2 trainable |
|---|---|---|---:|---:|---:|
| ResNet18 | `fc: Linear(512,1)` | `layer4` | 11,177,025 | 513 | 8,394,241 |
| EfficientNet-B0 | `classifier.1: Linear(1280,1)` | `features.7`, `features.8` | 4,008,829 | 1,281 | 1,130,673 |
| MobileNetV2 | `classifier.1: Linear(1280,1)` | `features.17`, `features.18` | 2,225,153 | 1,281 | 887,361 |

Counts are Torchvision-version dependent; values are documented as measured by the project under its recorded CPU implementation in `docs/architecture.md`.

## 7.4 Training engine

`training/trainer.py` orchestrates the two training phases, checks that loaders identify train and validation partitions, snapshots configuration, sets seeds, records epoch-level metrics, and selects checkpoints by validation ROC-AUC with validation-loss tie breaking. Helpers in `loss.py`, `optimizer.py`, `scheduler.py`, `validation.py`, `checkpoint.py`, `logging.py`, and `reproducibility.py` provide the binary objective, optimizer/scheduler creation, validation metrics, atomic checkpoints/resume, environment/run metadata, and seeding. A fresh Adam optimizer is used at the phase transition; Phase 2 begins from the best Phase 1 weights. Frozen BatchNorm modules are kept in evaluation mode.

## 7.5 Evaluation and provenance gates

`evaluation/metrics.py` validates labels/probabilities and defines the threshold, confusion counts, ranking metrics, and calibration-independent classification outputs. `predictions.py` exports per-image records and metadata; in Stage 13, the original stem-based identifier was not unique across class folders, leading to the documented offline ID correction. `comparison.py` and `visualization.py` build aggregate comparisons and vector charts. `provenance.py` reconstructs and verifies manifest-selected test membership, image hashes, the six-run lock, and authorization. `authorization.py` implements the separate final evaluator and prevents repeated evaluation through completion records.

The lock and authorization are unsigned workflow controls, not signatures. They improve traceability but do not authenticate the approver against a cryptographic identity.

## 7.6 Statistics, efficiency and explainability

`statistics/analysis.py` implements image-paired bootstrap, paired DeLong ROC-AUC comparisons, exact McNemar tests, correction, and ROI-gated CAR comparisons. `statistics/visualization.py` renders statistical outputs. The Stage 11 validation-only script is separately gated and does not use the test-only CLI.

`efficiency/` counts parameters and scoped Conv2d/Linear operations, summarizes checkpoint sizes and training-time records, and offers opt-in latency measurement. The configuration fixes batch-one 128×128 input, warm-up/repetition counts, MAC/FLOP convention, and latency summaries. These are engineering measurements, not clinical outcomes. No six-condition efficiency conclusion should be stated absent the matching output records.

`explainability/` contains architecture-specific Grad-CAM, provisional/frozen ROI support, development-only image review, CAR, and error-pattern helpers. The ROI is provisional; CAR is blocked pending explicit human ROI approval. No explainability output establishes clinical correctness or localization validity.

## 7.7 Scripts, tests and report support

Sixteen scripts are catalogued in Appendix F. They provide dataset/split utilities, preprocessing visualization, experiment lock and authorization, gated Stage 13 evaluation, offline Stage 13 analysis, statistical analysis, efficiency profiling, ROI review/freezing, Grad-CAM/CAR, source-package refresh, and report assembly. Training is exposed through the package API and launched in the private Kaggle notebook rather than a standalone training CLI.

Unit and integration tests use synthetic images, tensors, temporary manifests, and mocked model constructors; they test the pipeline and edge cases without requiring the research dataset or pretrained downloads. Historical test/lint/type-check outcomes are recorded in `docs/PROJECT_STATUS.md` and `docs/testing_strategy.md`. This report task did not rerun tests.

## 7.8 Architecture and data-flow diagram

**Figure 3.** [Research workflow and evidence boundary](../figures/diagrams/research_workflow.svg). The diagram shows the critical ordering: validation-based model selection occurs before Stage 13; Stage 13 is separately authorized; offline ID correction changes identifiers only; analysis does not rerun inference.
