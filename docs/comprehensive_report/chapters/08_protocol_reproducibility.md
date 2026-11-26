# 8. Experimental Protocol and Reproducibility

## 8.1 Design

The completed benchmark is a 3×2 comparison: ResNet18, EfficientNet-B0, and MobileNetV2, each with additional random horizontal reflection disabled or enabled. All six conditions used seed 42, batch size 32, ImageNet initialization, the same image-level partition, preprocessing, base rotation and brightness/contrast augmentation, and validation-based checkpoint selection. Each condition has one recorded 15-epoch history (3 head-only epochs and 12 partial fine-tuning epochs).

## 8.2 Data path and preprocessing

Images are 128×128 grayscale PNGs. The pipeline rejects dimension mismatches and does not resize. It replicates grayscale values into three channels, converts to tensors, and applies ImageNet normalization with means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`.

Training augmentation applies random rotation within ±10 degrees and Torchvision brightness and contrast jitter with delta 0.1. The flip condition adds horizontal reflection with probability 0.5. Vertical reflection and hue are disabled. Evaluation applies deterministic channel replication, tensor conversion, and normalization only.

## 8.3 Architecture, objective and optimization

Each model uses a one-logit head and unweighted `BCEWithLogitsLoss`. Phase 1 freezes the backbone and optimizes the classifier with Adam at learning rate 0.001 for 3 epochs. Phase 2 starts from the best Phase 1 validation checkpoint, unfreezes the architecture-specific final feature modules plus head, and uses a fresh Adam optimizer at 0.0001 for 12 additional epochs. The Phase 2 scheduler monitors validation loss using `ReduceLROnPlateau`, with `mode=min`, factor 0.5, patience 3, relative threshold 0.0001, cooldown 0, minimum learning rate 1e-7 and epsilon 1e-8. These scheduler values are explicit implementation decisions because the initial methodology did not supply them.

The best checkpoint is selected by validation ROC-AUC; lower validation loss breaks exact ROC-AUC ties. Test data is not used for checkpoint selection, learning-rate choice, threshold selection, or calibration. BatchNorm layers with frozen parameters remain in evaluation mode during training; BatchNorm layers in unfrozen modules remain trainable, as implemented in `src/cardiomegaly/models/base.py` and phase trainability code.

## 8.4 Evaluation and statistical protocol

The fixed classification threshold is 0.5 (`probability >= 0.5` predicts positive). Average Precision is the non-interpolated stepwise convention. Validation calibration uses ten equal-width bins. Stage 13 log-loss clips probabilities at `1e-15`, recorded in `analysis_metadata.json`.

Uncertainty uses 2,000 image-level bootstrap resamples with seed 42 and percentile 95% intervals with linear interpolation. One-class resamples are counted and omitted only for ROC-AUC/AP intervals where undefined. Paired architecture comparisons compare three pairs within each flip condition. Paired DeLong is used for ROC-AUC; two-sided exact McNemar is used for paired threshold correctness. Each test family has six comparisons with Bonferroni-adjusted alpha 0.05/6 = 0.008333…. Flip/no-flip effects are descriptive; no inferential augmentation test was specified.

## 8.5 Reproducibility records

The TOML protocol snapshot is `configs/experiment.toml`. Each run archive contains effective configuration, summary, history, environment and artifact provenance. The source manifest records a 77-file snapshot and a historical Git revision. Run metadata reports Kaggle Python 3.13.16, Torch 2.11.0+cu130, Torchvision 0.26.0+cu130, NumPy 2.1.3, Pillow 13.0.0, CUDA 13.0, and a Tesla T4.

The local developer environment documented earlier is different: Windows x64, CPython 3.13.14, CPU-only Torch 2.6.0+cpu/Torchvision 0.21.0+cpu, Pillow 13.0.0, NumPy 2.3.1, and no CUDA. Do not mix local verification environment metadata with Kaggle training-run environment. `requirements-cpu-py313.txt` is a Windows CPU lock, not the Kaggle GPU environment lock.

## 8.6 Reproducibility boundaries

All six runs use one seed and one split; there is no multi-seed or multi-site variation estimate. Image-level manifests and hashes improve artifact identity but do not establish dataset identity, patient linkage, or clinical validity. The Kaggle source-package revision and the later repository state differ; five unmanifested `.pyc` files are present in the local private package. See Chapter 14 and Appendix E.
