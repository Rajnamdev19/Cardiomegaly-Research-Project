# A Dataset-Specific Comparison of ResNet18, EfficientNet-B0, and MobileNetV2 With and Without Horizontal-Flip Augmentation for Chest X-Ray Classification

**Manuscript status:** Complete first draft for author review; not ready for submission.

**Author affiliations:** [AUTHOR INPUT REQUIRED: author names and affiliations]

**Corresponding author:** [AUTHOR INPUT REQUIRED: name and contact details]

## Abstract

**Background:** Convolutional neural networks (CNNs) are widely used to study chest-radiograph classification, but observed performance depends on the dataset, labels, training protocol, and evaluation design. An accessible cardiomegaly study reports results on a Kaggle dataset with aggregate counts and image characteristics matching those of the dataset supplied here, although byte-level correspondence is unverified. This study compared three ImageNet-initialized CNNs under two horizontal-flip conditions on the supplied, binary-labelled chest X-ray dataset.

**Methods:** ResNet18, EfficientNet-B0, and MobileNetV2 were each trained with and without additional random horizontal flipping (six runs, one seed). All conditions used the same image-level partitions, preprocessing, training schedule, and validation-based checkpoint selection. Performance was assessed on a frozen 1,114-image held-out partition using discrimination metrics, classification metrics at probability threshold 0.5, calibration metrics, paired DeLong and exact McNemar tests, and image-level bootstrap intervals.

**Results:** The held-out sample contained 557 project-positive and 557 project-negative images. ResNet18 without flip had the highest ROC-AUC (0.8140) and average precision (0.8118); ResNet18 with flip had the highest accuracy (0.7397) and F1 (0.7487). Calibration rankings varied by metric: MobileNetV2 with flip had the lowest ECE (0.0334), while EfficientNet-B0 without flip had the lowest MCE (0.0969), Brier score (0.1893), and log loss (0.5598). After Bonferroni correction, paired DeLong tests for ResNet18 versus MobileNetV2 were significant under both no-flip and flip conditions; no exact McNemar comparison was significant.

**Conclusions:** The results describe six frozen model runs on one supplied dataset and protocol. Dataset identity and derivative-label provenance are unresolved, patient-level independence is unknown, and the balanced test sample does not establish real-world performance. These findings do not constitute external or clinical validation.

**Keywords:** chest radiography; image classification; convolutional neural networks; transfer learning; horizontal-flip augmentation; calibration; paired comparison; reproducibility

## 1. Introduction

Chest radiographs are used in machine-learning research on thoracic findings, including cardiomegaly. Large public research collections such as NIH ChestX-ray8 use report-derived labels and support weakly supervised classification and localization research [1]. CheXpert further illustrates the importance of uncertainty labels and reference-standard design in chest-radiograph studies [2]. Such work provides context, but neither dataset establishes the identity or clinical meaning of labels in a separate derivative dataset.

CNN architecture and training choices may affect discrimination, fixed-threshold decisions, and probability estimates differently. ResNet18, EfficientNet-B0, and MobileNetV2 represent established architecture families [5–7]. Transfer learning is a common medical-imaging strategy, although the success of fine-tuning depends on the task and data [4]. Data augmentation can regularize training, but its effect depends on transformation semantics and implementation [8]. In particular, horizontal reflection changes left-right orientation; published chest-radiograph studies have used flipping among multiple transformations, without isolating its effect in the same way as a controlled flip/no-flip comparison [16–18].

Discrimination, threshold-based classification, and calibration are distinct properties. Calibration metrics can yield rankings different from ROC-AUC or accuracy, and calibration on one sample does not establish probability reliability in a different population [9,10]. Paired comparisons are appropriate when models are evaluated on the same records, but they do not address unknown patient clustering [11,12].

Guo’s CardioGraphFormer study reports cardiomegaly classification using a Kaggle dataset whose published counts, class balance, and PNG format match the project’s supplied dataset [3]. CardioGraphFormer states that it resized images to 128 × 128 during preprocessing; this is its model-input resolution, not evidence of the original Kaggle source-image resolution. The correspondence strongly suggests a common dataset source, but does not establish that local files, Kaggle files, and the Zenodo deposit are byte-identical or have identical image membership. The cited Zenodo record describes a 5,552-image dataset and reports NIH sourcing [19]; the original derivative archive was not available locally for checksum comparison.

This study asks: **How do ResNet18, EfficientNet-B0, and MobileNetV2 compare in discrimination, classification at a frozen threshold, and probability calibration across two horizontal-flip training conditions on the project’s supplied binary-labelled chest X-ray dataset, and what do prespecified paired comparisons show?** The work is a dataset- and protocol-specific technical comparison, not a clinical validation study. It does not claim novelty or first-of-its-kind status; the bounded contribution is the completed six-condition architecture/augmentation comparison, calibration assessment, and paired architecture comparisons under the documented protocol. The manuscript does not claim that local files have been verified as the Kaggle or Zenodo dataset.

## 2. Related Work

### 2.1 Chest X-ray classification and cardiomegaly research

NIH ChestX-ray8 established a large-scale setting for multi-label, report-mined chest-radiograph classification, including cardiomegaly [1]. CheXpert studied uncertainty labels and expert comparison [2]. Both illustrate why label construction and reference standards must be reported rather than inferred from a folder name.

Other cardiomegaly-specific research considers different datasets and tasks. Thiam et al. studied semi-supervised segmentation and cardiothoracic-ratio-based detection across multiple datasets [13]. Zhu et al. described a computer-assisted cardiomegaly and report-generation pipeline using MIMIC-CXR [14]. Yanar et al. evaluated a multi-source CNN/transformer ensemble [15].

Guo’s CardioGraphFormer article is accessible and reports a CNN, transformer, and graph-reasoning architecture for cardiomegaly classification [3]. The article describes a public Kaggle dataset with 5,552 chest X-ray images: 2,219 per class in training and 557 per class in testing. It identifies the source images as PNG and states that preprocessing resized them to 128 × 128. Thus 128 × 128 is the article’s preprocessed/model-input resolution, not a confirmed original resolution of Kaggle source images. Our supplied local images are recorded as 128 × 128 PNGs; counts, class balance, and format match the article’s dataset description. Together, the aggregate correspondence strongly suggests a common dataset source but does not prove byte-level identity or identical membership among the local files, Kaggle repository, and Zenodo archive.

The article describes its classes as cardiomegaly (True) and normal (False), evaluates its stated train/test split, and compares CardioGraphFormer with CNN and transformer baselines. It reports accuracy of 95.28%, sensitivity of 95.02%, specificity of 94.61%, ROC-AUC of 98.37%, Matthews correlation coefficient of 90.94%, and Brier score of 0.056. It also states that the model correctly classified 545 normal and 546 cardiomegaly images, with 12 false positives and 11 false negatives. If these counts refer to the full stated test partition of 557 images per class, they imply 1,091/1,114 correct (approximately 97.94% accuracy), 546/557 sensitivity (approximately 98.03%), and 545/557 specificity (approximately 97.85%). The article does not explain whether the reported metrics and counts refer to different runs, aggregation procedures, or evaluation conditions. This is an apparent internal reporting inconsistency, not a resolved discrepancy; we do not choose one set as correct or use the article’s results as a direct numerical benchmark. Its class descriptions also cannot establish the provenance or clinical meaning of the project’s local labels: local `false` is not thereby confirmed as clinically normal, nor are local `true` labels shown to be independently adjudicated.

The article states that its anonymized Kaggle records were not patient-wise and that it could not independently verify patient-wise separation between training and testing. It reports no external or multicenter validation and no prospective clinical validation or expert radiologist assessment. Those limitations apply to CardioGraphFormer; they do not establish the patient-level properties of our local files, for which patient-level independence remains independently unknown. Accordingly, neither study is described as patient-independent.

### 2.2 CNN architectures and transfer learning

ResNet uses residual learning [5], MobileNetV2 uses inverted residuals and linear bottlenecks [6], and EfficientNet scales model dimensions using a compound approach [7]. These are established architectures, not contributions of this study. Tajbakhsh et al. examined full training versus fine-tuning in medical-image analysis [4], providing context for the use of pretrained weights but not evidence that the present training schedule is optimal.

### 2.3 Data augmentation and horizontal flipping

Image augmentation encompasses geometric and appearance transformations, whose appropriateness depends on the task [8]. Yen and Tsao reported a bundle of transformations that included horizontal and vertical flipping, rotations, crops, and translations; the design does not isolate a horizontal-flip effect [16]. Chen et al. also used flipping with other transformations rather than reporting a flip-only ablation [17]. POTHER examined chest-radiograph bias and laterality-related cues, but did not test a horizontal-flip intervention [18]. These studies motivate careful description and interpretation; they do not demonstrate that flipping universally helps or harms cardiomegaly classification.

### 2.4 Calibration and statistical comparison

Modern neural networks may be miscalibrated, and post-hoc calibration methods such as temperature scaling have been studied [9]. Calibration assessment is important but depends on the sample and metric [10]. This study reports ECE, MCE, Brier score, and binary log loss separately and does not recalibrate on the test sample. DeLong’s method compares correlated ROC curves [11], while exact McNemar testing compares paired binary correctness outcomes [12]. Neither method resolves unknown patient-level dependence.

The focused literature review is not an exhaustive systematic review and does not establish novelty. CardioGraphFormer is prior cardiomegaly-classification work on a dataset with matching aggregate characteristics [3], which limits any claim that the dataset or task itself is new. The defensible contribution here is bounded to the controlled comparison of six completed architecture/flip conditions, separate calibration assessment, and paired architecture comparisons, with explicit provenance and evaluation caveats.

## 3. Dataset and Data Provenance

The experiments used a supplied collection of 5,552 grayscale PNG images, each recorded locally as 128 × 128 pixels. The project documentation references Zenodo record 10.5281/zenodo.17937122, whose metadata describes a dataset of 5,552 images, a 4,438/1,114 supplied train/test split, and NIH sourcing [19]. CardioGraphFormer reports the same aggregate image count and 4,438/1,114 train/test counts, with 2,219 images per class in training and 557 per class in testing; it identifies PNG format and says its preprocessing resized images to 128 × 128 [3]. This is the article's preprocessing/model-input resolution, not verification of the original Kaggle source-image resolution. The article identifies a public [Kaggle repository](https://www.kaggle.com/datasets/rahimanshu/cardiomegaly-disease-prediction-using-cnn) as its source. These matching aggregate characteristics strongly suggest a common dataset source, but do not prove byte-level identity or identical membership among the project’s local files, Kaggle files, and Zenodo archive. The original Zenodo derivative archive was not found locally; its published archive checksum could not be compared with the project files.

**Table 1. Dataset composition by partition and operational directory label.**

| Partition used in the experiments | Directory `false` (mapped to 0) | Directory `true` (mapped to 1) | Total |
|---|---:|---:|---:|
| Training | 1,997 | 1,997 | 3,994 |
| Validation | 222 | 222 | 444 |
| Held-out test | 557 | 557 | 1,114 |
| **Total** | **2,776** | **2,776** | **5,552** |

The supplied train set was subdivided into train and validation partitions by image, stratified using the literal directory labels and seed 42; the supplied test partition was preserved. The local operational mapping is `true` to label 1 and `false` to label 0. Although CardioGraphFormer describes its own data classes as cardiomegaly (True) and normal (False) [3], this does not establish the origin or clinical interpretation of the project’s derivative binary labels. Neither local label is treated here as an independently verified clinical reference; local `false` is not described as clinically normal, and local `true` is not described as independently adjudicated.

The split is image-level. Patient identifiers could not be recovered from available filenames and metadata; patient-level independence and cross-partition patient overlap therefore remain **unknown**. No demographic, site, or acquisition representativeness claim is supported. The test sample is balanced by directory label, while natural or deployment prevalence is unknown. Precision, average precision, F1, accuracy, and calibration summaries should not be read as estimates of performance at a real-world prevalence.

The Zenodo record’s licensing metadata and NIH source terms do not resolve redistribution rights for this derivative dataset or its underlying images. No legal conclusion is made. Ethics approval, exemption, data-use authorization, and privacy permissions were not established in the inspected project evidence.

## 4. Methodology

### 4.1 Experimental design

The study used a 3 × 2 design: three CNN architectures, each trained without and with an additional random horizontal flip. This produced six completed conditions. The approved model roles were set through the project’s model-selection process before held-out test analysis: ResNet18 without flip was designated primary and EfficientNet-B0 without flip secondary. These roles are study decisions, not claims of statistically established superiority. Test results did not change model selection.

### 4.2 Model architectures

Torchvision ResNet18, EfficientNet-B0, and MobileNetV2 were initialized with their default ImageNet-pretrained weights [5–7]. Each network’s classifier was replaced by a single-logit binary head. The positive operational label was 1.

### 4.3 Preprocessing and data augmentation

Images were loaded at native 128 × 128 resolution, converted from grayscale to three identical channels, and normalized using ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Training conditions shared random rotation up to ±10° and brightness/contrast changes of 0.1. The flip conditions additionally used random horizontal reflection with probability 0.5. No vertical flip or hue transformation was used. Validation and test inputs received deterministic preprocessing without stochastic augmentation.

### 4.4 Training procedure

Each condition used batch size 32 and random seed 42. The loss was unweighted binary cross-entropy with logits. Training had two phases: a three-epoch head-only phase using Adam at learning rate 0.001, followed by 12 additional epochs that unfroze the final convolutional block and classifier head and used a fresh Adam optimizer at learning rate 0.0001. Each archived run contained 15 training-history records. The phase-two ReduceLROnPlateau scheduler monitored validation loss, used mode `min`, factor 0.5, patience 3, relative threshold 0.0001, cooldown 0, minimum learning rate 1e-7, and epsilon 1e-8; these values match the effective configuration in all six run archives. One seed per condition was used; seed robustness was not assessed.

### 4.5 Model selection

The checkpoint with the highest validation ROC-AUC was selected; lower validation loss broke exact ties. The test partition was excluded from checkpoint and threshold selection. The approved classification threshold was 0.5. No test-based threshold tuning or recalibration was performed.

## 5. Experimental Setup and Evaluation Protocol

Validation comprised 444 images (222 per operational label) and informed checkpoint selection; its estimates are therefore selection-affected. The held-out test set comprised 1,114 images (557 per label). The evaluation was performed on the six frozen selected checkpoints, using paired predictions on the same image IDs.

Discrimination was summarized by ROC-AUC and average precision (AP). Classification metrics at threshold 0.5 included accuracy, precision, sensitivity, specificity, F1, and confusion counts. Calibration was summarized by ten-bin equal-width expected calibration error (ECE) and maximum calibration error (MCE), Brier score, and binary log loss. No calibration model was fitted.

Paired architecture comparisons were prespecified within each flip condition using paired DeLong tests for ROC-AUC and two-sided exact McNemar tests for thresholded correctness. Bonferroni-adjusted p-values were compared with nominal alpha = 0.05 for each six-comparison test family; equivalently, an unadjusted p-value was below 0.008333. Flip/no-flip contrasts were descriptive, not inferential. Two thousand image-level bootstrap resamples with seed 42 and percentile 95% intervals were used for individual metrics and paired ROC-AUC/accuracy differences. These procedures treat images as the sampling units and do not account for unknown patient clustering.

The recorded Kaggle training environment was Python 3.13.16, Torch 2.11.0+cu130, Torchvision 0.26.0+cu130, NumPy 2.1.3, Pillow 13.0.0, CUDA 13.0, and a Tesla T4 GPU.

**Stage 13 export correction:** The first authorized inference attempt generated prediction files whose identifiers used filename stems and did not uniquely identify images across class folders. The attempt was preserved. After validation failed, canonical identifiers were restored offline from the approved split manifest by changing only the identifier column. Prediction values were preserved, all corrected exports passed the recorded manifest checks, and inference was not rerun. Test metrics below were calculated from those corrected exports.

## 6. Results

### 6.1 Validation results

ResNet18 without flip had the highest reported validation ROC-AUC, AP, accuracy, and F1. EfficientNet-B0 without flip had the lowest reported validation ECE, MCE, Brier score, and log loss. Validation results are exploratory and selection-affected because validation ROC-AUC was used for checkpoint selection.

**Table 2. Validation discrimination, fixed-threshold, and loss metrics.**

| Architecture and condition | ROC-AUC | AP | Accuracy | Sensitivity | Specificity | F1 | Brier | Log loss | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet18, no flip | 0.824061 | 0.827209 | 0.740991 | 0.761261 | 0.720721 | 0.746137 | 0.204206 | 0.807379 | 62 | 53 |
| ResNet18, flip | 0.805495 | 0.803890 | 0.722973 | 0.765766 | 0.680180 | 0.734341 | 0.203316 | 0.713968 | 71 | 52 |
| EfficientNet-B0, no flip | 0.796486 | 0.770747 | 0.725225 | 0.765766 | 0.684685 | 0.735931 | 0.184413 | 0.553108 | 70 | 52 |
| EfficientNet-B0, flip | 0.797784 | 0.779046 | 0.731982 | 0.698198 | 0.765766 | 0.722611 | 0.185288 | 0.560046 | 52 | 67 |
| MobileNetV2, no flip | 0.792428 | 0.779210 | 0.713964 | 0.693694 | 0.734234 | 0.708046 | 0.188141 | 0.559467 | 59 | 68 |
| MobileNetV2, flip | 0.785651 | 0.782588 | 0.720721 | 0.734234 | 0.707207 | 0.724444 | 0.189367 | 0.560145 | 65 | 59 |

Validation calibration values also varied by metric. ECE/MCE/calibration slope were: ResNet18 no flip 0.173038/0.366023/0.296060; ResNet18 flip 0.151327/0.265043/0.368833; EfficientNet-B0 no flip 0.045812/0.094716/0.860659; EfficientNet-B0 flip 0.066807/0.151436/0.755184; MobileNetV2 no flip 0.054160/0.106051/0.751810; and MobileNetV2 flip 0.054928/0.138764/0.900294. Calibration values are sample- and metric-specific.

No validation architecture comparison passed the prespecified Bonferroni correction. Tables 3 and 4 give the archived validation test summaries and paired bootstrap intervals. All paired ROC-AUC and accuracy difference intervals include zero. These are exploratory analyses on the same validation partition used for checkpoint selection.

**Table 3. Validation paired-test adjusted p-values.**

| Flip condition | Architecture pair (A−B) | DeLong adjusted p | McNemar adjusted p |
|---|---|---:|---:|
| No flip | ResNet18 vs EfficientNet-B0 | 1.000000 | 1.000000 |
| No flip | ResNet18 vs MobileNetV2 | 0.577887 | 1.000000 |
| No flip | EfficientNet-B0 vs MobileNetV2 | 1.000000 | 1.000000 |
| Flip | ResNet18 vs EfficientNet-B0 | 1.000000 | 1.000000 |
| Flip | ResNet18 vs MobileNetV2 | 1.000000 | 1.000000 |
| Flip | EfficientNet-B0 vs MobileNetV2 | 1.000000 | 1.000000 |

**Table 4. Validation paired bootstrap intervals for architecture differences.**

| Flip condition | Architecture pair (A−B) | Paired ROC-AUC difference 95% CI | Paired accuracy difference 95% CI |
|---|---|---:|---:|
| No flip | ResNet18 − EfficientNet-B0 | −0.009118–0.067195 | −0.027027–0.060811 |
| No flip | ResNet18 − MobileNetV2 | −0.006699–0.070031 | −0.015766–0.069820 |
| No flip | EfficientNet-B0 − MobileNetV2 | −0.033994–0.042102 | −0.038288–0.058559 |
| Flip | ResNet18 − EfficientNet-B0 | −0.029864–0.046580 | −0.051802–0.033784 |
| Flip | ResNet18 − MobileNetV2 | −0.016840–0.059781 | −0.042793–0.047297 |
| Flip | EfficientNet-B0 − MobileNetV2 | −0.022986–0.050171 | −0.033784–0.058559 |

The confidence intervals are unadjusted paired percentile intervals from 2,000 image-level bootstrap resamples (seed 42). Bonferroni adjustment was applied to the paired tests, separately for each test family, across six architecture comparisons. Exact McNemar adjusted p-values were 1.0 for all six validation comparisons.

### 6.2 Held-out test results

Table 5 reports all six conditions on the frozen test sample. The 95% intervals are ordinary image-level percentile bootstrap intervals with 2,000 resamples and seed 42. They do not account for possible within-patient dependence.

**Table 5. Held-out test point performance and confusion counts.**

| Architecture and condition | ROC-AUC | AP | Accuracy | Precision | Sensitivity | Specificity | F1 | TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet18, no flip | 0.814036 | 0.811804 | 0.720826 | 0.697749 | 0.779174 | 0.662478 | 0.736217 | 369/188/123/434 |
| ResNet18, flip | 0.813044 | 0.807194 | 0.739677 | 0.723618 | 0.775583 | 0.703770 | 0.748700 | 392/165/125/432 |
| EfficientNet-B0, no flip | 0.786633 | 0.766317 | 0.711849 | 0.696013 | 0.752244 | 0.671454 | 0.723037 | 374/183/138/419 |
| EfficientNet-B0, flip | 0.784209 | 0.765109 | 0.710054 | 0.729412 | 0.667864 | 0.752244 | 0.697282 | 419/138/185/372 |
| MobileNetV2, no flip | 0.780393 | 0.770355 | 0.701077 | 0.694444 | 0.718133 | 0.684022 | 0.706090 | 381/176/157/400 |
| MobileNetV2, flip | 0.766249 | 0.756959 | 0.701077 | 0.693103 | 0.721724 | 0.680431 | 0.707124 | 379/178/155/402 |

Among these six runs, ResNet18 without flip had the highest test ROC-AUC and AP. ResNet18 with flip had the highest accuracy and F1. These rankings describe this test sample and do not alter the pre-test model roles.

**Table 6. Held-out test 95% percentile bootstrap intervals for individual metrics.**

| Architecture and condition | ROC-AUC 95% CI | AP 95% CI | Accuracy 95% CI | F1 95% CI |
|---|---:|---:|---:|---:|
| ResNet18, no flip | 0.789664–0.838603 | 0.778953–0.844713 | 0.694794–0.748654 | 0.707612–0.765046 |
| ResNet18, flip | 0.789216–0.836664 | 0.774402–0.840155 | 0.714542–0.764811 | 0.720484–0.776042 |
| EfficientNet-B0, no flip | 0.760592–0.811972 | 0.728061–0.803427 | 0.684897–0.736984 | 0.692375–0.750000 |
| EfficientNet-B0, flip | 0.757466–0.810696 | 0.725469–0.802663 | 0.682226–0.736984 | 0.664830–0.728070 |
| MobileNetV2, no flip | 0.754125–0.806157 | 0.735303–0.805223 | 0.675045–0.727110 | 0.676716–0.734089 |
| MobileNetV2, flip | 0.739309–0.792023 | 0.719561–0.792972 | 0.675045–0.727110 | 0.676389–0.735418 |

Intervals are unadjusted 95% percentile bootstrap intervals from 2,000 image-level resamples (seed 42). They are not patient-clustered intervals and do not incorporate between-seed variability.

## 7. Calibration Analysis

**Table 7. Held-out test calibration metrics.**

| Architecture and condition | ECE | MCE | Brier score | Log loss |
|---|---:|---:|---:|---:|
| ResNet18, no flip | 0.174326 | 0.308862 | 0.214033 | 0.795073 |
| ResNet18, flip | 0.149154 | 0.226154 | 0.201659 | 0.671750 |
| EfficientNet-B0, no flip | 0.041795 | 0.096949 | 0.189300 | 0.559767 |
| EfficientNet-B0, flip | 0.051659 | 0.112440 | 0.192502 | 0.571439 |
| MobileNetV2, no flip | 0.055288 | 0.093631 | 0.193806 | 0.571939 |
| MobileNetV2, flip | 0.033361 | 0.111206 | 0.197441 | 0.576238 |

MobileNetV2 with flip had the lowest test ECE. EfficientNet-B0 without flip had the lowest MCE, Brier score, and log loss. No condition led every calibration metric. ECE and MCE depend on binning; all calibration results describe the balanced test sample and do not establish calibration at deployment prevalence. No recalibration was performed.

## 8. Statistical Analysis

Table 8 gives the paired DeLong and exact McNemar results. Adjusted p-values use the prespecified six-comparison Bonferroni family for each test type.

**Table 8. Held-out test paired DeLong and exact McNemar comparisons.**

| Flip condition | Architecture pair | AUC difference (A−B) | DeLong raw p | DeLong adjusted p | McNemar discordant A-only/B-only | McNemar raw p | McNemar adjusted p |
|---|---|---:|---:|---:|---:|---:|---:|
| No flip | ResNet18 vs EfficientNet-B0 | 0.027404 | 0.036200211 | 0.217201260 | 162/152 | 0.611594497 | 1.000000 |
| No flip | ResNet18 vs MobileNetV2 | 0.033644 | 0.006808760 | 0.040852562 | 151/129 | 0.209404861 | 1.000000 |
| No flip | EfficientNet-B0 vs MobileNetV2 | 0.006240 | 0.632081520 | 1.000000000 | 147/135 | 0.512513499 | 1.000000 |
| Flip | ResNet18 vs EfficientNet-B0 | 0.028835 | 0.024015310 | 0.144091861 | 163/130 | 0.061374142 | 0.368244851 |
| Flip | ResNet18 vs MobileNetV2 | 0.046795 | 0.000273172 | 0.001639033 | 156/113 | 0.010310707 | 0.061864242 |
| Flip | EfficientNet-B0 vs MobileNetV2 | 0.017960 | 0.155177690 | 0.931066141 | 138/128 | 0.581151020 | 1.000000 |

In Table 8, “A-only” counts images correctly classified by model A and incorrectly classified by model B at threshold 0.5; “B-only” counts images correctly classified by model B and incorrectly classified by model A.

The raw DeLong p-values for ResNet18 versus MobileNetV2 were below 0.008333 in both conditions; their Bonferroni-adjusted p-values were 0.040853 without flip and 0.001639 with flip (both below nominal alpha 0.05). No McNemar comparison passed the corrected criterion. Statistical significance in these image-paired comparisons does not establish clinical value, patient-independent performance, or generalization. Paired bootstrap intervals are reported as resampling uncertainty for this image sample and likewise do not handle patient clustering or between-seed variability.

**Table 9. Held-out test paired bootstrap intervals for architecture differences.**

| Flip condition | Architecture pair (A−B) | ROC-AUC difference | Paired ROC-AUC difference 95% CI | Accuracy difference | Paired accuracy difference 95% CI |
|---|---|---:|---:|---:|---:|
| No flip | ResNet18 − EfficientNet-B0 | 0.027404 | 0.002029–0.053119 | 0.008977 | −0.021544–0.039520 |
| No flip | ResNet18 − MobileNetV2 | 0.033644 | 0.009550–0.057748 | 0.019749 | −0.010772–0.050270 |
| No flip | EfficientNet-B0 − MobileNetV2 | 0.006240 | −0.019716–0.031023 | 0.010772 | −0.019749–0.040417 |
| Flip | ResNet18 − EfficientNet-B0 | 0.028835 | 0.004149–0.054179 | 0.029623 | −0.000920–0.058348 |
| Flip | ResNet18 − MobileNetV2 | 0.046795 | 0.022894–0.072640 | 0.038600 | 0.009874–0.066450 |
| Flip | EfficientNet-B0 − MobileNetV2 | 0.017960 | −0.006692–0.041097 | 0.008977 | −0.019771–0.036804 |

These paired bootstrap intervals are unadjusted and are presented as estimation intervals; the family-wise inferential conclusions above use the specified adjusted DeLong and McNemar tests. In particular, an unadjusted interval excluding zero is not substituted for the prespecified multiplicity-adjusted test.

## 9. Discussion

The six completed runs show that discrimination, threshold-based classification, and calibration do not identify a single uniform leader. ResNet18 without flip achieved the highest test ROC-AUC and AP, while ResNet18 with flip achieved the highest accuracy and F1 at the fixed 0.5 threshold. These metrics answer different questions: ROC-AUC and AP summarize ranking behavior, whereas accuracy and F1 depend on the selected threshold and the sampled class distribution. The balanced test set and unknown natural prevalence constrain interpretation of all prevalence-sensitive metrics.

The paired analyses provide a qualified architecture comparison within each augmentation condition. ResNet18’s ROC-AUC was higher than MobileNetV2’s in both conditions, and the paired DeLong results remained significant after the stated correction. However, no McNemar test passed correction, so the prespecified thresholded correctness comparisons did not show a corrected difference. Non-significance is not evidence of equivalence. These tests are image-level, and any unrecognized patient clustering could affect uncertainty.

Calibration results were metric-specific. EfficientNet-B0 without flip had the lowest MCE, Brier score, and log loss, while MobileNetV2 with flip had the lowest ECE. ResNet18 without flip, the approved primary research model based on the prior validation selection process, had less favorable test calibration metrics. This contrast supports reporting calibration separately rather than describing one model as best overall. It does not support a claim about calibrated risk in another population.

Observed flip/no-flip differences varied across architecture and metric. The experiment did not define inferential tests for the flip factor, used one seed, and was conducted on one dataset-specific protocol. Consequently, differences are descriptive and do not show that horizontal flipping generally improves or harms chest-radiograph or cardiomegaly classification. A horizontal reflection may alter displayed laterality and orientation-bearing cues; the local derivative labels’ semantics and relationship to such cues are unresolved.

During validation-phase development only, Grad-CAM overlays were used to inspect gradient-weighted activation patterns from the final convolutional layer, and a Cardiac Attention Ratio (CAR) was calculated as mean fixed-ellipse Grad-CAM activation divided by global mean activation. The ellipse was a fixed geometric ROI (center 0.50, 0.58; radii 0.28, 0.32 in fractional coordinates), not an adaptive anatomical contour. It is not anatomical segmentation or clinical localization, and the researcher-reported verbal approval of the ellipse lacks written reviewer, qualification, or reviewed-image documentation. These validation-only analyses are exploratory activation-distribution proxies for internal development review, not test-set explainability evaluation or clinical validation. They do not establish clinically meaningful cardiac attention, anatomical accuracy, or diagnostic effectiveness.

The findings should be interpreted alongside cardiomegaly studies [3,13–15]. CardioGraphFormer is an important comparator because its article reports a Kaggle dataset whose counts, class balance, and PNG format match the project’s supplied data and whose preprocessing resizes images to 128 × 128 [3]. This strongly suggests a common source but does not establish byte-level identity or exact image overlap. Its reported accuracy, sensitivity, and specificity conflict with values implied by its published confusion counts if those counts refer to the entire stated test partition; the article does not explain this apparent internal reporting inconsistency. We do not numerically compare its results with ours. The article also says patient-wise separation could not be independently verified and reports no external or multicenter validation, prospective clinical validation, or expert radiologist assessment. These statements describe that article and do not resolve our local dataset’s separate identity or patient-independence uncertainties. The present study does not establish novelty: prior cardiomegaly classification work exists on a dataset with matching aggregate characteristics, and our contribution remains the bounded six-condition comparison, calibration assessment, and prespecified paired architecture comparisons.

Reproducibility is supported by archived training histories, a shared source-package manifest binding all six training runs, frozen checkpoint identities, and recorded analysis outputs. All six provenance records cite the same 77-file source-package manifest SHA-256 (`60aae9e07cfd75a42bf6d176dc111735a50ee85a41dea3fe8492389a11550423`). The package is the documented Kaggle runtime snapshot; its recorded Git commit (`862b348bd0123006a8977fa732a9ef9b67d1b305`) is base-revision metadata rather than proof of byte-for-byte Git equivalence. The Stage 13 identifier correction is an additional audit-trail detail: predictions came from the initial authorized inference and identifiers were corrected offline; no inference was rerun.

## 10. Limitations

1. **Dataset identity:** CardioGraphFormer reports a Kaggle source with aggregate counts, class balance, and PNG format matching the project’s supplied dataset [3]. Its article says images were resized to 128 × 128 during preprocessing; it does not establish the original Kaggle image resolution. This correspondence strongly suggests a common source, but local files have not been verified byte-for-byte or member-by-member against the Kaggle repository, referenced Zenodo deposit, or NIH source [19]. Exact image overlap with the CardioGraphFormer study is unknown.
2. **Label provenance and meaning:** The derivative binary-label generation process and clinical reference standard are unknown. CardioGraphFormer describes its own `False` class as normal [3], but that does not prove that the local `false` directory has that clinical meaning. Local `false` is not confirmed to mean clinically normal, and local `true` labels are not independently verified for each image.
3. **Patient-level independence:** Patient identifiers and cross-partition patient overlap are unknown. CardioGraphFormer also reports that its anonymized, non-patient-wise Kaggle records did not permit independent verification of patient-wise train/test separation [3]. Neither study should be described as patient-independent. The present split and statistical analyses are image-level.
4. **Representativeness and prevalence:** The held-out sample has 557 images in each operational class. Natural prevalence, demographics, acquisition sites, and selection mechanism are not established. Prevalence-sensitive results are not estimates of real-world clinical performance.
5. **Single seed and one split:** Each architecture/augmentation condition was run once with seed 42. Between-seed variability and robustness across partitions were not measured.
6. **Validation selection:** Checkpoints were selected using validation ROC-AUC, making validation estimates selection-affected. They are not independent confirmation.
7. **Statistical unit and multiplicity:** Paired tests and bootstrap intervals treat images as independent sampling units and do not account for unknown patient clustering. The analysis does not measure between-seed uncertainty.
8. **Augmentation interpretation:** Flip comparisons are descriptive and do not isolate a general causal effect across datasets or tasks.
9. **External and clinical evaluation:** The held-out test partition is not external validation. No independent external-site evaluation, prospective evaluation, clinical reader study, workflow assessment, or intended-use study was performed. CardioGraphFormer likewise reports no external or multicenter validation, prospective clinical validation, or expert radiologist assessment [3]; this does not change the local study’s independent limitations.
10. **Export correction:** The initial Stage 13 CSV identifier issue was corrected offline using canonical manifest identifiers. Prediction values were preserved and inference was not rerun; this chronology should remain visible in any final report.
11. **Literature scope and overlap:** The related-work search was focused, not exhaustive. CardioGraphFormer is accessible prior cardiomegaly-classification work using a dataset with matching aggregate characteristics [3]. A common source is strongly suggested, but exact local/Kaggle/Zenodo identity and image-level overlap with that study remain unverified; its internally inconsistent reported metrics and confusion counts are not directly compared here.
12. **Rights and ethics:** Redistribution rights for the derivative and underlying source images, as well as institutional ethics/data-use/privacy determinations, remain unresolved. No legal or ethics conclusion is made.

## 11. Conclusion and Future Work

This study reports a bounded, dataset-specific comparison of ResNet18, EfficientNet-B0, and MobileNetV2 under six completed architecture/flip conditions, alongside calibration assessment and paired architecture comparisons. This work is positioned in relation to CardioGraphFormer, which reports a dataset with matching aggregate characteristics, without claiming novelty or exact dataset identity. ResNet18 without flip had the highest test ROC-AUC and AP; ResNet18 with flip had the highest fixed-threshold accuracy and F1; calibration leaders differed by metric. Corrected paired DeLong comparisons found ResNet18/MobileNetV2 ROC-AUC differences under both flip conditions after the specified adjustment, whereas no paired McNemar comparison passed correction.

These are sample-specific image-level findings, not evidence of diagnostic effectiveness or clinical readiness. Before making stronger scientific or translational claims, future work should establish dataset and label provenance, recover authorized patient linkage and assess patient-disjoint partitions, document data-use and redistribution rights and institutional determinations, evaluate additional seeds, and test on an independent appropriately characterized cohort. Any future flip-effect study should prespecify the contrast and account for laterality and data-label semantics.

## 12. Declarations and Availability

- **Funding:** [AUTHOR INPUT REQUIRED: funding sources or explicit no-funding statement]
- **Conflicts of interest:** [AUTHOR INPUT REQUIRED: declarations from all authors]
- **Ethics and data-use determination:** [AUTHOR INPUT REQUIRED: institutional ethics review, exemption, or other applicable determination, with supporting reference]
- **Privacy authorization:** [AUTHOR INPUT REQUIRED: applicable privacy/data-use authorization]
- **Data availability:** [AUTHOR INPUT REQUIRED: identify data access restrictions and a rights-cleared access route; do not redistribute until permissions are resolved]
- **Code and artifacts:** [AUTHOR INPUT REQUIRED: specify a rights-cleared code/artifact repository and release scope. Current project records include private source and dataset packages; public availability is not asserted.]
- **Author contributions:** [AUTHOR INPUT REQUIRED: contribution statement]
- **Acknowledgments:** [AUTHOR INPUT REQUIRED, if applicable]

## 13. References

1. Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 2097–2106. https://doi.org/10.1109/CVPR.2017.369
2. Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C., Marklund, H., Haghgoo, B., Ball, R., Shpanskaya, K., Seekins, J., Mong, D. A., Halabi, S. S., Sandberg, J. K., Jones, R., Larson, D. B., Langlotz, C. P., Patel, B. N., Lungren, M. P., & Ng, A. Y. (2019). CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison. *Proceedings of the AAAI Conference on Artificial Intelligence, 33*(1), 590–597. https://doi.org/10.1609/aaai.v33i01.3301590
3. Guo, Z. (2026). CardioGraphFormer based automated cardiomegaly detection from chest radiographs using graph-enhanced deep learning. *Discover Computing, 29*, Article 539. https://doi.org/10.1007/s10791-026-10434-0. [Publisher article](https://link.springer.com/article/10.1007/s10791-026-10434-0).
4. Tajbakhsh, N., Shin, J. Y., Gurudu, S. R., Hurst, R. T., Kendall, C. B., Gotway, M. B., & Liang, J. (2016). Convolutional neural networks for medical image analysis: Full training or fine tuning? *IEEE Transactions on Medical Imaging, 35*(5), 1299–1312. https://doi.org/10.1109/TMI.2016.2535302
5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 770–778. https://doi.org/10.1109/CVPR.2016.90
6. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 4510–4520. https://doi.org/10.1109/CVPR.2018.00474
7. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *Proceedings of the 36th International Conference on Machine Learning, 97*, 6105–6114. https://proceedings.mlr.press/v97/tan19a.html
8. Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*, Article 60. https://doi.org/10.1186/s40537-019-0197-0
9. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning, 70*, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html
10. Van Calster, B., McLernon, D. J., van Smeden, M., Wynants, L., & Steyerberg, E. W. (2019). Calibration: The Achilles heel of predictive analytics. *BMC Medicine, 17*, Article 230. https://doi.org/10.1186/s12916-019-1466-7
11. DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. *Biometrics, 44*(3), 837–845. https://doi.org/10.2307/2531595
12. McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153–157. https://doi.org/10.1007/BF02295996
13. Thiam, P., Kloth, C., Blaich, D., Liebold, A., Beer, M., & Kestler, H. A. (2024). Segmentation-based cardiomegaly detection based on semi-supervised estimation of cardiothoracic ratio. *Scientific Reports, 14*(1), Article 5695. https://doi.org/10.1038/s41598-024-56079-1
14. Zhu, T., Xu, K., Son, W., Linton-Reid, K., Boubnovski-Martell, M., Grech-Sollars, M., Lain, A. D., & Posma, J. M. (2025). Designing a computer-assisted diagnosis system for cardiomegaly detection and radiology report generation. *PLOS Digital Health, 4*(5), e0000835. https://doi.org/10.1371/journal.pdig.0000835
15. Yanar, E., Hardalaç, F., & Ayturan, K. (2025). CELM: An ensemble deep learning model for early cardiomegaly diagnosis in chest radiography. *Diagnostics, 15*(13), 1602. https://doi.org/10.3390/diagnostics15131602
16. Yen, C.-T., & Tsao, C.-Y. (2024). Lightweight convolutional neural network for chest X-ray images classification. *Scientific Reports, 14*(1). https://doi.org/10.1038/s41598-024-80826-z
17. Chen, H., Alfred, M., Brown, A. D., Atinga, A., & Cohen, E. (2024). Intersection of performance, interpretability, and fairness in neural prototype tree for chest X-ray pathology detection: Algorithm development and validation study. *JMIR Formative Research, 8*, e59045. https://doi.org/10.2196/59045
18. Szczepański, T., Sitek, A., Trzciński, T., & Płotka, S. (2022). POTHER: Patch-voted deep learning-based chest X-ray bias analysis for COVID-19 detection. In *Computational Science – ICCS 2022* (Lecture Notes in Computer Science, pp. 441–454). https://doi.org/10.1007/978-3-031-08754-7_51
19. *Cardiomegaly Chest X-Ray image dataset*. Zenodo. https://doi.org/10.5281/zenodo.17937122. Cited as the referenced deposit; identity of the local derivative was not established.

## Figure placeholders and source artifacts

1. **Figure 1. Study workflow.** Existing publication figure: [study workflow PDF](ieee_latex/figures/latex/study_workflow.pdf), generated from [the manuscript workflow source](ieee_latex/generate_study_workflow.py). The diagram shows the 5,552-image dataset and image-level 3,994/444/1,114 partition, six conditions, 15-epoch two-phase training, validation ROC-AUC checkpoint selection, the frozen Stage 13 evaluation, and the Attempt 01/Attempt 02 identifier-correction lineage. It also marks validation-only Grad-CAM/CAR analyses and unknown patient-level independence.
2. **Figure 2. Training and validation histories.** Existing artifacts: [ResNet18 training curves](../../cloud/kaggle/experiment_exports/analysis_outputs/resnet18_training_curves.png), [EfficientNet-B0 training curves](../../cloud/kaggle/experiment_exports/analysis_outputs/efficientnet_b0_training_curves.png), and [MobileNetV2 training curves](../../cloud/kaggle/experiment_exports/analysis_outputs/mobilenet_v2_training_curves.png). Use only after confirming the plotted epochs and metric labels against the archived histories.
3. **Figure 3. ROC curves.** Existing test artifact: [ROC curves](../../results/stage13_independent_test_evaluation_analysis/plots/roc_curves.svg).
4. **Figure 4. Precision–recall curves.** Existing test artifact: [precision–recall curves](../../results/stage13_independent_test_evaluation_analysis/plots/precision_recall_curves.svg). State that AP is prevalence-sensitive and the test sample is balanced.
5. **Figure 5. Calibration reliability.** Existing test artifact: [calibration reliability](../../results/stage13_independent_test_evaluation_analysis/plots/calibration_reliability.svg). Specify the ten equal-width bins and sample context.
6. **Figure 6. Confusion matrices.** Existing individual artifacts: six [confusion matrix plots](../../results/stage13_independent_test_evaluation_analysis/plots/). Captions must state threshold 0.5 and operational labels.
7. **Figure 7. Validation training/ROC-AUC summaries.** Existing artifacts include [validation ROC-AUC comparison](../../cloud/kaggle/experiment_exports/analysis_outputs/validation_roc_auc_comparison.png) and [validation loss comparison](../../cloud/kaggle/experiment_exports/analysis_outputs/validation_loss_comparison.png). Label these as selection-affected validation summaries.

## Tables included in this draft

1. Dataset counts by partition and operational directory label.
2. Validation discrimination, fixed-threshold, and loss metrics for six conditions.
3. Validation paired-test adjusted p-values.
4. Validation paired bootstrap difference intervals.
5. Held-out test point performance and confusion counts.
6. Held-out test per-model bootstrap intervals.
7. Held-out test calibration metrics.
8. Prespecified paired DeLong and McNemar comparisons with corrected p-values.
9. Held-out test paired ROC-AUC and accuracy bootstrap difference intervals.

## Evidence sources for this draft

All experiment values were checked against the project’s manuscript-preparation validation/test reports, the validation backup CSVs, and the locally available Stage 13 machine-readable exports (`per_model_metrics.csv`, `paired_delong.csv`, `exact_mcnemar.csv`, `paired_auc_accuracy_bootstrap.csv`, and `model_bootstrap_intervals.csv`). Training and methodology statements were checked against the experiment summary, archived run records, and methodology documentation. Dataset and literature qualifications follow the dataset-provenance assessment and the focused related-literature review. The references were taken from the verified bibliography in document 12; citation numbering was adapted for this manuscript.
