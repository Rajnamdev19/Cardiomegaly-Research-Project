# Related Literature Review

**Purpose:** Stage 14 evidence review to inform a future manuscript. This is
not an Introduction, a claim of novelty, or a PRISMA systematic review. No
research results, model decisions, methods, data, or artifacts were changed.
**Supplementary investigation:** 2026-11-06.

## 1. Scope and search/verification approach

The review covers five related areas: cardiomegaly classification in chest
radiographs; CNNs and transfer learning in chest radiography/medical imaging;
medical-image augmentation; predictive-probability calibration; and paired
classifier comparisons. Searches and citation checks used publisher and
proceedings pages, Crossref records, arXiv, and OpenAlex metadata where
available. Priority was given to original research and authoritative
methodological papers. Bibliographic metadata below was checked against a
publisher/proceedings page or bibliographic registry linked in the entry.

This is a focused, reproducible-at-the-reference level survey, not an
exhaustive database search: no predefined database-complete search strategy,
screening flow, duplicate-resolution log, or formal risk-of-bias assessment
was maintained. Accordingly, it cannot establish that all relevant studies
were found or support a systematic novelty claim. A supplementary search
checked Crossref, Europe PMC full text, arXiv, and publisher records for
cardiomegaly studies and explicit chest-radiograph horizontal-flip evidence.
The full CardioGraphFormer article is now accessible on the publisher site
and was reviewed for its dataset description, preprocessing, architecture,
reported results, and limitations.
The supplementary full-text queries included cardiomegaly with classification
or detection, and chest-radiograph terms paired with “horizontal flip,”
“random horizontal flip,” and laterality/orientation terms. This was a
focused search rather than a database-complete protocol.

## 2. Cardiomegaly classification and chest-radiograph datasets

Wang et al.'s ChestX-ray8 paper is directly relevant because cardiomegaly is
one of the report-derived thoracic findings studied. It describes a
hospital-scale, multi-label NIH chest-radiograph dataset and weakly supervised
classification/localization. Its dataset is not the project's supplied
5,552-image derivative. The local project record points to a Zenodo
description of that derivative, but the original derivative archive was not
found and its image-level identity and label-generation chain remain
unverified. Similar topic, source attribution, counts, or dimensions do not
establish that two datasets are the same.

CheXpert is another large chest-radiograph study with uncertainty labels and
expert comparison. It is useful for explaining why chest-radiograph labels
can include uncertainty and why a directory label should not automatically
be equated with an adjudicated clinical reference standard. It does not
establish the labels in the project's derivative.

Guo's *CardioGraphFormer* is an accessible 2026 *Discover Computing*
article [3]. It reports a CNN, transformer, and graph-reasoning
classification system and identifies a public Kaggle dataset as its source.
The article describes 5,552 PNG chest X-rays, split into 2,219 images per
class for training and 557 per class for testing. It states that images
were resized to 128 x 128 during preprocessing. This resolution therefore
describes the article's preprocessed/model-input images; the article does
not establish that 128 x 128 was the original resolution of the Kaggle
source files.

The reported counts, class balance, PNG format, and 128 x 128 preprocessed
resolution match aggregate characteristics of the project's supplied
dataset, strongly suggesting a common dataset source. However, the article
names the Kaggle repository, while the project also references Zenodo
10.5281/zenodo.17937122; this correspondence does not prove that the local,
Kaggle, and Zenodo files are byte-identical or have identical image
membership. Exact identity and image-level overlap remain **UNKNOWN**.

The article describes its own classes as cardiomegaly (True) and normal
(False); those descriptions do not establish clinical meanings or
independent adjudication of the project's local labels. In particular,
local `false` is not thereby confirmed as clinically normal, and local
`true` is not thereby shown to be independently adjudicated.

The article reports accuracy 95.28%, sensitivity 95.02%, specificity
94.61%, ROC-AUC 98.37%, MCC 90.94%, and Brier score 0.056. It also states
that the proposed model correctly classified 545 normal and 546
cardiomegaly images, with 12 false positives and 11 false negatives. If
these counts refer to the full stated test partition of 557 images per
class, they imply 1,091/1,114 correct (approximately 97.94% accuracy),
546/557 sensitivity (approximately 98.03%), and 545/557 specificity
(approximately 97.85%). These implied values do not match the separately
reported accuracy, sensitivity, and specificity. The article does not
explain whether the metrics reflect different runs, aggregation procedures,
or evaluation conditions; this review therefore treats the discrepancy as
an **apparent internal reporting inconsistency**, not as a resolved error.
The article's metrics are reported as published and are not recalculated
or used as a numerical benchmark against this project.

The article states that its anonymized records were not patient-wise and
that it could not independently verify patient-wise separation between
training and testing. It also reports using a single publicly available
dataset, no external or multicenter validation, and no prospective clinical
validation or expert radiologist assessment. Those limitations describe
CardioGraphFormer; they do not establish the patient-level properties of
the project's local files, for which patient-level independence remains
**UNKNOWN**.

Other relevant, independently inspectable cardiomegaly studies include
Thiam et al.'s cross-domain, semi-supervised segmentation/CTR approach,
Zhu et al.'s MIMIC-CXR-based cardiomegaly/report-generation prototype, and
Yanar et al.'s multi-source CNN/ViT ensemble. They address different data,
targets, and model families from this project's six-condition comparison;
none establishes the provenance or clinical validity of the supplied
5,552-image labels. Zhu et al.'s paper reports a patient-nonoverlapping test
subset for its frontal-versus-lateral view-classification task; that
statement cannot be extended to the separate cardiomegaly model without
evidence that its split used the same patient grouping.

Use the NIH ChestX-ray8/ChestX-ray14 literature as context for large-scale
weakly labeled chest-radiograph research, not as evidence that the local
5,552-image files are byte-identical to NIH files or that their labels
followed the NIH text-mining pipeline. The project's dataset identity and
label-provenance assessment remains [UNKNOWN at byte/member level and for
derivative label generation](09_dataset_identity_label_provenance_and_licensing.md).

## 3. CNN architectures and transfer learning

ResNet, MobileNetV2, and EfficientNet are established general-purpose
architectures, not new contributions of this project. The primary papers
describe residual learning, inverted residual/linear-bottleneck design, and
compound model scaling, respectively. Their original benchmark results do
not predict relative performance on this derivative chest-radiograph
dataset.

Tajbakhsh et al. provide medical-imaging-specific evidence on training from
scratch versus fine-tuning pretrained CNNs. This supports describing
ImageNet-pretrained transfer learning as a motivated methodological choice;
it does not establish that the project's exact two-phase schedule is
optimal. The project implements and archives a controlled six-condition
comparison (three architectures crossed with horizontal flip on/off), but
only one seed was used. Therefore observed differences are conditional on
these trained runs, not evidence of architecture-wide performance
distributions or seed robustness.

ChestX-ray8 and CheXpert demonstrate larger and more varied chest-radiograph
research settings than the local dataset. Their size, label protocol,
population, splits, and prediction targets differ; numerical performance
should not be compared as if these studies shared a benchmark.

## 4. Augmentation, including horizontal flip

Shorten and Khoshgoftaar survey image augmentation strategies, including
geometric and appearance transforms, and provide general deep-learning
context. This is not a chest-radiograph-specific validation of horizontal
flipping. Augmentation semantics depend on the task: flipping a medical
image can change laterality or orientation cues, so a paper should state
exactly which transform was applied and should avoid assuming that all
geometric transforms preserve every clinical interpretation.

In the project, horizontal flip is one factor in six experiments. The
training transforms also include rotation and brightness/contrast changes.
The no-flip versus flip results are descriptive; the frozen protocol does
not provide inferential augmentation-effect tests. Thus the results can
describe the six observed conditions but cannot support a general causal
claim that horizontal flip improves or harms chest-radiograph classification.

The supplementary search found chest-radiograph papers that include
horizontal flipping, but no directly comparable, peer-reviewed study in the
accessible sources that isolates horizontal flip against an otherwise
identical no-flip condition for cardiomegaly classification:

- Yen and Tsao's three-class COVID-19/pneumonia/normal CXR study explicitly
  compares dataset variants with and without a *bundle* of augmentation:
  random horizontal and vertical flips, rotations, crops, and translations.
  The reported v4 validation accuracy was 96.53% without the augmentation
  bundle and 79.44% for the augmented-v4 condition. However, the paper says
  both training and validation were augmented (the test set was not), and
  only the two disease classes were augmented because the normal class was
  already sufficiently represented. It does not isolate the
  horizontal-flip component. The difference therefore combines multiple
  transformations, class-conditional augmentation, and validation-set
  augmentation; it is not an estimate of a flip-only effect and is not
  directly transferable to cardiomegaly.
- Chen et al.'s chest-pathology prototype-tree study uses random horizontal
  flip together with random affine transforms and random crops. It trains
  separate models for AP and PA views, but does not report a flip-only
  ablation in the inspected methods/results. This documents use, not effect.
- Szczepański et al.'s POTHER study is relevant to orientation risks rather
  than augmentation efficacy: its COVIDx analysis identifies left/right
  laterality tokens, ECG leads, and hospital markings among confounders that
  can influence model decisions. It does not experimentally test horizontal
  flipping. It supports checking whether a transformation mirrors side
  markers or other shortcuts, not a claim that flips necessarily invalidate
  global cardiomegaly labels.

Accordingly, the literature supports neither a universal recommendation for
nor against horizontal flipping. A horizontal reflection changes the
displayed left/right orientation and may mirror laterality-bearing
annotations or acquisition artifacts; label preservation is task-specific.
No augmentation paper found here matches the project's dataset, three
architectures, and protocol.

## 5. Calibration and probability estimation

Guo et al. show that modern neural networks can be miscalibrated and study
post-hoc temperature scaling. Van Calster et al. explain the importance of
calibration assessment for predictive analytics and the need for adequate
validation samples. These sources justify reporting probability calibration
separately from discrimination and threshold classification. They do not
make a calibration metric an estimate of clinical utility or transportable
risk.

The project reports fixed-bin ECE/MCE, Brier score, and log loss without
recalibration. These metrics answer different questions and can rank models
differently. In the held-out test sample, MobileNetV2 with horizontal flip
has the lowest ECE (0.033361), whereas EfficientNet-B0 without flip has the
lowest MCE (0.096949), Brier score (0.189300), and log loss (0.559767).
No single model leads every calibration metric. These are sample-specific
results, with unresolved labels and unknown deployment prevalence. The test
set is balanced (557 positive and 557 negative); calibration and other
prevalence-sensitive summaries must not be presented as expected real-world
clinical performance.

## 6. Statistical comparison of classifiers

DeLong et al. provide a nonparametric test for correlated ROC curves,
appropriate in design to paired predictions on the same records.
McNemar's test compares paired binary correctness outcomes. The project
uses paired image-level bootstrap intervals as well. These methods preserve
the image pairing; they do not address unknown patient clustering. The
project's statistical unit remains the image, and patient-level
independence is **UNKNOWN**.

The frozen comparison plan tests architecture pairs within each flip
condition, applying Bonferroni correction across the six architecture-pair
comparisons separately for each test family. Flip/no-flip contrasts are
descriptive only. Validation analyses are selection-affected; test analyses
followed the frozen selection and authorization process. Statistical
significance does not resolve source-label validity, patient overlap, model
uncertainty across seeds, or clinical generalization.

## 7. Literature comparison

| Study | Dataset | Models | Augmentation | Evaluation metrics | Main findings | Relevance to our study |
|---|---|---|---|---|---|---|
| Wang et al. (2017), ChestX-ray8 | NIH chest radiographs; 108,948 frontal images described in the paper, with eight report-mined findings | Weakly supervised CNN classification/localization framework | Not the focus of the comparison summarized here | Multi-label classification and localization measures, including ROC-based evaluation | Demonstrates large-scale weakly supervised learning and localization from report-derived labels; labels are not per-image expert adjudications by default | Cardiomegaly is among studied findings; important source/label context. Not the project's 5,552-image dataset |
| Irvin et al. (2019), CheXpert | Chest radiographs with 14 observations and uncertainty labels | CNN baselines and uncertainty-label strategies; radiologist comparison | Not a horizontal-flip comparison | Classification performance, including ROC-AUC; expert comparison | Studies uncertainty-label handling and comparison with radiologists on a chest-radiograph task | Supports careful discussion of uncertainty and reference standards, not derivative-label provenance |
| Guo (2026), CardioGraphFormer | Public Kaggle repository; 5,552 PNG images; training 2,219/class and test 557/class; article says preprocessing resized images to 128 x 128 | CNN, transformer, and graph reasoning | Article describes preprocessing; no controlled horizontal-flip comparison is asserted here | Accuracy, sensitivity, specificity, ROC-AUC, MCC, Brier score; confusion counts | Reports 95.28% accuracy, 95.02% sensitivity, 94.61% specificity, 98.37% ROC-AUC, 90.94% MCC, and Brier 0.056; separately gives 545/557 normal and 546/557 cardiomegaly correct with 12 FP and 11 FN. If the latter are full-test counts, implied accuracy/sensitivity/specificity are approximately 97.94%/98.03%/97.85%; article does not explain the discrepancy | Matching counts, balance, and PNG format, plus local 128 x 128 dimensions and the article's 128 x 128 preprocessing resolution, strongly suggest a common source, but do not establish original Kaggle resolution or exact identity/overlap. Do not compare numerical performance directly; patient-wise separation was not independently verified and external/clinical validation is absent |
| Thiam et al. (2024) | JSRT segmentation data and CXR Ulm, PadChest, Indiana/OpenI, and NIH CXR data; CXR Ulm included 131 patients and radiologist annotations | Semi-supervised cross-consistency segmentation of heart/lungs to estimate CTR; supervised and image-level transfer-learning comparisons | Not the focus; no flip-specific effect reported | Sensitivity, specificity, accuracy, ROC-AUC; segmentation overlap measures | The authors report semi-supervised segmentation outperformed supervised segmentation and an image-level classification comparator in their experiments; evaluation includes cross-dataset settings | Direct cardiomegaly work, but segmentation/CTR and cross-domain task differs from the project's ImageNet-pretrained CNN classifier comparison |
| Zhu et al. (2025) | MIMIC-CXR; paper reports 377,100 images and 227,827 reports | Prototype CAD pipeline with quality/view classifiers, segmentation-derived CTR and cardiomegaly severity classification, plus report generation | Synthetic/augmentation methods used for a poor-quality-image task; not a flip comparison | Abstract reports 95.2% binary cardiomegaly accuracy; other task-specific quality/view and report-review measures | The paper reports a cardiomegaly pipeline driven by report-linked severity categories. Four-radiologist review concerns generated reports, not a demonstrated per-image expert reference standard for the binary classifier. Its patient-nonoverlapping test statement is for frontal-versus-lateral view classification, not established for the cardiomegaly analysis | Cardiomegaly-specific recent work on a different large EHR-linked corpus; do not compare its accuracy numerically to this project |
| Yanar et al. (2025), CELM | Combined PA images from PadChest, NIH CXR, VinDr-CXR, and CheXpert | Pretrained CNNs, ViTs, and a stacking ensemble | Not a horizontal-flip comparison in the abstracted study summary | Abstract reports accuracy, precision, recall, F1, specificity, and ROC-AUC | Abstract reports CELM test accuracy 92% and AUC 0.90; results are from its multi-source design | Relevant recent cardiomegaly classification, but different datasets, label construction, model set, and evaluation protocol |
| Tajbakhsh et al. (2016) | Multiple medical-image analysis tasks/datasets in the paper | CNN training from scratch versus fine-tuning | Not a chest-radiograph flip study | Task-specific classification/segmentation measures | Evaluates transfer/fine-tuning choices across medical image tasks | Methodological precedent for pretrained initialization; not evidence for the project's exact schedule |
| He et al. (2016), ResNet | ImageNet | Residual networks | Standard vision training protocol; not a medical flip study | Image classification and localization benchmarks | Introduces residual learning and reports ImageNet benchmark performance | Architecture origin only; does not establish medical performance |
| Sandler et al. (2018), MobileNetV2 | ImageNet and transfer/mobile-vision benchmarks | MobileNetV2 | Standard vision training protocol; not a medical flip study | Image classification and efficiency measures | Introduces inverted residuals and linear bottlenecks | Architecture origin only |
| Tan & Le (2019), EfficientNet | ImageNet and transfer benchmarks | EfficientNet family | Standard vision training protocol; not a medical flip study | Accuracy and computational-efficiency measures | Proposes compound scaling across depth, width, and resolution | Architecture origin only |
| Shorten & Khoshgoftaar (2019) | Review across image-data applications | Survey of augmentation methods | Geometric, appearance, and other augmentation families | Review; no single common task metric | Organizes augmentation methods and discusses their use for deep learning | General augmentation background; not specific evidence for horizontal flip on chest X-rays |
| Yen & Tsao (2024) | COVID-19 Radiography Database variants; COVID-19, pneumonia, normal | Lightweight CNN | Compares a multi-transform augmentation bundle including horizontal and vertical flips, rotations, crops, and translations; validation was also augmented | Accuracy and loss | The augmented-v4 validation result (79.44%) was lower than the non-augmented-v4 validation result (96.53%); the design does not isolate flip and validates on augmented data | CXR augmentation evidence, but not cardiomegaly and not a clean horizontal-flip ablation |
| Chen et al. (2024) | Chest X-ray pathology datasets with AP/PA views | Neural prototype tree and ResNet comparator | Random horizontal flip, affine transform, and crop | Classification, interpretability, and fairness analyses | Horizontal flip is part of the combined training pipeline; no flip-specific effect was reported in inspected methods/results | Demonstrates use of flip in CXR modeling, not evidence of its independent benefit |
| Szczepański et al. (2022), POTHER | COVIDx chest-radiograph data | Patch-voted multi-task CNN and bias analyses | Not a horizontal-flip experiment | Classification and confounder/decision analyses | Identifies laterality tokens, ECG leads, and hospital markings among shortcuts that can influence predictions; proposes patch-voted bias mitigation | Orientation-cue caution only; does not test flip as an augmentation |
| Guo et al. (2017) | Image and document classification datasets | Modern neural networks; post-hoc calibration methods | Not applicable | Calibration error and classification results | Finds modern networks can be miscalibrated and evaluates temperature scaling | Supports treating calibration as distinct from discrimination; project did not recalibrate |
| Van Calster et al. (2019) | Methodological discussion of predictive analytics | Risk prediction models and flexible ML algorithms | Not applicable | Calibration assessment and curves | Argues calibration is important and discusses assessment/development considerations | Supports cautious calibration interpretation; not medical-image-specific evidence |
| DeLong et al. (1988) | Methodological, correlated ROC curves | Two or more correlated diagnostic tests/classifiers | Not applicable | ROC-AUC covariance and comparison | Provides a nonparametric approach for comparing correlated ROC areas | Methodological basis for paired DeLong test used in project |
| McNemar (1947) | Methodological, paired proportions | Paired binary outcomes | Not applicable | Difference between correlated proportions | Derives significance procedures for correlated proportions | Methodological basis for paired threshold-correctness comparison |

### Comparability boundary

The project differs from the large NIH datasets and their studies in data
identity, sample size, label provenance, target construction, and available
patient metadata. Its results are not directly comparable to published NIH
benchmark values. It also differs from the architecture-origin studies:
those establish model designs, not a medical performance ranking. The
local experiment's most appropriate comparison is internal across its six
conditions under the same split and protocol, with all source and sampling
limitations made explicit.

## 8. Contribution differentiation and novelty assessment

The defensible contribution is a bounded, dataset-specific, six-condition
comparison of three established CNN architectures with and without
horizontal-flip training, reporting discrimination, fixed-threshold
classification, calibration, and prespecified paired architecture
comparisons. The associated contribution is transparent reporting of
selection, test authorization, prediction-export correction, provenance,
and artifact hashes. These are useful features of this completed project;
they do not establish that the scientific question or results are novel.

The focused literature located multiple cardiomegaly-specific alternatives,
including segmentation/CTR systems, large multi-source ensembles, and
MIMIC-CXR-based pipelines, as well as CXR papers using combined augmentation
and studying laterality-related confounding. It did not establish that no
prior study has compared these exact three architectures and flip conditions
on this exact derivative. Nor can that absence be inferred from the limited
search. Do not use “first,” “novel,” or “state of the art” without a broader,
documented review and a verified dataset identity.

The 2026 *CardioGraphFormer* article is particularly important prior work:
the publisher article is accessible and has been reviewed. It identifies a
public Kaggle source and reports dataset characteristics that strongly
correspond to the supplied data, but does not establish an exact relation to
the referenced Zenodo archive or byte-level identity/image overlap. Its
reported summary metrics also appear inconsistent with its stated confusion
counts if those counts refer to the full test partition; the article does not
explain the discrepancy. Matching aggregate characteristics do not establish
the local snapshot's archive identity.

The focused flip search did not identify a cardiomegaly study that cleanly
isolates horizontal flip. Yen and Tsao compare a multi-transform augmentation
condition, but also augment validation data; Chen et al. report flip only as
part of a combined augmentation pipeline. The contribution may therefore
describe the project's six observed conditions as a dataset-specific
comparison, but should not claim a literature-supported general flip effect.

## 9. Where the sources belong

| Manuscript use | Recommended sources | Use and boundary |
|---|---|---|
| Introduction | Wang et al. (2017); Irvin et al. (2019); Thiam et al. (2024); Zhu et al. (2025); Yanar et al. (2025); Guo (2026) | Establish chest-radiograph and cardiomegaly context, weak/uncertain labels, and related work. Keep NIH source datasets distinct from the project derivative. |
| Related Work: CXR classification | Wang et al. (2017); Irvin et al. (2019); Thiam et al. (2024); Zhu et al. (2025); Yanar et al. (2025); verified cardiomegaly-specific works | Compare task/data/labels, not raw metrics across non-comparable datasets. |
| Related Work: architectures and transfer | He et al. (2016); Sandler et al. (2018); Tan & Le (2019); Tajbakhsh et al. (2016) | Cite architecture origins and transfer-learning rationale; do not imply these papers predict this dataset's winner. |
| Related Work: augmentation | Shorten & Khoshgoftaar (2019); Yen & Tsao (2024); Chen et al. (2024); Szczepański et al. (2022) | Distinguish combined augmentation use and laterality-confounder evidence from a controlled horizontal-flip effect. |
| Methods: training | Architecture papers; Tajbakhsh et al. (2016) | Cite model definitions and transfer-learning context, alongside the project's exact source/configuration. |
| Methods: calibration | Guo et al. (2017); Van Calster et al. (2019) | Motivate distinct calibration assessment; report the project's metric definitions and fixed bins. |
| Methods: statistics | DeLong et al. (1988); McNemar (1947) | Cite paired test methods; also disclose bootstrap unit and patient-clustering limitation. |

## 10. Verified bibliography

The links below point to publisher, official proceedings, registry, or
primary-source records used to verify metadata. DOI is omitted where the
proceedings source does not list one.

1. Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M.
   (2017). ChestX-ray8: Hospital-scale chest X-ray database and benchmarks
   on weakly-supervised classification and localization of common thorax
   diseases. *Proceedings of the IEEE Conference on Computer Vision and
   Pattern Recognition*, 3462–3471.
   [doi:10.1109/CVPR.2017.369](https://doi.org/10.1109/CVPR.2017.369) |
   [arXiv record](https://arxiv.org/abs/1705.02315).
2. Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C.,
   Marklund, H., Haghgoo, B., Ball, R., Shpanskaya, K., Seekins, J.,
   Mong, D. A., Halabi, S. S., Sandberg, J. K., Jones, R., Larson, D. B.,
   Langlotz, C. P., Patel, B. N., Lungren, M. P., & Ng, A. Y. (2019).
   CheXpert: A large chest radiograph dataset with uncertainty labels and
   expert comparison. *Proceedings of the AAAI Conference on Artificial
   Intelligence, 33*(1), 590–597.
   [doi:10.1609/aaai.v33i01.3301590](https://doi.org/10.1609/aaai.v33i01.3301590).
3. Guo, Z. (2026). CardioGraphFormer based automated cardiomegaly detection
   from chest radiographs using graph-enhanced deep learning. *Discover
   Computing, 29*, Article 539.
   [doi:10.1007/s10791-026-10434-0](https://doi.org/10.1007/s10791-026-10434-0) |
   [Publisher article](https://link.springer.com/article/10.1007/s10791-026-10434-0).
4. Tajbakhsh, N., Shin, J. Y., Gurudu, S. R., Hurst, R. T., Kendall, C. B.,
   Gotway, M. B., & Liang, J. (2016). Convolutional neural networks for
   medical image analysis: Full training or fine tuning? *IEEE Transactions
   on Medical Imaging, 35*(5), 1299–1312.
   [doi:10.1109/TMI.2016.2535302](https://doi.org/10.1109/TMI.2016.2535302).
5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for
   image recognition. *Proceedings of the IEEE Conference on Computer Vision
   and Pattern Recognition*, 770–778.
   [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).
6. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018).
   MobileNetV2: Inverted residuals and linear bottlenecks. *Proceedings of
   the IEEE Conference on Computer Vision and Pattern Recognition*,
   4510–4520. [doi:10.1109/CVPR.2018.00474](https://doi.org/10.1109/CVPR.2018.00474).
7. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for
   convolutional neural networks. *Proceedings of the 36th International
   Conference on Machine Learning*, 97, 6105–6114. [PMLR proceedings
   record](https://proceedings.mlr.press/v97/tan19a.html).
8. Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data
   augmentation for deep learning. *Journal of Big Data, 6*, Article 60.
   [doi:10.1186/s40537-019-0197-0](https://doi.org/10.1186/s40537-019-0197-0).
9. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration
   of modern neural networks. *Proceedings of the 34th International
   Conference on Machine Learning*, 70, 1321–1330. [PMLR proceedings
   record](https://proceedings.mlr.press/v70/guo17a.html).
10. Van Calster, B., McLernon, D. J., van Smeden, M., Wynants, L., &
    Steyerberg, E. W. (2019). Calibration: The Achilles heel of predictive
    analytics. *BMC Medicine, 17*, Article 230.
    [doi:10.1186/s12916-019-1466-7](https://doi.org/10.1186/s12916-019-1466-7).
11. DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing
    the areas under two or more correlated receiver operating
    characteristic curves: A nonparametric approach. *Biometrics, 44*(3),
    837–845. [doi:10.2307/2531595](https://doi.org/10.2307/2531595).
12. McNemar, Q. (1947). Note on the sampling error of the difference between
    correlated proportions or percentages. *Psychometrika, 12*(2), 153–157.
    [doi:10.1007/BF02295996](https://doi.org/10.1007/BF02295996).
13. Thiam, P., Kloth, C., Blaich, D., Liebold, A., Beer, M., & Kestler,
    H. A. (2024). Segmentation-based cardiomegaly detection based on
    semi-supervised estimation of cardiothoracic ratio. *Scientific
    Reports, 14*(1), Article 5695.
    [doi:10.1038/s41598-024-56079-1](https://doi.org/10.1038/s41598-024-56079-1) |
    [Europe PMC full text](https://europepmc.org/articles/PMC10923822).
14. Zhu, T., Xu, K., Son, W., Linton-Reid, K., Boubnovski-Martell, M.,
    Grech-Sollars, M., Lain, A. D., & Posma, J. M. (2025). Designing a
    computer-assisted diagnosis system for cardiomegaly detection and
    radiology report generation. *PLOS Digital Health, 4*(5), e0000835.
    [doi:10.1371/journal.pdig.0000835](https://doi.org/10.1371/journal.pdig.0000835) |
    [PLOS full text](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000835).
15. Yanar, E., Hardalaç, F., & Ayturan, K. (2025). CELM: An ensemble deep
    learning model for early cardiomegaly diagnosis in chest radiography.
    *Diagnostics, 15*(13), 1602.
    [doi:10.3390/diagnostics15131602](https://doi.org/10.3390/diagnostics15131602) |
    [Europe PMC full text](https://europepmc.org/articles/PMC12249172).
16. Yen, C.-T., & Tsao, C.-Y. (2024). Lightweight convolutional neural
    network for chest X-ray images classification. *Scientific Reports,
    14*(1).
    [doi:10.1038/s41598-024-80826-z](https://doi.org/10.1038/s41598-024-80826-z) |
    [Europe PMC full text](https://europepmc.org/articles/PMC11607463).
17. Chen, H., Alfred, M., Brown, A. D., Atinga, A., & Cohen, E. (2024).
    Intersection of performance, interpretability, and fairness in neural
    prototype tree for chest X-ray pathology detection: Algorithm
    development and validation study. *JMIR Formative Research, 8*,
    e59045. [doi:10.2196/59045](https://doi.org/10.2196/59045) |
    [Europe PMC full text](https://europepmc.org/articles/PMC11659703).
18. Szczepański, T., Sitek, A., Trzciński, T., & Płotka, S. (2022).
    POTHER: Patch-voted deep learning-based chest X-ray bias analysis for
    COVID-19 detection. In *Computational Science – ICCS 2022*, *Lecture
    Notes in Computer Science*, 441–454.
    [doi:10.1007/978-3-031-08754-7_51](https://doi.org/10.1007/978-3-031-08754-7_51) |
    [arXiv full text](https://arxiv.org/html/2201.09360v5).

## 11. Evidence gaps and required follow-up

1. **Dataset correspondence:** Obtain the derivative creator's provenance
   or original archive/checksum before describing the local files as the
   Zenodo, Kaggle, or NIH dataset. Matching aggregate characteristics and
   CardioGraphFormer's stated Kaggle source strongly suggest a common
   source, but do not establish byte-level identity or image-level overlap.
   The article's reported metrics and confusion counts also remain
   internally inconsistent without an explanation in the article.
2. **Horizontal-flip evidence:** Expand the focused search into a documented
   multi-database search and screen full methods/results for controlled
   flip-versus-no-flip comparisons, laterality-bearing labels, and marker
   handling. No directly isolated cardiomegaly flip effect was verified in
   this supplement; do not cite bundled augmentation or orientation-bias
   studies as proof of such an effect.
3. **Label validity and patient grouping:** Obtain the derivative
   label-generation protocol and patient/split documentation. These remain
   unresolved independently of published NIH dataset practices.
4. **Bibliographic completeness:** Verify each selected reference again at
   manuscript submission and record a complete search protocol if making a
   systematic or novelty claim.
5. **Statistical uncertainty:** Current inference is image-paired and
   single-seed. Patient-level clustering and between-seed variability are
   not addressed by the cited tests or existing outputs.

CardioGraphFormer is prior cardiomegaly classification work using a
Kaggle-reported dataset with matching aggregate characteristics, so the
project must not imply novelty of the task or dataset. The project's
bounded contribution remains its six-condition comparison of three CNN
architectures under two horizontal-flip conditions, calibration assessment,
and prespecified paired architecture comparisons, with explicit provenance
and evaluation caveats. Novelty relative to the complete literature remains
**UNKNOWN**.
