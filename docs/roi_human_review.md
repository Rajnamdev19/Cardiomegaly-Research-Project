# Final Cardiac ROI Human Review

## Project

**Resource-Efficient Deep Learning for Automated Cardiomegaly Detection from
Chest X-Rays**

Dataset source: Zenodo `10.5281/zenodo.17937122`.

## Purpose and status

This package requests human review of a fixed elliptical region of interest
(ROI), intended as an anatomical prior for exploratory Cardiac Attention Ratio
(CAR) calculations on development data. The ellipse is fixed across images; it
does not segment or adapt to individual cardiac anatomy.

**The original candidate record remains PROVISIONAL with its historical
approval status FALSE.** A separate addendum,
`results/car/roi_review/final_human_review/reported_verbal_approval_addendum.md`,
records the researcher's report that the reviewer verbally agreed to Narrow
Candidate 1. This is verbal approval as reported, not signed documentary
approval; reviewer name, qualifications/affiliation, written signature, and
independently documented review date are unavailable.

The historical schema-1 configuration hash includes status and review fields
and is preserved unchanged. A version-2 migration now hashes immutable
geometry separately from approval metadata. Narrow Candidate 1 has been
verified and frozen for exploratory validation-only CAR using a separate
researcher-attested approval record. Geometry identity is
`d1db22cea497c25b32c3b1c0d74dfaa7fc78e71197838b05a515cfcf85d2e845`; the
frozen CAR configuration hash is
`0680d0c5e7e6c55b241cef0ccf48a36a35ae346ca5a8483b9664d4c575ae192b`; and the
approval-record hash is
`38f55d1773fc87b12f53dbbb240e3bf9400e765f06cf54004d0c605c8db8adc3`.
Record-entry date: 2026-11-20. Actual review date: undocumented. Reviewer
identity, qualifications, affiliation, signature and reviewed-image IDs:
unavailable/not supplied. The record does not claim that all 40 sampled
training images were individually reviewed. The original review form and
integrity records remain preserved unchanged.

## Candidate under review

| Parameter | Value |
|---|---:|
| Center x | 0.50 |
| Center y | 0.58 |
| Horizontal radius x | 0.28 |
| Vertical radius y | 0.32 |
| Image dimensions | 128 × 128 |
| Coordinate convention | `x/(width-1), y/(height-1)` |
| Rasterized ROI pixel area | 4,540 of 16,384 pixels |
| Rasterized image coverage | 27.71% |
| Inclusive pixel-center bounding box | x: 28–99, y: 34–114 |
| Historical provisional configuration SHA-256 | `536a5a4987b1d02a89a3161748233b21ab68d9f469d501ae96964d924381927d` |
| Geometry identity SHA-256 | `d1db22cea497c25b32c3b1c0d74dfaa7fc78e71197838b05a515cfcf85d2e845` |
| Frozen CAR configuration SHA-256 | `0680d0c5e7e6c55b241cef0ccf48a36a35ae346ca5a8483b9664d4c575ae192b` |
| Approval record SHA-256 | `38f55d1773fc87b12f53dbbb240e3bf9400e765f06cf54004d0c605c8db8adc3` |
| Original candidate status | PROVISIONAL; unchanged |
| Frozen configuration status | FROZEN |
| Approval evidence | Researcher-reported verbal confirmation; unsigned |

Pixel area counts pixel centers inside the rasterized binary ellipse. This
percentage is a geometric area statistic, not a measure of heart coverage.

## Review sample and integrity

The package uses exactly the existing 40-image review manifest:

- 20 images from the literal `false` directory label.
- 20 images from the literal `true` directory label.
- All 40 images are in the training partition.
- The 40-image package is a geometry-review sample; no reviewed-image IDs
  were supplied, and this record does not claim that all 40 were individually
  reviewed.
- Source review manifest SHA-256:
  `DA63F02C8528AD809AFE1C90F03AF31CF9E2472187C51F60220974F925ECBFFE`.

The manifest is copied byte-for-byte into
`results/car/roi_review/final_human_review/review_manifest.csv`. Original
128 × 128 PNGs are copied byte-for-byte into the package's `originals/`
directory. Overlay images and side-by-side comparisons are separate derived
visualizations; source images are not modified.

No test images or test predictions were accessed. No model predictions,
Grad-CAM outputs, or CAR values were used to choose or tune this candidate.
The SHA-256 verification report records the manifest, candidate, source image,
copy, and package artifact hashes.

## Package visual references

All paths below are relative to
`results/car/roi_review/final_human_review/`:

- False-label contact sheet: `contact_sheet_false.png`.
- True-label contact sheet: `contact_sheet_true.png`.
- Original images without ROI: `originals/<image-id>.png`.
- Narrow Candidate 1 overlay copies: `overlays/<image-id>.png`.
- Side-by-side individual comparisons: `individual_comparisons/<image-id>.png`.
- Candidate geometry: `geometry_summary.json`.
- Integrity evidence: `sha256_verification.json`.

The contact sheets pair each original with its candidate overlay and identify
the image outside the radiograph panel. Individual comparisons use enlarged
nearest-neighbor display only; the original pixel content and dimensions are
preserved.

## CAR execution record

The approved/frozen Narrow Candidate 1 was used for validation-only CAR on
444 validation images per condition (three architectures, with and without
training-time horizontal flip). The six archived prediction files and frozen
checkpoints were verified; the final split-manifest partition, not the
`train` component in some original paths, governs inclusion. No held-out test
images were opened, and training, classification evaluation, checkpoint
modification and model selection were not performed. Results and
reproducibility records are under
`results/car/analysis/20261120T145139Z_d1db22cea497/`; the comprehensive
report contains condition summaries, protocol-specified no-flip comparisons,
figures and limitations.

## Assessment criteria

Please assess the candidate across both label sheets and individual images:

1. Is the ellipse reasonably centred over the apparent cardiac silhouette?
2. Does it capture a plausible cardiac region?
3. Does it include excessive surrounding lung tissue?
4. Does it exclude substantial portions of the apparent cardiac silhouette?
5. Is its placement reasonably consistent across both directory labels?
6. How does it perform visually on rotated images?
7. How does it perform on off-centred images?
8. How does it perform on differently cropped images?
9. Is it reasonable to use as a fixed heuristic ROI for exploratory CAR
   analysis?

## Research limitations

- A fixed ellipse cannot adapt to individual cardiac anatomy.
- Image positioning varies between radiographs.
- Rotation can reduce alignment between the fixed ellipse and anatomy.
- Cropping and off-centering can change apparent overlap.
- No expert segmentation masks are available for overlap validation.
- This review does not constitute expert cardiac segmentation or clinical
  anatomical validation.
- CAR is an application-specific attention proxy, not a clinically validated
  measure of cardiac localization.
- A high CAR does not establish diagnostic correctness.
- Expert review availability has not been established in this package. If a
  suitably qualified expert reviewer is unavailable, record that explicitly
  in the comments; the absence of expert review remains a limitation and must
  not be represented as clinical validation.

## Reviewer approval — leave blank until completed by a human

Reviewer name:

Reviewer role / qualification:

Date of review:

Assessment:

Approved / Rejected / Requires revision

Reviewer comments:

Approved ROI configuration hash:

Reviewer signature or documented approval reference:
