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

**Current status: PROVISIONAL. Approval status: FALSE.** This document and its
visuals are for human assessment only. They are not expert cardiac
segmentation or clinical anatomical validation. No approval or freeze has
been performed.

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
| Configuration SHA-256 | `536a5a4987b1d02a89a3161748233b21ab68d9f469d501ae96964d924381927d` |
| ROI status | PROVISIONAL |
| Approval status | false |

Pixel area counts pixel centers inside the rasterized binary ellipse. This
percentage is a geometric area statistic, not a measure of heart coverage.

## Review sample and integrity

The package uses exactly the existing 40-image review manifest:

- 20 images from the literal `false` directory label.
- 20 images from the literal `true` directory label.
- All 40 images are in the training partition.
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
