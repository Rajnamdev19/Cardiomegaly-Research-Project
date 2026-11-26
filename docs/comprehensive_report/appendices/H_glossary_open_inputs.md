# Appendix H. Glossary and Unresolved Author Inputs

## H.1 Glossary

| Term | Meaning in this report |
|---|---|
| AP | Average Precision using the project’s non-interpolated stepwise precision–recall convention |
| BatchNorm | Batch normalization; frozen-parameter modules remain in evaluation mode during training in the implementation |
| Brier score | Mean squared error between predicted probabilities and binary labels |
| CAR | Cardiac Attention Ratio; exploratory ROI-based score, not clinically validated |
| ECE / MCE | Expected / maximum calibration error under ten equal-width probability bins |
| FN / FP | False negative / false positive at the stated threshold |
| Image-level split | Images are assigned to partitions; no verified patient grouping |
| McNemar test | Paired binary correctness comparison using discordant outcomes |
| DeLong test | Paired comparison of ROC-AUC estimates |
| POTHER | Literature review’s orientation-related confounder/bias discussion; not evidence of a controlled flip experiment |
| Stage 12 | Validation-based primary/secondary decision; precedes Stage 13 |
| Stage 13 | Frozen independent test evaluation of all six checkpoints, at threshold 0.5 |
| Attempt 01 | Original one-time Stage 13 predictions with duplicate basename IDs |
| Attempt 02 | Offline canonical-ID-corrected exports; prediction values unchanged |
| Validation | 444 development images used for checkpoint selection; estimates are selection-affected |

## H.2 Unresolved scientific and governance questions

- Can the local archive’s identity, source version, exact membership and label history be established from an authorized authoritative source?
- What was the source population, selection process, and label-generation/adjudication procedure?
- Can patient identifiers be recovered through authorized metadata? If not, patient overlap remains unknown.
- What are the dataset’s rights, license, privacy conditions, and permitted redistribution scope?
- Is an independently sampled patient-disjoint/external cohort available? No such validation is present in this project record.
- Are all detailed validation report versions and calibration-bin definitions adequate for future external reproducibility requirements?
- Resolve the source-package Git revision and five unmanifested `.pyc` files before making a current-source reproducibility claim.

## H.3 Author-supplied publication inputs

The separate IEEE manuscript retains author placeholders. Before submission, authors must supply/approve:

- Author names, order, affiliations, location and correspondence details.
- Funding sources or an explicit no-funding statement.
- Conflict-of-interest declarations for all authors.
- Ethics/data-use determination and supporting institutional reference.
- Privacy authorization and any applicable waiver/consent documentation.
- Data availability, rights-cleared access route and restrictions.
- Code/artifact repository and release scope, after rights review.
- Author contributions and acknowledgments.
- Confirmed manuscript citations and publisher formatting requirements.

These are not scientific findings. The report does not invent answers.
