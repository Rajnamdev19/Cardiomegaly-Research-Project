# Reproducibility and Artifact Inventory

## Frozen manifests and protocol identities

| Artifact | SHA-256 | Scope |
|---|---|---|
| Split manifest `data/manifests/split_manifest.csv` | `12f2eca66411719680e6da0659a36e45e9def46cdf9e683e3d0f3e7cc70fb59a` | 5,552 image-level partition records; test 1,114 |
| Image manifest `results/data_audit/milestone2-final/image_manifest.csv` | `06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8` | File/image integrity metadata, not image payload |
| Audit report `results/data_audit/milestone2-final/audit_report.json` | `d2324ece375312cec2c6966c6ddb2c322b763753bdb893474cdfddaa55a6d805` | Audit summary |
| Source package manifest | `60aae9e07cfd75a42bf6d176dc111735a50ee85a41dea3fe8492389a11550423` | 77-file training source package |
| Preparation-time TOML | `42bc40bbdfd24a33a13ed81b16327f26d452553195caeb090e280aaeab3297ed` | Raw `configs/experiment.toml` bytes |
| Archived effective configuration | `ec17ec83cf7436cc3fe7202fcda052824bb902f5a82ca7862ee652005bd0bfa4` | Normalized effective configuration; distinct input from raw TOML |
| Experiment lock | `8a3517d26cfe104d442eddd2d0ef0ac625d7f0512bf4043a33d3ad6b727d729b` | Six experiment identities and 24 checkpoints |
| Final test authorization | `7da741c02a01a295b868329ab988c6fac53bc9f2c5cc7f6aedf4472fcb99cece` | Exact approved lock/manifests/test scope |

## Training source and environment

The private Kaggle notebook verified the source package manifest and added
its `src` directory to the import path. Six provenance records refer to the
same manifest hash. The package's `git_commit` is base revision
`862b348bd0123006a8977fa732a9ef9b67d1b305`, not a byte-perfect assertion.
The current local repository at audit was branch `master`, HEAD
`de9109d4ff6e57c69f0b67e13ec75183b2ce43b5`, with pre-existing dirty changes.
Do not use the current local tree as a substitute for the packaged training
snapshot.

Recorded training runtime: Kaggle Linux; Python 3.13.16; Torch 2.11.0+cu130;
Torchvision 0.26.0+cu130; NumPy 2.1.3; Pillow 13.0.0; CUDA 13.0; Tesla T4.
Recorded Stage 13 offline analysis runtime: Windows 11; Python 3.13.14;
Torch 2.6.0+cpu; Torchvision 0.21.0+cpu; NumPy 2.3.1; Pillow 13.0.0.
Analysis did not load checkpoints or access image contents.

## Stage 13 products

### Distinct directories

| Directory | Contents | Status |
|---|---|---|
| `results/stage13_independent_test_evaluation/` | Six original prediction CSVs, six inference sidecars, six completion markers | Preserved failed validation attempt; do not overwrite |
| `results/stage13_independent_test_evaluation_attempt_02/predictions/` | Six corrected CSVs, six correction sidecars, correction validation report and inventory | Offline canonical-ID correction; no new inference |
| `results/stage13_independent_test_evaluation_analysis/` | 21 inventory-listed payload files plus inventory | Final metrics/statistics/plots/report and analysis provenance |

Analysis metadata SHA-256:
`f4f855ce6c6b78d6b70f2ea25636fcd003b53243741f317c0b7c75775b5778ba`.
It binds correction report/inventory, experiment lock, authorization, split
and image manifests, prediction hashes, threshold 0.5 and environment.

### Final analysis payload inventory (21 files)

Hashes below are from the verified `output_inventory.json`; the inventory
file itself has SHA-256
`ebfbd7f789705544417323e1276107b9e71d8cdd24d8a90cb7b01e301cf52b87`.

| Relative path | SHA-256 |
|---|---|
| `calibration/reliability_bins.csv` | `a503d5cd6135ae9b20b6a143ce5b17b999944c24eeb9bacf4163b61b4279fd70` |
| `metrics/classification_comparison.csv` | `94db03793d72cd4b8d629309e88878b36eb21f472597ddfab0c805fee7acc7bc` |
| `metrics/per_model_metrics.csv` | `8b1bba0a5d45364436f6355d308de5a57c285c5dbbe9d0726773c4a3259dcdbd` |
| `metrics/per_model_metrics.json` | `0953bd717897c33b57743c958a4ea7839634bcc5f69154d37d6ddb30bed68dd4` |
| `plots/calibration_reliability.svg` | `fa26fb7aee1ca47d1aa6b921271c334afcb247ecde0b9e7e0cda8d012103930f` |
| `plots/confusion_efficientnet_b0_horizontal_flip.svg` | `16229701b003d7193f4f76195945bc617b4f31e7d302f43bc9eb0d7f31c639c7` |
| `plots/confusion_efficientnet_b0_no_flip.svg` | `5175260807db89d85cfe473fb980897cbb4add5aeb693ca9a2f63c5f90fcdd15` |
| `plots/confusion_mobilenet_v2_horizontal_flip.svg` | `bb6503549d0925db9755e8eb381c990ddfcfe29fd4274a57a56376dfaf6f72da` |
| `plots/confusion_mobilenet_v2_no_flip.svg` | `a212aba227970d197da8fcf438d5b77ea53a2fce453ca559a0eec576e05525a4` |
| `plots/confusion_resnet18_horizontal_flip.svg` | `db164b7fea20d7129a8b0e4e680ff5041b5fbbbe44e69f8e10a6121f6522a36d` |
| `plots/confusion_resnet18_no_flip.svg` | `9192d4684ad4e189d6046723687c2692b8dc26ab0a213c7126028e2fa36e67a2` |
| `plots/metric_comparison.svg` | `b0cdd70ada7ca57139fd27b4ca269f5659da1c8bd94dc9a04524e59fa3975b6d` |
| `plots/precision_recall_curves.svg` | `6de69351963a829b0d0ef6eb5c11cecfa21e62d7678ec8c15c928c7c91b583a1` |
| `plots/roc_curves.svg` | `1b32f9d07cc5d02528fc9c794de0406cce4cfb627a406ada7d91339c3879db06` |
| `provenance/analysis_metadata.json` | `f4f855ce6c6b78d6b70f2ea25636fcd003b53243741f317c0b7c75775b5778ba` |
| `reports/stage13_test_evaluation_report.md` | `8347ea6471895d01accdd5b03670f6b2feb28f864c15f60433cf67805ab9b0df` |
| `statistics/exact_mcnemar.csv` | `fb6228580de6fb7ac44f4cdababfef11c5b32e583bd5db015d337977e5901dec` |
| `statistics/flip_condition_descriptive_only.csv` | `9b9aecc6f9377767e3fcf04971a916fad1f4163164b51cf631802f11bc257bc2` |
| `statistics/model_bootstrap_intervals.csv` | `cec63a0989beacee13437c62fe6df3ac46f2549299ac04abedb3098baa2cf01e` |
| `statistics/paired_auc_accuracy_bootstrap.csv` | `e2004f4ff36f6175f609c85968015f79e3bef6cdba3a1de2574ef7ea7e2eab10` |
| `statistics/paired_delong.csv` | `59e0c3296137637d71f9aaae75d680b1e6ebe2d2412d87021fbb7a7e7b489d76` |

Correction validation report SHA-256:
`c0dd892773e9153e01ebb97a69657f9a56b9fb613538315a5eff03e567b57b76`.
Correction output inventory SHA-256:
`b43fa0c4ef35cad91f11272937b073a30172e7092ab20a6b54ccffde925949eb`.
The original Attempt 01 files and each corrected CSV/sidecar are individually
hashed in their corresponding metadata and inventory; see those local
records rather than substituting the combined archive hash.

## Backups and preservation

- Five original validation backup ZIPs were verified in Stage 9. The
  validation prediction ZIP had no embedded manifest; its contents were
  byte-identical to the validated analysis bundle.
- The Stage 13 consolidated backup contains 63 payload files plus its
  SHA-256 manifest; it includes Attempt 01, corrected Attempt 02, complete
  analysis, lock/authorization, decision/log, approved manifests, audit
  report, methodology and statistical plan. No medical images or checkpoint
  binaries are included.
- Stage 13 backup ZIP SHA-256:
  `dead2b350a01d615b5a7b39cbf73800ecfacf8b2429a2bb9bc7a5f020ccef4e9`.
  Archive members were hash-verified; ZIP CRC passed; source hashes before
  and after archiving matched.
- The project owner reported copying all six backup ZIPs to a physically
  separate laptop and verifying SHA-256. No medical research outputs were
  uploaded to third-party cloud storage. This is a user-reported action,
  distinct from what this audit itself inspected.

## Reproducibility boundary

The evaluation is reproducible from frozen prediction exports and analysis
code without opening images or loading model checkpoints. Reproducing model
inference would additionally require authorized access to the private
training snapshot, dataset, pretrained weights and checkpoint artifacts,
plus compatible dependencies. Do not execute inference for manuscript
preparation.
