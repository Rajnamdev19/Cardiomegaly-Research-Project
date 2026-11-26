# Appendix E. Checkpoint, Manifest, Archive and Stage 13 Provenance

## E.1 Dataset manifests and source package

| Record | Path | Recorded value / role |
|---|---|---|
| Audit JSON | `results/data_audit/milestone2-final/audit_report.json` | 5,552-image integrity summary |
| Image manifest | `results/data_audit/milestone2-final/image_manifest.csv` | Per-image hashes/metadata |
| Split manifest | `data/manifests/split_manifest.csv` | Image-level train/validation/test assignment |
| Source package manifest | `cloud/kaggle/private_upload/source_package/source_manifest.json` | 77 listed files, configuration hash, Git revision field |
| Source package `git_commit` | Same | `862b348bd0123006a8977fa732a9ef9b67d1b305` |
| Training source-manifest SHA-256 | Run provenance / Stage 12 records | `60aae9e07cfd75a42bf6d176dc111735a50ee85a41dea3fe8492389a11550423` |

The report did not rehash these source records. Local package inspection found five unmanifested `.pyc` files under package `__pycache__` directories. This unresolved exact-inventory discrepancy is recorded; no fix was applied.

## E.2 Checkpoint identities

The six `best_overall.pth` hashes are recorded in the per-run `artifact_provenance.json`, the experiment lock, and Appendix B. The local experiment ZIPs hold each selected checkpoint and run metadata. Stage 13 records that checkpoint hashes were verified immediately before load. This report does not bundle checkpoint files.

## E.3 Stage 13 lock, authorization, and artifacts

| Record | Path | Recorded SHA-256 |
|---|---|---|
| Experiment lock | `results/experiment_lock.json` | `8a3517d26cfe104d442eddd2d0ef0ac625d7f0512bf4043a33d3ad6b727d729b` |
| Final-test authorization | `results/final_test_authorization.json` | `7da741c02a01a295b868329ab988c6fac53bc9f2c5cc7f6aedf4472fcb99cece` |
| Stage 13 report | `results/stage13_independent_test_evaluation_analysis/reports/stage13_test_evaluation_report.md` | `8347ea6471895d01accdd5b03670f6b2feb28f864c15f60433cf67805ab9b0df` |
| Analysis output inventory | `results/stage13_independent_test_evaluation_analysis/output_inventory.json` | `ebfbd7f789705544417323e1276107b9e71d8cdd24d8a90cb7b01e301cf52b87` |
| Attempt 02 validation report | `results/stage13_independent_test_evaluation_attempt_02/validation_report.json` | `c0dd892773e9153e01ebb97a69657f9a56b9fb613538315a5eff03e567b57b76` |
| Attempt 02 inventory | `results/stage13_independent_test_evaluation_attempt_02/output_inventory.json` | `b43fa0c4ef35cad91f11272937b073a30172e7092ab20a6b54ccffde925949eb` |
| Combined Stage 13 archive | `cloud/kaggle/validation_outputs/backups/stage13_independent_test_evaluation_backup.zip` | `dead2b350a01d615b5a7b39cbf73800ecfacf8b2429a2bb9bc7a5f020ccef4e9` |

These values are transcribed from project records and earlier documented verification; this report does not recalculate SHA-256 values. The test lock/authorization are unsigned local controls, not cryptographic authentication.

## E.4 Attempt chronology and source-output chain

Frozen lock + approval + manifests + six hash-identified checkpoints → Attempt 01 predictions → manifest path-to-canonical-ID correction in Attempt 02 → metric/calibration/statistical/plot/report outputs → hash inventory and consolidated archive.

Attempt 01 remains the inference-origin record. Attempt 02 preserves all non-ID prediction values and corrects IDs offline. Stage 13 analysis used Attempt 02; metadata says no images or checkpoints were accessed during analysis and no inference was performed during analysis. Raw prediction rows and held-out image contents are excluded from this report.

## E.5 Limits on provenance

Checksums establish byte identity relative to a trusted recorded digest, not author identity, dataset label validity, patient independence, or scientific truth. The local private source package revision is older than the current repository and includes five unmanifested bytecode files; do not claim exact current-source reproduction until resolved.
