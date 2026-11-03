# Decision 004: Final evaluation provenance and authorization

## Status

Accepted implementation decisions for Milestone 7A. These controls do not
authorize or start a research experiment or final test evaluation.

## Dataset provenance

Final test data must be reconstructed through
`create_verified_test_dataset` from the current dataset audit report, image
manifest, and split manifest. The factory checks manifest consistency and
coverage, the expected test count, exact image identifiers and paths, that
train/validation/test records are disjoint, and the current SHA-256 of every
selected test image. It also checks that the existing dataset factory returns
exactly the manifest-selected test samples. A mutable `partition` attribute or
arbitrary DataLoader is not accepted as proof of provenance.

## Experiment lock

`create_experiment_lock` requires exactly the six unique architecture and
horizontal-flip conditions and refuses incomplete runs. The non-overwriting
lock records the audit-report, image-manifest, and split-manifest hashes,
partition identities, test IDs/paths/count, and for each run its effective
configuration hash, selected checkpoint hash, architecture, augmentation,
validation ROC-AUC/loss, selected phase/epoch, and completion status. Lock
verification rechecks manifests, run history, checkpoint metadata, and hashes.
The lock is an integrity manifest, not a digital signature; an actor able to
rewrite both the lock and its approval can rewrite this local workflow record.

## Explicit final-test authorization

Authorization is a separate, manual action after lock creation. The CLI
requires the exact phrase `AUTHORIZE FINAL TEST EVALUATION` and creates a
non-overwriting JSON record containing approval status/time, lock hash, split
hash, and threshold/provenance. Evaluation rejects absent, non-approved,
future-dated, mismatched, or stale authorization. Training never creates this
artifact automatically. It is an unsigned local workflow control and is not
cryptographic authentication. Cryptographic signing is a possible future
extension; no signing key management or dependency is introduced.

## Frozen model semantics

- **Frozen checkpoint:** selected checkpoint bytes identified by a verified
  SHA-256 and experiment lock, with the selected phase, epoch, and validation
  metrics checked against checkpoint contents.
- **Frozen inference model:** the selected checkpoint loaded into the requested
  architecture, with all parameters set to `requires_grad=False` and the model
  placed in `eval()` mode before inference.

A state dictionary does not encode `requires_grad` configuration or establish
complete training history by itself. Lock verification checks the associated
completion records and training history separately. The evaluator records
phase, epoch, validation ROC-AUC/loss, architecture, augmentation condition,
and checkpoint hash with its output metadata.

## Metric edge cases

The existing metric definitions are preserved. Label 1 is positive;
thresholding uses `probability >= threshold`; the primary threshold remains
0.50. Inputs must be non-empty one-dimensional binary labels and finite
probabilities in `[0, 1]`. ROC-AUC and Average Precision are undefined and
rejected when either label class is absent. Average Precision is the
non-interpolated stepwise convention and remains the primary PR-AUC measure.
Undefined threshold metrics (for example precision when there are no positive
predictions) remain explicitly missing rather than silently replaced.

## Limitations

The approval process is local and unsigned. SHA-256 detects changed referenced
files only while the recorded lock is trusted; it does not authenticate the
person creating the lock or authorization. The current controls do not prove
patient-level independence because patient overlap in the source dataset
remains unknown. Synthetic tests validate workflows and edge cases only; no
real training or test evaluation has been performed.
