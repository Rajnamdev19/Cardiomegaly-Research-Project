# Decision 003: Training engine policies

## Status

Accepted implementation decisions for Milestone 6. These choices supplement
the research methodology where it does not prescribe implementation details.
They do not authorize or start an experiment.

## Scheduler

The methodology specifies `ReduceLROnPlateau` monitored on validation loss,
but leaves its parameters unspecified. The following explicit implementation
decision is used identically for all three architectures and both horizontal
flip conditions:

| Parameter | Value |
|---|---:|
| `mode` | `min` |
| `factor` | `0.5` |
| `patience` | `3` |
| `threshold` | `0.0001` |
| `threshold_mode` | `rel` |
| `cooldown` | `0` |
| `min_lr` | `0.0000001` |
| `eps` | `0.00000001` |

It monitors validation loss exclusively and is stepped once after each
Phase 2 validation epoch. It is not created or stepped during Phase 1. The
single shared scheduler section in `configs/experiment.toml` prevents
architecture- or augmentation-specific drift.

## Optimizer transition

Phase 1 uses Adam at learning rate `0.001`; Phase 2 uses Adam at `0.0001`.
Each optimizer contains only parameters trainable in its phase. A fresh Adam
instance is created at the Phase 1 → Phase 2 transition, resetting Adam state
at that boundary. This applies to all six experiment conditions.

## Phase transition

Phase 2 starts from the model weights in `best_phase1.pth`, selected by
validation ROC-AUC (with validation loss as the tie-breaker), rather than the
last Phase 1 epoch. Model buffers, including BatchNorm running statistics, are
restored along with parameters. The Phase 1 optimizer is not restored into
Phase 2; Phase 2 creates a new optimizer and scheduler. When resuming a run
from a Phase 2 checkpoint, recovery continues from that checkpoint rather than
restarting Phase 2 from Phase 1.

## Checkpoint selection and recovery

Validation ROC-AUC is the primary checkpoint criterion. Higher ROC-AUC wins;
on an exact tie, lower validation loss wins. The trainer retains
`best_phase1.pth`, `best_phase2.pth`, `best_overall.pth`, and an atomic
`latest_checkpoint.pth`. Test data is not accepted by the training or
validation loader paths and is never used for checkpoint selection.

Checkpoints store model, optimizer and scheduler state; phase and epoch; run
identity and augmentation condition; effective configuration; manifest hashes;
environment details; best-so-far selection metadata; and Python, NumPy,
PyTorch, CUDA, and DataLoader-generator RNG state. A resumed run must match
architecture, condition, seed, training settings, scheduler settings, and any
available manifest hashes.

## Reproducibility

The configured seed, 42, is applied to Python, NumPy, PyTorch CPU, and available
CUDA RNGs before model construction and again before DataLoader iteration.
DataLoaders use dedicated seeded generators; worker initialization seeds
Python and NumPy from PyTorch's worker seed. Checkpoint recovery restores RNG
and training-loader generator states.

Seeded execution does not guarantee bitwise determinism for every CUDA
operation or across hardware, library versions, and worker configurations.
No experiment has run as part of this decision.

## Class balance and loss

The audited dataset contains 2,776 images per literal directory label; the
current final split has matching counts in each partition (1,997 train, 222
validation, and 557 test per label). The engine uses ordinary unweighted
`BCEWithLogitsLoss` and the existing non-oversampling DataLoader. This balance
does not validate the directory labels' clinical meaning or patient-level
independence.
