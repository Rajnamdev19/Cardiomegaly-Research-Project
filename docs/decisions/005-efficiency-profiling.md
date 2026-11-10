# Decision 005: Computational efficiency profiling

## Status

Accepted implementation policy for Milestone 8. This does not start training
or execute a research latency benchmark.

## MAC/FLOP tool and convention

The project uses the PyTorch FX symbolic tracer and shape propagation already
included in PyTorch 2.6.0. Installed-package inspection found no `fvcore`,
`ptflops`, `thop`, or Matplotlib package in the project environment. No
dependency is added or installed. FX profiles an evaluation-mode forward at
the fixed shape `(1, 3, 128, 128)` and records its PyTorch version.

The counting scope is multiply-accumulate arithmetic in `nn.Conv2d` and
`nn.Linear`. By explicit convention, **one MAC = two FLOPs** (one multiply and
one accumulation add). Bias additions, BatchNorm, activations, pooling,
residual elementwise operations, memory traffic, and other scalar operations
are excluded from the scoped FLOP value and listed separately. Therefore the
reported FLOPs are not total whole-network FLOPs. Unknown operators invalidate
exact totals and leave only a labeled partial MAC count. This avoids
presenting a partially covered total as exact.

An established third-party profiler was not introduced because a first-party
FX trace covers the currently tested Torchvision models for the stated
Conv2d/Linear scope without adding dependency/version-resolution risk. The
limitation is the intentionally narrow FLOP scope and FX traceability; any
unsupported or unrecognized operation is surfaced in the report.

## Model-size definition

Raw bytes are the sum of unique underlying tensor storage sizes for the model
state dictionary. Deployment-style serialized weights are the byte length of
`torch.save` applied uniformly to a CPU state dictionary (PyTorch zip
serialization). The complete selected `.pth` checkpoint file size is a
separate value and can include optimizer, scheduler, RNG, and history metadata.
These measures are not interchangeable.

## Latency methodology

Models are loaded and moved to the target device before timing, set to
evaluation mode, and invoked under `torch.inference_mode()`. Input is generated
before timing; only forward execution is measured, not image I/O,
preprocessing, or checkpoint loading. The input is batch 1, three channels,
128 by 128, float32. Run ten warm-ups and 100 timed repetitions.

CPU uses `time.perf_counter_ns()`. CUDA is reported separately and synchronizes
immediately before and after each timed forward. Report mean, sample standard
deviation with denominator `n-1`, and P95 using linear interpolation at
`(n-1)*0.95`. Every result records device, shape, dtype, thread count,
iteration counts, timestamp, experiment ID, and checkpoint hash.

## Training time and comparison levels

Training duration is computed only from successful epoch rows in
`training_history.csv`, checked for complete contiguous epoch records against
`effective_config.json`. Sum and mean are reported separately for Phase 1 and
Phase 2, plus their recorded-duration sum. The trainer's duration includes
training, validation, and scheduler work; it ends before checkpoint writes and
excludes setup. Missing/failed/inconsistent data are null, not estimated.

Hardware/software matching compares OS, CPU identity/count, RAM, thread count,
Python, PyTorch, Torchvision, NumPy, project version, CUDA/GPU identity and
memory, and selected device. Missing metadata or differing values disqualify
unqualified comparison; the report preserves the mismatch details.

Architecture-level parameters and MAC/FLOP/latency records are reported once
per architecture, linked to the representative selected checkpoint used.
Experiment-level records retain all six architecture/flip run IDs, selected
checkpoint hashes, weight and full-checkpoint sizes, recorded training times,
and environment metadata. Architecture counts are not duplicated as six
independent measurements.

## Limitations

The current environment is CPU-only, so CUDA measurements are unavailable.
When this decision was recorded, no completed experiment directories or
training histories were available in the workspace; no training duration or
selected research-checkpoint size was fabricated. The six research training
conditions have since completed, with run artifacts and provenance indexed
from [`../../RESEARCH_LOG.md`](../../RESEARCH_LOG.md). This decision specifies
profiling methodology; it does not assert that every efficiency measurement
has been performed. No new dependency is proposed.
