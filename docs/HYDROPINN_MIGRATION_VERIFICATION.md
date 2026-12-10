# HydroPINN separation verification — 10 December 2026

The canonical hydrology repository is https://github.com/behzadshakouri/HydroPINN.
The local source retirement is on `hydropinn-repository-migration`; it has not
been pushed to the shared PyTorchCPP upstream. The original tracked research
CSV artifacts and local ignored files are retained. No research calibration,
real-data model fitting or manuscript changes were performed during this check.

## Build and startup checks

Verified on this Linux host with Qt5, GCC and the installed LibTorch distribution:

| Target | Build | Isolated offscreen startup |
|---|---|---|
| NeuroForge | PASS | PASS, alive5seconds, then deliberately terminated |
| PyTorchCPP compatibility application | PASS | PASS, alive5seconds, then deliberately terminated |
| LSTMTimeSeriesPredictor | PASS | PASS, alive5seconds, then deliberately terminated |
| torch_qt_test training example | PASS | Not run: execution starts its training workload |
| Standalone HydroPINN GUI | PASS after folder rename | PASS, isolated configuration |
| Standalone HydroBatch | PASS | `--help` passes without starting a job |

Fresh configuration directories were used so GUI startup could not auto-load
the user's last saved project. These are startup checks, not certification of
all interactive dialogs, cancellation paths, platforms or graphics drivers.

## Corrections found by the build checks

- Qt5 chart namespace compatibility in shared chart/progress headers.
- Complete source/dependency lists for the compatibility and example projects.
- A dedicated qmake target for the previously unconfigured LSTM source tree.
- Qt keyword compatibility, supported LibTorch interfaces and correct module-holder access.
- Stacked LSTM batches, singleton-batch shapes and sample-weighted loss reporting.
- LSTM UI creation before logging to its controls.
- Strict rectangular numeric CSV parsing; double buffers converted as doubles
  before conversion to float32, instead of reinterpreting their bytes.
- Chronological default splitting and scalers fitted only to training windows
  and targets, rather than to the entire record.

These separate legacy LSTM sources are not the networks used in the HydroPINN
paper. No saved scientific results were regenerated or changed.

## Meaningful synthetic check

After building the LSTM target:

```sh
LIBTORCH_PATH=/path/to/libtorch bash LSTM/tests/run_smoke_test.sh build-lstm
```

The test uses a fabricated40-row CSV and two tiny training epochs. It checks
raw numeric conversion, exact split support, training-only means, unchanged
training tensors/scalers after future-only perturbation, invalid CSV refusal,
a singleton final batch, actual parameter change and finite prediction shape.
This is a plumbing regression, not a research fit or a skill result.

Raw build and check logs are retained in ignored `build-neuroforge-verified/`,
`build-lstm-verified/` and the standalone repository's build directories. Initial
failed attempts are preserved separately from the final passing logs. No blanket
claim that every feature is error-free follows from these checks.
