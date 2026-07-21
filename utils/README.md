# utils/

## TL;DR

- `Loss.py` — composable losses; `ListLoss` builds from `cfg.loss.list` + `cfg.loss.weight` and returns `(total, {name: part})`.
- `schedule.py` — `create_lr(cfg, base_lr, steps_per_epoch)` maps `cfg.scheduler` onto native Keras LR schedules / callbacks.
- `callbacks.py` — `EvalCallback` (waveform-domain metrics per epoch), `LearningRateLogger`; both inject into `logs`, so place them **before** the TensorBoard callback.
- `metric.py` — framework-free numpy metrics (`run_metric`): PESQ, STOI, SISDR, SNR, and ONNX-based DNSMOS / SigMOS.
- `*.onnx` — DNSMOS / SigMOS scoring models used by `metric.py`.

## Details

**Loss.py** — losses are plain callables/classes over TF tensors; per-loss
options live under `cfg.loss.<LossName>`. `ListLoss.names` exposes component
names so `ModelWrapper.compile` can create one metric tracker per component.
Spectrogram losses expect the `[B, F, T]` torch layout produced by the
module-level `_stft` helper.

**schedule.py** — returns `(learning_rate, callbacks)`. Metric-driven types
(`Plateau`) map to `keras.callbacks.ReduceLROnPlateau` (+ a `WarmUp` callback
when `use_warmup`); step-driven types (`CosineAnnealingLR`,
`CosineAnnealingWarmRestarts`, `StepLR`, `oneCycle`) map to
`keras.optimizers.schedules.*` with epoch-based config values converted to
optimizer steps via `steps_per_epoch`. Warm-up for cosine decay is baked into
the schedule (`warmup_target`); types that can't express warm-up print a
warning and ignore it.

**metric.py** — `pesq` / `pystoi` are imported lazily inside the metrics that
need them, so environments without them can still use the rest.
