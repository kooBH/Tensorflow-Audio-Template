# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A TensorFlow/Keras training template for speech enhancement, originally ported
from `../Pytorch-Audio-Template` and since restructured around idiomatic
TensorFlow: training runs through `model.fit()` with a custom `train_step`,
LR scheduling and checkpointing use native Keras schedules/callbacks. The
config schema and the loss math in `utils/Loss.py` still mirror the PyTorch
template (same names, same `[B, F, T]` layout) so experiments stay comparable
— keep that surface stable, but prefer TF/Keras idioms for training mechanics.

There are no tests or linters configured. For an end-to-end smoke test,
generate a few synthetic wavs in the expected directory layouts and run
`train.py` on CPU with `train.epoch=2 log.eval.metric=[SISDR]` and the data
paths overridden.

# Base Rule
- Every directory has a `README.md` that describes the purpose of the directory and how to use it. Check the `README.md` first before working with the code. If something is updated, the `README.md` should be updated as well. 
- Every `README.md` contains `TL;DR` section that summarizes the contents of the directory in itemized list. If you are hurrying, read the `TL;DR` first. If you are not sure about something, read the `README.md` carefully.

## Commands

```bash
pip install -r requirements.txt

# Train (config name = a top-level yaml in config/, e.g. config/v0.yaml)
python train.py --config-name v0 version=v0 device=cuda:0
# or: bash train_d0.sh   (edit VERSION/DEVICE inside)

# Resume (BackupAndRestore restores weights, optimizer state, epoch counter)
python train.py --config-name v0 version=v0 device=cuda:0 resume_last=True

# Inference
python inference.py -c v0 -m <chkpt>.weights.h5 -i <noisy_wav_dir> -o output/ -d cuda:0

# Sanity-check the data pipeline standalone
cd data && python DatasetVD.py <path_to_composed_config.yaml>

# Monitor
tensorboard --logdir <log.root>/log
```

Checkpoints go to `<log.root>/chkpt/<version>/{best,last}model.weights.h5`;
`log.root` is set in `config/common/common_v0.yaml`.

## Configuration (Hydra)

Configs are composed: a top-level `config/<version>.yaml` (e.g. `v0.yaml`)
pulls one file from each group — `config/common/`, `config/train/`,
`config/data/`, `config/model/` — via `defaults` with `@_global_`, so all
group keys land at the top level of `cfg` (e.g. `cfg.train.batch_size`,
`cfg.data.sr`, `cfg.loss.list`). The workflow for a new experiment is to copy
`v0.yaml` to a new version name and swap group entries; `version=` on the CLI
names the checkpoint/log directories. `inference.py` composes the same config
by name via `hydra.compose`.

`optimizer.type` is any `keras.optimizers` class name; `optimizer.params`
are passed straight to the constructor, so they use Keras names (`beta_1`,
`epsilon`, `weight_decay`).

## Architecture

**Signal path** — `ModelWrapper` (`models/model.py`) is the trainable unit:
it takes raw waveforms `[B, L]`, applies a magnitude-compressed STFT, runs the
inner `Model` on `[B, F, T, 2]` (real/imag as channels-last), decompresses,
and iSTFTs back to `[B, L]`. New architectures are implemented by replacing
the inner `Model`; the STFT/iSTFT plumbing stays. Constructor kwargs come from
`cfg.model.params`. The model has no fixed input length — it is built by
calling it once on a dummy `(1, sr)` waveform before loading weights (both
`train.py` and `inference.py` do this; any new entry point must too).

**Layout convention** — spectrograms use the torch layout `[B, F, T]`
(transposed from `tf.signal.stft`'s `[B, T, F]`) so `utils/Loss.py` matches
the PyTorch template. STFT centering is emulated with reflect padding of a
full `n_fft` (wider than torch's `n_fft//2`) so
`tf.signal.inverse_stft_window_fn` gives perfect reconstruction at the edges;
`_to_signal` strips the same padding.

**Training loop** — `train.py` composes everything and calls `model.fit()`.
The actual step logic lives in `ModelWrapper.train_step`/`test_step`
(`models/model.py`): they run the criterion, apply a graph-safe non-finite
loss guard (`tf.where`, not Python conditionals — steps are traced), and
update one `keras.metrics.Mean` per loss component, so per-loss values flow
into the progress bar, TensorBoard, `logs`, and `ModelCheckpoint.monitor`
(`loss`, `val_loss`, `val_<LossName>`, `eval_VD_<metric>`, ...).
Checkpointing (`lastmodel`/`bestmodel`), plateau LR, TensorBoard, and resume
are stock Keras callbacks; `utils/callbacks.py` adds `EvalCallback`
(waveform metrics per epoch) and `LearningRateLogger`, which inject into
`logs` and therefore must precede the TensorBoard callback in the list.
Metric trackers are created in `compile()` inside a `SimpleNamespace` on
purpose — Keras locks attribute tracking after the model is built.

**LR scheduling** — `utils/schedule.py::create_lr(cfg, base_lr,
steps_per_epoch)` maps `cfg.scheduler` onto native mechanisms and returns
`(learning_rate, callbacks)`: metric-driven types (`Plateau`) become
`keras.callbacks.ReduceLROnPlateau` (+ `WarmUp` callback keyed off
`optimizer.iterations`), step-driven types become
`keras.optimizers.schedules.*` with epoch-valued config (`T_max`, `T_0`,
`step_size`) converted to optimizer steps. A schedule LR cannot be combined
with plateau/warm-up callbacks (the optimizer LR is not a variable then).

**Resume** — `keras.callbacks.BackupAndRestore(backup_dir,
delete_checkpoint=False)` persists weights + optimizer state + epoch counter
in `<chkpt>/<version>/backup/`. `resume_last=True` continues from there
(also works after a completed run with a higher `train.epoch`);
`resume_last=False` deletes a stale backup so fresh runs never silently
resume. The old `step=` counter is gone.

**Losses** — `utils/Loss.py` losses are plain callables/classes composed by
`ListLoss` from `cfg.loss.list` + `cfg.loss.weight`; per-loss options live
under `cfg.loss.<LossName>`. `ListLoss` returns `(total, dict_of_parts)` used
for per-loss TensorBoard logging.

**Data** — `data/DatasetVD.py` resolves noisy/clean path pairs up front, then
builds `from_tensor_slices → shuffle → map(AUTOTUNE) → batch → prefetch`;
decoding stays in `librosa` via `tf.numpy_function` (it handles resampling).
Noisy/clean pairing is by filename for train and by a `clean_fileid_N.wav`
convention for the DNS-style validation set. Training batches use
`drop_remainder=True`. `cfg.data.type=DNS` (on-the-fly mixing) is not ported
and raises `NotImplementedError`.

**Metrics** — `utils/metric.py` is framework-free numpy (`run_metric`
dispatches PESQ_WB/STOI/SISDR/SNR and ONNX-based DNSMOS/SigMOS using the
`.onnx` files in `utils/`). Evaluation runs full-length files one at a time,
unbatched (`common.evaluate`).

**Device selection** — torch-style strings (`cuda:0`, `cpu`) are mapped to TF
visible-device config by `common.setup_device()`, which must run before any
TF op initializes the runtime.
