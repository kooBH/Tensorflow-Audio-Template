# config/

## TL;DR

- Hydra composed configs: a top-level `<version>.yaml` (e.g. `v0.yaml`) pulls one file from each group directory.
- Groups: `common/` (STFT, sr, logging/eval), `train/` (epochs, optimizer, loss, scheduler), `data/` (dataset paths), `model/` (architecture params).
- All groups use `@_global_`, so keys land at the top level of `cfg` (`cfg.train.batch_size`, `cfg.data.sr`, `cfg.loss.list`, ...).
- New experiment = copy `v0.yaml` to a new version name and swap group entries; run with `--config-name <version> version=<version>`.
- `optimizer.type` is any `keras.optimizers` class name; `optimizer.params` are passed straight to its constructor (use Keras names: `beta_1`, `epsilon`, `weight_decay`).

## Details

Top-level keys in `<version>.yaml`: `version`, `device` (`cuda:N` / `cpu`),
`seed` (-1 disables), `chkpt` (optional pre-trained weights to load),
`lr_override` (force a new base LR, e.g. when resuming), `resume_last`
(continue from `BackupAndRestore` state).

Scheduler options live under `scheduler.<Type>` and are interpreted by
`utils/schedule.py::create_lr`; epoch-valued settings (`T_max`, `T_0`,
`step_size`) are converted to optimizer steps internally.

`inference.py` composes the same config by name via `hydra.compose`.
