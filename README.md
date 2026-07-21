# Tensorflow-Audio-Template

A TensorFlow training template for speech enhancement — originally a port of
[Pytorch-Audio-Template](../Pytorch-Audio-Template), now restructured around
idiomatic TensorFlow/Keras: training runs through `model.fit()` with a custom
`train_step`, LR scheduling uses native Keras schedules/callbacks, and
logging/checkpointing/resume are handled by standard Keras callbacks.

## TL;DR

- Implement your architecture in `models/model.py` (`Model`, spectrogram in/out).
- Configs are composed by Hydra from `config/` groups; copy `config/v0.yaml` per experiment.
- Train: `python train.py --config-name v0 version=v0 device=cuda:0` (or `bash train_d0.sh`).
- Resume: add `resume_last=True` (epoch counter and optimizer state restore automatically).
- Inference: `python inference.py -c v0 -m <chkpt> -i <noisy_dir> -o output/`.
- Outputs: `<log.root>/chkpt/<version>/` (weights) and `<log.root>/log/<version>/` (TensorBoard).

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Quick Start

### 1. Implement your model

Edit `models/model.py` to define your architecture. `ModelWrapper` handles the
compressed STFT / iSTFT around your model, so `Model` operates on spectrograms:

```python
class Model(keras.Model):
    def __init__(self, **kwargs):
        super().__init__()
        # define layers

    def call(self, x, training=None):
        # input:  (B, F, T, 2) compressed STFT (real/imag last)
        # output: (B, F, T, 2)
        return y
```

### 2. Set up your config

Configs are composed by Hydra from `config/` groups (`common`, `train`, `data`,
`model`). Copy `config/v0.yaml` to a new version and fill in your data paths in
`config/data/data_VD.yaml`:

```yaml
data:
  train:
    clean: "/path/to/clean_trainset_wav"
    noisy: "/path/to/noisy_trainset_wav"
  valid:
    root: "/path/to/validation_set"
  eval:
    VD: "/path/to/Voicebank+Demand"
```

### 3. Train

```bash
# Using the shell launcher (edit VERSION and DEVICE inside first)
bash train_d0.sh

# Or directly
python train.py --config-name v0 version=v0 device=cuda:0
```

Resume an interrupted (or finished, with a higher `train.epoch`) run:

```bash
python train.py --config-name v0 version=v0 device=cuda:0 resume_last=True
```

`keras.callbacks.BackupAndRestore` keeps `<chkpt>/<version>/backup/` with model
weights, optimizer state, and the epoch counter, so resuming continues exactly
where training stopped. `lr_override=0.0001` still forces a new base LR.

### 4. Inference

```bash
python inference.py -c v0 -m /path/to/logs/chkpt/v0/bestmodel.weights.h5 \
    -i /path/to/noisy/wavs -o output/
```

---

## Configuration

| Section | Key options |
|---|---|
| `train` | `epoch`, `batch_size`, `num_workers` |
| `optimizer.type` | any class name in `keras.optimizers` (e.g. `Adam`, `AdamW`); `optimizer.params` passed to its constructor |
| `loss.list` | any class in `utils/Loss.py`, weighted via `loss.weight` |
| `scheduler.type` | `Plateau`, `oneCycle`, `CosineAnnealingLR`, `CosineAnnealingWarmRestarts`, `StepLR`, `LinearPerEpoch`, `Fixed` (+ `use_warmup`) |
| `data` | `train.clean`, `train.noisy`, `valid.root`, `sr`, `len_data` |
| `log` | `root` (output dir), `eval` (metrics: `PESQ_WB`, `SISDR`, `DNSMOS`, `SigMOS`, `STOI`, `SNR`) |

Scheduler types are mapped onto native Keras mechanisms by
`utils/schedule.py::create_lr` — metric-driven types (`Plateau`) become Keras
callbacks, step-driven types (cosine/step decay) become
`keras.optimizers.schedules.LearningRateSchedule`s.

### Losses (`utils/Loss.py`)

TensorFlow ports of the PyTorch template losses, usable via `loss.list`
(`ListLoss` composes them):

`SISDRLoss`, `mSDRLoss`, `wSDRLoss`, `wMSELoss`,
`CosSDRLoss` / `MultiscaleCosSDRLoss`,
`SpectrogramLoss` / `MultiscaleSpectrogramLoss`,
`AntiWrappingLoss` / `MultiscaleAntiWrappingLoss`, `MultiMagnitudeLoss`,
`TrunetLoss`, `MultiLoss1`, `MultiLoss2`, `MultiDecibelLoss`,
`LevelInvariantNormalizedLoss`, `MagMSELoss`, `ComplexMSELoss`, `WavL1Loss`,
`ConsistencyLoss`.

Not ported (PyTorch-only dependencies): `UTMOSLoss` (torch.hub), `PESQLoss`
(torch_pesq), `PITLoss`, ACCDOA losses.

---

## Output Structure

```
<log.root>/
├── chkpt/<version>/
│   ├── bestmodel.weights.h5   # lowest validation loss
│   ├── lastmodel.weights.h5   # most recent epoch
│   └── backup/                # BackupAndRestore state for resume_last=True
└── log/<version>/             # TensorBoard logs (train / validation / eval / lr)
```

Monitor training:

```bash
tensorboard --logdir <log.root>/log
```

---

## Project Layout

```
train.py          # Hydra entry point: builds model/data/callbacks, calls model.fit()
inference.py      # batch inference
common.py         # get_model(), evaluate(), setup_device(), eval file listing
models/model.py   # model definition + ModelWrapper (STFT wrap, train_step/test_step)
data/
  DatasetVD.py    # pre-paired dataset (VoiceBank+DEMAND) as a tf.data pipeline
config/           # Hydra config groups (common / train / data / model)
utils/
  Loss.py         # composable losses (ListLoss)
  schedule.py     # cfg.scheduler -> native Keras LR schedules / callbacks
  callbacks.py    # EvalCallback (PESQ/DNSMOS/... per epoch), LearningRateLogger
  metric.py       # PESQ / STOI / SISDR / DNSMOS / SigMOS (framework-free)
```

## TensorFlow-style design notes

- Training is `model.fit()`: `ModelWrapper` overrides `train_step`/`test_step`
  and tracks the composite loss plus each `ListLoss` component as Keras
  metrics, so the progress bar, TensorBoard, and `ModelCheckpoint.monitor`
  all see them (`loss`, `val_loss`, `val_<LossName>`, ...).
- Checkpointing, best-model selection, LR-on-plateau, and resume are stock
  Keras callbacks (`ModelCheckpoint`, `ReduceLROnPlateau`, `BackupAndRestore`,
  `TensorBoard`); custom callbacks only exist for waveform-domain evaluation
  metrics and LR logging.
- `torch.stft(center=True)` is reproduced with reflect padding +
  `tf.signal.stft`; iSTFT uses `tf.signal.inverse_stft_window_fn` for a
  perfect-reconstruction synthesis window.
- Spectrogram tensors use the layout `[B, F, T]` (transposed from
  `tf.signal.stft`'s `[B, T, F]`) so loss code matches the PyTorch template.
- The DNS on-the-fly mixing dataset (`DatasetDNS`, `Mixer`, `Augmentation`) is
  not ported yet — `data.type=DNS` raises `NotImplementedError`.
