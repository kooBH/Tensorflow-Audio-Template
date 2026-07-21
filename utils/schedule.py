"""LR scheduling via native Keras schedules and callbacks.

`create_lr(cfg, base_lr, steps_per_epoch)` maps the `cfg.scheduler` section
onto TensorFlow-idiomatic mechanisms and returns `(learning_rate, callbacks)`:

- `learning_rate` is either a float (metric-driven / callback-driven types)
  or a `keras.optimizers.schedules.LearningRateSchedule` (step-driven types).
  Pass it to the optimizer constructor.
- `callbacks` is a list of `keras.callbacks.Callback` to hand to `fit()`.

Native schedules advance per optimizer step, whereas the config values
(`T_max`, `T_0`, `step_size`, oneCycle's `total_steps`) are in epochs — the
factory converts with `steps_per_epoch`.
"""

from tensorflow import keras


class WarmUp(keras.callbacks.Callback):
    """Linear LR warm-up from 0 to the optimizer's base LR over
    `warmup_steps` batches.

    Keyed off `optimizer.iterations`, so resuming a run past the warm-up
    window leaves the LR alone. Only valid when the optimizer LR is a plain
    variable (not a `LearningRateSchedule`) — schedule types get their
    warm-up baked into the schedule instead.
    """

    def __init__(self, warmup_steps):
        super().__init__()
        self.warmup_steps = int(warmup_steps)
        self.base_lr = None

    def on_train_begin(self, logs=None):
        self.base_lr = float(self.model.optimizer.learning_rate)

    def on_train_batch_begin(self, batch, logs=None):
        it = int(self.model.optimizer.iterations)
        if it <= self.warmup_steps:
            scale = it / self.warmup_steps
            self.model.optimizer.learning_rate = self.base_lr * scale


class LinearPerEpoch(keras.callbacks.Callback):
    """LR ramps linearly from 0 to the base LR within every epoch (sawtooth)."""

    def __init__(self, steps_per_epoch):
        super().__init__()
        self.steps_per_epoch = int(steps_per_epoch)
        self.base_lr = None

    def on_train_begin(self, logs=None):
        self.base_lr = float(self.model.optimizer.learning_rate)

    def on_train_batch_begin(self, batch, logs=None):
        scale = (batch + 1) / self.steps_per_epoch
        self.model.optimizer.learning_rate = self.base_lr * min(scale, 1.0)


def create_lr(cfg, base_lr, steps_per_epoch):
    """Build the learning rate (float or schedule) and scheduler callbacks."""
    s = cfg.scheduler
    callbacks = []
    warmup_steps = steps_per_epoch if s.use_warmup else 0

    if s.type == "Plateau":
        lr = base_lr
        callbacks.append(keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode=s.Plateau.mode,
            factor=s.Plateau.factor,
            patience=s.Plateau.patience,
            min_lr=s.Plateau.min_lr,
        ))
        if warmup_steps:
            callbacks.append(WarmUp(warmup_steps))
    elif s.type == "Fixed":
        lr = base_lr
        if warmup_steps:
            callbacks.append(WarmUp(warmup_steps))
    elif s.type == "LinearPerEpoch":
        lr = base_lr
        callbacks.append(LinearPerEpoch(steps_per_epoch))
    elif s.type == "CosineAnnealingLR":
        decay_steps = s.CosineAnnealingLR.T_max * steps_per_epoch
        lr = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.0 if warmup_steps else base_lr,
            decay_steps=decay_steps,
            alpha=s.CosineAnnealingLR.eta_min / base_lr,
            warmup_target=base_lr if warmup_steps else None,
            warmup_steps=warmup_steps,
        )
    elif s.type == "CosineAnnealingWarmRestarts":
        lr = keras.optimizers.schedules.CosineDecayRestarts(
            initial_learning_rate=base_lr,
            first_decay_steps=s.CosineAnnealingWarmRestarts.T_0 * steps_per_epoch,
            t_mul=float(s.CosineAnnealingWarmRestarts.T_mult),
            alpha=s.CosineAnnealingWarmRestarts.eta_min / base_lr,
        )
    elif s.type == "StepLR":
        lr = keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=base_lr,
            decay_steps=s.StepLR.step_size * steps_per_epoch,
            decay_rate=s.StepLR.gamma,
            staircase=True,
        )
    elif s.type == "oneCycle":
        # ramp up over the first 30% of training, cosine-decay after
        total_steps = cfg.train.epoch * steps_per_epoch
        up_steps = max(int(total_steps * 0.3), 1)
        max_lr = s.oneCycle.max_lr
        lr = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=max_lr / 25.0,
            decay_steps=total_steps - up_steps,
            alpha=1.0 / (25.0 * 1e4),
            warmup_target=max_lr,
            warmup_steps=up_steps,
        )
    else:
        raise ValueError("Unsupported scheduler type : {}".format(s.type))

    if warmup_steps and s.type in ("CosineAnnealingWarmRestarts", "StepLR", "LinearPerEpoch", "oneCycle"):
        print("WARNING::use_warmup is ignored for scheduler type {}".format(s.type))

    return lr, callbacks
