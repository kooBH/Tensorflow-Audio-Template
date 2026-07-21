"""Custom Keras callbacks for training.

These callbacks inject their values into the `logs` dict, so they must be
placed *before* `keras.callbacks.TensorBoard` in the callback list — the
TensorBoard callback then writes them out, and they also become available to
`ModelCheckpoint.monitor` and `model.fit()`'s history.
"""

from tensorflow import keras


class EvalCallback(keras.callbacks.Callback):
    """Runs waveform-domain metrics (PESQ / DNSMOS / ...) over the eval file
    lists at the end of every epoch.

    Results land in `logs` as `eval_<set>_<metric>`.
    """

    def __init__(self, cfg, list_eval):
        super().__init__()
        self.cfg = cfg
        self.list_eval = list_eval  # {set_name: [(noisy_path, clean_path), ...]}

    def on_epoch_end(self, epoch, logs=None):
        from common import evaluate
        for set_name, pairs in self.list_eval.items():
            metric = evaluate(self.cfg, self.model, pairs)
            for m, val in metric.items():
                print(f"EVAL::{set_name}_{m}: {val:.4e}")
                if logs is not None:
                    logs[f"eval_{set_name}_{m}"] = val


class LearningRateLogger(keras.callbacks.Callback):
    """Adds the current LR to `logs` so it shows up in TensorBoard."""

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["learning_rate"] = float(self.model.optimizer.learning_rate)
