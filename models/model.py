from types import SimpleNamespace

import numpy as np
import tensorflow as tf
from tensorflow import keras


def calculate_window(frame_size, hop_size):
    """Energy-normalized analysis window.

    Normalized so that sum(w^2)/hop == 1, which makes the same window usable
    for both analysis and synthesis (COLA-squared).
    """
    n = np.arange(frame_size)
    if frame_size // hop_size == 4:
        window = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / frame_size))
        energy_sum = np.sum(window ** 2) / hop_size
        window = window / np.sqrt(energy_sum)
    elif frame_size // hop_size == 2:
        window = np.sin(np.pi * (n + 0.5) / frame_size)
        energy_sum = np.sum(window ** 2) / hop_size
        window = window / np.sqrt(energy_sum)
    else:
        raise RuntimeError(
            "Not supported frame_size // hop_size {}//{}".format(frame_size, hop_size))
    return window.astype(np.float32)


class Model(keras.Model):
    def __init__(self, **kwargs):
        super().__init__()

        self.layer = keras.layers.Conv2D(2, kernel_size=3, padding="same")

    def call(self, x, training=None):
        #  x : [B,F,T,2]
        # channels-last : real/imag pair is already the channel axis
        Y = self.layer(x, training=training)  # Y : [B,F,T,2]
        return Y


class ModelWrapper(keras.Model):
    """Waveform-to-waveform model with a built-in training step.

    Wraps the spectrogram-domain ``Model`` with a magnitude-compressed
    STFT / iSTFT front-end, and overrides ``train_step`` / ``test_step`` so
    it plugs directly into ``model.fit()`` with a composite criterion
    (``utils.Loss.ListLoss``) and per-loss metric tracking.
    """

    def __init__(self,
                 n_fft: int = 512,
                 hop_size: int = 256,
                 input_compression: float = 0.3,
                 **kwargs
                 ):
        super().__init__()
        self.model = Model(**kwargs)

        eps = 1e-7

        # Compressed STFT
        self.frame_size = n_fft
        self.hop_size = hop_size
        self.compression = input_compression
        self.eps = eps

        # kept as numpy so the constant is created inside the tracing graph
        self.window = calculate_window(n_fft, hop_size)

    def _window_fn(self, window_length, dtype=tf.float32):
        return tf.constant(self.window, dtype)

    def _to_spec(self, x):
        # x : [B,L]
        # Pad a full frame on both sides (torch.stft center=True pads n_fft//2,
        # but tf.signal.inverse_stft_window_fn assumes full frame overlap at
        # every sample; the wider padding keeps the edges exactly invertible).
        pad = self.frame_size
        x = tf.pad(x, [[0, 0], [pad, pad]], mode="REFLECT")

        # [B,T,F] complex
        X = tf.signal.stft(x,
                           frame_length=self.frame_size,
                           frame_step=self.hop_size,
                           fft_length=self.frame_size,
                           window_fn=self._window_fn)
        X = tf.transpose(X, [0, 2, 1])  # [B,F,T]
        X = tf.stack([tf.math.real(X), tf.math.imag(X)], axis=-1)  # [B,F,T,2]

        # Magnitude Compression
        mag = tf.maximum(tf.norm(X, axis=-1, keepdims=True), self.eps)
        X = X * tf.pow(mag, self.compression - 1.0)
        return X

    def _to_signal(self, Y, length=None):
        # Y : [B,F,T,2]
        Y = tf.complex(Y[..., 0], Y[..., 1])  # [B,F,T]

        # Magnitude Decompression
        mag_compressed = tf.maximum(tf.abs(Y), self.eps)
        scale = tf.pow(mag_compressed, (1.0 / self.compression) - 1.0)
        Y = Y * tf.cast(tf.complex(scale, tf.zeros_like(scale)), Y.dtype)

        Y = tf.transpose(Y, [0, 2, 1])  # [B,T,F]
        y = tf.signal.inverse_stft(
            Y,
            frame_length=self.frame_size,
            frame_step=self.hop_size,
            fft_length=self.frame_size,
            window_fn=tf.signal.inverse_stft_window_fn(
                self.hop_size, forward_window_fn=self._window_fn))

        # undo center padding
        pad = self.frame_size
        y = y[:, pad:]
        if length is not None:
            y = y[:, :length]
        return y

    def call(self, x, training=None):
        # x : [B,L]
        L = tf.shape(x)[1]

        X = self._to_spec(x)
        Y = self.model(X, training=training)

        y = self._to_signal(Y, length=L)
        return y

    # ------------------------------------------------------------------
    # Keras training integration
    # ------------------------------------------------------------------
    def compile(self, optimizer, criterion=None, **kwargs):
        """`criterion` is a `ListLoss`-style callable:
        (estim, clean, return_dict=True) -> (total_loss, {name: part}).
        """
        super().compile(optimizer=optimizer, **kwargs)
        self.criterion = criterion
        # kept in a namespace: attribute tracking is locked once the model is
        # built, and compile() may legitimately run after build
        self._trackers = SimpleNamespace(
            loss=keras.metrics.Mean(name="loss"),
            parts=[
                keras.metrics.Mean(name=name)
                for name in (criterion.names if criterion is not None else [])
            ],
        )

    @property
    def metrics(self):
        if getattr(self, "_trackers", None) is None:
            return []
        return [self._trackers.loss, *self._trackers.parts]

    def _compute_loss(self, data, training):
        estim = self(data["noisy"], training=training)
        loss, loss_dict = self.criterion(estim, data["clean"], return_dict=True)
        # guard against inf/nan in loss (graph-mode safe)
        loss = tf.where(tf.math.is_finite(loss), loss, tf.zeros_like(loss))
        return loss, loss_dict

    def _update_metrics(self, loss, loss_dict):
        self._trackers.loss.update_state(loss)
        for tracker in self._trackers.parts:
            tracker.update_state(loss_dict[tracker.name])
        return {m.name: m.result() for m in self.metrics}

    def train_step(self, data):
        with tf.GradientTape() as tape:
            loss, loss_dict = self._compute_loss(data, training=True)
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return self._update_metrics(loss, loss_dict)

    def test_step(self, data):
        loss, loss_dict = self._compute_loss(data, training=False)
        return self._update_metrics(loss, loss_dict)
