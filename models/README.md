# models/

## TL;DR

- `model.py` holds `Model` (your architecture, spectrogram-domain) and `ModelWrapper` (the trainable unit).
- Implement new architectures by editing `Model`; input/output is `[B, F, T, 2]` compressed STFT, real/imag channels-last.
- `ModelWrapper` handles waveform ↔ spectrogram (compressed STFT / iSTFT) and owns `train_step` / `test_step` for `model.fit()`.
- Constructor kwargs for `ModelWrapper` come from `cfg.model.params`.
- The model is variable-length; build it by calling it once on a dummy waveform before `load_weights()`.

## Details

`ModelWrapper.call` takes raw waveforms `[B, L]`, applies a
magnitude-compressed STFT (`input_compression`, default 0.3), runs the inner
`Model` on `[B, F, T, 2]`, decompresses, and inverts back to `[B, L]` cropped
to the input length.

STFT centering is emulated with reflect padding of a full `n_fft` (wider than
torch's `n_fft//2`) so `tf.signal.inverse_stft_window_fn` reconstructs the
edges exactly; `_to_signal` strips the same padding. Spectrograms use the
`[B, F, T]` layout (transposed from `tf.signal.stft`) so `utils/Loss.py`
matches the PyTorch template.

`ModelWrapper.compile(optimizer, criterion)` takes a
`utils.Loss.ListLoss`-style criterion; `train_step`/`test_step` compute the
composite loss (with a graph-safe non-finite guard) and update one
`keras.metrics.Mean` per loss component, so per-loss values appear in the
progress bar, TensorBoard, and `logs` (as `<LossName>` / `val_<LossName>`).
