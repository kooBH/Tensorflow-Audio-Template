# data/

## TL;DR

- `DatasetVD.py`: pre-paired noisy/clean dataset (VoiceBank+DEMAND style) as a `tf.data` pipeline.
- Pairing: train by identical filename in `train.noisy` / `train.clean`; valid by `<valid.root>/<type>/{noisy,clean}` with `clean_fileid_N.wav` naming.
- `get_loader(batch_size)` yields `{'noisy': [B, L], 'clean': [B, L]}`, random-cropped/wrap-padded to `cfg.data.len_data`.
- Decoding/resampling stays in `librosa` via `tf.numpy_function`; parallelism and prefetch use `tf.data.AUTOTUNE`.
- `data.type=DNS` (on-the-fly mixing) is not implemented yet.
- Standalone check: `python DatasetVD.py <composed_config.yaml>`.

## Details

`DatasetVD.__init__` resolves all noisy/clean path pairs up front; the
pipeline is `from_tensor_slices(paths) → shuffle → map(load, AUTOTUNE) →
batch → prefetch(AUTOTUNE)`. Training uses `drop_remainder=True` (static batch
shape) and non-deterministic map order; validation is deterministic.

`load_pair` loads with `librosa` (handles resampling to `cfg.data.sr`), crops
clean and noisy with the *same* random start index, and wrap-pads clips
shorter than `len_data`.
