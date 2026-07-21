import os
from os.path import join
from glob import glob

import numpy as np
import librosa as rs
import tensorflow as tf

# Due to 'PySoundFile failed. Trying audioread instead'
import warnings
warnings.filterwarnings('ignore')


def get_list(item, format):
    list_item = []
    if type(item) is str:
        list_item = glob(join(item, "**", format), recursive=True)
    elif type(item) is list:
        for i in item:
            list_item += glob(join(i, "**", format), recursive=True)
    return list_item


"""
VoiceBank+Demand Dataset

noisy/clean data pair has same file name
"""


class DatasetVD:
    def __init__(self, cfg, is_train=True):
        self.cfg = cfg
        self.is_train = is_train
        if is_train:
            list_noisy = get_list(cfg.data.train.noisy, "*.wav")
        else:
            list_noisy = glob(join(cfg.data.valid.root, "*", "noisy", "*.wav"), recursive=True)

        # resolve noisy/clean path pairs up front; the tf.data pipeline
        # then only shuffles/loads tensors of paths
        self.pairs = [(p, self.get_clean_path(p)) for p in list_noisy]

        self.len_data = cfg.data.get("len_data", 48000)
        self.sr = cfg.data.sr

        print("DatasetVD[{}] : {}".format("train" if is_train else "valid", len(self.pairs)))

    def match_length(self, wav, idx_start=None):
        if len(wav) > self.len_data:
            left = len(wav) - self.len_data
            if idx_start is None:
                idx_start = np.random.randint(left)
            wav = wav[idx_start:idx_start + self.len_data]
        elif len(wav) < self.len_data:
            shortage = self.len_data - len(wav)
            wav = np.pad(wav, (0, shortage), mode="wrap")
        return wav, idx_start

    def get_clean_path(self, path_noisy):

        if self.is_train:
            base_name = os.path.basename(path_noisy)
            path_clean = os.path.join(self.cfg.data.train.clean, base_name)
        else:
            path_after_root = path_noisy.split(self.cfg.data.valid.root)[-1]
            dev_type = path_after_root.split("/")[0]

            fid = path_noisy.split("_")[-1]
            fid = fid.split(".")[0]

            path_clean = os.path.join(self.cfg.data.valid.root, dev_type, "clean", "clean_fileid_{}.wav".format(fid))

        return path_clean

    def load_pair(self, path_noisy, path_clean):
        # librosa handles resampling, so decoding stays in numpy-land
        # (wrapped by tf.numpy_function in the pipeline)
        clean = rs.load(path_clean.decode(), sr=self.sr)[0]
        noisy = rs.load(path_noisy.decode(), sr=self.sr)[0]

        clean, idx_start = self.match_length(clean)
        noisy, _ = self.match_length(noisy, idx_start)

        return noisy.astype(np.float32), clean.astype(np.float32)

    def __len__(self):
        return len(self.pairs)

    def get_loader(self, batch_size, num_workers=None, shuffle=None):
        """Build a tf.data pipeline yielding {'noisy':[B,L], 'clean':[B,L]}.

        `num_workers` is accepted for API compatibility; parallelism is
        delegated to tf.data.AUTOTUNE.
        """
        if shuffle is None:
            shuffle = self.is_train

        noisy_paths = tf.constant([p[0] for p in self.pairs])
        clean_paths = tf.constant([p[1] for p in self.pairs])
        ds = tf.data.Dataset.from_tensor_slices((noisy_paths, clean_paths))
        if shuffle:
            ds = ds.shuffle(len(self), reshuffle_each_iteration=True)

        def _load(path_noisy, path_clean):
            noisy, clean = tf.numpy_function(
                self.load_pair, [path_noisy, path_clean], (tf.float32, tf.float32))
            noisy.set_shape([self.len_data])
            clean.set_shape([self.len_data])
            return {"noisy": noisy, "clean": clean}

        ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE,
                    deterministic=not self.is_train)
        ds = ds.batch(batch_size, drop_remainder=self.is_train)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds


## DEV
if __name__ == "__main__":
    import sys
    sys.path.append("../")
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(sys.argv[1])

    db = DatasetVD(cfg, is_train=True)

    for i, batch in enumerate(db.get_loader(2)):
        print(batch["noisy"].shape, batch["clean"].shape)
        if i > 3:
            break
