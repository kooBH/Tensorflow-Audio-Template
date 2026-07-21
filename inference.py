import os
import glob
import argparse

import numpy as np
import librosa as rs
import soundfile as sf
from tqdm import tqdm

from hydra import initialize, compose

import tensorflow as tf

from common import get_model, setup_device

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, required=True,
                        help='hydra config name in ./config (e.g. v0)')
    parser.add_argument('-m', '--model', type=str, default='./model_ckpt/bestmodel.weights.h5')
    parser.add_argument('-i', '--input_dir', type=str, required=True)
    parser.add_argument('-o', '--output_dir', type=str, required=True)
    parser.add_argument('-d', '--device', type=str, default='cuda:0')
    args = parser.parse_args()

    ## Parameters
    with initialize(version_base=None, config_path="config"):
        cfg = compose(config_name=args.config)
    print('NOTE::Loading configuration :: ' + args.config)

    setup_device(args.device)

    ## dirs
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    list_input = sorted(glob.glob(os.path.join(args.input_dir, "**", "*.wav"), recursive=True))
    print('NOTE::{} files to process'.format(len(list_input)))

    ## Model
    model = get_model(cfg)
    model(tf.zeros((1, cfg.data.sr), tf.float32), training=False)
    model.load_weights(args.model)
    print('NOTE::Loading pre-trained model : ' + args.model)

    for path_in in tqdm(list_input):
        noisy = rs.load(path_in, sr=cfg.data.sr)[0]

        x = tf.expand_dims(tf.constant(noisy, tf.float32), 0)
        estim = model(x, training=False).numpy()[0]

        ## Save
        name = os.path.basename(path_in)
        sf.write(os.path.join(output_dir, name), estim, cfg.data.sr)
