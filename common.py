import os
import glob

import librosa as rs
import tensorflow as tf

from utils.metric import run_metric


def setup_device(device: str):
    """Map a 'cuda:N' / 'cpu' style device string onto TensorFlow's device config.

    Must be called before any TF op creates the runtime context.
    """
    gpus = tf.config.list_physical_devices("GPU")
    if device.startswith("cuda"):
        idx = int(device.split(":")[-1]) if ":" in device else 0
        if len(gpus) == 0:
            print("WARNING::No GPU found, falling back to CPU")
            return
        tf.config.set_visible_devices(gpus[idx], "GPU")
        tf.config.experimental.set_memory_growth(gpus[idx], True)
    else:
        tf.config.set_visible_devices([], "GPU")


def get_model(cfg):

    from models.model import ModelWrapper
    model = ModelWrapper(**cfg.model.params)

    return model


def evaluate(hp, model, list_data):
    #### EVAL ####
    ## Metric
    metric = {}
    for m in hp.log.eval.metric:
        metric[m] = 0.0

    for pair_data in list_data:
        path_noisy = pair_data[0]
        path_clean = pair_data[1]
        noisy = rs.load(path_noisy, sr=hp.data.sr)[0]
        noisy = tf.expand_dims(tf.constant(noisy, tf.float32), 0)
        estim = model(noisy, training=False).numpy()[0]
        clean = rs.load(path_clean, sr=hp.data.sr)[0]

        if len(clean) > len(estim):
            clean = clean[:len(estim)]
        else:
            estim = estim[:len(clean)]
        for m in hp.log.eval.metric:
            val = run_metric(estim, clean, m)
            metric["{}".format(m)] += val

    for m in hp.log.eval.metric:
        key = "{}".format(m)
        metric[key] /= len(list_data)
    return metric


def set_seed(seed: int = 42):
    if seed == -1:
        return
    # seeds python, numpy and the TF/Keras backend at once
    tf.keras.utils.set_random_seed(seed)

    # deterministic GPU kernels where available
    os.environ["TF_DETERMINISTIC_OPS"] = "1"

    # hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)


def listing_eval(root):
    dir_noisy = os.path.join(root, "noisy")
    dir_clean = os.path.join(root, "clean")
    list_noisy = glob.glob(os.path.join(dir_noisy, "*.wav"))
    list_eval = []
    for path_noisy in list_noisy:
        # name : noisy_1.wav
        # clean_name : clean_1.wav
        basename = os.path.basename(path_noisy)
        path_clean = os.path.join(dir_clean, basename.replace("noisy", "clean"))
        list_eval.append((path_noisy, path_clean))
    return list_eval


def listing_VD(root):
    # root      : "/home/data/Voicebank+Demand
    # dir_noisy : "/home/data/Voicebank+Demand/noisy_testset_wav"
    # dir_clean :  "/home/data/Voicebank+Demand/clean_testset_wav"
    dir_noisy = os.path.join(root, "noisy_testset_wav")
    dir_clean = os.path.join(root, "clean_testset_wav")
    list_VD = []
    for path_noisy in glob.glob(os.path.join(dir_noisy, "*.wav")):
        basename = os.path.basename(path_noisy)
        path_clean = os.path.join(dir_clean, basename)
        list_VD.append([path_noisy, path_clean])
    return list_VD


def listing_DNS_no_reverb(root):
    list_DNS_noisy = glob.glob(os.path.join(root, "noisy", "*.wav"), recursive=True)
    list_DNS = []
    for path_noisy in list_DNS_noisy:
        token = path_noisy.split("/")[-1]
        token = token.split("_")
        fileid = token[-1].split(".")[0]
        path_clean = os.path.join(root, "clean", "clean_fileid_{}.wav".format(fileid))
        list_DNS.append((path_noisy, path_clean))

    return list_DNS
