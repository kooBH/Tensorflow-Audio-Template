import os
import shutil

import hydra
from omegaconf import DictConfig, OmegaConf

import tensorflow as tf
from tensorflow import keras

from common import get_model, set_seed, listing_VD, setup_device
from utils import schedule
from utils.callbacks import EvalCallback, LearningRateLogger


def get_criterion(cfg):
    from utils.Loss import ListLoss
    return ListLoss(cfg.loss, cfg.loss.list, cfg.loss.weight)


def get_optimizer(cfg, lr):
    """`lr` may be a float or a keras LearningRateSchedule."""
    params = OmegaConf.to_container(cfg.optimizer.params, resolve=True)
    cls = getattr(keras.optimizers, cfg.optimizer.type, None)
    if cls is None:
        raise ValueError("Unknown optimizer : {}".format(cfg.optimizer.type))
    return cls(learning_rate=lr, **params)


@hydra.main(version_base=None, config_path="config", config_name="default")
def main(cfg: DictConfig) -> None:

    setup_device(cfg.device)
    set_seed(cfg.seed)

    version = cfg.version
    modelsave_path = os.path.join(cfg.log.root, "chkpt", version)
    log_dir = os.path.join(cfg.log.root, "log", version)
    os.makedirs(modelsave_path, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    ## Data
    if cfg.data.type == "DNS":
        # TODO
        raise NotImplementedError("DNS dataset is not implemented yet.")
    elif cfg.data.type == "VD":
        from data.DatasetVD import DatasetVD
        train_ds = DatasetVD(cfg, is_train=True).get_loader(
            cfg.train.batch_size, num_workers=cfg.train.num_workers)
        val_ds = DatasetVD(cfg, is_train=False).get_loader(
            cfg.train.batch_size, num_workers=cfg.train.num_workers)
    else:
        raise ValueError("Unsupported dataset : {}".format(cfg.data.type))

    ## Model
    model = get_model(cfg)

    # build & report size
    model(tf.zeros((1, cfg.data.sr), tf.float32), training=False)
    print("model : PARAM {}K".format(model.count_params() / 1e3))

    if cfg.chkpt is not None:
        print("NOTE::Loading pre-trained model : " + cfg.chkpt)
        model.load_weights(cfg.chkpt)

    ## Optimizer / LR / criterion
    steps_per_epoch = len(train_ds)
    base_lr = cfg.get("lr_override", None)
    if base_lr is not None:
        print(f"NOTE::Using overridden learning rate: {base_lr}")
    else:
        base_lr = cfg.optimizer.lr

    lr, sched_callbacks = schedule.create_lr(cfg, base_lr, steps_per_epoch)
    model.compile(optimizer=get_optimizer(cfg, lr), criterion=get_criterion(cfg))

    ## Eval data
    list_eval = {}
    for db in cfg.log.eval.DB:
        if db == "VD":
            list_eval["VD"] = listing_VD(cfg.data.eval.VD)
        else:
            raise NotImplementedError("Evaluation dataset {} is not implemented".format(db))

    ## Resume
    # BackupAndRestore keeps <chkpt>/backup with model + optimizer state and
    # the epoch counter; with resume_last=True an interrupted run continues
    # where it stopped. Without it, a stale backup must not silently resume.
    backup_dir = os.path.join(modelsave_path, "backup")
    if not cfg.resume_last and os.path.isdir(backup_dir):
        print(f"NOTE::resume_last=False, removing stale backup : {backup_dir}")
        shutil.rmtree(backup_dir)
    if cfg.resume_last and not os.path.isdir(backup_dir):
        last_chkpt_path = os.path.join(modelsave_path, "lastmodel.weights.h5")
        if os.path.exists(last_chkpt_path):
            print(f"NOTE::No backup dir; loading weights from {last_chkpt_path} (epoch counter restarts)")
            model.load_weights(last_chkpt_path)
        else:
            print(f"WARNING::No checkpoint found at {last_chkpt_path}. Starting from scratch.")

    ## Callbacks
    # EvalCallback / LearningRateLogger write into `logs`, so they must come
    # before the TensorBoard callback that flushes those logs.
    callbacks = [
        *sched_callbacks,
        EvalCallback(cfg, list_eval),
        LearningRateLogger(),
        keras.callbacks.ModelCheckpoint(
            os.path.join(modelsave_path, "lastmodel.weights.h5"),
            save_weights_only=True),
        keras.callbacks.ModelCheckpoint(
            os.path.join(modelsave_path, "bestmodel.weights.h5"),
            save_weights_only=True, save_best_only=True,
            monitor="val_loss", mode="min"),
        # delete_checkpoint=False keeps the backup after a completed run, so
        # rerunning with resume_last=True and a higher train.epoch continues
        # from the last finished epoch instead of restarting at 0
        keras.callbacks.BackupAndRestore(backup_dir, delete_checkpoint=False),
        keras.callbacks.TensorBoard(log_dir=log_dir),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.train.epoch,
        callbacks=callbacks,
    )

if __name__ == "__main__":
    main()
