import numpy as np
import tensorflow as tf

EPS = 1e-7


class LossModule:
    """Minimal nn.Module-like base for stateless losses."""

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError()


def _identity(x):
    return x


def _make_window_fn(window):
    # `window` is kept as a numpy array so the tensor is created inside
    # whichever graph is currently tracing (tf.function-safe).
    def window_fn(window_length, dtype=tf.float32):
        return tf.constant(window, dtype)
    return window_fn


def _stft(x, n_fft, hop_length, window=None, center=False):
    """torch.stft equivalent. Returns [B,F,T] complex to match the torch layout."""
    if center:
        pad = n_fft // 2
        x = tf.pad(x, [[0, 0], [pad, pad]], mode="REFLECT")
    if window is None:
        # torch.stft(window=None) uses a rectangular window
        window_fn = _make_window_fn(np.ones(n_fft, np.float32))
    else:
        window_fn = _make_window_fn(window)
    X = tf.signal.stft(x, frame_length=n_fft, frame_step=hop_length,
                       fft_length=n_fft, window_fn=window_fn)  # [B,T,F]
    return tf.transpose(X, [0, 2, 1])  # [B,F,T]


def calulate_window(window_size, hop_length, norm=True):
    n = np.arange(window_size)
    denom = window_size // hop_length
    if norm:
        if denom == 4:
            window = np.sin(np.pi * (n + 0.5) / window_size)
            tmp = np.sum(window ** 2) / (window_size / 4)
            window = window / np.sqrt(tmp)
        elif denom == 2:
            # sine window for 50% overlap
            window = np.sin(np.pi * (n + 0.5) / window_size)
        else:
            window = np.zeros(window_size)
    else:
        # periodic hann
        window = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / window_size))
    return window.astype(np.float32)


def _stable_phase(X):
    """exp(1j*angle(X)) with gradient-safe magnitude clipping."""
    mag = tf.maximum(tf.abs(X), EPS)
    return X / tf.cast(tf.complex(mag, tf.zeros_like(mag)), X.dtype)


def _view_as_real(X):
    return tf.stack([tf.math.real(X), tf.math.imag(X)], axis=-1)


class SpecLoss(LossModule):
    def __init__(self, n_fft, n_hop):
        self.n_fft = n_fft
        self.n_hop = n_hop
        self.window = calulate_window(n_fft, n_hop, True)

    def Analysis(self, x):
        return _stft(x, self.n_fft, self.n_hop, window=self.window, center=False)


"""
SI-SDR(Scale Invariant Source-to-Distortion Ratio)
== SI-SNR
(2019,ICASSP)SDR - Half-baked or Well Done?
https://ieeexplore.ieee.org/abstract/document/8683855
"""
def SISDRLoss(output, target):
    # scaling factor
    alpha = output * target / tf.reduce_sum(target ** 2)

    numer = tf.reduce_sum((alpha * target) ** 2)
    denom = tf.reduce_sum((output - alpha * target) ** 2)
    # dB scale
    sdr = 20 * tf.math.log(numer / denom) / tf.math.log(10.0)

    return -sdr


# mSDR == CosineSimilarity
# mSDR is not Scale Invariant
def mSDRLoss(output, target, eps=1e-7):
    # Modified SDR loss, <x, x`> / (||x|| * ||x`||) : L2 Norm.
    #  > Maximize Correlation while producing minimum energy output.
    correlation = tf.reduce_sum(target * output, axis=1)
    energies = tf.norm(target, axis=1) * tf.norm(output, axis=1)

    return tf.reduce_mean(-(correlation / (energies + eps)))


class wSDRLoss(LossModule):
    def __init__(self, alpha=0.01, inSTFT=True, eps=2e-7, **kwargs):
        self.alpha = alpha
        self.eps = eps

    def forward(self, output, noisy, target):
        noise = noisy - target
        noise_est = noisy - output

        alpha = self.alpha
        if alpha == -1:
            alpha = tf.reduce_sum(target ** 2) / (
                tf.reduce_sum(target ** 2) + tf.reduce_sum(noise ** 2) + self.eps)
        wSDR = alpha * mSDRLoss(output, target, eps=self.eps) \
            + (1 - alpha) * mSDRLoss(noise_est, noise, eps=self.eps)
        return wSDR


class wMSELoss(LossModule):
    def __init__(self, alpha=0.99, **kwargs):
        self.alpha = alpha

    def forward(self, output, target):
        s_mag = tf.abs(target)
        s_hat_mag = tf.abs(output)

        # scale
        s_mag = tf.math.log(1 + s_mag) / tf.math.log(10.0)
        s_hat_mag = tf.math.log(1 + s_hat_mag) / tf.math.log(10.0)

        s_mag = s_mag / tf.reduce_max(s_mag)
        s_hat_mag = s_hat_mag / tf.reduce_max(s_hat_mag)

        d = s_mag - s_hat_mag

        return tf.reduce_mean(
            self.alpha * (d + tf.abs(d)) / 2
            + (1 - self.alpha) * tf.abs(d - tf.abs(d)) / 2)


"""
weighted-SDR loss
"""
class CosSDRLossSegment(LossModule):
    """
    It's a cosine similarity between predicted and clean signal
        loss = - <y_true, y_pred> / (||y_true|| * ||y_pred||)
    This loss function is always bounded between -1 and 1
    Ref: https://openreview.net/pdf?id=SkeRTsAcYm
    Hyeong-Seok Choi et al., Phase-aware Speech Enhancement with Deep Complex U-Net,
    """
    def __init__(self, reduction=tf.reduce_mean):
        self.reduction = reduction

    def forward(self, output, target):
        num = tf.reduce_sum(target * output, axis=-1)
        den = tf.norm(target, axis=-1) * tf.norm(output, axis=-1)
        loss_per_element = -num / (den + EPS)
        loss = self.reduction(loss_per_element)
        return loss


class CosSDRLoss(LossModule):
    def __init__(self, reduction=tf.reduce_mean):
        self.segment_loss = CosSDRLossSegment(_identity)
        self.reduction = reduction

    def forward(self, output, target, chunk_size=1024):
        if output.shape[1] % chunk_size != 0:
            output = output[..., : -(output.shape[-1] % chunk_size)]
            target = target[..., : -(target.shape[-1] % chunk_size)]

        out_chunks = tf.reshape(output, [tf.shape(output)[0], -1, chunk_size])
        trg_chunks = tf.reshape(target, [tf.shape(target)[0], -1, chunk_size])
        loss_per_element = tf.reduce_mean(
            self.segment_loss(out_chunks, trg_chunks), axis=-1)
        loss = self.reduction(loss_per_element)
        return loss


class MultiscaleCosSDRLoss(LossModule):
    def __init__(self, chunk_sizes, reduction=tf.reduce_mean, **kwargs):
        self.chunk_sizes = chunk_sizes
        self.loss = CosSDRLoss(_identity)
        self.reduction = reduction

    def forward(self, output, target):
        loss_per_scale = [
            self.loss(output, target, cs) for cs in self.chunk_sizes
        ]
        loss_per_element = tf.reduce_mean(tf.stack(loss_per_scale), axis=0)
        loss = self.reduction(loss_per_element)
        return loss


class SpectrogramLoss(LossModule):
    def __init__(self, reduction=tf.reduce_mean, overlap=0.25, type_weight=0,
                 norm_window=False, weight_mag=1.0, weight_cplx=1.0, alpha_mag=None):
        self.gamma = 0.3
        self.reduction = reduction
        self.type_weight = type_weight
        self.norm_window = norm_window

        self.weight_mag = weight_mag
        self.weight_cplx = weight_cplx

        if overlap == 0.5:
            self.denom = 2
        else:
            self.denom = 4

        self.alpha_mag = alpha_mag
        self.windows = {}

    def apply_weight(self, value, nfft):
        # value : [B,F,T]
        if self.type_weight == 0:
            return value

        nhfft = nfft // 2 + 1
        # double weight on high freq
        if self.type_weight == 1:
            mid = int(nhfft / 2)
            low, high = value[:, :mid, :], value[:, mid:, :]
            return tf.concat([low, high * 2], axis=1)
        return value

    def get_window(self, chunk_size):
        key = "{}".format(chunk_size)
        if key not in self.windows:
            self.windows[key] = calulate_window(
                chunk_size, chunk_size // self.denom, norm=self.norm_window)
        return self.windows[key]

    def forward(self, output, target, chunk_size=1024, out_dict=True):
        window = self.get_window(chunk_size)

        # stft.shape == (batch_size, fft_size, num_chunks)
        stft_output = _stft(output, chunk_size, chunk_size // self.denom, window=window)
        stft_target = _stft(target, chunk_size, chunk_size // self.denom, window=window)

        # clip is needed to avoid nan gradients in the backprop
        mag_output = tf.maximum(tf.abs(stft_output), EPS) ** self.gamma
        mag_target = tf.maximum(tf.abs(stft_target), EPS) ** self.gamma
        if self.alpha_mag is not None:
            d = mag_target - mag_output
            # if mag_target >= mag_output
            #   dist_mag = alpha_mag * d
            # else
            #   dist_mag = (1-alpha_mag) * d
            dist_mag = self.alpha_mag * (d + tf.abs(d)) / 2 \
                + (1 - self.alpha_mag) * tf.abs(d - tf.abs(d)) / 2
        else:
            dist_mag = tf.abs(mag_target - mag_output)

        cplx_output = _view_as_real(
            tf.cast(tf.complex(mag_output, tf.zeros_like(mag_output)), stft_output.dtype)
            * _stable_phase(stft_output))
        cplx_target = _view_as_real(
            tf.cast(tf.complex(mag_target, tf.zeros_like(mag_target)), stft_target.dtype)
            * _stable_phase(stft_target))

        dist_cplx = tf.reduce_mean((cplx_output - cplx_target) ** 2)

        distance = self.weight_mag * dist_mag + self.weight_cplx * dist_cplx

        distance = self.apply_weight(distance, chunk_size)

        # average out
        loss_per_chunk = tf.reduce_mean(distance ** 2, axis=1)
        loss_per_element = tf.reduce_mean(loss_per_chunk, axis=-1)
        loss = self.reduction(loss_per_element)
        return {"SpectrogramLoss": loss} if out_dict else loss


class MultiscaleSpectrogramLoss(LossModule):
    def __init__(self, chunk_sizes, reduction=tf.reduce_mean, overlap=0.25,
                 type_weight=None, norm_window=False, weight_mag=1.0,
                 weight_cplx=1.0, alpha_mag=None, **kwargs):
        self.chunk_sizes = chunk_sizes
        self.loss = SpectrogramLoss(_identity, overlap=overlap, type_weight=type_weight,
                                    norm_window=norm_window, weight_mag=weight_mag,
                                    weight_cplx=weight_cplx, alpha_mag=alpha_mag)
        self.reduction = reduction

    def forward(self, output, target):
        loss_per_scale = [
            self.loss(output, target, cs, False) for cs in self.chunk_sizes
        ]
        loss_per_element = tf.reduce_mean(tf.stack(loss_per_scale), axis=0)
        loss = self.reduction(loss_per_element)
        return loss


"""
Y. Ai and Z. -H. Ling, "Neural Speech Phase Prediction Based on Parallel Estimation
Architecture and Anti-Wrapping Losses," ICASSP 2023.

ERROR::This makes weird behavior for data longer than training data
"""
class AntiWrappingLoss(LossModule):
    def forward(self, output, target, chunk_size=1024, hop_length=None):
        if hop_length is None:
            hop_length = chunk_size // 4

        stft_output = _stft(output, chunk_size, hop_length)
        stft_target = _stft(target, chunk_size, hop_length)

        p_hat = tf.math.angle(stft_output)
        p = tf.math.angle(stft_target)

        # (7)
        error = tf.abs(p_hat - p - 2 * np.pi * tf.round((p_hat - p) / (2 * np.pi)))

        # (8)
        return tf.reduce_mean(error)


class MultiscaleAntiWrappingLoss(LossModule):
    def __init__(self, chunk_sizes, **kwargs):
        self.chunk_sizes = chunk_sizes
        self.loss = AntiWrappingLoss()

    def forward(self, output, target, out_dict=True):
        loss_per_scale = [
            self.loss(output, target, cs) for cs in self.chunk_sizes
        ]
        loss = tf.reduce_mean(tf.stack(loss_per_scale), axis=0)
        return loss


class MultiMagnitudeLoss(LossModule):
    def __init__(self,
                 n_fft=512,
                 weight=[1.0, 1.0, 1.0],
                 PC_factor=0.3,
                 reduction=tf.reduce_mean,
                 **kwargs):
        self.gamma = PC_factor
        self.reduction = reduction
        self.weight = weight
        self.n_fft = n_fft

    def to_db(self, magnitude):
        return 20 * tf.math.log(magnitude + 1e-10) / tf.math.log(10.0)

    # estim : (B,L) time domain audio
    # target :(B,L) time domain audio
    def forward(self, estim, target):
        # torch.stft defaults : hop = n_fft//4, center=True, rectangular window
        spec_estim = _stft(estim, self.n_fft, self.n_fft // 4, center=True)
        spec_target = _stft(target, self.n_fft, self.n_fft // 4, center=True)

        mag_estim = tf.abs(spec_estim)
        mag_target = tf.abs(spec_target)

        db_target = self.to_db(mag_target)
        max_target = self.to_db(tf.reduce_max(mag_target))

        m10_mask = db_target >= (max_target - 10)
        m20_mask = (db_target >= (max_target - 20)) & (db_target < (max_target - 10))
        m30_mask = db_target < (max_target - 20)

        floor = tf.constant(1e-13, dtype=mag_estim.dtype)

        m10_estim = tf.where(m10_mask, mag_estim, floor)
        m20_estim = tf.where(m20_mask, mag_estim, floor)
        m30_estim = tf.where(m30_mask, mag_estim, floor)

        m10_target = tf.where(m10_mask, mag_target, floor)
        m20_target = tf.where(m20_mask, mag_target, floor)
        m30_target = tf.where(m30_mask, mag_target, floor)

        m10_dist = m10_target ** self.gamma - m10_estim ** self.gamma
        m20_dist = m20_target ** self.gamma - m20_estim ** self.gamma
        m30_dist = m30_target ** self.gamma - m30_estim ** self.gamma

        m10_loss = self.reduction(tf.reduce_mean(m10_dist ** 2, axis=1)) + 1e-13
        m20_loss = self.reduction(tf.reduce_mean(m20_dist ** 2, axis=1)) + 1e-13
        m30_loss = self.reduction(tf.reduce_mean(m30_dist ** 2, axis=1)) + 1e-13

        loss = self.weight[0] * m10_loss + self.weight[1] * m20_loss + self.weight[2] * m30_loss
        return loss


################# Multi-Losses

# Mutliscale Loss
class TrunetLoss(LossModule):
    def __init__(self, frame_size_sdr=[4096, 2048, 1024, 512],
                 frame_size_spec=[1024, 512, 256], overlap=0.25, **kwargs):
        self.max_size = max(max(frame_size_sdr), max(frame_size_spec))

        self.sdr_loss = MultiscaleCosSDRLoss(frame_size_sdr)
        self.spc_loss = MultiscaleSpectrogramLoss(frame_size_spec, overlap=overlap)

    def forward(self, outputs, targets, out_dict=False):
        # shape: (batch_size, num_samples)
        yd = outputs
        td = targets

        if yd.shape[1] % self.max_size != 0:
            yd = yd[..., : -(yd.shape[-1] % self.max_size)]
            td = td[..., : -(td.shape[-1] % self.max_size)]

        losses = {
            "MultiscaleSpectrogramLoss_Direct": self.spc_loss(yd, td),
            "MultiscaleCosSDRWavLoss_Direct": self.sdr_loss(yd, td),
        }
        return (
            losses if out_dict else tf.add_n(list(losses.values()))
        )


## MutiLoss
class MultiLoss1(LossModule):
    def __init__(self,
                 frame_size_sdr=[4096, 2048, 1024, 512],
                 frame_size_spec=[1024, 512, 256],
                 frame_size_aw=[1024, 512, 256],
                 weight_spec=15,
                 weight_sdr=1,
                 weight_aw=1, **kwargs):
        self.max_size = max(max(frame_size_sdr), max(frame_size_spec), max(frame_size_aw))

        self.sdr_loss = MultiscaleCosSDRLoss(frame_size_sdr)
        self.spc_loss = MultiscaleSpectrogramLoss(frame_size_spec)
        self.aw_loss = MultiscaleAntiWrappingLoss(frame_size_aw)

        self.weight_spec = weight_spec
        self.weight_sdr = weight_sdr
        self.weight_aw = weight_aw

    def forward(self, outputs, targets, out_dict=False):
        yd = outputs
        td = targets

        if yd.shape[1] % self.max_size != 0:
            yd = yd[..., : -(yd.shape[-1] % self.max_size)]
            td = td[..., : -(td.shape[-1] % self.max_size)]

        losses = {
            "MultiscaleSpectrogramLoss_Direct": self.weight_spec * self.spc_loss(yd, td),
            "MultiscaleCosSDRWavLoss_Direct": self.weight_sdr * self.sdr_loss(yd, td),
            "MultiscaleAntiWrappingLoss_Direct": self.weight_aw * self.aw_loss(yd, td),
        }
        return (
            losses if out_dict else tf.add_n(list(losses.values()))
        )


# Multi-loss 2
class MultiLoss2(LossModule):
    def __init__(self, frame_size_sdr=[4096, 2048, 1024, 512],
                 frame_size_spec=[1024, 512, 256], overlap=0.25,
                 weight_spec=15, weight_sdr=1, **kwargs):
        self.weight_spec = weight_spec
        self.weight_sdr = weight_sdr

        self.max_size = max(max(frame_size_sdr), max(frame_size_spec))

        self.sdr_loss = MultiscaleCosSDRLoss(frame_size_sdr)
        self.spc_loss = MultiscaleSpectrogramLoss(frame_size_spec, overlap=overlap)

    def forward(self, outputs, targets, out_dict=False):
        yd = outputs
        td = targets

        if yd.shape[1] % self.max_size != 0:
            yd = yd[..., : -(yd.shape[-1] % self.max_size)]
            td = td[..., : -(td.shape[-1] % self.max_size)]

        losses = {
            "MultiscaleSpectrogramLoss_Direct": self.weight_spec * self.spc_loss(yd, td),
            "MultiscaleCosSDRWavLoss_Direct": self.weight_sdr * self.sdr_loss(yd, td),
        }
        return (
            losses if out_dict else tf.add_n(list(losses.values()))
        )


# Multi-loss3
class MultiDecibelLoss(LossModule):
    def __init__(self,
                 frame_size_sdr=[4096, 2048, 1024, 512],
                 weight=[1, 1, 1], **kwargs):
        self.max_size = max(frame_size_sdr)

        self.sdr_loss = MultiscaleCosSDRLoss(frame_size_sdr)
        self.mdb_loss = MultiMagnitudeLoss(weight=weight)

    def forward(self, outputs, targets, out_dict=False):
        yd = outputs
        td = targets

        if yd.shape[1] % self.max_size != 0:
            yd = yd[..., : -(yd.shape[-1] % self.max_size)]
            td = td[..., : -(td.shape[-1] % self.max_size)]

        losses = {
            "MultiDecibelLoss": self.mdb_loss(yd, td),
            "MultiscaleCosSDRWavLoss_Direct": self.sdr_loss(yd, td),
        }
        return (
            losses if out_dict else tf.add_n(list(losses.values()))
        )


class LevelInvariantNormalizedLoss(LossModule):
    """
    Braun, Sebastian, and Ivan Tashev. "Data augmentation and loss normalization
    for deep noise suppression." SPECOM 2020.
    """
    def __init__(self, alpha=0.3, c=0.3, n_fft=512, **kwargs):
        self.n_fft = n_fft
        n = np.arange(n_fft)
        self.window = (0.5 * (1.0 - np.cos(2.0 * np.pi * n / n_fft))).astype(np.float32)
        self.alpha = alpha
        self.c = c

    def forward(self, output, target):
        # STFT (torch.stft default hop = n_fft//4)
        Y = _stft(output, self.n_fft, self.n_fft // 4, window=self.window)
        S = _stft(target, self.n_fft, self.n_fft // 4, window=self.window)

        # Compress
        mag_Y = tf.pow(tf.abs(Y), self.c)
        mag_S = tf.pow(tf.abs(S), self.c)

        # Complex
        phase_Y = _stable_phase(Y)
        phase_S = _stable_phase(S)

        cplx_Y = tf.cast(tf.complex(mag_Y, tf.zeros_like(mag_Y)), Y.dtype) * phase_Y
        cplx_S = tf.cast(tf.complex(mag_S, tf.zeros_like(mag_S)), S.dtype) * phase_S

        cL = tf.reduce_mean(tf.abs(cplx_Y - cplx_S) ** 2)
        mL = tf.reduce_mean((mag_Y - mag_S) ** 2)

        # Loss
        L = self.alpha * cL + (1 - self.alpha) * mL
        return L


class MagMSELoss(SpecLoss):
    def __init__(self, n_fft, n_hop, **kwargs):
        super().__init__(n_fft, n_hop)

    def forward(self, s1, s2):
        s1 = tf.abs(self.Analysis(s1))
        s2 = tf.abs(self.Analysis(s2))
        return tf.reduce_mean((s1 - s2) ** 2)


class ComplexMSELoss(SpecLoss):
    def __init__(self, n_fft, n_hop, **kwargs):
        super().__init__(n_fft, n_hop)

    def forward(self, s1, s2):
        s1 = _view_as_real(self.Analysis(s1))
        s2 = _view_as_real(self.Analysis(s2))
        return tf.reduce_mean((s1 - s2) ** 2)


class WavL1Loss(LossModule):
    def __init__(self, **kwargs):
        pass

    def forward(self, wav_hat, wav):
        return tf.reduce_mean(tf.abs(wav_hat - wav))


class ConsistencyLoss(SpecLoss):
    def __init__(self, n_fft, n_hop, compression: float = 1.0, eps=1e-7, **kwargs):
        super().__init__(n_fft, n_hop)
        self.compression = compression
        self.eps = eps

    def forward(self, estim, target):
        estim = self.Analysis(estim)
        target = self.Analysis(target)

        mag_hat = tf.maximum(tf.abs(estim), self.eps)
        mag = tf.maximum(tf.abs(target), self.eps)

        scale_hat = tf.pow(mag_hat, self.compression - 1.0)
        scale = tf.pow(mag, self.compression - 1.0)

        estim = estim * tf.cast(tf.complex(scale_hat, tf.zeros_like(scale_hat)), estim.dtype)
        target = target * tf.cast(tf.complex(scale, tf.zeros_like(scale)), target.dtype)

        loss = tf.reduce_mean((_view_as_real(estim) - _view_as_real(target)) ** 2)
        return loss


### Integrated Loss Module
class ListLoss(LossModule):
    def __init__(self, hp, loss_list: list, weight_list=None):
        self.loss_list = loss_list
        self.hp = hp

        losses = []
        for loss in loss_list:
            cls = globals()[loss]
            m = cls(**hp[loss])
            losses.append(m)

        self.weight = [1.0] * len(losses)

        if weight_list is not None:
            if len(weight_list) != len(losses):
                raise ValueError("weight_list must be the same length as loss_list")

            for i, weight in enumerate(weight_list):
                if weight is not None:
                    self.weight[i] = weight

        self.n_modules = len(losses)
        self.losses = losses

    @property
    def names(self):
        return list(self.loss_list)

    def forward(self, output, target, return_dict=False):
        loss = 0.0
        lost_dict = {}
        for i in range(self.n_modules):
            l = self.losses[i](output, target) * self.weight[i]
            loss = loss + l
            if tf.executing_eagerly() and bool(tf.math.is_nan(l)):
                print(f"Loss {self.loss_list[i]} is NaN")
            lost_dict[self.loss_list[i]] = l

        if return_dict:
            return loss, lost_dict
        return loss
