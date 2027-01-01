"""FastAPI backend for the WCNS Automatic Modulation Classification (AMC) Signal Lab.

Serves live TensorFlow inference for the trained Residual Conv-Transformer and VT-CNN2
models (plus any optional teammate weights placed in models/), held-out RML2016.10a
test-split sampling, synthetic RF channel simulation, and live batch benchmarking.
"""

from __future__ import annotations

import io
import json
import math
import os
import pickle
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import initializers, layers, models, ops

# ---------- Paths & Constants ----------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PKL = ROOT_DIR / "data" / "RML2016.10a_dict.pkl"
MODEL_DIR = ROOT_DIR / "models"
OUT4_DIR = ROOT_DIR / "task4_outputs"
OUT5_DIR = ROOT_DIR / "task5_outputs"
STATIC_DIR = Path(__file__).resolve().parent / "static"

SEED = 42


# ---------- Custom Layers (must match trained Conv-Transformer weights) ----------
class IQPhysicsFeatures(layers.Layer):
    """Convert (B, 2, 128, 1) I/Q tensor to (B, 128, 4): [I, Q, |z|, dPhi/pi]."""

    def call(self, x):
        x2 = ops.squeeze(x, axis=-1)
        x_t = ops.transpose(x2, (0, 2, 1))
        i_ch = x_t[:, :, 0:1]
        q_ch = x_t[:, :, 1:2]
        amp = ops.sqrt(ops.square(i_ch) + ops.square(q_ch) + 1e-8)

        i_prev = ops.concatenate([i_ch[:, :1, :], i_ch[:, :-1, :]], axis=1)
        q_prev = ops.concatenate([q_ch[:, :1, :], q_ch[:, :-1, :]], axis=1)
        re = i_ch * i_prev + q_ch * q_prev
        im = q_ch * i_prev - i_ch * q_prev
        dphi = ops.arctan2(im, re + 1e-8) / math.pi
        return ops.concatenate([i_ch, q_ch, amp, dphi], axis=-1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2], 4)


class AddPositionalEmbedding(layers.Layer):
    """Learnable 1D positional embedding added to temporal tokens."""

    def __init__(self, seq_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def build(self, input_shape):
        self.pos_emb = self.add_weight(
            name="pos_emb",
            shape=(1, self.seq_len, self.d_model),
            initializer=initializers.RandomNormal(stddev=0.02),
            trainable=True,
        )

    def call(self, x):
        return x + self.pos_emb

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return cfg


def _residual_conv_block(x, filters: int, kernel_size: int = 3, strides: int = 1, dropout: float = 0.10, name: str = "rcb"):
    shortcut = x
    if strides != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, strides=strides, padding="same", use_bias=False, name=f"{name}_proj")(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name}_proj_bn")(shortcut)

    y = layers.Conv1D(filters, kernel_size, strides=strides, padding="same", use_bias=False, name=f"{name}_conv1")(x)
    y = layers.BatchNormalization(name=f"{name}_bn1")(y)
    y = layers.Activation("gelu", name=f"{name}_gelu1")(y)
    y = layers.SpatialDropout1D(dropout, name=f"{name}_sdrop")(y)
    y = layers.Conv1D(filters, kernel_size, strides=1, padding="same", use_bias=False, name=f"{name}_conv2")(y)
    y = layers.BatchNormalization(name=f"{name}_bn2")(y)

    out = layers.Add(name=f"{name}_add")([shortcut, y])
    return layers.Activation("gelu", name=f"{name}_out")(out)


def _transformer_block(x, d_model: int = 128, num_heads: int = 4, ff_dim: int = 256, dropout: float = 0.15, name: str = "enc"):
    x_norm = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_ln1")(x)
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout, name=f"{name}_mha")(
        x_norm, x_norm
    )
    x = layers.Add(name=f"{name}_attn_res")([x, layers.Dropout(dropout, name=f"{name}_attn_drop")(attn)])

    x_norm2 = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_ln2")(x)
    ffn = layers.Dense(ff_dim, activation="gelu", name=f"{name}_ff1")(x_norm2)
    ffn = layers.Dropout(dropout, name=f"{name}_ff_drop1")(ffn)
    ffn = layers.Dense(d_model, name=f"{name}_ff2")(ffn)
    return layers.Add(name=f"{name}_ff_res")([x, layers.Dropout(dropout, name=f"{name}_ff_drop2")(ffn)])


def build_conv_transformer(num_classes: int = 11) -> keras.Model:
    inp = layers.Input(shape=(2, 128, 1), name="iq_frame")
    x = IQPhysicsFeatures(name="iq_physics")(inp)
    x = layers.Conv1D(64, 7, padding="same", use_bias=False, name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("gelu", name="stem_gelu")(x)
    x = _residual_conv_block(x, 64, kernel_size=5, strides=2, dropout=0.10, name="res_stage1")
    x = _residual_conv_block(x, 128, kernel_size=3, strides=2, dropout=0.10, name="res_stage2")

    x = AddPositionalEmbedding(seq_len=32, d_model=128, name="pos_embedding")(x)
    x = layers.Dropout(0.10, name="tok_dropout")(x)
    for b in range(3):
        x = _transformer_block(x, d_model=128, num_heads=4, ff_dim=256, dropout=0.15, name=f"transformer_blk{b + 1}")

    x = layers.LayerNormalization(epsilon=1e-6, name="encoder_norm")(x)
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = layers.Dropout(0.20, name="pool_dropout")(x)
    x = layers.Dense(128, activation="gelu", name="penultimate_embedding")(x)
    x = layers.Dropout(0.30, name="head_dropout")(x)
    out = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    return models.Model(inp, out, name="Residual_Conv_Transformer")


def build_vt_cnn2(num_classes: int = 11) -> keras.Model:
    inp = layers.Input(shape=(2, 128, 1), name="input_layer")
    x = layers.ZeroPadding2D((0, 2), name="zero_padding2d")(inp)
    x = layers.Conv2D(256, (1, 3), padding="valid", activation="relu", kernel_initializer="glorot_uniform", name="conv2d")(x)
    x = layers.Dropout(0.6, name="dropout")(x)
    x = layers.ZeroPadding2D((0, 2), name="zero_padding2d_1")(x)
    x = layers.Conv2D(80, (2, 3), padding="valid", activation="relu", kernel_initializer="glorot_uniform", name="conv2d_1")(x)
    x = layers.Dropout(0.6, name="dropout_1")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(256, activation="relu", kernel_initializer="he_normal", name="dense")(x)
    x = layers.Dropout(0.6, name="dropout_2")(x)
    out = layers.Dense(num_classes, activation="softmax", name="dense_1")(x)
    return models.Model(inp, out, name="VT_CNN2")


def build_cnn_bilstm(num_classes: int = 11) -> keras.Model:
    inp = layers.Input(shape=(2, 128, 1), name="iq_frame")
    x = layers.Reshape((2, 128), name="remove_singleton_channel")(inp)
    x = layers.Permute((2, 1), name="time_major_iq")(x)
    x = layers.Conv1D(64, 5, padding="same", activation="relu", kernel_initializer="he_normal", name="conv1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Dropout(0.20, name="dropout1")(x)
    x = layers.Conv1D(96, 5, strides=2, padding="same", activation="relu", kernel_initializer="he_normal", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu", kernel_initializer="he_normal", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=False, dropout=0.25), name="bidirectional_lstm")(x)
    x = layers.Dropout(0.35, name="recurrent_dropout")(x)
    x = layers.Dense(128, activation="relu", kernel_initializer="he_normal", name="dense_features")(x)
    x = layers.Dropout(0.35, name="classifier_dropout")(x)
    out = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    return models.Model(inp, out, name="CNN_BiLSTM_CLDNN")


def build_resscale(num_classes: int = 11) -> keras.Model:
    inp = layers.Input(shape=(2, 128, 1), name="raw_iq_input")
    x_flat = layers.Reshape((2, 128))(inp)
    x_t = layers.Permute((2, 1))(x_flat)
    i_ch = layers.Lambda(lambda z: z[:, :, 0:1])(x_t)
    q_ch = layers.Lambda(lambda z: z[:, :, 1:2])(x_t)
    amp = layers.Lambda(lambda z: tf.sqrt(tf.square(z[0]) + tf.square(z[1]) + 1e-8))([i_ch, q_ch])
    phase = layers.Lambda(lambda z: tf.atan2(z[1], z[0]))([i_ch, q_ch])
    x_features = layers.Concatenate(axis=-1)([i_ch, q_ch, amp, phase])
    b3 = layers.Conv1D(32, 3, padding="same", activation="relu")(x_features)
    b7 = layers.Conv1D(32, 7, padding="same", activation="relu")(x_features)
    b11 = layers.Conv1D(32, 11, padding="same", activation="relu")(x_features)
    xm = layers.BatchNormalization()(layers.Concatenate(axis=-1)([b3, b7, b11]))
    s1 = layers.Conv1D(128, 1, padding="same")(xm)
    r1 = layers.BatchNormalization()(layers.Conv1D(128, 3, padding="same", activation="relu")(xm))
    r1 = layers.BatchNormalization()(layers.Conv1D(128, 3, padding="same")(r1))
    r1 = layers.MaxPooling1D(2)(layers.Activation("relu")(layers.Add()([s1, r1])))
    s2 = layers.Conv1D(256, 1, padding="same")(r1)
    r2 = layers.BatchNormalization()(layers.Conv1D(256, 3, padding="same", activation="relu")(r1))
    r2 = layers.BatchNormalization()(layers.Conv1D(256, 3, padding="same")(r2))
    r2 = layers.MaxPooling1D(2)(layers.Activation("relu")(layers.Add()([s2, r2])))
    xg = layers.Dropout(0.3)(layers.GlobalAveragePooling1D()(r2))
    xd = layers.Dropout(0.3)(layers.Dense(128, activation="relu")(xg))
    out = layers.Dense(num_classes, activation="softmax")(xd)
    return models.Model(inp, out, name="ResScale")


# ---------- Signal Processing Helpers ----------
def l2_normalize_batch(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=(1, 2), keepdims=True)
    return (arr / np.maximum(norms, eps)).astype(np.float32)


def compute_signal_analysis(frame_2x128: np.ndarray) -> dict[str, Any]:
    """Compute time, envelope, CV, and 128-pt Hann-windowed FFT telemetry for a (2, 128) frame."""
    norm = float(np.linalg.norm(frame_2x128))
    normed = frame_2x128 / max(norm, 1e-8)
    i_arr = normed[0].astype(np.float64)
    q_arr = normed[1].astype(np.float64)
    amp = np.sqrt(i_arr ** 2 + q_arr ** 2)
    mean_amp = float(np.mean(amp))
    cv = float(np.std(amp) / max(mean_amp, 1e-8))
    papr_db = float(10.0 * np.log10(max(np.max(amp ** 2), 1e-12) / max(float(np.mean(amp ** 2)), 1e-12)))

    # 128-point Hann-windowed FFT centered via fftshift
    z = i_arr + 1j * q_arr
    win = np.hanning(128)
    spec = np.fft.fftshift(np.fft.fft(z * win, n=128))
    mag = np.abs(spec) / max(float(np.sum(win)), 1e-8)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-6))
    freqs = np.fft.fftshift(np.fft.fftfreq(128, d=1.0))

    return {
        "i": np.round(i_arr, 5).tolist(),
        "q": np.round(q_arr, 5).tolist(),
        "amp": np.round(amp, 5).tolist(),
        "freqs": np.round(freqs, 4).tolist(),
        "fft_db": np.round(mag_db, 3).tolist(),
        "envelope_cv": round(cv, 4),
        "papr_db": round(papr_db, 2),
        "raw_l2_norm": round(norm, 6),
    }


def _rrc_taps(sps: int = 8, beta: float = 0.35, num_taps: int = 33) -> np.ndarray:
    """Root-raised-cosine pulse shaping filter taps."""
    t = np.arange(-(num_taps // 2), num_taps // 2 + 1, dtype=np.float64) / sps
    h = np.zeros_like(t)
    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 - beta + 4.0 * beta / np.pi
        elif abs(abs(4.0 * beta * ti) - 1.0) < 1e-8:
            h[idx] = (beta / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * np.cos(np.pi * ti * (1.0 + beta))
            den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[idx] = num / den
    h /= np.sqrt(np.sum(h ** 2))
    return h


def synthesize_rf_frame(
    modulation: str,
    snr_db: float,
    cfo_norm: float = 0.0,
    phase_deg: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate a realistic 128-sample baseband (2, 128) frame with channel impairments."""
    rng = np.random.default_rng(seed)
    n_samples = 128
    sps = 8
    n_syms = n_samples // sps + 12

    if modulation in ("BPSK", "QPSK", "8PSK", "QAM16", "QAM64", "PAM4"):
        if modulation == "BPSK":
            const = np.array([-1.0, 1.0], dtype=np.complex128)
        elif modulation == "QPSK":
            const = np.exp(1j * (np.pi / 4.0 + np.arange(4) * np.pi / 2.0))
        elif modulation == "8PSK":
            const = np.exp(1j * (np.arange(8) * np.pi / 4.0))
        elif modulation == "PAM4":
            const = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.complex128) / np.sqrt(5.0)
        elif modulation == "QAM16":
            levels = np.array([-3.0, -1.0, 1.0, 3.0])
            const = np.array([x + 1j * y for x in levels for y in levels]) / np.sqrt(10.0)
        else:  # QAM64
            levels = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0])
            const = np.array([x + 1j * y for x in levels for y in levels]) / np.sqrt(42.0)

        syms = rng.choice(const, size=n_syms)
        up = np.zeros(n_syms * sps, dtype=np.complex128)
        up[::sps] = syms
        taps = _rrc_taps(sps=sps, beta=0.35, num_taps=33)
        shaped = np.convolve(up, taps, mode="same")
        offset = rng.integers(sps * 2, len(shaped) - n_samples - sps)
        sig = shaped[offset : offset + n_samples]
    elif modulation in ("GFSK", "CPFSK"):
        bits = rng.choice([-1.0, 1.0], size=n_syms)
        rect = np.repeat(bits, sps)
        if modulation == "GFSK":
            t_g = np.linspace(-1.5, 1.5, sps * 2 + 1)
            gauss = np.exp(-2.0 * (t_g ** 2))
            gauss /= np.sum(gauss)
            freq_pulse = np.convolve(rect, gauss, mode="same")
            h_idx = 0.5
        else:
            freq_pulse = rect
            h_idx = 0.5
        phase = np.cumsum(freq_pulse) * (np.pi * h_idx / sps)
        start = sps * 2
        sig = np.exp(1j * phase[start : start + n_samples])
    elif modulation in ("AM-DSB", "AM-SSB", "WBFM"):
        t = np.arange(n_samples, dtype=np.float64)
        f1, f2 = rng.uniform(0.015, 0.045), rng.uniform(0.05, 0.11)
        msg = 0.65 * np.sin(2 * np.pi * f1 * t + rng.uniform(0, 2 * np.pi)) + 0.35 * np.cos(
            2 * np.pi * f2 * t + rng.uniform(0, 2 * np.pi)
        )
        if modulation == "AM-DSB":
            sig = (1.0 + 0.75 * msg) + 0j
        elif modulation == "AM-SSB":
            analytic = np.fft.fft(msg)
            freqs_m = np.fft.fftfreq(n_samples)
            analytic[freqs_m < 0] = 0.0
            sig = np.fft.ifft(analytic) * 2.0
        else:  # WBFM
            sig = np.exp(1j * 0.45 * np.cumsum(msg))
    else:
        raise ValueError(f"Unsupported synthetic modulation: {modulation}")

    # Apply CFO and phase rotation
    n = np.arange(n_samples, dtype=np.float64)
    sig = sig * np.exp(1j * (2.0 * np.pi * cfo_norm * n + np.deg2rad(phase_deg)))

    # Normalize signal power to 1.0 then add complex AWGN at requested SNR
    sig_pow = float(np.mean(np.abs(sig) ** 2))
    sig = sig / np.sqrt(max(sig_pow, 1e-12))
    noise_pow = 10.0 ** (-snr_db / 10.0)
    noise = np.sqrt(noise_pow / 2.0) * (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples))
    rx = sig + noise

    # Scale near RML2016.10a scale before L2 normalization inside analysis
    return np.vstack([rx.real, rx.imag]).astype(np.float32) * 0.01


# ---------- Application State ----------
class LabState:
    def __init__(self) -> None:
        self.mods: list[str] = []
        self.snrs: list[int] = []
        self.label2id: dict[str, int] = {}
        self.X_test_raw: np.ndarray | None = None
        self.X_test: np.ndarray | None = None
        self.y_test: np.ndarray | None = None
        self.snr_test: np.ndarray | None = None
        self.cell_index: dict[tuple[str, int], np.ndarray] = {}
        self.spotlights: dict[str, list[int]] = {}
        self.models_registry: dict[str, dict[str, Any]] = {}
        self.benchmark_rows: list[dict[str, Any]] = []

    def load(self) -> None:
        if not DATA_PKL.exists():
            raise FileNotFoundError(f"Missing dataset at {DATA_PKL}")
        with open(DATA_PKL, "rb") as f:
            xd = pickle.load(f, encoding="latin1")

        self.mods = sorted({k[0] for k in xd.keys()})
        self.snrs = sorted({int(k[1]) for k in xd.keys()})
        self.label2id = {m: i for i, m in enumerate(self.mods)}

        x_list, y_list, snr_list = [], [], []
        for m in self.mods:
            for s in self.snrs:
                arr = xd[(m, s)]
                x_list.append(arr)
                y_list.append(np.full(len(arr), self.label2id[m], dtype=np.int64))
                snr_list.append(np.full(len(arr), s, dtype=np.int64))

        x_all = np.vstack(x_list).astype(np.float32)
        y_all = np.concatenate(y_list)
        snr_all = np.concatenate(snr_list)

        strat_key = y_all * 100 + (snr_all + 20)
        idx = np.arange(len(x_all))
        _, idx_temp, _, key_temp = train_test_split(idx, strat_key, test_size=0.30, random_state=SEED, stratify=strat_key)
        _, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=SEED, stratify=key_temp)

        self.X_test_raw = x_all[idx_test]
        self.y_test = y_all[idx_test]
        self.snr_test = snr_all[idx_test]
        self.X_test = l2_normalize_batch(self.X_test_raw)[..., np.newaxis]

        for m in self.mods:
            cid = self.label2id[m]
            for s in self.snrs:
                self.cell_index[(m, s)] = np.where((self.y_test == cid) & (self.snr_test == s))[0]

        # Load benchmark CSV if available
        bench_csv = OUT5_DIR / "task5_unified_benchmark.csv"
        if bench_csv.exists():
            self.benchmark_rows = pd.read_csv(bench_csv).fillna("").to_dict(orient="records")

        # Load live Keras models (CPU inference for ultra-low single-frame dispatch overhead)
        specs = [
            {
                "id": "conv_transformer",
                "name": "Residual Conv-Transformer",
                "short": "Conv-Transformer",
                "family": "Self-Attention + Residual 1D-CNN",
                "builder": build_conv_transformer,
                "weights": [MODEL_DIR / "conv_transformer_best.weights.h5"],
                "test_acc": 61.19,
                "macro_f1": 63.47,
            },
            {
                "id": "vt_cnn2",
                "name": "VT-CNN2 (Baseline)",
                "short": "VT-CNN2",
                "family": "2D-CNN Baseline",
                "builder": build_vt_cnn2,
                "weights": [MODEL_DIR / "vt_cnn2_baseline.weights.h5"],
                "test_acc": 54.67,
                "macro_f1": 55.22,
            },
            {
                "id": "cnn_bilstm",
                "name": "CNN–BiLSTM (CLDNN)",
                "short": "CNN–BiLSTM",
                "family": "1D-CNN + Bidirectional LSTM",
                "builder": build_cnn_bilstm,
                "weights": [MODEL_DIR / "cnn_bilstm_cldnn_best.weights.h5"],
                "test_acc": 58.01,
                "macro_f1": 59.52,
            },
            {
                "id": "resscale",
                "name": "ResScale (1D ResNet)",
                "short": "ResScale",
                "family": "Multi-Scale Residual 1D-CNN",
                "builder": build_resscale,
                "weights": [MODEL_DIR / "resscale_best.weights.h5", MODEL_DIR / "adv_resscale_best.weights.h5"],
                "test_acc": 58.93,
                "macro_f1": 60.98,
            },
        ]

        dummy = np.zeros((1, 2, 128, 1), dtype=np.float32)
        with tf.device("/CPU:0"):
            for sp in specs:
                wpath = next((p for p in sp["weights"] if p.exists()), None)
                if wpath is None:
                    continue
                try:
                    m = sp["builder"](len(self.mods))
                    m.load_weights(wpath)
                    _ = m(dummy, training=False)
                    self.models_registry[sp["id"]] = {
                        "id": sp["id"],
                        "name": sp["name"],
                        "short": sp["short"],
                        "family": sp["family"],
                        "params": int(m.count_params()),
                        "test_acc": sp["test_acc"],
                        "macro_f1": sp["macro_f1"],
                        "model": m,
                    }
                except Exception as exc:
                    print(f"[WARN] Skipped {sp['id']} ({wpath}): {exc}")

        self._build_spotlights()

    def _build_spotlights(self) -> None:
        """Identify real test frames showcasing key physical & architectural behaviors."""
        assert self.X_test is not None and self.y_test is not None and self.snr_test is not None

        # Precompute quick predictions if both Conv-Transformer and VT-CNN2 are loaded
        ct = self.models_registry.get("conv_transformer", {}).get("model")
        vt = self.models_registry.get("vt_cnn2", {}).get("model")

        qam64_id = self.label2id["QAM64"]
        qpsk_id = self.label2id["QPSK"]
        wbfm_id = self.label2id["WBFM"]

        qam_candidates = np.where((self.y_test == qam64_id) & (self.snr_test == 18))[0]
        qpsk_candidates = np.where((self.y_test == qpsk_id) & (self.snr_test == 10))[0]
        wbfm_candidates = np.where((self.y_test == wbfm_id) & (self.snr_test == 18))[0]
        low_candidates = np.where(self.snr_test == -10)[0]

        qam_spot, qpsk_spot = qam_candidates.tolist(), qpsk_candidates.tolist()
        if ct is not None and vt is not None:
            with tf.device("/CPU:0"):
                ct_q = ct(self.X_test[qam_candidates], training=False).numpy().argmax(axis=1)
                vt_q = vt(self.X_test[qam_candidates], training=False).numpy().argmax(axis=1)
                disagree_qam = qam_candidates[(ct_q == qam64_id) & (vt_q != qam64_id)]
                if len(disagree_qam) > 0:
                    qam_spot = disagree_qam.tolist()

                ct_p = ct(self.X_test[qpsk_candidates], training=False).numpy().argmax(axis=1)
                vt_p = vt(self.X_test[qpsk_candidates], training=False).numpy().argmax(axis=1)
                disagree_qpsk = qpsk_candidates[(ct_p == qpsk_id) & (vt_p != qpsk_id)]
                if len(disagree_qpsk) > 0:
                    qpsk_spot = disagree_qpsk.tolist()

        self.spotlights = {
            "qam_disagreement": qam_spot,
            "psk_disagreement": qpsk_spot,
            "wbfm_silence": wbfm_candidates.tolist(),
            "low_snr_collapse": low_candidates.tolist(),
        }

    def run_inference(self, x_tensor: np.ndarray, true_label: str | None = None, model_ids: list[str] | None = None) -> list[dict[str, Any]]:
        ids = model_ids or list(self.models_registry.keys())
        results = []
        with tf.device("/CPU:0"):
            for mid in ids:
                entry = self.models_registry.get(mid)
                if entry is None:
                    continue
                m = entry["model"]
                t0 = time.perf_counter()
                probs = m(x_tensor, training=False).numpy()[0]
                dt_ms = (time.perf_counter() - t0) * 1000.0
                pred_idx = int(np.argmax(probs))
                pred_label = self.mods[pred_idx]
                top_order = np.argsort(probs)[::-1][:5]
                top5 = [
                    {
                        "modulation": self.mods[int(idx)],
                        "prob": round(float(probs[idx]) * 100.0, 2),
                        "is_true": (self.mods[int(idx)] == true_label) if true_label else False,
                    }
                    for idx in top_order
                ]
                true_prob = round(float(probs[self.label2id[true_label]]) * 100.0, 2) if (true_label in self.label2id) else None
                results.append(
                    {
                        "id": entry["id"],
                        "name": entry["name"],
                        "short": entry["short"],
                        "family": entry["family"],
                        "params": entry["params"],
                        "benchmark_acc": entry["test_acc"],
                        "predicted": pred_label,
                        "confidence": round(float(probs[pred_idx]) * 100.0, 2),
                        "is_correct": (pred_label == true_label) if true_label else None,
                        "true_prob": true_prob,
                        "latency_ms": round(dt_ms, 2),
                        "top5": top5,
                    }
                )
        return results


STATE = LabState()
app = FastAPI(title="ENSIA WCNS · AMC Signal Lab", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def _startup() -> None:
    STATE.load()


# ---------- Request Schemas ----------
class SampleRequest(BaseModel):
    mode: str = Field(default="targeted", pattern="^(targeted|random|spotlight|by_index)$")
    modulation: str | None = "QAM64"
    snr: int | None = 18
    spotlight_type: str | None = "qam_disagreement"
    frame_idx: int | None = None
    model_ids: list[str] | None = None


class SyntheticRequest(BaseModel):
    modulation: str = "QPSK"
    snr_db: float = Field(default=10.0, ge=-20.0, le=24.0)
    cfo_norm: float = Field(default=0.0, ge=-0.05, le=0.05)
    phase_deg: float = Field(default=0.0, ge=0.0, le=360.0)
    seed: int | None = None
    model_ids: list[str] | None = None


class CustomJsonRequest(BaseModel):
    iq: list[list[float]]
    true_label: str | None = None
    model_ids: list[str] | None = None


class BatchEvalRequest(BaseModel):
    snr: int | str = 10
    n_frames: int = Field(default=220, ge=22, le=1100)
    model_ids: list[str] | None = None


# ---------- Routes ----------
@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/info")
def get_info():
    return {
        "modulations": STATE.mods,
        "snrs": STATE.snrs,
        "test_total": int(len(STATE.y_test)) if STATE.y_test is not None else 0,
        "models": [
            {
                "id": v["id"],
                "name": v["name"],
                "short": v["short"],
                "family": v["family"],
                "params": v["params"],
                "test_acc": v["test_acc"],
                "macro_f1": v["macro_f1"],
            }
            for v in STATE.models_registry.values()
        ],
        "spotlights": [
            {"id": "qam_disagreement", "label": "QAM64 @ +18 dB (Transformer vs VT-CNN2)"},
            {"id": "psk_disagreement", "label": "QPSK @ +10 dB (Phase Ambiguity)"},
            {"id": "wbfm_silence", "label": "WBFM @ +18 dB (Analog Silence Limit)"},
            {"id": "low_snr_collapse", "label": "Low SNR @ -10 dB (Noise Collapse)"},
        ],
        "benchmarks": STATE.benchmark_rows,
    }


@app.post("/api/sample")
def sample_test_frame(req: SampleRequest):
    assert STATE.X_test_raw is not None and STATE.X_test is not None and STATE.y_test is not None and STATE.snr_test is not None
    rng = np.random.default_rng()

    if req.mode == "by_index" and req.frame_idx is not None:
        if not (0 <= req.frame_idx < len(STATE.y_test)):
            raise HTTPException(status_code=400, detail="frame_idx out of range")
        chosen_idx = int(req.frame_idx)
    elif req.mode == "spotlight":
        pool = STATE.spotlights.get(req.spotlight_type or "qam_disagreement", [])
        if not pool:
            raise HTTPException(status_code=404, detail="No spotlight frames found")
        chosen_idx = int(rng.choice(pool))
    elif req.mode == "random":
        chosen_idx = int(rng.integers(0, len(STATE.y_test)))
    else:
        mod = req.modulation if req.modulation in STATE.label2id else STATE.mods[0]
        snr = req.snr if req.snr in STATE.snrs else 10
        pool = STATE.cell_index[(mod, snr)]
        chosen_idx = int(rng.choice(pool))

    raw = STATE.X_test_raw[chosen_idx]
    tensor = STATE.X_test[chosen_idx : chosen_idx + 1]
    true_mod = STATE.mods[int(STATE.y_test[chosen_idx])]
    snr_val = int(STATE.snr_test[chosen_idx])

    return {
        "source": "RML2016.10a Held-Out Test Split",
        "frame_id": chosen_idx,
        "true_modulation": true_mod,
        "snr_db": snr_val,
        "signal": compute_signal_analysis(raw),
        "predictions": STATE.run_inference(tensor, true_label=true_mod, model_ids=req.model_ids),
    }


@app.post("/api/synthetic")
def generate_synthetic(req: SyntheticRequest):
    if req.modulation not in STATE.mods:
        raise HTTPException(status_code=400, detail=f"Unknown modulation: {req.modulation}")
    raw = synthesize_rf_frame(req.modulation, req.snr_db, req.cfo_norm, req.phase_deg, seed=req.seed)
    tensor = l2_normalize_batch(raw[np.newaxis, ...])[..., np.newaxis]
    return {
        "source": "Synthetic RF Channel Simulator",
        "frame_id": None,
        "true_modulation": req.modulation,
        "snr_db": req.snr_db,
        "cfo_norm": req.cfo_norm,
        "phase_deg": req.phase_deg,
        "signal": compute_signal_analysis(raw),
        "predictions": STATE.run_inference(tensor, true_label=req.modulation, model_ids=req.model_ids),
    }


def _parse_iq_array(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape == (2, 128):
        return arr
    if arr.shape == (128, 2):
        return arr.T
    raise HTTPException(status_code=400, detail=f"Expected shape (2, 128) or (128, 2), got {arr.shape}")


@app.post("/api/classify-json")
def classify_custom_json(req: CustomJsonRequest):
    raw = _parse_iq_array(np.array(req.iq, dtype=np.float32))
    tensor = l2_normalize_batch(raw[np.newaxis, ...])[..., np.newaxis]
    return {
        "source": "Custom JSON Frame",
        "frame_id": None,
        "true_modulation": req.true_label,
        "snr_db": None,
        "signal": compute_signal_analysis(raw),
        "predictions": STATE.run_inference(tensor, true_label=req.true_label, model_ids=req.model_ids),
    }


@app.post("/api/classify-upload")
async def classify_upload(file: UploadFile = File(...), true_label: str | None = None):
    content = await file.read()
    name = (file.filename or "").lower()
    try:
        if name.endswith(".npy"):
            raw = _parse_iq_array(np.load(io.BytesIO(content)))
        elif name.endswith(".json"):
            payload = json.loads(content.decode("utf-8"))
            arr = payload["iq"] if isinstance(payload, dict) and "iq" in payload else payload
            raw = _parse_iq_array(np.array(arr, dtype=np.float32))
        else:
            # Try CSV / whitespace text
            txt = content.decode("utf-8").strip()
            arr = np.loadtxt(io.StringIO(txt), delimiter="," if "," in txt else None, dtype=np.float32)
            raw = _parse_iq_array(arr)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse I/Q file: {exc}") from exc

    tensor = l2_normalize_batch(raw[np.newaxis, ...])[..., np.newaxis]
    return {
        "source": f"Uploaded ({file.filename})",
        "frame_id": None,
        "true_modulation": true_label,
        "snr_db": None,
        "signal": compute_signal_analysis(raw),
        "predictions": STATE.run_inference(tensor, true_label=true_label),
    }


@app.post("/api/batch-eval")
def run_batch_eval(req: BatchEvalRequest):
    assert STATE.X_test is not None and STATE.y_test is not None and STATE.snr_test is not None
    rng = np.random.default_rng()
    if isinstance(req.snr, int) or (isinstance(req.snr, str) and req.snr.lstrip("-").isdigit()):
        snr_val = int(req.snr)
        pool = np.where(STATE.snr_test == snr_val)[0]
        if len(pool) == 0:
            raise HTTPException(status_code=400, detail=f"Invalid SNR: {snr_val}")
        snr_label = f"{snr_val:+d} dB"
    else:
        pool = np.arange(len(STATE.y_test))
        snr_label = "All SNRs (-20 to +18 dB)"

    take = min(req.n_frames, len(pool))
    chosen = rng.choice(pool, size=take, replace=False)
    x_batch = STATE.X_test[chosen]
    y_true = STATE.y_test[chosen]

    ids = req.model_ids or list(STATE.models_registry.keys())
    out_models = []
    with tf.device("/CPU:0"):
        for mid in ids:
            entry = STATE.models_registry.get(mid)
            if entry is None:
                continue
            m = entry["model"]
            t0 = time.perf_counter()
            probs = m(x_batch, training=False).numpy()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            preds = probs.argmax(axis=1)
            cm = (confusion_matrix(y_true, preds, labels=range(len(STATE.mods)), normalize="true") * 100.0)
            out_models.append(
                {
                    "id": entry["id"],
                    "name": entry["name"],
                    "short": entry["short"],
                    "accuracy": round(float(accuracy_score(y_true, preds)) * 100.0, 2),
                    "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)) * 100.0, 2),
                    "total_ms": round(dt_ms, 1),
                    "ms_per_frame": round(dt_ms / take, 3),
                    "confusion_pct": np.round(cm, 1).tolist(),
                }
            )

    return {
        "snr_label": snr_label,
        "n_frames": take,
        "modulations": STATE.mods,
        "models": out_models,
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
