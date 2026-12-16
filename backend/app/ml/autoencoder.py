"""Dense autoencoder detector (FR-06).

Trained to reconstruct normal (or predominantly normal) login feature vectors.
The anomaly signal is the per-record mean squared reconstruction error.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

from app.config import AutoencoderConfig  # noqa: E402


def _tf():
    import tensorflow as tf  # imported lazily: TensorFlow is slow to import
    return tf


# Measured on an Apple M5 Max (40-core GPU, TensorFlow 2.18 + Metal, batch 1024): the GPU trains slower than the
# CPU below ~1M weights (10x slower at this project's ~3k) and 2.6x faster at 4.5M. See docs/DATASET_RBA.md.
GPU_MIN_WEIGHTS = 1_000_000


def gpu_available() -> bool:
    return bool(_tf().config.list_physical_devices("GPU"))


def gpu_is_metal() -> bool:
    """True for Apple's tensorflow-metal plugin. In this project's tests (M5 Max, TF 2.18 + Metal 1.2, Keras 3.8 and
    3.16) it trained this autoencoder incorrectly: validation loss 0.37-0.87 instead of ~0.16 on the CPU, test F1
    0.18-0.62 instead of 0.91-0.94, over three seeds. So it is never used here (docs/DATASET_RBA.md)."""
    tf = _tf()
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            if "METAL" in str(tf.config.experimental.get_device_details(gpu).get("device_name", "")).upper():
                return True
        except (ValueError, RuntimeError):
            continue
    return False


def dense_weights(input_dim: int, hidden: List[int], latent: int) -> int:
    """Number of trainable weights of the mirrored dense autoencoder (kernels + biases)."""
    widths = [input_dim, *hidden, latent, *reversed(hidden), input_dim]
    return sum(a * b + b for a, b in zip(widths[:-1], widths[1:]))


class DeviceUnavailableError(RuntimeError):
    pass


class AutoencoderDetector:
    def __init__(self, config: AutoencoderConfig, random_state: int = 42):
        self.config = config
        self.random_state = random_state
        self.model: Optional[Any] = None  # keras.Model once built / loaded
        self.input_dim: Optional[int] = None
        self.history: Dict[str, List[float]] = {}
        self.feature_scale: Optional[np.ndarray] = None  # per-feature mean training error (standardized weighting)
        self.device_used: Optional[str] = None
        self.device_reason: Optional[str] = None

    def choose_device(self, input_dim: int) -> str:
        """'/GPU:0' or '/CPU:0' for training, with the reason kept for the training log and metadata."""
        choice = getattr(self.config, "device", "auto")
        weights = dense_weights(input_dim, self.config.hidden_layers, self.config.latent_dim)
        has_gpu = gpu_available()
        metal = has_gpu and gpu_is_metal()
        if choice == "gpu" and metal:
            raise DeviceUnavailableError("the only GPU is Apple Metal, which trained this autoencoder incorrectly in "
                                         "validation tests (much higher loss, far lower F1); use 'cpu' or 'auto'")
        if metal:
            has_gpu = False
        if choice == "gpu":
            if not has_gpu:
                raise DeviceUnavailableError("autoencoder.device is 'gpu' but TensorFlow sees no GPU; install the GPU build "
                                        "(pip install -r requirements-gpu.txt) or use 'auto' / 'cpu'")
            self.device_reason = f"GPU as configured ({weights:,} weights)"
            return "/GPU:0"
        if choice == "auto" and has_gpu and weights >= GPU_MIN_WEIGHTS:
            self.device_reason = f"auto: GPU, {weights:,} weights >= {GPU_MIN_WEIGHTS:,} where the GPU is faster"
            return "/GPU:0"
        if choice == "cpu":
            self.device_reason = f"CPU as configured ({weights:,} weights)"
        elif has_gpu:
            self.device_reason = (f"auto: CPU, {weights:,} weights is below {GPU_MIN_WEIGHTS:,}; for a network this "
                                  f"small the CPU is faster than the GPU")
        elif metal:
            self.device_reason = f"auto: CPU; the Apple Metal GPU is not used (incorrect training in tests; {weights:,} weights)"
        else:
            self.device_reason = f"auto: CPU (no GPU visible to TensorFlow; {weights:,} weights)"
        return "/CPU:0"

    def _build(self, input_dim: int):
        tf = _tf()
        keras = tf.keras
        reg = keras.regularizers.l2(self.config.l2) if self.config.l2 else None
        inputs = keras.Input(shape=(input_dim,), name="login_features")
        x = inputs
        if getattr(self.config, "noise_std", 0.0):
            x = keras.layers.GaussianNoise(self.config.noise_std, name="input_noise")(x)  # active in training only
        for i, units in enumerate(self.config.hidden_layers):
            x = keras.layers.Dense(units, activation=self.config.activation, kernel_regularizer=reg, name=f"enc_{i}")(x)
            if self.config.dropout:
                x = keras.layers.Dropout(self.config.dropout)(x)
        latent = keras.layers.Dense(self.config.latent_dim, activation=self.config.activation, name="latent")(x)
        x = latent
        for i, units in enumerate(reversed(self.config.hidden_layers)):
            x = keras.layers.Dense(units, activation=self.config.activation, kernel_regularizer=reg, name=f"dec_{i}")(x)
        outputs = keras.layers.Dense(input_dim, activation="linear", name="reconstruction")(x)
        model = keras.Model(inputs, outputs, name="login_autoencoder")
        model.compile(optimizer=keras.optimizers.Adam(self.config.learning_rate), loss="mse")
        return model

    def fit(self, X_train: np.ndarray, X_val: Optional[np.ndarray] = None, verbose: int = 0,
            on_epoch: Optional[Callable[[int, Dict[str, float]], None]] = None) -> AutoencoderDetector:
        """``on_epoch(epoch, logs)`` is called as each epoch finishes (used for the live training log)."""
        tf = _tf()
        tf.keras.utils.set_random_seed(self.random_state)
        self.input_dim = int(X_train.shape[1])
        device = self.choose_device(self.input_dim)
        self.device_used = "GPU" if device.startswith("/GPU") else "CPU"
        with tf.device(device):
            self._fit_on_device(tf, X_train, X_val, verbose, on_epoch)
        raw = self._raw_feature_errors(X_train)
        self.feature_scale = np.maximum(raw.mean(axis=0), 1e-3).astype(np.float32)
        return self

    def _fit_on_device(self, tf, X_train: np.ndarray, X_val: Optional[np.ndarray], verbose: int,
                       on_epoch: Optional[Callable[[int, Dict[str, float]], None]]) -> None:
        model = self.model = self._build(int(X_train.shape[1]))
        monitor = "val_loss" if X_val is not None and len(X_val) else "loss"
        callbacks = [tf.keras.callbacks.EarlyStopping(monitor=monitor, patience=self.config.patience, restore_best_weights=True)]
        if on_epoch is not None:
            callbacks.append(tf.keras.callbacks.LambdaCallback(
                on_epoch_end=lambda epoch, logs: on_epoch(epoch + 1, {k: float(v) for k, v in (logs or {}).items()})))
        hist = model.fit(
            X_train, X_train,
            validation_data=(X_val, X_val) if monitor == "val_loss" else None,
            epochs=self.config.epochs, batch_size=self.config.batch_size,
            shuffle=True, callbacks=callbacks, verbose=verbose,
        )
        self.history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}

    def _raw_feature_errors(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Autoencoder is not trained")
        with _tf().device("/CPU:0"):  # scoring: the CPU is faster for this network size (see GPU_MIN_WEIGHTS)
            recon = self.model.predict(X, batch_size=2048, verbose=0)
        return np.square(X - recon)

    def feature_errors(self, X: np.ndarray) -> np.ndarray:
        """Per-feature reconstruction error, weighted as configured (also used for explanations)."""
        err = self._raw_feature_errors(X)
        if getattr(self.config, "error_weighting", "uniform") == "standardized" and self.feature_scale is not None:
            err = err / self.feature_scale
        return err

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score: mean (weighted) squared reconstruction error per record."""
        return self.feature_errors(X).mean(axis=1)

    # ------------------------------------------------------------------ persistence
    def save(self, directory: Path) -> None:
        if self.model is None:
            raise RuntimeError("Autoencoder is not trained")
        self.model.save(directory / "autoencoder.keras")

    def load(self, directory: Path) -> AutoencoderDetector:
        model = self.model = _tf().keras.models.load_model(directory / "autoencoder.keras", compile=False)
        self.input_dim = int(model.input_shape[-1])
        return self

    def __getstate__(self):
        # The Keras model is stored separately (autoencoder.keras); keep the pickle light.
        state = dict(self.__dict__)
        state["model"] = None
        return state

    def __setstate__(self, state):
        state.setdefault("feature_scale", None)
        state.setdefault("device_used", None)
        state.setdefault("device_reason", None)
        self.__dict__.update(state)

    def describe(self) -> Dict[str, Any]:
        layers: List[Any] = [self.input_dim, *self.config.hidden_layers, self.config.latent_dim, *reversed(self.config.hidden_layers), self.input_dim]
        epochs_run = len(self.history.get("loss", []))
        return {
            "framework": "TensorFlow / Keras",
            "trained_on": self.device_used,
            "device_choice": self.device_reason,
            "architecture": " -> ".join(str(u) for u in layers),
            "layer_units": layers,
            "activation": self.config.activation,
            "output_activation": "linear",
            "dropout": self.config.dropout,
            "l2": self.config.l2,
            "optimizer": f"Adam(lr={self.config.learning_rate})",
            "loss": "mean squared error",
            "batch_size": self.config.batch_size,
            "max_epochs": self.config.epochs,
            "epochs_run": epochs_run,
            "early_stopping_patience": self.config.patience,
            "final_train_loss": self.history["loss"][-1] if self.history.get("loss") else None,
            "final_val_loss": self.history["val_loss"][-1] if self.history.get("val_loss") else None,
            "parameters": int(self.model.count_params()) if self.model is not None else None,
            "trained_on_normal_only": self.config.train_on_normal_only,
            "score": ("mean squared reconstruction error per record, each feature divided by its mean training error"
                      if getattr(self.config, "error_weighting", "uniform") == "standardized"
                      else "mean squared reconstruction error per record"),
            "error_weighting": getattr(self.config, "error_weighting", "uniform"),
            "input_noise_std": getattr(self.config, "noise_std", 0.0),
            "loss_history": {k: [round(v, 6) for v in vals] for k, vals in self.history.items()},
        }
