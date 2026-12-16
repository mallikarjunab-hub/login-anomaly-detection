"""Training-device choice for the autoencoder (app/ml/autoencoder.py)."""
import pytest

from app.config import AutoencoderConfig
from app.ml import autoencoder as ae_mod
from app.ml.autoencoder import GPU_MIN_WEIGHTS, AutoencoderDetector, DeviceUnavailableError, dense_weights


def test_dense_weights_counts_kernels_and_biases():
    # 34 -> 32 -> 16 -> 6 -> 16 -> 32 -> 34
    assert dense_weights(34, [32, 16], 6) == 34 * 32 + 32 + 32 * 16 + 16 + 16 * 6 + 6 + 6 * 16 + 16 + 16 * 32 + 32 + 32 * 34 + 34


def _detector(device, hidden=(32, 16), latent=6):
    return AutoencoderDetector(AutoencoderConfig(device=device, hidden_layers=list(hidden), latent_dim=latent))


@pytest.fixture
def gpu(monkeypatch):
    def set_gpu(available: bool, metal: bool = False):
        monkeypatch.setattr(ae_mod, "gpu_available", lambda: available)
        monkeypatch.setattr(ae_mod, "gpu_is_metal", lambda: metal)
    return set_gpu


def test_auto_uses_the_cpu_for_small_networks_even_with_a_gpu(gpu):
    gpu(True)
    d = _detector("auto")
    assert d.choose_device(34) == "/CPU:0" and "below" in d.device_reason


def test_auto_uses_the_gpu_for_large_networks(gpu):
    gpu(True)
    d = _detector("auto", hidden=(2048, 1024), latent=64)
    assert dense_weights(34, [2048, 1024], 64) >= GPU_MIN_WEIGHTS
    assert d.choose_device(34) == "/GPU:0"


def test_forced_gpu_without_a_gpu_is_a_clear_error(gpu):
    gpu(False)
    with pytest.raises(DeviceUnavailableError, match="no GPU"):
        _detector("gpu").choose_device(34)


def test_apple_metal_is_never_used(gpu):
    gpu(True, metal=True)
    with pytest.raises(DeviceUnavailableError, match="Metal"):
        _detector("gpu").choose_device(34)
    d = _detector("auto", hidden=(2048, 1024), latent=64)
    assert d.choose_device(34) == "/CPU:0" and "Metal" in d.device_reason


def test_cpu_is_always_allowed(gpu):
    gpu(True)
    d = _detector("cpu", hidden=(2048, 1024), latent=64)
    assert d.choose_device(34) == "/CPU:0" and "as configured" in d.device_reason
