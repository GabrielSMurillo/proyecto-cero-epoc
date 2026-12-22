import io
import math
import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from api import app, predictor

client = TestClient(app)


def _make_synthetic_wav_bytes(
    duration_sec: float = 1.0,
    sample_rate: int = 44100,
    frequency_hz: float = 440.0,
) -> bytes:
    """Generate a valid in-memory 16-bit mono PCM WAV sine wave for smoke testing."""
    num_samples = int(duration_sec * sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            sample = int(16000 * math.sin(2.0 * math.pi * frequency_hz * i / sample_rate))
            frames.extend(struct.pack("<h", sample))
        wav_file.writeframes(bytes(frames))
    return buffer.getvalue()


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["model_loaded"] is True
    assert "COPD" in payload["classes"]


def test_predict_synthetic_wav():
    wav_bytes = _make_synthetic_wav_bytes()
    response = client.post(
        "/predict",
        files={"audio_file": ("synthetic_lung.wav", wav_bytes, "audio/wav")},
    )
    assert response.status_code == 200
    payload = response.json()
    valid_classes = {str(c) for c in predictor.label_encoder.classes_}
    assert payload["predicted_class"] in valid_classes
    confidence = float(payload["confidence"])
    assert 0.0 <= confidence <= 1.0

    temp_dir = Path("temp_audio")
    if temp_dir.exists():
        assert list(temp_dir.glob("*.wav")) == []


def test_predict_sanitizes_path_traversal_filename():
    wav_bytes = _make_synthetic_wav_bytes(duration_sec=0.5)
    escaped_target = Path("evil.wav")
    parent_escaped = Path("..") / "evil.wav"

    response = client.post(
        "/predict",
        files={"audio_file": ("../../evil.wav", wav_bytes, "audio/wav")},
    )
    assert response.status_code == 200
    assert not escaped_target.exists()
    assert not parent_escaped.exists()

    temp_dir = Path("temp_audio")
    if temp_dir.exists():
        assert list(temp_dir.glob("*evil.wav")) == []
