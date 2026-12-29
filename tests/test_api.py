import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import create_app
from src.audio import SR


class FakeTranscriber:
    """Stands in for the real model so the tests run anywhere in seconds."""

    def __init__(self):
        self.calls = []

    def transcribe(self, audios):
        self.calls.append([len(a) for a in audios])
        return ["नमस्ते"] * len(audios)


def wav_bytes(seconds, sr=SR, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    tone = (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    data = np.stack([tone] * channels, axis=1) if channels > 1 else tone
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV")
    return buf.getvalue()


@pytest.fixture
def client():
    fake = FakeTranscriber()
    with TestClient(create_app(transcriber=fake)) as c:
        c.fake = fake
        yield c


def post(client, data, name="a.wav"):
    return client.post("/transcribe", files={"file": (name, data, "audio/wav")})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Hindi speech to text" in r.text


def test_transcribe(client):
    r = post(client, wav_bytes(3))
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "नमस्ते"
    assert body["duration_s"] == 3.0
    assert body["processing_s"] >= 0


def test_resamples_stereo_44k_to_16k_mono(client):
    post(client, wav_bytes(2, sr=44100, channels=2))
    assert client.fake.calls[-1] == [2 * SR]


def test_long_audio_is_split_into_30s_chunks(client):
    r = post(client, wav_bytes(65))
    assert client.fake.calls[-1] == [30 * SR, 30 * SR, 5 * SR]
    assert r.json()["text"] == "नमस्ते नमस्ते नमस्ते"


def test_empty_file(client):
    assert post(client, b"").status_code == 400


def test_not_audio(client):
    r = post(client, b"this is not audio", name="a.txt")
    assert r.status_code == 400 and "could not read" in r.json()["detail"]


def test_too_long(client):
    assert post(client, wav_bytes(301, sr=8000)).status_code == 413
