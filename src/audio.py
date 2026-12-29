"""Read uploaded audio and cut it into pieces Whisper can handle."""
import io

import numpy as np
import soundfile as sf
import soxr

SR = 16000
CHUNK_S = 30          # Whisper looks at 30 seconds at a time


class AudioError(ValueError):
    pass


def decode(data):
    """Audio file bytes (WAV, FLAC, OGG, MP3) -> float32 mono at 16 kHz."""
    if not data:
        raise AudioError("empty file")
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as e:
        raise AudioError("could not read the audio, use WAV, FLAC, OGG or MP3") from e
    wav = wav.mean(axis=1)                       # stereo -> mono
    if sr != SR:
        wav = soxr.resample(wav, sr, SR)
    return wav.astype(np.float32)


def chunks(wav, seconds=CHUNK_S):
    step = seconds * SR
    return [wav[i:i + step] for i in range(0, max(len(wav), 1), step)]
