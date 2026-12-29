"""Runs the real int8 model on a short clip. Skipped when the model isn't there (e.g. on GitHub CI)."""
import numpy as np
import pytest

from src.transcriber import HF_DIR, ct2_dir

needs_model = pytest.mark.skipif(not (ct2_dir("int8") / "model.bin").exists() or not HF_DIR.exists(),
                                 reason="fine-tuned model not available")


@needs_model
def test_real_model_returns_text_for_each_clip():
    from src.transcriber import CT2Transcriber

    model = CT2Transcriber(compute_type="int8")
    silence = np.zeros(16000, dtype=np.float32)
    tone = (0.1 * np.sin(2 * np.pi * 220 * np.arange(32000) / 16000)).astype(np.float32)
    out = model.transcribe([silence, tone])
    assert len(out) == 2 and all(isinstance(t, str) for t in out)
