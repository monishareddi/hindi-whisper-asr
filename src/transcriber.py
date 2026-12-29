"""Turn 16 kHz audio into Hindi text with the fine-tuned model.

Two back-ends so they can be compared:
- TorchTranscriber: the normal Hugging Face / PyTorch model (float32 on CPU)
- CT2Transcriber:   the same model converted to CTranslate2, optionally with int8 weights
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HF_DIR = ROOT / "models" / "whisper-small-hi"            # from step 2
SR = 16000
MAX_TOKENS = 225


def ct2_dir(quantization):
    return ROOT / "models" / f"whisper-small-hi-ct2-{quantization}"


class CT2Transcriber:
    def __init__(self, model_dir=None, hf_dir=HF_DIR, compute_type="int8", threads=0):
        import ctranslate2
        from transformers import WhisperProcessor

        self._ct2 = ctranslate2
        model_dir = model_dir or ct2_dir(compute_type)
        self.model = ctranslate2.models.Whisper(str(model_dir), device="cpu",
                                                compute_type=compute_type, intra_threads=threads)
        self.processor = WhisperProcessor.from_pretrained(hf_dir)
        # tell the decoder: start, Hindi, transcribe (not translate), no timestamps
        self.prompt = ["<|startoftranscript|>", "<|hi|>", "<|transcribe|>", "<|notimestamps|>"]

    def transcribe(self, audios):
        feats = self.processor.feature_extractor(audios, sampling_rate=SR, return_tensors="np").input_features
        feats = self._ct2.StorageView.from_array(np.ascontiguousarray(feats, dtype=np.float32))
        # CTranslate2 keeps half of max_length for the prompt (like OpenAI's Whisper), so 448 gives
        # ~224 output tokens, the same budget as max_new_tokens=225 in PyTorch. With 225 it stopped
        # long Hindi sentences at 112 tokens (Hindi needs ~1 token per character).
        results = self.model.generate(feats, [self.prompt] * len(audios), beam_size=1, max_length=2 * MAX_TOKENS - 2)
        return [self.processor.tokenizer.decode(r.sequences_ids[0], skip_special_tokens=True).strip()
                for r in results]


class TorchTranscriber:
    def __init__(self, hf_dir=HF_DIR, threads=0):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        from transformers.utils import logging
        logging.set_verbosity_error()            # hides the repeated max_new_tokens / max_length warning
        if threads:
            torch.set_num_threads(threads)
        self._torch = torch
        self.processor = WhisperProcessor.from_pretrained(hf_dir)
        self.model = WhisperForConditionalGeneration.from_pretrained(hf_dir, dtype=torch.float32).eval()

    def transcribe(self, audios):
        feats = self.processor.feature_extractor(audios, sampling_rate=SR, return_tensors="pt").input_features
        with self._torch.no_grad():
            ids = self.model.generate(input_features=feats, language="hi", task="transcribe",
                                      max_new_tokens=MAX_TOKENS)
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]


def convert(quantization="int8"):
    """Convert the Hugging Face model to CTranslate2 (int8 or float32 weights)."""
    from ctranslate2.converters import TransformersConverter

    out = ct2_dir(quantization)
    if not (out / "model.bin").exists():
        print(f"converting to CTranslate2 ({quantization}) -> {out.relative_to(ROOT)}")
        TransformersConverter(str(HF_DIR)).convert(str(out), quantization=quantization, force=True)
    return out


if __name__ == "__main__":
    for q in ("int8", "float32"):
        convert(q)
