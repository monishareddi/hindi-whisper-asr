"""Compare PyTorch vs CTranslate2 (float32 / int8) on CPU: size, speed, RAM and WER.

python -m src.transcriber          # once: converts the model (int8 + float32)
python -m src.benchmark --n 100    # ~1.5 h on a laptop CPU (PyTorch is the slow part)
python -m src.benchmark --n 100 --skip-torch   # re-run only the CTranslate2 parts
"""
import argparse
import io
import time

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

from src.text_norm import wer_cer
from src.transcriber import HF_DIR, ROOT, SR, CT2Transcriber, TorchTranscriber, convert, ct2_dir

REPORTS = ROOT / "reports"


def fleurs_clips(n):
    path = hf_hub_download("google/fleurs", "hi_in/test/0000.parquet", repo_type="dataset",
                           revision="refs/convert/parquet")
    t = pq.read_table(path, columns=["audio", "raw_transcription"]).to_pandas()
    audio, text = [], []
    for a, txt in zip(t["audio"], t["raw_transcription"]):
        wav, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        wav = wav.mean(1) if wav.ndim > 1 else wav
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR) if sr != SR else wav
        if len(wav) <= 30 * SR and str(txt).strip():
            audio.append(wav); text.append(txt)
    idx = np.random.default_rng(0).permutation(len(audio))[:n]
    return [audio[i] for i in idx], [text[i] for i in idx]


def folder_mb(path, pattern="*"):
    return sum(f.stat().st_size for f in path.glob(pattern) if f.is_file()) / 1e6


def run(name, make, audio, text, size_mb):
    proc = psutil.Process()
    ram_before = proc.memory_info().rss
    t0 = time.time()
    model = make()
    load_s = time.time() - t0
    # memory taken by the loaded model, measured right after loading (later the OS may move
    # memory out of RAM, which made the old "after minus before" number negative)
    ram_model = max(proc.memory_info().rss - ram_before, 0)

    model.transcribe([audio[0]])                      # warm-up, not timed
    hyps, latencies = [], []
    for k, wav in enumerate(audio, 1):                # one clip at a time, like a live app
        t0 = time.time()
        hyps += model.transcribe([wav])
        latencies.append(time.time() - t0)
        if k % 10 == 0 or k == len(audio):
            print(f"  {name}: {k}/{len(audio)} clips, {sum(latencies) / 60:.1f} min")
    audio_s = sum(len(w) for w in audio) / SR
    wer, cer = wer_cer(text, hyps)
    row = {"model": name, "size_MB": round(size_mb), "load_s": round(load_s, 1),
           "ram_MB": round(ram_model / 1e6),
           "x_realtime": round(audio_s / sum(latencies), 2),
           "latency_per_clip_s": round(float(np.median(latencies)), 2),
           "WER": round(wer, 4), "CER": round(cer, 4), "n": len(audio)}
    print(row)
    del model
    return row, hyps


def chart(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ["#bdc3c7", "#7f8c8d", "#c0392b"][: len(df)]
    for ax, col, title in zip(axes, ["size_MB", "x_realtime", "WER"],
                              ["Size on disk (MB)", "Speed (x real time, higher = faster)", "WER on FLEURS sample"]):
        ax.bar(df["model"], df[col], color=colors)
        for i, v in enumerate(df[col]):
            ax.text(i, v, f"{v:.0%}" if col == "WER" else f"{v:g}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title); ax.tick_params(axis="x", labelrotation=15)
    plt.suptitle("Fine-tuned whisper-small on a laptop CPU", fontweight="bold")
    plt.tight_layout(); plt.savefig(REPORTS / "figures" / "benchmark.png", dpi=120); plt.close()


def main(n, threads, skip_torch=False):
    for q in ("float32", "int8"):
        convert(q)
    audio, text = fleurs_clips(n)
    print(f"{len(audio)} FLEURS clips, {sum(len(w) for w in audio) / SR / 60:.1f} min of audio")

    variants = [
        ("PyTorch", lambda: TorchTranscriber(threads=threads), folder_mb(HF_DIR, "*.safetensors")),
        ("CTranslate2 fp32", lambda: CT2Transcriber(compute_type="float32", threads=threads),
         folder_mb(ct2_dir("float32"), "model.bin")),
        ("CTranslate2 int8", lambda: CT2Transcriber(compute_type="int8", threads=threads),
         folder_mb(ct2_dir("int8"), "model.bin")),
    ]
    rows, preds = [], {"reference": text}
    if skip_torch:
        # reuse the PyTorch results from the last run (it's the slow one); same clips, same order
        old = pd.read_csv(REPORTS / "benchmark.csv")
        old_preds = pd.read_csv(REPORTS / "benchmark_predictions.csv").fillna("")
        assert list(old_preds["reference"]) == text, "different clips than last run - run without --skip-torch"
        rows.append(old[old["model"] == "PyTorch"].iloc[0].to_dict())
        preds["PyTorch"] = list(old_preds["PyTorch"])
        variants = variants[1:]
    for name, make, size in variants:
        row, hyps = run(name, make, audio, text, size)
        rows.append(row); preds[name] = hyps

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "benchmark.csv", index=False)
    pd.DataFrame(preds).to_csv(REPORTS / "benchmark_predictions.csv", index=False)
    chart(df)
    print("\n" + df.to_string(index=False))
    print("\nSaved reports/benchmark.csv and reports/figures/benchmark.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100, help="number of FLEURS clips")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all)")
    p.add_argument("--skip-torch", action="store_true", help="reuse PyTorch results from the last run")
    a = p.parse_args()
    main(a.n, a.threads, a.skip_torch)
