"""Combine baseline / fine-tuned / FLEURS results into one table, a chart and an error summary.

python -m src.report
"""
from collections import Counter
from pathlib import Path

import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.text_norm import normalize_hi

REPORTS = Path(__file__).resolve().parents[1] / "reports"
FIGS = REPORTS / "figures"
BASE, TUNED = "whisper-small (no fine-tuning)", "whisper-small + LoRA (Kathbath hi)"


def results_table():
    parts = [pd.read_csv(REPORTS / "baseline_results.csv"), pd.read_csv(REPORTS / "finetune_results.csv")]
    if (REPORTS / "fleurs_results.csv").exists():
        parts.append(pd.read_csv(REPORTS / "fleurs_results.csv"))
    df = pd.concat(parts, ignore_index=True)
    df = df[df["normalisation"] == "indic"][["model", "test_set", "WER", "CER", "n"]]
    df.to_csv(REPORTS / "results.csv", index=False)
    return df


def wer_chart(df):
    pivot = df.pivot(index="test_set", columns="model", values="WER")[[BASE, TUNED]]
    ax = (pivot * 100).plot.bar(figsize=(7, 4.5), color=["#bdc3c7", "#c0392b"], rot=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=9)
    ax.set_ylabel("word error rate (%)"); ax.set_xlabel("")
    ax.set_title("Hindi WER before and after LoRA fine-tuning (lower is better)")
    ax.legend(["whisper-small", "whisper-small + LoRA"])
    plt.tight_layout(); plt.savefig(FIGS / "wer_comparison.png", dpi=120); plt.close()


def clip_stats(refs, hyps):
    r = [normalize_hi(x) for x in refs]
    h = [normalize_hi(x) for x in hyps]
    per_clip = pd.Series([jiwer.wer(a, b) if a else None for a, b in zip(r, h)])
    loops = sum(max([t.split().count(w) for w in set(t.split())] or [0]) >= 5 for t in h)
    return per_clip, loops


def error_summary():
    b = pd.read_csv(REPORTS / "baseline_predictions.csv").fillna("")
    f = pd.read_csv(REPORTS / "finetune_predictions.csv").fillna("")
    assert (b["reference"].values == f["reference"].values).all(), "test clips don't match"

    rows = {}
    for name, d in [("baseline", b), ("fine-tuned", f)]:
        per_clip, loops = clip_stats(d["reference"], d["prediction"])
        rows[name] = {"perfect clips": (per_clip == 0).mean(), "clips with WER > 100%": int((per_clip > 1).sum()),
                      "repetition loops": loops}
        rows[name]["_per_clip"] = per_clip
    summary = pd.DataFrame({k: {m: v for m, v in r.items() if m != "_per_clip"} for k, r in rows.items()})
    diff = rows["fine-tuned"]["_per_clip"] - rows["baseline"]["_per_clip"]
    summary.loc["clips improved", "fine-tuned"] = (diff < 0).mean()
    summary.loc["clips worse", "fine-tuned"] = (diff > 0).mean()
    summary.to_csv(REPORTS / "error_summary.csv")

    # which words does the fine-tuned model still confuse?
    subs = Counter()
    for ref, hyp in zip(f["reference"], f["prediction"]):
        out = jiwer.process_words(normalize_hi(ref), normalize_hi(hyp))
        for a in out.alignments[0]:
            if a.type == "substitute":
                for i, j in zip(range(a.ref_start_idx, a.ref_end_idx), range(a.hyp_start_idx, a.hyp_end_idx)):
                    subs[(out.references[0][i], out.hypotheses[0][j])] += 1
    top = pd.DataFrame([{"reference": r, "predicted": p, "count": n} for (r, p), n in subs.most_common(20)])
    top.to_csv(REPORTS / "top_substitutions.csv", index=False)
    return summary, top


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    df = results_table()
    print(df.to_string(index=False), "\n")
    wer_chart(df)
    summary, top = error_summary()
    print(summary.round(3).to_string(), "\n")
    print("most common remaining word confusions (fine-tuned, Kathbath):")
    print(top.head(10).to_string(index=False))
    print("\nSaved: reports/results.csv, error_summary.csv, top_substitutions.csv, figures/wer_comparison.png")
