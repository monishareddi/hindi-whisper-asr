# Hindi Speech Recognition: Fine-tuning Whisper

I fine-tuned OpenAI's Whisper (small) on Hindi speech with LoRA, quantized it to INT8 so it runs faster
than real time on a laptop CPU, and served it as a small web app where you speak Hindi and get text.

## Results

Word error rate (WER) and character error rate (CER), lower is better. All scores use Indic text
normalisation (explained below).

| Test set | Whisper-small | + LoRA fine-tuning |
|---|---|---|
| Kathbath Hindi (1,000 clips) | 71.9% WER / 36.1% CER | **23.9% WER / 8.2% CER** |
| FLEURS Hindi (417 clips, different dataset, never seen in training) | 66.1% WER / 33.4% CER | **28.7% WER / 12.6% CER** |

![WER before and after](reports/figures/wer_comparison.png)

What I found:
- Fine-tuning removed two thirds of the word errors on Kathbath and more than half on FLEURS, which has
  different speakers and Wikipedia-style sentences, so the model got better at Hindi, not just at Kathbath.
- 95.5% of the Kathbath test clips improved (1.4% got worse). The base model got stuck repeating itself on
  40 of 1,000 clips; after fine-tuning that happened on none. Perfect transcriptions went from 0% to 13.9%.
- Most errors left are grammar (है/हैं, की/के) or spelling variants that are both valid Hindi
  (गाँव/गांव, लिये/लिए). On FLEURS, sentences with numbers score worse partly because the model writes
  numbers as words ("छह तीस" where the reference has "06:30").
- Only 13M of 255M parameters (5.1%) were trained, on one free Kaggle T4 GPU.

### Why Indic normalisation
Before scoring, both texts are cleaned (punctuation, spacing). Whisper's built-in normaliser is made for
English and strips Hindi vowel signs (`हमने उस उम्मीदवार को चुना` becomes `हमन उस उम म दव र क च न`). That hides
spelling mistakes: with it, the base model scores 49.0% WER instead of 71.9%. I use the Indic NLP
library's normaliser instead.

## Running it on a CPU

Benchmarked on 100 FLEURS clips on my laptop (Intel i7-11th gen, 16 GB RAM, no GPU).

| | Size on disk | Speed (x real time) | Latency per clip | RAM | WER |
|---|---|---|---|---|---|
| PyTorch (fp16 weights) | 484 MB | 0.38x | 15.3 s | n/a | 29.0% |
| CTranslate2 fp32 | 967 MB | 1.08x | 10.7 s | 1.5 GB | 29.0% |
| **CTranslate2 int8** | **245 MB** | **2.17x** | **5.4 s** | **350 MB** | **28.4%** |

![CPU benchmark](reports/figures/benchmark.png)

INT8 quantization made the model 5.7x faster than PyTorch and 4x smaller than fp32, with no loss in
accuracy. (PyTorch RAM isn't shown because Windows trimmed the process memory during the measurement.)

A bug I ran into: CTranslate2 counts its length limit differently from Hugging Face (half of it is kept
for the prompt), so my first run cut long sentences off at 112 tokens and WER came out as 42%. Hindi
needs roughly one token per character in Whisper's tokenizer, so long sentences hit the limit fast.
After fixing the limit, WER was back to 28.4%.

## Approach
1. **Baseline**: whisper-small on Kathbath Hindi (AI4Bharat), scored with Indic normalisation.
2. **Fine-tuning**: LoRA (r=32) on the attention and feed-forward layers, 22,444 training clips, 1 epoch
   (1,403 steps). A short comparison picked learning rate 1e-3 over 1e-4 (25.1% vs 30.7% validation WER
   after 200 steps). fp16, gradient checkpointing and gradient accumulation to fit in a T4's memory.
   Validation WER at the end: 15.3%.
3. **Evaluation**: the same 1,000 Kathbath test clips as the baseline, plus Google's FLEURS Hindi test set.
4. **Optimisation**: converted to CTranslate2 (fp32 and int8) and benchmarked on CPU.
5. **App**: FastAPI service with a page that records from the mic. Audio longer than 30 s is split into
   chunks. The tests use a fake model so CI doesn't need the weights, and the Docker image has no PyTorch.

## Running it

Training and evaluation ran on Kaggle (`notebooks/`, GPU T4). Everything else runs locally.

```bash
python -m venv .venv
.venv\Scripts\activate             # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Put the fine-tuned model (output of notebook 02) in `models/whisper-small-hi/`, then:

```bash
python -m src.transcriber          # convert to CTranslate2 (int8 + fp32)
python -m src.benchmark --n 100    # CPU benchmark
python -m src.report               # results table, charts, error analysis
pytest -q
uvicorn app.main:app --reload      # open http://localhost:8000
```

With Docker (the model folder is mounted, not copied into the image):
```bash
docker build -t hindi-asr .
docker run -p 8000:8000 -v ${PWD}/models:/app/models hindi-asr
```

API: `POST /transcribe` with an audio file (WAV, FLAC or OGG, up to 5 minutes) returns
`{"text", "duration_s", "processing_s", "x_realtime"}`.

## Structure
```
whisper_asr/
├── app/
│   ├── main.py              FastAPI app (/, /health, /transcribe)
│   └── static/index.html    record-from-mic page
├── notebooks/
│   ├── 01_data_and_baseline_kaggle.ipynb
│   ├── 02_finetune_lora_kaggle.ipynb
│   └── 03_evaluate_fleurs_kaggle.ipynb
├── reports/                 results, predictions, figures
├── src/
│   ├── text_norm.py         Hindi normalisation + WER/CER
│   ├── report.py            results table, chart, error analysis
│   ├── transcriber.py       PyTorch and CTranslate2 transcribers, model conversion
│   ├── benchmark.py         CPU benchmark
│   └── audio.py             decoding, resampling, 30 s chunks
├── tests/
├── Dockerfile
└── requirements.txt / requirements-app.txt
```

## Limitations and next steps
- Names and places are the weakest part. When I tested the app, "Visakhapatnam" came out as
  "विशा का पटनम". More varied training data or biasing the model towards a list of expected names would help.
- Numbers come out as words; an inverse text normalisation step would turn "सत्तर" into "70".
- Trained on part of Kathbath for one epoch. More data and epochs would likely help.
- Only read speech was used; noisy or conversational audio would need other data.

## Data and references
- [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath), AI4Bharat
- [FLEURS](https://huggingface.co/datasets/google/fleurs), Google
- Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper), 2022
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021
