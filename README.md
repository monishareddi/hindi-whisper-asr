# Hindi Speech Recognition: Fine-tuning Whisper

Fine-tuning OpenAI's Whisper (small) on Hindi speech with LoRA, then quantizing it and serving
real-time transcription.

Data: [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) (AI4Bharat), Hindi subset.
WER/CER use Indic normalisation, since Whisper's default normaliser strips Hindi vowel signs.

Work in progress.
