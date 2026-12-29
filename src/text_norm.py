"""Hindi text normalisation and WER/CER.

Whisper's built-in normaliser strips Hindi vowel signs (matras), e.g.
"हमने उस उम्मीदवार को चुना।" -> "हमन उस उम म दव र क च न", which makes WER meaningless.
So we normalise with the Indic NLP library instead.
"""
import re
import unicodedata

import jiwer
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

_hi = IndicNormalizerFactory().get_normalizer("hi")


def normalize_hi(text):
    text = _hi.normalize(str(text))
    # drop punctuation (including the danda "।" and "॥"), keep letters, vowel signs and digits
    text = "".join(" " if unicodedata.category(ch).startswith("P") or ch in "।॥" else ch for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def wer_cer(refs, hyps):
    refs = [normalize_hi(r) for r in refs]
    hyps = [normalize_hi(h) for h in hyps]
    keep = [i for i, r in enumerate(refs) if r]          # empty references can't be scored
    refs, hyps = [refs[i] for i in keep], [hyps[i] for i in keep]
    return jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)
