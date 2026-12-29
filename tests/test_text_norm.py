from src.text_norm import normalize_hi, wer_cer


def test_keeps_vowel_signs():
    assert normalize_hi("हमने उस उम्मीदवार को चुना।") == "हमने उस उम्मीदवार को चुना"


def test_removes_punctuation_and_spaces():
    assert normalize_hi("  नमस्ते,   दुनिया! ") == "नमस्ते दुनिया"


def test_wer_cer():
    wer, cer = wer_cer(["मेरा नाम राम है"], ["मेरा नाम श्याम है"])
    assert wer == 0.25
    assert 0 < cer < 0.25


def test_perfect_match_after_normalisation():
    assert wer_cer(["नमस्ते।"], ["नमस्ते"]) == (0.0, 0.0)
