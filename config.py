"""Central settings. Change SRC/TGT here (or pass --src/--tgt) to run another direction,
e.g. the bonus reverse direction tur_Latn -> nld_Latn."""
from pathlib import Path

SRC = "nld_Latn"      # Dutch
TGT = "tur_Latn"      # Turkish
PIVOT = "eng_Latn"    # English
MODEL = "facebook/nllb-200-distilled-600M"
NUM_BEAMS = 4
MAX_NEW_TOKENS = 256
SEED = 42

LANG_NAMES = {
    "nld_Latn": "Dutch", "tur_Latn": "Turkish", "eng_Latn": "English",
    "arb_Arab": "Arabic", "ind_Latn": "Indonesian", "deu_Latn": "German",
}


def direction_dir(src, tgt):
    return Path("outputs") / f"{src}-{tgt}"


def lang_name(code):
    return LANG_NAMES.get(code, code)
