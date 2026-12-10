"""Slide 1 demo: same Dutch sentence, only the forced target tag changes."""
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import MODEL
from utils import env_info

SENTENCES = ["Het regent vandaag heel hard in Amsterdam.", "Kunt u mij vertellen waar het station is?"]
TARGETS = ["tur_Latn", "eng_Latn", "deu_Latn"]

device = env_info()["device"]
tokenizer = AutoTokenizer.from_pretrained(MODEL, src_lang="nld_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(device).eval()
for sent in SENTENCES:
    print(f"\nnld_Latn: {sent}")
    inputs = tokenizer(sent, return_tensors="pt").to(device)
    for tgt in TARGETS:
        out = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt),
                             max_new_tokens=128, num_beams=4)
        print(f"  -> {tgt}: {tokenizer.batch_decode(out, skip_special_tokens=True)[0]}")
