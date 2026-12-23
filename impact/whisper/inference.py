"""
Whisper-small inference on facebook/multilingual_librispeech (test split)
Languages: Dutch, French, Spanish, German, Italian

Outputs one JSON per language + a combined results JSON.
Run:
    python infer_mls_whisper.py
"""

import io
import re
import json
import torch
import numpy as np
import soundfile as sf
from tqdm import tqdm
from itertools import islice
from datasets import load_dataset
from datasets.features import Audio as AudioFeature
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# =========================================================
# CONFIG
# =========================================================

MODEL_ID    = "/mount/arbeitsdaten/studenten4/shahidmm/SLT/impact/whisper-large-v3"
tokenzier   = "/mount/arbeitsdaten/studenten4/shahidmm/SLT/impact/whisper-large-v3"
processor  = "/mount/arbeitsdaten/studenten4/shahidmm/SLT/impact/whisper-large-v3"
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16000
BATCH_SIZE  = 4

# MLS language names → Whisper language codes
LANGUAGES = {
    "bengali":   "bn",
   
}

OUTPUT_JSON = "whisper_results.json"

# =========================================================
# TEXT NORMALIZATION (applied to reference transcripts only)
# =========================================================

# Characters to remove
REMOVE_CHARS = ':.,"-_/;\\'
_TRANS_TABLE = str.maketrans('', '', REMOVE_CHARS)


def normalize_transcript(text: str) -> str:
    """Lowercase, strip punctuation, and collapse repeated whitespace."""
    #text = text.lower()
    #text = text.translate(_TRANS_TABLE)
    text = re.sub(r"\s{2,}", " ", text)  # Replace 2+ whitespace chars with a single space
    return text.strip()

# =========================================================
# LOAD MODEL
# =========================================================

print(f"Loading model: {MODEL_ID} ...")
processor = WhisperProcessor.from_pretrained(processor)
model     = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
model.to(DEVICE)
model.eval()
print(f"Running on: {DEVICE}\n")

# =========================================================
# AUDIO DECODING (manual — bypasses torchcodec entirely)
# =========================================================

def decode_audio(item: dict) -> np.ndarray:
    """
    Decode audio from a raw MLS item without using datasets' Audio decoder.
    MLS stores audio bytes under item["audio"]["bytes"] when decode=False.
    Falls back to torchaudio if soundfile can't handle the format.
    """
    audio_bytes = item["audio_filepath"]["bytes"]
    try:
        audio_array, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    except Exception:
        # fallback: torchaudio (works independently of torchcodec)
        import torchaudio
        waveform, sr = torchaudio.load(io.BytesIO(audio_bytes))
        audio_array  = waveform.squeeze().numpy()

    # Resample if needed
    if sr != SAMPLE_RATE:
        import torchaudio
        waveform  = torch.tensor(audio_array).unsqueeze(0)
        resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
        audio_array = resampler(waveform).squeeze().numpy()

    return audio_array.astype(np.float32)

# =========================================================
# HELPERS
# =========================================================

def get_forced_decoder_ids(language_code: str):
    return processor.get_decoder_prompt_ids( language=language_code)


def iter_batches(iterable_ds, batch_size: int):
    """Yield successive batches from a streaming IterableDataset."""
    iterator = iter(iterable_ds)
    while True:
        batch = list(islice(iterator, batch_size))
        if not batch:
            break
        yield batch


def run_inference_on_dataset(ds, language_code: str):
    forced_decoder_ids = processor.get_decoder_prompt_ids(
    language="bengali",
    task="transcribe"
    )
    results = []

    for batch in tqdm(iter_batches(ds, BATCH_SIZE), desc="  Inferencing"):

        audios = []
        for item in batch:
            audios.append(decode_audio(item))

        inputs = processor(
            audios,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            max_length=480000,   # → 3000 mel frames (30 s)
            truncation=True,
        ).to(DEVICE)

        with torch.no_grad():
            predicted_ids = model.generate(
                inputs.input_features,
                forced_decoder_ids=forced_decoder_ids,
                max_new_tokens=444,
            )

        transcriptions = processor.tokenizer.batch_decode(
            predicted_ids,
            skip_special_tokens=True,
        )

        for i, item in enumerate(batch):
            reference = item["normalized"]
            if isinstance(reference, str):
                reference = normalize_transcript(reference)

            results.append({
                #"id":               item["id"],
                "language":         language_code,
                "reference":        reference,
                "model_prediction": transcriptions[i].strip(),
            })

    return results

# =========================================================
# MAIN
# =========================================================

all_results = {}

for lang_name, lang_code in LANGUAGES.items():
    print(f"\n{'='*60}")
    print(f"  Language : {lang_name.upper()} ({lang_code})")
    print(f"{'='*60}")

    print(f"  Loading XKaab/ASR-Bengali_6hrs [{lang_name}] valid (streaming, decode=False) ...")
    ds = load_dataset(
        "XKaab/ASR-Bengali_6hrs",
        split="valid",
        streaming=True,
    ).cast_column(
        # Disable datasets' audio decoder — we decode manually with soundfile
        "audio_filepath", AudioFeature(decode=False)
    )

    ds = ds.take(1300)  # Limit to 100 samples for quick testing; remove for full evaluation

    results = run_inference_on_dataset(ds, lang_code)
    all_results[lang_name] = results

    lang_output = f"mls_whisper_{lang_name}.json"
    with open(lang_output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  Saved → {lang_output}  ({len(results)} samples)")

    print(f"\n  --- Sanity check (first 3 samples) ---")
    for s in results[:3]:
        #print(f"  ID        : {s['id']}")
        print(f"  Reference : {s['reference'][:120]}")
        print(f"  Prediction: {s['model_prediction'][:1120]}")
        print(f"  {'-'*50}")

# =========================================================
# SAVE COMBINED JSON
# =========================================================

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print(f"\n{'='*60}")
print(f"All done.  Combined results → {OUTPUT_JSON}")
print(f"{'='*60}")