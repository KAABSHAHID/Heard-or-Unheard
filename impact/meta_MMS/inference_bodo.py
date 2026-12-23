"""
Meta MMS (facebook/mms-1b-all) inference on XKaab/ASR-Dogri_*hrs.

Dogri (dgo) has no native MMS adapter -> use the Hindi (hin) adapter as proxy
(Indo-Aryan, Devanagari), matching the Bodo setup.

- Uses ONE-THIRD of the dataset (len // 3, first slice).
- Reads audio WITHOUT the datasets Python decoder by using the Arrow formatter
  (with_format("arrow")) -> raw pyarrow.Table -> {bytes,path} struct OR path str
  -> soundfile. This never imports torchcodec, so a broken FFmpeg env is irrelevant.
- CTC decoding (argmax over logits -> batch_decode).
- Computes overall + per-sample WER and CER.
- Saves predictions to CSV.

Run:
    pip install jiwer soundfile scipy    # if not already present
    python infer_mms_dogri.py
"""

import io
import re
import math
import torch
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm
from datasets import load_dataset
from transformers import Wav2Vec2ForCTC, AutoProcessor
import jiwer

# =========================================================
# CONFIG
# =========================================================

MODEL_ID    = "facebook/mms-1b-all"
DATASET_ID  = "XKaab/ASR-Bodo_5hrs"   # <-- SET to your exact Bodo repo (check hours suffix)
SPLIT       = "valid"          # <-- change if your dataset uses "test"/"validation"
TARGET_LANG = "hin"            # Hindi adapter as proxy for Bodo ( bod has no MMS adapter)
SAMPLE_RATE = 16000
BATCH_SIZE  = 4                # MMS-1b is large; bump up if you have VRAM headroom
USE_FRACTION = 1 / 3           # use total_len // 3 samples

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16 = False               # set True on GPU for speed (argmax is unaffected)

AUDIO_COLUMN     = "audio_filepath"
REFERENCE_COLUMN = "normalized"        # None = auto-detect from common column names
NORMALIZE_TEXT   = True        # strip punctuation + collapse spaces before scoring

OUTPUT_CSV = "mms_bodo_predictions.csv"

# =========================================================
# LOAD MODEL + PROCESSOR (Hindi adapter — proxy for Bodo)
# =========================================================

print(f"Loading processor + model: {MODEL_ID} ...")
processor = AutoProcessor.from_pretrained(MODEL_ID)
model     = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)

# Order matters: set the tokenizer target language, THEN load the matching adapter.
processor.tokenizer.set_target_lang(TARGET_LANG)
model.load_adapter(TARGET_LANG)

model.to(DEVICE)
if USE_FP16 and DEVICE == "cuda":
    model.half()
model.eval()
print(f"Running on: {DEVICE}  (target_lang={TARGET_LANG})\n")

# =========================================================
# AUDIO DECODING (manual — never touches torchcodec)
# =========================================================

def _resample(arr: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample with scipy (preferred), else torchaudio, else fail loudly."""
    if orig_sr == target_sr:
        return arr
    try:
        from scipy.signal import resample_poly
        g = math.gcd(orig_sr, target_sr)
        return resample_poly(arr, target_sr // g, orig_sr // g).astype(np.float32)
    except Exception:
        pass
    try:
        import torchaudio
        wav = torch.tensor(arr).unsqueeze(0)
        out = torchaudio.transforms.Resample(orig_sr, target_sr)(wav)
        return out.squeeze().numpy().astype(np.float32)
    except Exception as e:
        raise RuntimeError(
            f"Audio at {orig_sr} Hz needs resampling to {target_sr} Hz but no backend "
            f"is available ({e}). Pre-resample the dataset to 16 kHz."
        )


def decode_audio(audio) -> np.ndarray:
    """
    Decode one audio entry. Handles both forms:
      - HF Audio struct: {"bytes": <raw bytes> | None, "path": <str> | None}
      - plain filesystem path string (common when the column is 'audio_filepath')
    """
    if isinstance(audio, str):
        arr, sr = sf.read(audio, dtype="float32", always_2d=False)
    else:
        audio_bytes = audio.get("bytes")
        if audio_bytes is not None:
            arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        else:
            arr, sr = sf.read(audio["path"], dtype="float32", always_2d=False)

    if arr.ndim > 1:            # downmix to mono
        arr = arr.mean(axis=1)

    arr = _resample(arr, sr, SAMPLE_RATE)
    return arr.astype(np.float32)

# =========================================================
# TEXT NORMALIZATION (for fair WER/CER against CTC output)
# =========================================================

# MMS CTC output carries no punctuation, so strip it from both sides.
# Covers Devanagari (danda ।, double danda ॥, Devanagari digits) for Dogri/Bodo,
# plus Urdu/Arabic marks and ASCII so the script stays reusable across languages.
_PUNCT = set(
    "।॥०१२३४५६७८९"                    # Devanagari: danda, double danda, digits
    "۔،؛؟٪۰۱۲۳۴۵۶۷۸۹«»…“”‘’"          # Urdu / Arabic-Indic
    "\"'`.,!?;:()[]{}<>/\\|@#$%^&*_+=~-—–"  # ASCII
)

def normalize(text: str) -> str:
    text = str(text)
    if NORMALIZE_TEXT:
        text = "".join(ch if ch not in _PUNCT else " " for ch in text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_metric(fn, ref: str, hyp: str):
    """Per-sample metric that tolerates empty references."""
    if not ref.strip():
        return None
    try:
        return round(float(fn(ref, hyp)), 4)
    except Exception:
        return None

# =========================================================
# LOAD DATASET + take one-third  (Arrow format => no decoder)
# =========================================================

print(f"Loading {DATASET_ID} [{SPLIT}] ...")
ds = load_dataset(DATASET_ID, split=SPLIT)
print(f"Columns: {ds.column_names}")

# Resolve reference (transcript) column
if REFERENCE_COLUMN is not None:
    ref_col = REFERENCE_COLUMN
else:
    candidates = ["sentence", "text", "transcription", "transcript",
                  "normalized", "normalized_text", "target", "label"]
    ref_col = next((c for c in candidates if c in ds.column_names), None)
    if ref_col is None:
        raise ValueError(
            f"Could not auto-detect a transcript column in {ds.column_names}. "
            f"Set REFERENCE_COLUMN manually."
        )
print(f"Using transcript column: '{ref_col}'")

id_col = "id" if "id" in ds.column_names else None

n_total = len(ds)                              # metadata only, no decoding
n_use   = max(1, int(n_total * USE_FRACTION))  # == n_total // 3 for 1/3
ds = ds.select(range(n_use))

# Arrow formatter: slicing returns a raw pyarrow.Table and does NOT invoke the
# Python feature decoder (torchcodec). Audio column stays raw (struct or path str).
ds_arrow = ds.with_format("arrow")
print(f"Total samples: {n_total}  |  Using: {n_use}\n")

# =========================================================
# INFERENCE
# =========================================================

rows          = []
refs_norm_all = []
hyps_norm_all = []

for start in tqdm(range(0, n_use, BATCH_SIZE), desc="Inferencing"):
    table = ds_arrow[start:start + BATCH_SIZE]      # pyarrow.Table, no decoding

    audio_items = table.column(AUDIO_COLUMN).to_pylist()   # struct dicts OR path strs
    ref_texts   = table.column(ref_col).to_pylist()
    if id_col:
        ids = table.column(id_col).to_pylist()
    else:
        ids = list(range(start, start + len(ref_texts)))

    audios = [decode_audio(a) for a in audio_items]

    inputs = processor(
        audios,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    if USE_FP16 and DEVICE == "cuda":
        inputs["input_values"] = inputs["input_values"].half()

    with torch.no_grad():
        logits = model(**inputs).logits

    pred_ids = torch.argmax(logits, dim=-1)
    preds    = processor.batch_decode(pred_ids)

    for i in range(len(preds)):
        reference  = ref_texts[i]
        prediction = preds[i].strip()

        ref_n = normalize(reference)
        hyp_n = normalize(prediction)

        refs_norm_all.append(ref_n)
        hyps_norm_all.append(hyp_n)

        rows.append({
            "id":              ids[i],
            "reference":       reference,
            "prediction":      prediction,
            "reference_norm":  ref_n,
            "prediction_norm": hyp_n,
            "wer":             safe_metric(jiwer.wer, ref_n, hyp_n),
            "cer":             safe_metric(jiwer.cer, ref_n, hyp_n),
        })

# =========================================================
# OVERALL METRICS (corpus-level, empties filtered out)
# =========================================================

pairs = [(r, h) for r, h in zip(refs_norm_all, hyps_norm_all) if r.strip()]
ref_list = [r for r, _ in pairs]
hyp_list = [h for _, h in pairs]

overall_wer = jiwer.wer(ref_list, hyp_list)
overall_cer = jiwer.cer(ref_list, hyp_list)

# =========================================================
# SAVE + REPORT
# =========================================================

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

print("\n" + "=" * 60)
print(f"Samples scored : {len(pairs)} / {len(rows)}")
print(f"Overall WER    : {overall_wer:.4f}  ({overall_wer * 100:.2f}%)")
print(f"Overall CER    : {overall_cer:.4f}  ({overall_cer * 100:.2f}%)")
print(f"Predictions    : {OUTPUT_CSV}")
print("=" * 60)

print("\n--- Sanity check (first 3) ---")
for r in rows[:3]:
    print(f"ID   : {r['id']}")
    print(f"REF  : {r['reference'][:120]}")
    print(f"HYP  : {r['prediction'][:120]}")
    print(f"WER  : {r['wer']}   CER: {r['cer']}")
    print("-" * 50)