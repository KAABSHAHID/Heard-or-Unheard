#!/usr/bin/env python3
"""
Severity / Harm analysis for ASR fairness audit (paper section 4.4) -- v2.

CHANGE LOG (v2)
---------------
* REMOVED the Ol Chiki -> Devanagari transliteration path. indic_transliteration
  has no OL_CHIKI scheme, so v1 silently fell back to raw Ol Chiki and fed it to
  LaBSE, which has ~no Ol Chiki coverage -> every Santali string embedded to a
  near-identical null vector -> artificially ~0 semantic distance. That made
  Santali look like the LOWEST-harm language despite WER 0.33. Bug fixed.
* Two severity instruments, never mixed silently:
    - EMBEDDING languages (LaBSE reliable): hindi, tamil, urdu, bengali,
      kashmiri, dogri  -> severity from LaBSE cosine distance.
    - CHAR languages (LaBSE unreliable): santali (Ol Chiki), bodo -> severity
      from normalized character edit distance (CER-like), reported separately.
* torchcodec import neutralized so sentence-transformers loads in the broken
  FFmpeg/ABI env.

Output: severity_results.json  (send this back)

Deps: pip install pandas numpy scipy
      pip install "sentence-transformers==3.0.1"   # or use the transformers
                                                   # fallback (see get_embedder)
"""

# ---- neutralize broken torchcodec BEFORE importing sentence-transformers ----
import sys, types
for _m in ("torchcodec", "torchcodec.decoders"):
    if _m not in sys.modules:
        sys.modules[_m] = types.ModuleType(_m)
sys.modules["torchcodec.decoders"].AudioDecoder = None
sys.modules["torchcodec.decoders"].VideoDecoder = None

import os, glob, json, argparse
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- config ----
CSV_GLOB = "csvs/*.csv"
REF_COL  = "reference"
HYP_COL  = "prediction"          # <-- your column is 'prediction'

LANGS = ["hindi","tamil","urdu","bengali","kashmiri","dogri","santali","bodo"]

# Which severity instrument each language uses.
CHAR_LANGS  = {"santali", "bodo"}                       # char-distance severity
EMBED_LANGS = set(LANGS) - CHAR_LANGS                   # LaBSE severity

N_BOOT = 2000
SEED   = 42

# Severity thresholds on a [0,1] distance (embedding cosine OR normalized CER).
# A near-zero-WER pair is forced Minor regardless of instrument noise.
SEV_THRESH = {"Minor": 0.15, "Moderate": 0.35, "Severe": 0.60}   # >0.60 = Critical
W_LINEAR = {"Minor":1, "Moderate":2, "Severe":3, "Critical":4}
W_CONVEX = {"Minor":1, "Moderate":2, "Severe":4, "Critical":8}


def edit_distance(a, b):
    n, m = len(a), len(b)
    if n == 0: return m
    if m == 0: return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0]*m
        for j in range(1, m + 1):
            cost = 0 if a[i-1] == b[j-1] else 1
            cur[j] = min(cur[j-1]+1, prev[j]+1, prev[j-1]+cost)
        prev = cur
    return prev[m]


def lang_of(fname):
    f = fname.lower()
    for L in LANGS:
        if L in f:
            return L
    return None


def model_of(fname):
    f = os.path.basename(fname).lower()
    for key, name in [
        ("indicconformer","IndicConformer"), ("indic_conformer","IndicConformer"),
        ("indic-seamless","Indic-Seamless"), ("indicseamless","Indic-Seamless"),
        ("seamless","SeamlessM4T"), ("m4t","SeamlessM4T"),
        ("mms","MMS"), ("owsm","OWSM"), ("whisper","Whisper-v3"),
    ]:
        if key in f:
            return name
    return os.path.basename(fname)


def get_embedder():
    """Prefer sentence-transformers; fall back to raw transformers (no ST/torchcodec)."""
    try:
        from sentence_transformers import SentenceTransformer
        print("Loading LaBSE via sentence-transformers ...")
        m = SentenceTransformer("sentence-transformers/LaBSE")
        def enc(texts, batch=64):
            return m.encode(texts, batch_size=batch, convert_to_numpy=True,
                            show_progress_bar=False)
        return enc
    except Exception as e:
        print(f"sentence-transformers unavailable ({e}); using transformers fallback.")
        import torch, torch.nn.functional as F
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained("sentence-transformers/LaBSE")
        mdl = AutoModel.from_pretrained("sentence-transformers/LaBSE").eval()
        @torch.no_grad()
        def enc(texts, batch=64):
            out = []
            for i in range(0, len(texts), batch):
                b = tok(texts[i:i+batch], padding=True, truncation=True,
                        max_length=128, return_tensors="pt")
                emb = mdl(**b).last_hidden_state[:, 0]     # CLS pooling for LaBSE
                out.append(F.normalize(emb, p=2, dim=1).cpu().numpy())
            return np.concatenate(out)
        return enc


def cosine_distance(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return np.clip(1.0 - np.sum(a*b, axis=1), 0.0, 2.0)


def char_distance(refs, hyps):
    """Normalized character edit distance in [0,1]; the CHAR-language instrument."""
    d = []
    for r, h in zip(refs, hyps):
        r2, h2 = r.replace(" ", ""), h.replace(" ", "")
        denom = max(len(r2), 1)
        d.append(min(edit_distance(list(r2), list(h2)) / denom, 1.0))
    return np.array(d)


def bucket(distance, wer):
    if wer <= 0.05:
        return "Minor"
    if distance <= SEV_THRESH["Minor"]:    return "Minor"
    if distance <= SEV_THRESH["Moderate"]: return "Moderate"
    if distance <= SEV_THRESH["Severe"]:   return "Severe"
    return "Critical"


def boot_ci(x, n_boot=N_BOOT, seed=SEED):
    x = np.asarray(x, float)
    if len(x) == 0: return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed); n = len(x)
    b = np.array([x[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def wer_of(r, h):
    rw = r.split(); n = len(rw)
    return edit_distance(rw, h.split()) / n if n else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=CSV_GLOB)
    ap.add_argument("--ref", default=REF_COL)
    ap.add_argument("--hyp", default=HYP_COL)
    ap.add_argument("--out", default="severity_results.json")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    if not files:
        raise SystemExit(f"No CSVs matched {args.glob}")

    need_embed = any(lang_of(f) in EMBED_LANGS for f in files if lang_of(f))
    embed = get_embedder() if need_embed else None

    results = {}
    for f in files:
        L, M = lang_of(f), model_of(f)
        if L is None:
            print(f"SKIP (no language in name): {f}"); continue
        df = pd.read_csv(f)
        if args.ref not in df.columns or args.hyp not in df.columns:
            print(f"SKIP (missing cols): {f} has {list(df.columns)}"); continue
        refs = df[args.ref].fillna("").astype(str).tolist()
        hyps = df[args.hyp].fillna("").astype(str).tolist()

        wers = np.array([wer_of(r, h) for r, h in zip(refs, hyps)])

        if L in CHAR_LANGS:
            instrument = "char_distance"
            dist = char_distance(refs, hyps)
        else:
            instrument = "labse_cosine"
            dist = cosine_distance(embed(refs, args.batch), embed(hyps, args.batch))

        buckets = [bucket(d, w) for d, w in zip(dist, wers)]
        counts = {b: int(sum(x == b for x in buckets))
                  for b in ["Minor","Moderate","Severe","Critical"]}
        N = len(buckets); pct = {b: counts[b]/N for b in counts}
        harm_lin = sum(W_LINEAR[b]*counts[b] for b in counts)/N
        harm_cvx = sum(W_CONVEX[b]*counts[b] for b in counts)/N
        md, lo, hi = boot_ci(dist)

        results[f"{M}__{L}"] = {
            "model": M, "language": L, "n_utterances": N,
            "severity_instrument": instrument,          # <-- explicit, never silent
            "mean_distance": round(md, 4),
            "distance_ci95": [round(lo, 4), round(hi, 4)],
            "severity_counts": counts,
            "severity_pct": {k: round(v, 4) for k, v in pct.items()},
            "pct_severe_plus_critical": round(pct["Severe"]+pct["Critical"], 4),
            "harm_index_linear": round(harm_lin, 4),
            "harm_index_convex": round(harm_cvx, 4),
        }
        print(f"{M:<16}{L:<10} N={N:<5} [{instrument:<13}] "
              f"dist={md:.3f}[{lo:.3f},{hi:.3f}] "
              f"Harm={harm_lin:.2f} %sev+crit={pct['Severe']+pct['Critical']:.2%}")

    json.dump(results, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"\nSaved {len(results)} cells to {args.out}")
    print("NOTE: santali/bodo use char-distance; the other six use LaBSE. "
          "Report them in separate columns.")


if __name__ == "__main__":
    main()