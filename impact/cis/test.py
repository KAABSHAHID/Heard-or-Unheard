#!/usr/bin/env python3
"""
Bootstrap 95% CIs for corpus-level WER and CER from per-sentence CSVs.

Key correctness point
----------------------
Corpus WER = sum(edit_ops) / sum(ref_words), a RATIO OF SUMS.
So the bootstrap resamples UTTERANCES and recomputes that ratio each time.
Do NOT bootstrap the mean of per-sentence WERs -- that mis-weights short
utterances and is unstable when a short reference gives WER > 1.

Input
-----
A per-sentence CSV with a reference-text column and a hypothesis-text column.
Point to your normalized text (same normalization you used for the paper).
If your CSV instead already has per-sentence (errors, ref_len) columns, skip
the edit-distance step and load those two arrays directly -- the bootstrap
loop is identical.

Usage
-----
python wer_bootstrap.py file.csv --ref reference --hyp hypothesis
python wer_bootstrap.py "results/*.csv" --ref ref --hyp hyp   # many files
"""

import argparse
import glob
import json
import os
import numpy as np
import pandas as pd


def edit_distance(a, b):
    """Levenshtein distance between two token sequences = S + D + I."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev_row = list(range(m + 1))
    for i in range(1, n + 1):
        cur_row = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur_row[j] = min(
                cur_row[j - 1] + 1,       # insertion
                prev_row[j] + 1,          # deletion
                prev_row[j - 1] + cost,   # substitution / match
            )
        prev_row = cur_row
    return prev_row[m]


def per_utterance_counts(refs, hyps):
    """Return arrays: (word_err, word_den, char_err, char_den) per utterance."""
    w_err, w_den, c_err, c_den = [], [], [], []
    for r, h in zip(refs, hyps):
        r, h = str(r), str(h)
        rw, hw = r.split(), h.split()
        w_err.append(edit_distance(rw, hw))
        w_den.append(len(rw))
        # CER: drop spaces so word boundaries don't inflate char count.
        # Match this to whatever normalization you used in the paper.
        rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
        c_err.append(edit_distance(rc, hc))
        c_den.append(len(rc))
    return (np.array(w_err), np.array(w_den),
            np.array(c_err), np.array(c_den))


def bootstrap_ratio(err, den, n_boot=2000, seed=42, alpha=0.05):
    """Percentile bootstrap CI for sum(err)/sum(den), resampling utterances."""
    err = np.asarray(err, float)
    den = np.asarray(den, float)
    n = len(err)
    point = err.sum() / den.sum()
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        d = den[idx].sum()
        boot[b] = err[idx].sum() / d if d > 0 else np.nan
    lo, hi = np.nanpercentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, lo, hi


def analyze(path, ref_col, hyp_col, n_boot, seed):
    df = pd.read_csv(path)
    if ref_col not in df.columns or hyp_col not in df.columns:
        raise KeyError(
            f"{path}: expected columns '{ref_col}' and '{hyp_col}', "
            f"found {list(df.columns)}"
        )
    refs = df[ref_col].fillna("").tolist()
    hyps = df[hyp_col].fillna("").tolist()
    w_err, w_den, c_err, c_den = per_utterance_counts(refs, hyps)
    wer = bootstrap_ratio(w_err, w_den, n_boot, seed)
    cer = bootstrap_ratio(c_err, c_den, n_boot, seed)
    return len(refs), wer, cer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="folder of CSVs, a single CSV, or a glob")
    ap.add_argument("--ref", default="reference")
    ap.add_argument("--hyp", default="hypothesis")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="bootstrap_ci.json",
                    help="output file (.json or .txt)")
    args = ap.parse_args()

    # Accept a folder, a single file, or a glob pattern.
    if os.path.isdir(args.path):
        files = sorted(glob.glob(os.path.join(args.path, "*.csv")))
    else:
        files = sorted(glob.glob(args.path))
    if not files:
        raise SystemExit(f"No CSV files found at: {args.path}")

    results = {}
    print(f"{'file':<45} {'N':>6}  {'WER [95% CI]':<26} {'CER [95% CI]'}")
    for f in files:
        name = os.path.basename(f)
        try:
            n, (wer, wlo, whi), (cer, clo, chi) = analyze(
                f, args.ref, args.hyp, args.n_boot, args.seed
            )
        except Exception as e:                       # keep going on bad files
            print(f"{name:<45}  SKIPPED: {e}")
            results[name] = {"error": str(e)}
            continue
        results[name] = {
            "n_utterances": n,
            "wer": round(wer, 4),
            "wer_ci95": [round(wlo, 4), round(whi, 4)],
            "cer": round(cer, 4),
            "cer_ci95": [round(clo, 4), round(chi, 4)],
        }
        print(f"{name:<45} {n:>6}  "
              f"{wer:.4f} [{wlo:.4f}, {whi:.4f}]   "
              f"{cer:.4f} [{clo:.4f}, {chi:.4f}]")

    if args.out.endswith(".txt"):
        with open(args.out, "w") as fh:
            for name, r in results.items():
                if "error" in r:
                    fh.write(f"{name}\tERROR: {r['error']}\n")
                    continue
                fh.write(
                    f"{name}\tN={r['n_utterances']}\t"
                    f"WER={r['wer']} CI95={r['wer_ci95']}\t"
                    f"CER={r['cer']} CI95={r['cer_ci95']}\n"
                )
    else:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()