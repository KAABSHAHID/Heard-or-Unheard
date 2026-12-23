#!/usr/bin/env python3
"""Why is MMS short on Urdu/Kashmiri/Bodo -- v2, aligned on reference text.

    python mms_subset_check.py per_utterance_severity.csv

v1 aligned on utt_id. That was wrong: MMS's ids run 0..N-1 (renumbered), so
matching by id silently compared the other models' FIRST N rows instead of the
same utterances, and any "subset is harder" signal it produced was an artifact
of file ordering. This version matches on the reference transcript, which is
stable under renumbering.

Reports:
  1. How many MMS references can be matched into the full set (sanity).
  2. Each other model's mean WER on the full set vs. on the MATCHED subset --
     a real test of whether MMS's subset is easier or harder.
  3. What distinguishes the DROPPED utterances: reference length in words and
     characters. A length cliff means a duration/length filter; no difference
     means an arbitrary or failure-driven subset.
"""
import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict

SCRIPT_RANGES = [
    ("Devanagari", 0x0900, 0x097F), ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F), ("Gujarati", 0x0A80, 0x0AFF),
    ("Oriya", 0x0B00, 0x0B7F), ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F), ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F), ("Arabic", 0x0600, 0x06FF),
    ("OlChiki", 0x1C50, 0x1C7F), ("Latin", 0x0041, 0x007A),
]
SHARED_PUNCT = {0x0964, 0x0965}


def dominant_script(s):
    c = Counter()
    for ch in s:
        cp = ord(ch)
        if cp in SHARED_PUNCT or ch.isspace() or ch.isdigit():
            continue
        for name, lo, hi in SCRIPT_RANGES:
            if lo <= cp <= hi:
                c[name] += 1
                break
    return c.most_common(1)[0][0] if c else "empty/other"

SHORT = ["urdu", "kashmiri", "bodo"]
OTHERS = ["indicconformer", "seamless", "indic-seamless", "owsm", "whisper"]


def norm(s):
    s = unicodedata.normalize("NFC", s).strip()
    return re.sub(r"\s+", " ", s)


def quantiles(xs):
    xs = sorted(xs)
    if not xs:
        return (0, 0, 0)

    def q(p):
        return xs[min(int(p * len(xs)), len(xs) - 1)]
    return (q(0.25), q(0.5), q(0.75))


def main(path):
    data = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            data[(r["model"], r["language"])].append(
                (norm(r["reference"]), float(r["wer"])))

    for lang in SHORT:
        mms = data.get(("mms", lang))
        ref_model = "indicconformer"
        full = data.get((ref_model, lang))
        if not mms or not full:
            print(f"{lang}: missing rows (mms={bool(mms)}, {ref_model}={bool(full)})")
            continue

        print("=" * 70)
        print(f"{lang.upper()}   MMS n={len(mms)}   full n={len(full)}   "
              f"dropped={len(full) - len(mms)}")
        print("=" * 70)

        # Multiset matching: a reference repeated k times in MMS may be consumed
        # at most k times from the full set. Set matching over-counts duplicates
        # and biases the subset toward frequently repeated (usually short) lines.
        budget = Counter(r for r, _ in mms)
        dup = sum(v - 1 for v in budget.values() if v > 1)
        matched, dropped = [], []
        for r, w in full:
            if budget[r] > 0:
                budget[r] -= 1
                matched.append((r, w))
            else:
                dropped.append((r, w))
        print(f"  matched {len(matched)}/{len(mms)} MMS rows "
              f"({100.0*len(matched)/max(len(mms),1):.1f}%); "
              f"{dup} duplicate reference strings within MMS")
        unconsumed = sum(budget.values())
        if unconsumed:
            print(f"  [NOTE] {unconsumed} MMS rows have no counterpart in the full set")

        print("\n  mean per-utterance WER: full set vs MATCHED subset")
        for m in OTHERS:
            rows = data.get((m, lang))
            if not rows:
                continue
            b = Counter(r for r, _ in mms)
            fu, su = [], []
            for r, w in rows:
                fu.append(w)
                if b[r] > 0:
                    b[r] -= 1
                    su.append(w)
            if not su:
                continue
            fm, sm = sum(fu) / len(fu), sum(su) / len(su)
            d = sm - fm
            tag = ""
            if abs(d) > 0.02:
                tag = f"  <-- subset {'EASIER' if d < 0 else 'HARDER'} by {abs(d):.3f}"
            print(f"    {m:16s} full {fm:6.3f} (n={len(fu):5d})   "
                  f"subset {sm:6.3f} (n={len(su):5d}){tag}")

        if dropped:
            print("\n  what got dropped? reference length, kept vs dropped (Q1/median/Q3)")
            for label, rows in (("kept   ", matched), ("dropped", dropped)):
                words = [len(r.split()) for r, _ in rows]
                chars = [len(r) for r, _ in rows]
                print(f"    {label}  words {quantiles(words)}   chars {quantiles(chars)}")
            kw = sorted(len(r.split()) for r, _ in matched)
            dw = sorted(len(r.split()) for r, _ in dropped)
            if kw and dw:
                kmed, dmed = kw[len(kw) // 2], dw[len(dw) // 2]
                if dmed > 1.3 * kmed:
                    print("    -> dropped utterances are markedly LONGER: consistent with a")
                    print("       duration/length cap in the MMS run.")
                elif dmed < 0.77 * kmed:
                    print("    -> dropped utterances are markedly SHORTER.")
                else:
                    print("    -> no clear length difference: not explained by a length")
                    print("       filter (more likely a manifest or failure-driven drop).")

            print("\n  reference SCRIPT, kept vs dropped"
                  " (tests the script-qualified adapter hypothesis)")
            for label, rs in (("kept   ", matched), ("dropped", dropped)):
                c = Counter(dominant_script(r) for r, _ in rs)
                n = sum(c.values()) or 1
                top = ", ".join(f"{k} {100.0*v/n:.1f}%" for k, v in c.most_common(3))
                print(f"    {label}  {top}")
            ck = Counter(dominant_script(r) for r, _ in matched)
            cd = Counter(dominant_script(r) for r, _ in dropped)
            mk = ck.most_common(1)[0][0] if ck else None
            share_k = 100.0 * ck[mk] / max(sum(ck.values()), 1)
            share_d = 100.0 * cd[mk] / max(sum(cd.values()), 1)
            if mk and share_k - share_d > 20:
                print(f"    -> dropped rows are much less often {mk}: consistent with a")
                print("       script-qualified adapter excluding off-script references.")
        print()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])