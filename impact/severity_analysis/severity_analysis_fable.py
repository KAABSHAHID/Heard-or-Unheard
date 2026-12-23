#!/usr/bin/env python3
r"""
severity_analysis.py -- one CSV in, four TODOs out.

INPUT: a UTF-8 CSV with ONE ROW PER (model, language, utterance):

    model,language,utt_id,reference,hypothesis,wer,score,instrument[,level]

    model       e.g. indicconformer | mms | seamless | indic-seamless | owsm | whisper
    language    e.g. hindi | tamil | urdu | bengali | kashmiri | dogri | santali | bodo
    utt_id      any unique id
    reference   gold transcript, native script
    hypothesis  model output, native script
    wer         per-utterance WER (float; >1 possible = net hallucination)
    score       the distance d that was thresholded (LaBSE 1-cos, or normalized
                char distance for santali/bodo). MUST be the exact quantity your
                pipeline thresholded at 0.15/0.35/0.60.
    instrument  labse | char
    level       OPTIONAL: your pipeline's assigned level (Minor/Moderate/Severe/
                Critical). If present, the script cross-checks its own re-derivation
                against yours and reports mismatches.

OUTPUT:
    1. Threshold-sensitivity verdict (+/-0.05) -> which sentence variant in
       Sec 3.5 of main.tex you may uncomment (A, B, or neither).
    2. tab_sev_lang.tex -- the per-language appendix table (HI / %s+c).
    3. Verification of every in-text severity figure (39.9 / 14.7 / 29.3,
       98-99% Minor, ~90% Minor LRL, >50% s+c LRL) with PASS/FAIL.
    4. Paste-ready LaTeX rows (escaped, \dev/\beng/\olck-wrapped) for the four
       target cells of tab_examples.tex, top-3 candidates each.
    Bonus: re-verifies the convex-weight (1,2,4,8) claim of Appendix C.

USAGE (three modes):
    # A. raw decode folders + the aggregate JSON (recommended -- does everything)
    python severity_analysis.py /path/to/cis severity_results.json
       Walks <root>/<model_folder>/*.csv (folder name = model, filename = language),
       recomputes per-utterance severity distances, CALIBRATES the distance
       definition against severity_results.json, refuses to proceed if it cannot
       reproduce it, writes per_utterance_severity.csv, then runs mode B on it.
       Decode CSVs are expected in the form:
         idx,reference,prediction,ref_prep,hyp_prep,wer,cer

    # B. per-utterance CSV (full analysis)
    python severity_analysis.py per_utterance_severity.csv

    # C. aggregate JSON only (appendix table + figure checks; no sensitivity/examples)
    python severity_analysis.py severity_results.json
"""

import csv
import re
import sys
import unicodedata
from collections import defaultdict

# ============================== CONFIG =====================================
# !! Every constant here must match your pipeline. Edit before trusting output.

THRESHOLDS = (0.15, 0.35, 0.60)     # Minor <= t1 < Moderate <= t2 < Severe <= t3 < Critical
SHIFT = 0.05                        # sensitivity perturbation
LINEAR_W = {"Minor": 1, "Moderate": 2, "Severe": 3, "Critical": 4}
CONVEX_W = {"Minor": 1, "Moderate": 2, "Severe": 4, "Critical": 8}

# Sec 3.5: "any pair whose WER is near zero is forced to Minor".
# Set this to the EXACT cutoff your pipeline used (0.0 if only exact matches).
FORCE_MINOR_WER_MAX = 0.05

# If True, use the CSV's `level` column as ground truth everywhere instead of
# re-deriving (only do this if re-derivation mismatches and you trust the CSV).
USE_STORED_LEVELS = False

HRL = ["hindi", "tamil", "urdu", "bengali"]
LRL = ["kashmiri", "dogri", "santali", "bodo"]
LANG_ORDER = HRL + LRL
CHAR_INSTRUMENT_LANGS = {"santali", "bodo"}

MODEL_ORDER = ["indicconformer", "mms", "seamless", "indic-seamless", "owsm", "whisper"]
DISPLAY = {
    "indicconformer": "IndicConformer", "mms": "MMS", "seamless": "SeamlessM4T",
    "indic-seamless": "Indic-Seamless", "owsm": "OWSM", "whisper": "Whisper-v3",
}
LANG_DISPLAY = {l: l.capitalize() for l in LANG_ORDER}

# In-text figures to verify: (claimed %s+c, model, language)
TEXT_CLAIMS_SC = [(39.9, "owsm", "hindi"), (14.7, "whisper", "hindi"), (29.3, "whisper", "bengali")]
GENERAL_MODELS = [m for m in MODEL_ORDER if m != "indicconformer"]

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
OL_CHIKI = re.compile(r"[\u1C50-\u1C7F]")
BENGALI = re.compile(r"[\u0980-\u09FF]")
# ===========================================================================


def assign_level(score, wer, thresholds):
    if wer is not None and wer <= FORCE_MINOR_WER_MAX:
        return "Minor"
    t1, t2, t3 = thresholds
    if score <= t1:
        return "Minor"
    if score <= t2:
        return "Moderate"
    if score <= t3:
        return "Severe"
    return "Critical"


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["model"] = resolve_model(r["model"])
            r["language"] = r["language"].strip().lower()
            r["wer"] = float(r["wer"])
            r["score"] = float(r["score"])
            rows.append(r)
    return rows


def levels_for(rows, thresholds):
    """{(model, lang): {level: count}} plus per-row level list (parallel)."""
    table = defaultdict(lambda: defaultdict(int))
    per_row = []
    for r in rows:
        if USE_STORED_LEVELS and r.get("level"):
            lv = r["level"].strip().capitalize()
        else:
            lv = assign_level(r["score"], r["wer"], thresholds)
        table[(r["model"], r["language"])][lv] += 1
        per_row.append(lv)
    return table, per_row


def harm_index(counts, weights):
    n = sum(counts.values())
    return sum(weights[lv] * c for lv, c in counts.items()) / n if n else float("nan")


def pct(counts, lvls):
    n = sum(counts.values())
    return 100.0 * sum(counts.get(l, 0) for l in lvls) / n if n else float("nan")


def tier_stats(table, weights):
    """{model: {tier: (mean HI over langs, mean %s+c over langs)}} -- unweighted
    language mean, matching how tab_harm reports tier averages."""
    out = defaultdict(dict)
    for m in MODEL_ORDER:
        for tier, langs in (("HRL", HRL), ("LRL", LRL)):
            his, scs = [], []
            for l in langs:
                c = table.get((m, l))
                if c:
                    his.append(harm_index(c, weights))
                    scs.append(pct(c, ("Severe", "Critical")))
            if his:
                out[m][tier] = (sum(his) / len(his), sum(scs) / len(scs))
    return out


def ranking(stats, tier, idx):
    """Models sorted by the given stat (idx 0=HI, 1=%s+c) within a tier."""
    have = [(m, stats[m][tier][idx]) for m in MODEL_ORDER if tier in stats.get(m, {})]
    return [m for m, _ in sorted(have, key=lambda x: x[1])]


SCRIPT_RANGES = [
    ("Devanagari", 0x0900, 0x097F), ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F), ("Gujarati", 0x0A80, 0x0AFF),
    ("Oriya", 0x0B00, 0x0B7F), ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F), ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F), ("Sinhala", 0x0D80, 0x0DFF),
    ("Arabic", 0x0600, 0x06FF), ("OlChiki", 0x1C50, 0x1C7F),
    ("Latin", 0x0041, 0x007A),
]
# U+0964/U+0965 (danda) sit in the Devanagari block but are shared punctuation
# across Indic scripts, so they must NOT count as evidence of Devanagari.
SHARED_PUNCT = {0x0964, 0x0965}


def dominant_script(s):
    counts = defaultdict(int)
    for ch in s:
        cp = ord(ch)
        if cp in SHARED_PUNCT or ch.isspace() or ch.isdigit():
            continue
        for name, lo, hi in SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[name] += 1
                break
    if not counts:
        return "empty/other"
    return max(counts.items(), key=lambda kv: kv[1])[0]


EXPECTED_SCRIPT = {
    "hindi": "Devanagari", "bengali": "Bengali", "tamil": "Tamil",
    "urdu": "Arabic", "kashmiri": "Arabic", "dogri": "Devanagari",
    "santali": "OlChiki", "bodo": "Devanagari",
}


def script_audit(rows):
    """Per model x language, what script do the hypotheses actually come out in?

    Feeds two things: the wrong-script claim in Sec 3.5, and the H (nominal but
    unusable) cells of the RQ1 coverage table."""
    print("\n" + "=" * 72)
    print("5. OUTPUT SCRIPT AUDIT (share of hypotheses by dominant script)")
    print("=" * 72)
    by = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by[(r["model"], r["language"])][dominant_script(r["hypothesis"])] += 1
    for l in LANG_ORDER:
        exp = EXPECTED_SCRIPT[l]
        header = False
        for m in MODEL_ORDER:
            c = by.get((m, l))
            if not c:
                continue
            n = sum(c.values())
            right = 100.0 * c.get(exp, 0) / n
            if right >= 99.5:
                continue  # unremarkable; only report script problems
            if not header:
                print(f"\n  {LANG_DISPLAY[l]} (expected {exp}):")
                header = True
            other = sorted(((v, k) for k, v in c.items() if k != exp), reverse=True)
            top = ", ".join(f"{k} {100.0*v/n:.1f}%" for v, k in other[:3])
            print(f"    {DISPLAY[m]:16s} in-script {right:5.1f}%   |  {top}")
    print("\n  (languages/models not listed are >=99.5% in the expected script)")


def latex_escape(s):
    s = unicodedata.normalize("NFC", s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def wrap_script(s):
    """Wrap runs of native-script text in the preamble's font macros."""
    s = latex_escape(s.strip())
    cont = "\\s\u0964\u0965'\u2019,.!?0-9-"
    for rx, macro in (("[\u0900-\u097F][\u0900-\u097F" + cont + "]*", "dev"),
                      ("[\u1C50-\u1C7F][\u1C50-\u1C7F" + cont + "]*", "olck"),
                      ("[\u0980-\u09FF][\u0980-\u09FF" + cont + "]*", "beng")):
        s = re.sub(rx, lambda m: "\\%s{%s}" % (macro, m.group(0).strip()), s)
    return s


def truncate(s, n=90):
    return s if len(s) <= n else s[:n].rstrip() + " [...]"


# --- aggregate-JSON mode -----------------------------------------------------
# severity_results.json keys two models by CSV filename. Identity was resolved by
# matching tab_harm.tex rows and in-text figures EXACTLY (4 decimal places):
#   <Lang>_predictions.csv  -> whisper        (HI 1.73/2.80, s+c 18.4/55.5; hindi 14.7, bengali 29.3)
#   predictions_<lang>.csv  -> indic-seamless (HI 1.31/3.16, s+c  7.2/70.0)
def resolve_model(name):
    n = name.strip()
    exact = {"IndicConformer": "indicconformer", "MMS": "mms",
             "SeamlessM4T": "seamless", "OWSM": "owsm"}
    if n in exact:
        return exact[n]
    if n.lower().startswith("predictions_"):
        return "indic-seamless"
    if n.lower().endswith("_predictions.csv"):
        return "whisper"
    # CSV mode: accept natural spellings ("Whisper-large-v3", "SeamlessM4T",
    # "indic_seamless", ...). Order matters -- indic-seamless before seamless.
    k = re.sub(r"[^a-z0-9]", "", n.lower())
    for needle, canon in (("indicconformer", "indicconformer"),
                          ("indicseamless", "indic-seamless"),
                          ("seamless", "seamless"), ("m4t", "seamless"),
                          ("whisper", "whisper"),
                          ("owsm", "owsm"), ("mms", "mms")):
        if needle in k:
            return canon
    raise ValueError(
        f"unknown model key: {name!r}. Expected something containing one of: "
        "IndicConformer, MMS, SeamlessM4T, Indic-Seamless, OWSM, Whisper.")


def main_aggregates(path):
    import json
    d = json.load(open(path, encoding="utf-8"))
    table, char_langs = {}, set()
    for v in d.values():
        m, l = resolve_model(v["model"]), v["language"].strip().lower()
        table[(m, l)] = dict(v["severity_counts"])
        if v["severity_instrument"].startswith("char"):
            char_langs.add(l)
        # ingest sanity: our HI must reproduce the stored one
        assert abs(harm_index(table[(m, l)], LINEAR_W) - v["harm_index_linear"]) < 5e-4, (m, l)
        assert abs(harm_index(table[(m, l)], CONVEX_W) - v["harm_index_convex"]) < 5e-4, (m, l)
    assert char_langs == CHAR_INSTRUMENT_LANGS, char_langs
    print(f"Loaded aggregates: {len(table)} model x language cells; "
          f"stored linear+convex Harm Index reproduced for all cells.\n")

    base_stats = tier_stats(table, LINEAR_W)
    print("=" * 72)
    print("1. THRESHOLD SENSITIVITY: SKIPPED -- aggregates cannot be re-bucketed.")
    print("   Variants A/B in Sec 3.5 stay commented until a per-utterance CSV exists.")
    print("=" * 72)

    conv = tier_stats(table, CONVEX_W)
    for tier in ("HRL", "LRL"):
        lin_r, con_r = ranking(base_stats, tier, 0), ranking(conv, tier, 0)
        if lin_r == con_r:
            print(f"\n  Appendix C convex claim, {tier}: PASS (ranking unchanged)")
        else:
            print(f"\n  Appendix C convex claim, {tier}: FAIL -- ranking changes:")
            print(f"    linear: {[f'{m}={base_stats[m][tier][0]:.2f}' for m in lin_r]}")
            print(f"    convex: {[f'{m}={conv[m][tier][0]:.2f}' for m in con_r]}")

    print("\n" + "=" * 72)
    print("2. WRITING tab_sev_lang.tex")
    print("=" * 72)
    write_sev_lang(table)

    print("\n" + "=" * 72)
    print("3. IN-TEXT FIGURE VERIFICATION")
    print("=" * 72)
    verify_figures(table)


def write_sev_lang(table):
    lines = [r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{l" + "c" * len(LANG_ORDER) + "}", r"\toprule",
             "Model & " + " & ".join(
                 LANG_DISPLAY[l] + (r"$^\dagger$" if l in CHAR_INSTRUMENT_LANGS else "")
                 for l in LANG_ORDER) + r" \\", r"\midrule"]
    best = {l: min((harm_index(table[(m, l)], LINEAR_W), m)
                   for m in MODEL_ORDER if table.get((m, l)))[1]
            for l in LANG_ORDER if any(table.get((m, l)) for m in MODEL_ORDER)}
    for m in MODEL_ORDER:
        cells = []
        for l in LANG_ORDER:
            c = table.get((m, l))
            if not c:
                cells.append("--")
                continue
            cell = f"{harm_index(c, LINEAR_W):.2f}\\,/\\,{pct(c, ('Severe', 'Critical')):.1f}"
            cells.append(r"\textbf{%s}" % cell if best.get(l) == m else cell)
        lines.append(DISPLAY[m] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open("tab_sev_lang.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("  wrote tab_sev_lang.tex")


def verify_figures(table):
    for claimed, m, l in TEXT_CLAIMS_SC:
        got = pct(table[(m, l)], ("Severe", "Critical"))
        tag = "PASS" if abs(got - claimed) < 0.05 else "FAIL"
        print(f"  [{tag}] {DISPLAY[m]} on {LANG_DISPLAY[l]}: text {claimed} %s+c, recomputed {got:.1f}")
    print("  IndicConformer benign share (Minor+Moderate) per language:")
    for l in LANG_ORDER:
        c = table[("indicconformer", l)]
        print(f"    {LANG_DISPLAY[l]:9s} Minor {pct(c, ('Minor',)):5.1f}   Min+Mod {pct(c, ('Minor', 'Moderate')):5.1f}")
    per_lang_min = min(pct(table[(m, l)], ("Severe", "Critical"))
                       for m in GENERAL_MODELS for l in LRL if table.get((m, l)))
    tier_min = min(sum(pct(table[(m, l)], ("Severe", "Critical")) for l in LRL) / len(LRL)
                   for m in GENERAL_MODELS)
    print(f"  general-model s+c on LRL: per-language MIN {per_lang_min:.1f} "
          f"(so '>50% in every language' would be FALSE); tier-averaged MIN {tier_min:.1f} "
          f"({'PASS' if tier_min > 50 else 'FAIL'} for the tier-averaged claim)")


# --- directory mode: rebuild per-utterance distances from the raw decode CSVs ---
# Layout expected (folder name = model, filename contains the language):
#   cis/
#     indic_conformer/indicconformer__hindi.csv ...
#     m4t/ mms/ owsm/ whisper/ indic_seamless/
# Each CSV: idx,reference,prediction,ref_prep,hyp_prep,wer,cer
#
# The CSVs do NOT store the severity distance, so it is recomputed here. Which
# exact definition the original run used is not recorded anywhere, so instead of
# guessing we CALIBRATE: every candidate definition is scored against
# severity_results.json (48 mean distances + 192 severity counts) and the one
# that reproduces it is used. If none reproduces it, the script says so and
# refuses to write, rather than silently producing numbers that disagree with
# the paper.

CHAR_CANDIDATES = ["orig_nospace", "cer_capped", "lev_prep", "lev_raw"]
LABSE_CANDIDATES = ["raw", "prep"]


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_distance(row, mode):
    if mode == "cer_capped":
        return min(float(row["cer"]), 1.0)
    if mode == "orig_nospace":
        # Exact reproduction of char_distance() in the original pipeline:
        # spaces removed from both sides, denominator = len(reference), capped at 1.
        r2 = row["reference"].replace(" ", "")
        h2 = row["prediction"].replace(" ", "")
        return min(levenshtein(list(r2), list(h2)) / max(len(r2), 1), 1.0)
    a, b = (row["ref_prep"], row["hyp_prep"]) if mode == "lev_prep" else (row["reference"], row["prediction"])
    n = max(len(a), len(b))
    return min(levenshtein(a, b) / n, 1.0) if n else 0.0


def discover(root):
    """-> [(model, language_or_None, path)]; model from folder, language from filename."""
    import os
    found = []
    for entry in sorted(os.listdir(root)):
        sub = os.path.join(root, entry)
        if not os.path.isdir(sub):
            continue
        try:
            model = resolve_model(entry)
        except ValueError:
            print(f"  [skip] folder {entry!r} does not name a known model")
            continue
        for fn in sorted(os.listdir(sub)):
            if not fn.lower().endswith(".csv"):
                continue
            langs = [l for l in LANG_ORDER if l in fn.lower()]
            found.append((model, langs[0] if len(langs) == 1 else None,
                          os.path.join(sub, fn)))
    return found


# Column-name aliases: decode CSVs differ across models, so nothing is assumed.
COLUMN_ALIASES = {
    "reference": ["reference", "ref", "gold", "target", "ground_truth", "truth",
                  "transcript", "reference_text", "sentence"],
    "prediction": ["prediction", "hypothesis", "hyp", "pred", "predicted", "output",
                   "prediction_text", "transcription", "asr_output"],
    "ref_prep": ["ref_prep", "reference_prep", "ref_norm", "reference_normalized",
                 "ref_clean", "ref_normalized"],
    "hyp_prep": ["hyp_prep", "prediction_prep", "hyp_norm", "hypothesis_normalized",
                 "hyp_clean", "pred_prep", "hyp_normalized"],
    "wer": ["wer"], "cer": ["cer"],
    "language": ["language", "lang"],
    "utt_id": ["idx", "id", "utt_id", "index", "utterance_id", "audio_id",
               "file", "filename", "audio"],
}


def map_columns(fieldnames):
    lower = {(c or "").strip().lower(): c for c in fieldnames}
    out = {}
    for canon, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            if a in lower:
                out[canon] = lower[a]
                break
    return out


def error_rate(ref, hyp, unit):
    a = ref.split() if unit == "word" else list(ref)
    b = hyp.split() if unit == "word" else list(hyp)
    if not a:
        return 0.0 if not b else 1.0
    return levenshtein(a, b) / len(a)


def read_decodes(root, ref_by):
    """Read every decode CSV, tolerating differing schemas.

    Missing wer/cer are computed from reference/prediction. Missing language is
    taken from a language column, or inferred by matching the row count against
    severity_results.json for that model (the per-language counts are distinct,
    so this is unambiguous when it resolves at all)."""
    cells, notes = {}, []
    for model, lang, path in discover(root):
        with open(path, newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            cols = map_columns(rdr.fieldnames or [])
            if "reference" not in cols or "prediction" not in cols:
                notes.append(f"  [skip] {path}: no reference/prediction columns "
                             f"(found {rdr.fieldnames})")
                continue
            raw = list(rdr)
        if not raw:
            notes.append(f"  [skip] {path}: empty")
            continue

        # --- language resolution ---
        source = "filename"
        if lang is None and "language" in cols:
            v = (raw[0][cols["language"]] or "").strip().lower()
            if v in LANG_ORDER:
                lang, source = v, "column"
        if lang is None:
            hits = [l for l in LANG_ORDER
                    if (model, l) in ref_by and ref_by[(model, l)]["n_utterances"] == len(raw)]
            if len(hits) == 1:
                lang, source = hits[0], f"row-count fingerprint ({len(raw)})"
        if lang is None:
            notes.append(f"  [skip] {path}: cannot determine language "
                         f"(not in filename, no language column, {len(raw)} rows "
                         f"matches no JSON entry for {model})")
            continue

        # --- build rows ---
        # Fidelity note: the original pipeline ignores any wer/cer columns in the
        # decode CSVs and recomputes WER from the RAW reference/prediction with
        # word-level edit distance, then buckets with `wer <= 0.05 -> Minor`.
        # We do the same, so a CSV wer computed on preprocessed text cannot shift
        # any bucket. It also does not strip whitespace, so neither do we.
        have_prep = "ref_prep" in cols and "hyp_prep" in cols
        rows = []
        for i, r in enumerate(raw):
            ref = r[cols["reference"]] or ""
            hyp = r[cols["prediction"]] or ""
            rp = (r[cols["ref_prep"]] or "") if have_prep else ref
            hp = (r[cols["hyp_prep"]] or "") if have_prep else hyp
            rows.append({
                "reference": ref, "prediction": hyp, "ref_prep": rp, "hyp_prep": hp,
                "model": model, "language": lang,
                "utt_id": (r.get(cols.get("utt_id", ""), "") or str(i)).strip() or str(i),
                "wer": error_rate(ref, hyp, "word"),
                "cer": (float(r[cols["cer"]]) if "cer" in cols
                        and (r[cols["cer"]] or "").strip() not in ("", "nan")
                        else error_rate(ref, hyp, "char")),
            })
        cells[(model, lang)] = rows
        flags = []
        if not have_prep:
            flags.append("no *_prep cols")
        if source != "filename":
            flags.append("lang via " + source)
        notes.append(f"  {model:15s} {lang:9s} {len(rows):5d} rows"
                     + ("   [" + "; ".join(flags) + "]" if flags else ""))
    for n in notes:
        print(n)
    return cells


def counts_from(dists, wers, thresholds=THRESHOLDS):
    c = defaultdict(int)
    for d, w in zip(dists, wers):
        c[assign_level(d, w, thresholds)] += 1
    return dict(c)


def score_against(ref_entry, dists, wers):
    """Agreement of a candidate definition with one JSON cell. Lower = better."""
    got = counts_from(dists, wers)
    n = sum(got.values())
    want = ref_entry["severity_counts"]
    count_err = sum(abs(got.get(k, 0) - want.get(k, 0)) for k in LINEAR_W) / max(n, 1)
    mean_err = abs(sum(dists) / len(dists) - ref_entry["mean_distance"])
    return count_err + mean_err, got


def main_directory(root, ref_path):
    import json
    ref = json.load(open(ref_path, encoding="utf-8"))
    ref_by = {(resolve_model(v["model"]), v["language"]): v for v in ref.values()}

    print("Discovering decode CSVs...")
    cells = read_decodes(root, ref_by)
    print(f"\n  {len(cells)}/48 model x language cells found.\n")
    missing_ref = [k for k in cells if k not in ref_by]
    if missing_ref:
        print(f"  [WARN] no JSON entry to calibrate against for: {missing_ref}\n")

    # ---- size check: catches wrong split / stale CSVs before anything else ----
    bad = [(k, len(v), ref_by[k]["n_utterances"]) for k, v in cells.items()
           if k in ref_by and len(v) != ref_by[k]["n_utterances"]]
    if bad:
        print("  [STOP] utterance counts disagree with severity_results.json:")
        for k, got, want in bad[:10]:
            print(f"    {k}: csv has {got}, json says {want}")
        print("  These must match before calibration is meaningful.\n")
        return

    char_cells = [k for k in cells if k[1] in CHAR_INSTRUMENT_LANGS and k in ref_by]
    labse_cells = [k for k in cells if k[1] not in CHAR_INSTRUMENT_LANGS and k in ref_by]

    # ---- calibrate the character instrument (cheap, no model needed) ----
    print("=" * 72)
    print("CALIBRATION: character instrument (Santali, Bodo)")
    print("=" * 72)
    best_char, best_err = "orig_nospace", None
    if not char_cells:
        print("  no character-instrument cells in this directory; skipping.\n")
    else:
        for mode in CHAR_CANDIDATES:
            errs = []
            for k in char_cells:
                rows = cells[k]
                d = [char_distance(r, mode) for r in rows]
                e, _ = score_against(ref_by[k], d, [r["wer"] for r in rows])
                errs.append(e)
            m = sum(errs) / len(errs)
            print(f"  {mode:12s} mean disagreement {m:.4f}"
                  + ("   <-- exact" if m < 1e-4 else ""))
            if best_err is None or m < best_err:
                best_char, best_err = mode, m
        if best_err > 0.02:
            print(f"\n  [STOP] no character-distance definition reproduces the JSON "
                  f"(best {best_char} at {best_err:.4f}).")
            print("  Your original definition differs from all candidates. Send me the")
            print("  function that produced severity_results.json and I will add it.")
            return
        print(f"\n  -> using {best_char}\n")

    # ---- calibrate the LaBSE instrument ----
    print("=" * 72)
    print("CALIBRATION: LaBSE instrument (6 languages)")
    print("=" * 72)
    best_field, encode = "raw", None
    if not labse_cells:
        print("  no LaBSE-instrument cells in this directory; skipping.\n")
    else:
        cands = load_labse()
        if cands is None:
            return
        cal_key = ("indicconformer", "hindi")
        if cal_key not in cells:
            cal_key = labse_cells[0]
        rows = cells[cal_key]
        print(f"  calibrating on {cal_key} ({len(rows)} utterances)...")
        best_err = None
        for enc_name, enc in cands:
            for field in LABSE_CANDIDATES:
                a, b = (("ref_prep", "hyp_prep") if field == "prep"
                        else ("reference", "prediction"))
                d = labse_distance([r[a] for r in rows], [r[b] for r in rows], enc)
                e, _ = score_against(ref_by[cal_key], d, [r["wer"] for r in rows])
                print(f"  {enc_name:6s} + {field:4s} ({a}/{b}): disagreement {e:.4f}"
                      + ("   <-- exact" if e < 1e-4 else ""))
                if best_err is None or e < best_err:
                    best_field, encode, best_err = field, enc, e
        if best_err > 0.02:
            print(f"\n  [STOP] no embedder/field combination reproduces the JSON "
                  f"(best {best_err:.4f}).")
            print("  Send me this output; the likely cause is a different")
            print("  sentence-transformers version or pooling.")
            return
        print(f"\n  -> using {best_field} text\n")

    # ---- recompute everything and write the canonical per-utterance CSV ----
    print("Recomputing all cells...")
    out_rows, mismatched = [], []
    for (m, l), rows in sorted(cells.items()):
        if l in CHAR_INSTRUMENT_LANGS:
            dists = [char_distance(r, best_char) for r in rows]
            instr = "char"
        else:
            a, b = (("ref_prep", "hyp_prep") if best_field == "prep" else ("reference", "prediction"))
            dists = labse_distance([r[a] for r in rows], [r[b] for r in rows], encode)
            instr = "labse"
        if (m, l) in ref_by:
            e, got = score_against(ref_by[(m, l)], dists, [r["wer"] for r in rows])
            if e > 0.02:
                mismatched.append(((m, l), e, got, ref_by[(m, l)]["severity_counts"]))
        for r, d in zip(rows, dists):
            out_rows.append({
                "model": m, "language": l, "utt_id": r["utt_id"],
                "reference": r["reference"], "hypothesis": r["prediction"],
                "wer": f"{r['wer']:.4f}", "score": f"{d:.6f}", "instrument": instr,
                "level": assign_level(d, r["wer"], THRESHOLDS)})

    print(f"\n  cells reproducing severity_results.json: "
          f"{len(cells) - len(mismatched)}/{len(cells)}")
    for k, e, got, want in mismatched[:8]:
        print(f"    [MISMATCH] {k} (err {e:.3f}) recomputed {got} vs json {want}")
    if mismatched:
        print("\n  [STOP] not writing output. Some cells do not reproduce the paper's")
        print("  numbers, so the per-utterance data would disagree with the results")
        print("  already in the paper. Send me this output before proceeding.")
        return

    out = "per_utterance_severity.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "language", "utt_id", "reference",
                                          "hypothesis", "wer", "score", "instrument", "level"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n  wrote {out} ({len(out_rows)} rows) -- every cell reproduces the JSON.\n")
    print("Running the full analysis on it:\n")
    main(out)


def _neutralize_torchcodec():
    """Stub out a broken torchcodec, as the original pipeline does.

    The original set sys.modules entries to bare ModuleType objects, whose
    __spec__ is None. `datasets` (imported by sentence-transformers) calls
    importlib.util.find_spec("torchcodec"), which raises ValueError on a module
    with __spec__ None. Attaching a real ModuleSpec keeps the stub working
    without breaking find_spec.
    """
    import importlib.machinery
    import types
    for name in ("torchcodec", "torchcodec.decoders"):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
            sys.modules[name] = mod
    sys.modules["torchcodec.decoders"].AudioDecoder = None
    sys.modules["torchcodec.decoders"].VideoDecoder = None


def load_labse():
    """-> [(name, encode_fn)] candidate embedders.

    The original get_embedder() wraps the sentence-transformers import in
    `except Exception` and silently falls back to raw transformers with CLS
    pooling. Those two produce DIFFERENT embeddings, and nothing in
    severity_results.json records which one ran. So we offer both and let
    calibration decide which reproduces the JSON.
    """
    _neutralize_torchcodec()
    cands = []
    try:
        from sentence_transformers import SentenceTransformer
        print("  [ok] sentence-transformers importable; loading LaBSE ...")
        m = SentenceTransformer("sentence-transformers/LaBSE")
        cands.append(("st", lambda t: m.encode(list(t), batch_size=64,
                                               convert_to_numpy=True,
                                               show_progress_bar=False)))
    except Exception as e:
        print(f"  [--] sentence-transformers unavailable ({type(e).__name__}: {e})")
        print("       -> your original run would have hit the same fallback.")
    try:
        import numpy as np
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer
        print("  [ok] transformers importable; loading LaBSE (CLS pooling) ...")
        tok = AutoTokenizer.from_pretrained("sentence-transformers/LaBSE")
        mdl = AutoModel.from_pretrained("sentence-transformers/LaBSE").eval()

        @torch.no_grad()
        def enc_hf(texts, batch=64):
            texts = list(texts)
            out = []
            for i in range(0, len(texts), batch):
                b = tok(texts[i:i + batch], padding=True, truncation=True,
                        max_length=128, return_tensors="pt")
                emb = mdl(**b).last_hidden_state[:, 0]
                out.append(F.normalize(emb, p=2, dim=1).cpu().numpy())
            return np.concatenate(out)

        cands.append(("hf_cls", enc_hf))
    except Exception as e:
        print(f"  [--] transformers fallback unavailable ({type(e).__name__}: {e})")
    if not cands:
        print("\n  [STOP] no LaBSE embedder could be loaded. On the server:")
        print("         pip install sentence-transformers    # or at least transformers")
        return None
    return cands


def labse_distance(refs, hyps, encode):
    import numpy as np
    a, b = encode(list(refs)), encode(list(hyps))
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    # Original clips to [0, 2], NOT [0, 1]: opposed embeddings can exceed 1.
    return [float(v) for v in np.clip(1.0 - np.sum(a * b, axis=1), 0.0, 2.0)]


def which_embedder(path, n=200):
    """Identify which encoder produced the `score` column, on a small sample.

    The stored scores came from whichever candidate won calibration. Re-encoding
    a couple of hundred LaBSE-instrument rows with each candidate and comparing
    against those scores answers it in about a minute instead of re-running the
    whole pipeline."""
    rows = [r for r in load(path) if r["language"] not in CHAR_INSTRUMENT_LANGS]
    if not rows:
        print("No LaBSE-instrument rows in this file.")
        return
    key = (rows[0]["model"], rows[0]["language"])
    sample = [r for r in rows if (r["model"], r["language"]) == key][:n]
    print(f"Checking {len(sample)} rows from {key} against the stored scores.\n")
    cands = load_labse()
    if cands is None:
        return
    for name, enc in cands:
        d = labse_distance([r["reference"] for r in sample],
                           [r["hypothesis"] for r in sample], enc)
        diff = sum(abs(a - b["score"]) for a, b in zip(d, sample)) / len(sample)
        verdict = "MATCH -- this produced your scores" if diff < 1e-4 else "does not match"
        print(f"  {name:6s} mean |difference| {diff:.6f}   {verdict}")
    print("\nIf hf_cls matches, severity_results.json came from the raw-transformers")
    print("CLS-pooling fallback, not sentence-transformers. Worth stating in the")
    print("reproducibility appendix.")


def main(path):
    if path.lower().endswith(".json"):
        return main_aggregates(path)
    rows = load(path)
    present = {(r["model"], r["language"]) for r in rows}
    missing = [(m, l) for m in MODEL_ORDER for l in LANG_ORDER if (m, l) not in present]
    print(f"Loaded {len(rows)} rows covering {len(present)}/48 model x language cells.")
    if missing:
        print(f"  {len(missing)} cells absent, e.g. {missing[:6]}")
        print("  -> sensitivity verdict + tab_sev_lang.tex need all 48; example rows do not.")
    print()

    # sanity: instrument column consistent with language
    bad = [r for r in rows if (r["language"] in CHAR_INSTRUMENT_LANGS) != (r["instrument"] == "char")]
    if bad:
        print(f"[WARN] {len(bad)} rows where instrument does not match the "
              f"santali/bodo=char convention -- check your export.\n")

    base_table, base_levels = levels_for(rows, THRESHOLDS)

    # cross-check stored levels, if provided
    if rows and rows[0].get("level") and not USE_STORED_LEVELS:
        mism = sum(1 for r, lv in zip(rows, base_levels)
                   if r["level"].strip().capitalize() != lv)
        tag = "OK" if mism == 0 else "MISMATCH"
        print(f"[{tag}] re-derived levels vs CSV `level` column: {mism} mismatches "
              f"/ {len(rows)} rows."
              + ("" if mism == 0 else "  -> fix FORCE_MINOR_WER_MAX / score definition "
                                      "before trusting anything below.") + "\n")

    # ---- 1. threshold sensitivity ----------------------------------------
    print("=" * 72)
    print(f"1. THRESHOLD SENSITIVITY (+/-{SHIFT})")
    print("=" * 72)
    base_stats = tier_stats(base_table, LINEAR_W)
    hi_stable, sc_stable = True, True
    for d in (-SHIFT, +SHIFT):
        sh = tuple(t + d for t in THRESHOLDS)
        st = tier_stats(levels_for(rows, sh)[0], LINEAR_W)
        for tier in ("HRL", "LRL"):
            if ranking(st, tier, 0) != ranking(base_stats, tier, 0):
                hi_stable = False
                print(f"  [CHANGE] HI ordering, {tier}, thresholds {sh}:")
                print(f"           base : {ranking(base_stats, tier, 0)}")
                print(f"           shift: {ranking(st, tier, 0)}")
            if ranking(st, tier, 1) != ranking(base_stats, tier, 1):
                sc_stable = False
                print(f"  [CHANGE] %s+c ordering, {tier}, thresholds {sh}:")
                print(f"           base : {ranking(base_stats, tier, 1)}")
                print(f"           shift: {ranking(st, tier, 1)}")
        # the specific reported contrasts must keep their direction too
        for claimed, m, l in TEXT_CLAIMS_SC:
            t = levels_for(rows, sh)[0]
            ic = t.get(("indicconformer", l))
            gm = t.get((m, l))
            if ic and gm and pct(gm, ("Severe", "Critical")) <= pct(ic, ("Severe", "Critical")):
                sc_stable = False
                print(f"  [CHANGE] contrast {DISPLAY[m]} vs IndicConformer on "
                      f"{LANG_DISPLAY[l]} no longer holds at {sh}")
    print()
    if hi_stable and sc_stable:
        print("  VERDICT: uncomment VARIANT A in Sec 3.5 (all orderings + contrasts stable).")
    elif hi_stable:
        print("  VERDICT: uncomment VARIANT B only (HI orderings stable; some %s+c detail moved).")
    else:
        print("  VERDICT: uncomment NEITHER. Rankings move under +/-0.05; the paper needs an")
        print("           honest caveat instead -- send me this output and we will write it.")

    # ---- bonus: convex-weight claim of Appendix C ------------------------
    conv = tier_stats(base_table, CONVEX_W)
    ok = all(ranking(conv, t, 0) == ranking(base_stats, t, 0) for t in ("HRL", "LRL"))
    print(f"\n  Appendix C convex-weight (1,2,4,8) claim: {'PASS' if ok else 'FAIL'}"
          f" (ranking by HI {'unchanged' if ok else 'CHANGES -- fix the appendix text!'})")

    # ---- 2. per-language appendix table ----------------------------------
    print("\n" + "=" * 72)
    print("2. WRITING tab_sev_lang.tex")
    print("=" * 72)
    lines = [r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{l" + "c" * len(LANG_ORDER) + "}", r"\toprule",
             "Model & " + " & ".join(
                 LANG_DISPLAY[l] + (r"$^\dagger$" if l in CHAR_INSTRUMENT_LANGS else "")
                 for l in LANG_ORDER) + r" \\", r"\midrule"]
    best = {l: min((harm_index(base_table[(m, l)], LINEAR_W), m)
                   for m in MODEL_ORDER if base_table.get((m, l)))[1]
            for l in LANG_ORDER if any(base_table.get((m, l)) for m in MODEL_ORDER)}
    for m in MODEL_ORDER:
        cells = []
        for l in LANG_ORDER:
            c = base_table.get((m, l))
            if not c:
                cells.append("--")
                continue
            cell = f"{harm_index(c, LINEAR_W):.2f}\\,/\\,{pct(c, ('Severe', 'Critical')):.1f}"
            cells.append(r"\textbf{%s}" % cell if best.get(l) == m else cell)
        lines.append(DISPLAY[m] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open("tab_sev_lang.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("  wrote tab_sev_lang.tex -- move it next to main.tex, then uncomment the")
    print("  appendix section (sec:appendix-sevlang) and the pointer in Sec 4.4.")

    # ---- 3. verify in-text figures ---------------------------------------
    print("\n" + "=" * 72)
    print("3. IN-TEXT FIGURE VERIFICATION")
    print("=" * 72)
    for claimed, m, l in TEXT_CLAIMS_SC:
        c = base_table.get((m, l))
        if not c:
            print(f"  [n/a ] {DISPLAY[m]} on {LANG_DISPLAY[l]}: not in this dataset")
            continue
        got = pct(c, ("Severe", "Critical"))
        tag = "PASS" if abs(got - claimed) < 0.05 else "FAIL"
        print(f"  [{tag}] {DISPLAY[m]} on {LANG_DISPLAY[l]}: text says {claimed}%s+c, "
              f"recomputed {got:.1f}")
    ic = [(l, base_table[('indicconformer', l)]) for l in LANG_ORDER
          if base_table.get(('indicconformer', l))]
    if ic:
        print("  IndicConformer benign share (Minor+Moderate) per language:")
        for l, c in ic:
            print(f"    {LANG_DISPLAY[l]:9s} Minor {pct(c, ('Minor',)):5.1f}   "
                  f"Min+Mod {pct(c, ('Minor', 'Moderate')):5.1f}")
    sc = [pct(base_table[(m, l)], ("Severe", "Critical"))
          for m in GENERAL_MODELS for l in LRL if base_table.get((m, l))]
    if sc:
        tier = [sum(pct(base_table[(m, l)], ("Severe", "Critical")) for l in LRL) / len(LRL)
                for m in GENERAL_MODELS
                if all(base_table.get((m, l)) for l in LRL)]
        msg = f"  general-model s+c on LRL: per-language MIN {min(sc):.1f}"
        if tier:
            msg += (f"; tier-averaged MIN {min(tier):.1f} "
                    f"({'PASS' if min(tier) > 50 else 'FAIL'} for the tier-averaged claim)")
        print(msg)

    # ---- 4. example candidates for tab_examples.tex ----------------------
    print("\n" + "=" * 72)
    print("4. CANDIDATE ROWS FOR tab_examples.tex (top 3 each; pick one, paste, done)")
    print("=" * 72)
    lv = {id(r): b for r, b in zip(rows, base_levels)}

    def emit(title, cands, model_disp, lang_disp, sev):
        print(f"\n  --- {title} ---")
        if not cands:
            print("  (no matching rows found -- check filters/CSV)")
        for r in cands[:3]:
            # Always label with the row's own model: filters that admit several
            # models must not inherit a hardcoded name.
            model_disp = DISPLAY.get(r["model"], r["model"])
            print(f"  utt={r['utt_id']}  wer={r['wer']:.2f}  d={r['score']:.3f}  model={model_disp}")
            print(f"  {lang_disp} & {model_disp} & {wrap_script(truncate(r['reference']))} "
                  f"\\emph{{([gloss])}} & {wrap_script(truncate(r['hypothesis']))} "
                  f"\\emph{{([gloss])}} & {sev} \\\\")

    hin_crit = sorted((r for r in rows if r["model"] == "whisper" and r["language"] == "hindi"
                       and lv[id(r)] == "Critical" and 5 <= len(r["reference"].split()) <= 15),
                      key=lambda r: -r["score"])
    emit("Row 1: Critical, Whisper on Hindi", hin_crit, "Whisper-v3", "Hindi", "Critical")

    # Any script other than Ol Chiki counts as wrong-script. Using a Devanagari
    # test here was wrong: the danda (U+0964) lives in the Devanagari block but is
    # shared punctuation, so Bengali output containing it matched spuriously.
    sant_ws = sorted((r for r in rows if r["language"] == "santali"
                      and r["model"] in GENERAL_MODELS
                      and OL_CHIKI.search(r["reference"])
                      and dominant_script(r["hypothesis"]) not in ("OlChiki", "empty/other")),
                     key=lambda r: -r["score"])
    emit("Row 2: wrong-script Santali (Ol Chiki reference, non-Ol-Chiki output)",
         sant_ws, None, "Santali", "Critical")

    bodo_nh = sorted((r for r in rows if r["language"] == "bodo"
                      and r["model"] == "indic-seamless" and r["wer"] > 1.0),
                     key=lambda r: -r["wer"])
    emit("Row 3: net-hallucinated Bodo, Indic-Seamless (WER > 1)", bodo_nh,
         "Indic-Seaml.", "Bodo", "Critical")

    ic_minor = sorted((r for r in rows if r["model"] == "indicconformer"
                       and r["language"] == "hindi" and lv[id(r)] == "Minor" and r["wer"] > 0),
                      key=lambda r: r["score"])
    emit("Row 4: Minor, IndicConformer on Hindi (nonzero WER, benign)", ic_minor,
         "IndicConf.", "Hindi", "Minor")

    script_audit(rows)

    print("\nDone. Remember: glosses are yours to write -- the script cannot translate.")


def _usage(msg):
    print(f"ERROR: {msg}\n", file=sys.stderr)
    print("Usage:", file=sys.stderr)
    print("  python severity_analysis.py <decode_dir> <severity_results.json>", file=sys.stderr)
    print("  python severity_analysis.py <per_utterance.csv>", file=sys.stderr)
    print("  python severity_analysis.py <severity_results.json>", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    import os
    args = sys.argv[1:]
    print(f"severity_analysis.py starting; {len(args)} argument(s): {args}", flush=True)
    if len(args) == 2:
        d, j = args
        if j == "--which-embedder":
            if not os.path.exists(d):
                _usage(f"file does not exist: {d!r}")
            which_embedder(d)
            sys.exit(0)
        if not os.path.exists(d):
            _usage(f"first argument does not exist: {d!r}")
        if not os.path.isdir(d):
            _usage(f"first argument is not a directory: {d!r}")
        if not os.path.exists(j):
            _usage(f"second argument does not exist: {j!r} "
                   f"(resolved from cwd {os.getcwd()!r})")
        main_directory(d, j)
    elif len(args) == 1:
        p = args[0]
        if not os.path.exists(p):
            _usage(f"file does not exist: {p!r} (resolved from cwd {os.getcwd()!r})")
        if os.path.isdir(p):
            _usage(f"{p!r} is a directory; directory mode also needs the JSON as a "
                   f"second argument")
        main(p)
    else:
        _usage(f"expected 1 or 2 arguments, got {len(args)}")