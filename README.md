# Heard or Unheard?

**A Fairness Audit of Foundation ASR Models Across India's Resource Spectrum**

Speech models advertise broad multilingual coverage, but advertised support is not the same as usable transcription. This repository holds the model outputs, analysis scripts and results of an audit of six ASR systems on eight Indian languages, along three axes:

- **Coverage:** can the model transcribe the language at all?
- **Disparity:** how large is the error gap between high- and low-resource languages?
- **Severity:** how much meaning do the errors destroy?

## Setup

| | |
|---|---|
| **Models** | IndicConformer-600M, MMS-1B-all, SeamlessM4T-v2-large, Indic-Seamless, OWSM v4 (medium, 1B), Whisper-large-v3 |
| **High-resource (HRL)** | Hindi, Tamil, Urdu, Bengali |
| **Low-resource (LRL)** | Kashmiri, Dogri, Santali, Bodo |
| **Data** | IndicVoices validation split, about 2 hours per language |

## Results

Tier-averaged scores; lower is better in every column.

| Model | HRL WER | LRL WER | LRL languages with WER > 1 | HRL severe + critical | LRL severe + critical |
|---|---|---|---|---|---|
| **IndicConformer** | **0.185** | **0.317** | **0/4** | **1.2%** | **5.6%** |
| MMS | 0.550 | 0.969 | 2/4 | 21.2% | 53.9% |
| SeamlessM4T | 0.599 | 1.417 | 3/4 | 9.9% | 62.3% |
| Indic-Seamless | 0.443 | 1.636 | 3/4 | 7.2% | 70.0% |
| OWSM | 0.764 | 1.028 | 2/4 | 26.8% | 54.1% |
| Whisper-large-v3 | 0.630 | 1.285 | 3/4 | 18.4% | 55.5% |

- **Coverage comes first.** IndicConformer is the only system usable on all eight languages. Every other model exceeds WER 1 on at least two low-resource languages.
- **Nominal support can be hollow.** MMS, SeamlessM4T and OWSM list Santali, yet all exceed WER 1 on it, and SeamlessM4T and OWSM never write it in its own script (Ol Chiki).
- **WER alone misleads.** Tamil's rich morphology inflates its WER, so CER and severity are reported alongside it.

## Repository layout

Everything is under [`impact/`](impact):

| Path | Contents |
|---|---|
| `cis/<model>/` | Per-utterance references and predictions, one CSV per language (`m4t` is SeamlessM4T) |
| `cis/bootstrap_ci_*.json` | Bootstrap confidence intervals for each model |
| `severity_analysis/` | Severity scripts, outputs and per-utterance scores (`per_utterance_severity.csv`) |
| `whisper/`, `meta_MMS/` | Inference scripts, logs and outputs for Whisper and MMS |
| `owsm/` | OWSM predictions |

Model weights are not included; download them from their original sources. Some scripts contain absolute paths that you will need to change.

## Severity scoring

Each utterance is scored by the semantic distance between reference and prediction: LaBSE cosine distance for six languages, and normalised character distance for Santali and Bodo.

| Level | Distance |
|---|---|
| Minor | ≤ 0.15 |
| Moderate | 0.15 – 0.35 |
| Severe | 0.35 – 0.60 |
| Critical | > 0.60 |

This is an automatic proxy, not human annotation. Santali and Bodo scores should not be compared in absolute terms with those of the other languages.

## Data source

Transcripts and speaker metadata come from [IndicVoices](https://aclanthology.org/2024.findings-acl.639/) (Javed et al., 2024). Please follow its licence and cite it when reusing this data.
