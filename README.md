# Noise In, Harm Out

Code, data, and analysis for *Severity-Weighted Evaluation of Acoustic Noise in Clinical Scribe Pipelines*. The paired estimates describe ASR transcripts and the facts that GPT-5-mini recorded in extracts from scribe drafts for 11 enacted consultations.

## Verify the results

Run from the repository root with Python 3.10 or newer:

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r analysis/requirements.txt
(cd analysis && shasum -a 256 -c SHA256SUMS)
python analysis/verify_results.py
python analysis/render_primary.py
~~~

The verifier recomputes the primary, physician-audit, and extended Opus 5.5 paired severity contrasts and 95% intervals from coded consultation effects. Each comparison uses 10,000 consultation bootstrap draws with seed 42. The audit checks also reproduce the physician and Sol Tier 1–2 contrasts, verify error detection agreement and recompute quadratic-weighted κ from the released tier confusion counts. The renderer writes the primary figures and selected analysis and physician-audit tables to `analysis/generated/`. These steps require no API key.

| Paper results | Released inputs and outputs |
| --- | --- |
| Main paired comparisons and Appendices G–I | [Paired results](analysis/paired_results/) include run metrics, consultation effects, fact-state summaries, pair coverage, and missing-extract bounds. |
| Physician audit and Appendix E | [Audit results](analysis/physician_audit/) include [coded effects for physicians, Sol, and Opus 4.6](analysis/physician_audit/consultation_H_deltas.csv), [coded physician and Sol Tier 1–2 effects](analysis/physician_audit/consultation_tier12_deltas.csv), [severity and error-count contrasts](analysis/physician_audit/paired_noise_contrasts.csv), [detection counts](analysis/physician_audit/class_counts_and_detection.csv), and [matched tier counts](analysis/physician_audit/matched_tier_confusion.csv). The Opus 4.6 files document coverage and model-to-model required-fact agreement on the audit panel. |
| Extended same-reference comparison and Appendix F | [Opus 5.5 results](analysis/model_comparison/) include the 1,258 available extracts, matched effects, and required-fact agreement. |
| Analysis displays | [Figures](analysis/figures/) and [tables](analysis/tables/) include the three-scorer audit tables used in the appendix. |

## Earlier pipeline stages

The [audio mixer](audio_corruption/) and [ASR scripts](asr/) document audio preparation and transcription. Audio regeneration requires PriMock57 clean audio and access to the BBC Rewind clips listed in the paper. The original crop offsets and realized SNR measurements are unavailable. The paper provides prompt listings. Exact reruns would also require the original rendered requests and model snapshots.

The [legacy analysis](analysis/legacy/) can be rerun with SciPy and statsmodels using `python analysis/legacy/reviewer_analysis.py`. The earlier judge and prompt scripts require provider credentials, and the diarization script requires reference RTTMs. The repository includes [ASR transcripts](generated_transcripts/) and [earlier evaluation outputs](results/).

The reported comparisons start from recorded scores and coded consultation summaries. Individual physician worksheets, audit keys, and private judge logs stay in the controlled study workspace.
