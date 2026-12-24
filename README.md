# Noise In, Harm Out

Code, data, and analysis for *Severity-Weighted Evaluation of Acoustic Noise in Clinical Scribe Pipelines*. The reported paired severity estimates cover the same 11 consultations.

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

The verifier recomputes the paired means and 95% intervals using 10,000 consultation bootstrap draws with seed 42. The renderer writes the rebuilt figures and tables to `analysis/generated/`. These steps require no API key.

| Folder | Contents |
| --- | --- |
| [analysis/paired_results](analysis/paired_results/) | Sol and legacy run metrics, paired estimates, availability, and sensitivity analyses |
| [analysis/physician_audit](analysis/physician_audit/) | Aggregate physician grades, agreement, and paired comparisons |
| [analysis/model_comparison](analysis/model_comparison/) | Claude Opus 5.5 and Sol comparison for all 1,258 available extracts in the extended panel |
| [analysis/figures](analysis/figures/) and [analysis/tables](analysis/tables/) | Figures and tables used in the paper |
| [analysis/legacy](analysis/legacy/) | Historical analysis scripts, inputs, and saved outputs |
| [audio_corruption](audio_corruption/) and [asr](asr/) | Audio mixing, ASR scripts, and speaker-segment annotations |
| [generated_transcripts](generated_transcripts/) and [results](results/) | Archived ASR transcripts and evaluation outputs |

## Rerun earlier pipeline stages

Install SciPy and statsmodels to rerun the historical statistics with `python analysis/legacy/reviewer_analysis.py`. The legacy judge and prompt scripts require provider credentials. The diarization script requires reference RTTMs.

Audio regeneration requires PriMock57 clean audio and the BBC Rewind clips listed in the paper. Run `python audio_corruption/merge_corrupt.py --clean-dir /path/to/clean --noise-dir /path/to/clips`. Each ASR script documents its model and input settings. The paper appendix contains the note-generation and judge prompts.

The reported estimates use saved extracts and coded consultation-level inputs. Individual physician worksheets, audit keys, and private judge logs stay in the controlled study workspace.
