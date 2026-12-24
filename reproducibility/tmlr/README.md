# TMLR revision reproducibility bundle

The original repository provides the historical pipeline. This directory records
the revised analysis of the same 11 consultations, using the archived note
extracts. The upstream data snapshot used for the historical archive is
64d0935af1b1ec97642179a2f099c739a8679e8b. The verified analysis used packaged
transcripts to keep the input consistent where a local working copy had drifted.

- **primary/** contains the consultation estimates and aggregate outputs for
  paired effects, error counts, omission composition, availability, and sensitivity.
  The numeric run-level export includes the matched design, WER, score components,
  and availability for all 3,861 archived slots.
  The severe-noise H increase is 9.20 under Sol and 3.93 under legacy grading
  on the same 1,150 pairs.
- **physician_audit/** contains de-identified consultation-level H contrasts and
  aggregate audit results. The audit covers 127 extracts and five unavailable slots.
  On the same 32 clean-to-severe pairs, H increased by 2.85 under adjudicated
  physician grades and 7.08 under Sol.
- **automated_extended/** contains the complete Claude Opus 5.5 versus Sol
  matched analysis, agreement summaries, and coded consultation effects for
  the same 11 consultations. All 1,258 available extracts were scored.
- **tables/** and **figures/** contain the primary analysis table sources and PDF
  figures used in the manuscript.

From the repository root, run:

    python3 -m venv .venv-verify
    source .venv-verify/bin/activate
    python -m pip install -r reproducibility/tmlr/requirements.txt
    python reproducibility/tmlr/verify_results.py

To regenerate the primary plots and core tables from the saved summaries, run
python reproducibility/tmlr/render_primary.py. Generated files appear under primary/.
The regenerated forest uses the released consultation labels.

The verifier recomputes the reported H intervals from the saved case contrasts,
with equal consultation weights and 10,000 bootstrap draws. Both workflows
use seed 42. The primary analysis uses NumPy's generator. The physician comparison
uses Python's random generator with successive draws across SNR conditions. Differences in interval endpoints reflect the
resampling implementations.

The bundle supports verification of the published statistics from derived data.
It excludes the private physician worksheets, annotation records, audit keys,
new raw dialogue and note excerpts, model requests and responses, and credentials.
Exact relabeling from individual audit records or rerunning judge inference
requires the controlled working files and applicable permissions.
