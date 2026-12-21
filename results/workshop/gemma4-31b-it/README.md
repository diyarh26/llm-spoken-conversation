# Gemma 4 C1–C3 workshop analysis

This directory contains Phase 1 results for Aleen Nijim's 500 completed Gemma production calls. The main comparison covers C1–C3 at P0–P2, with 50 calls per condition. The separate listener comparison adds 50 C3-P3 calls. [Meeting PDF](Gemma4_C1-C3_Analysis_Report.pdf) · [Tables](tables/) · [Figures](figures/) · [Run report](../../../reports/gemma4-31b-it-run.md)

The turn, backchannel, ALIGN, and original statistical checks are complete. The same-checkpoint CPU dialogue-act pass is still running. Dialogue-act distributions and divergence will be added after validation.

## Reproduce the existing evaluation

The inputs are the original JSONs and manifests in [the Gemma production dataset](../../../data/generated_workshop/gemma4-31b-it/). Verify filenames against the official target manifest and each record against its run manifest. [Provenance](provenance.json) records source revisions and hashes. Use the original repository code at the recorded source revision in an isolated checkout, with separate output paths. Extract the repository's Switchboard archive to the location required by [the project methods](../../../docs/methods.md) and preserve its upstream terms.

1. Evaluate cleaned turns with `analysis/evaluate_generated.py --switchboard --data_dir <input> --out_dir <output>`. For the P0–P2 comparison point it at the nine main condition directories. Evaluate P3 separately. Use the same topic-matched 50 human baseline in both displays. `turn_metrics_per_conversation_*.csv` omits the source file and topic fields.
2. Run `analysis/export_align.py --data-dir <input> --include-sb --pretrained-vectors <Google News word2vec archive> --work-dir <private scratch> --out <output CSV>`. The source exporter prepares its own units and compares adjacent turns. Split the numeric pairs into the main and listener views. Average valid pairs within a call, then average calls within a condition for the summary. The repository regression instead uses the pair-level data.
3. Run `analysis/alignment_checks.py --csv <pair CSV> --out <directory>` for each view. The script performs its within-call earlier/later check, last-two-pairs sensitivity, length-controlled regression and 5–40 word restriction. `analysis/stats.py` runs the original turn-length and marker checks, with its documented P2 marker exclusions. An analysis-only wrapper pointed the script's ALIGN CSV setting at the exported workshop pairs.
4. Run `analysis/dialogue_acts.py --generated-root <ten condition directories> --out-dir <private output> --no-figures` in the pinned tagger environment. This uses the original DialogTag classifier and the full SwDA human reference. Run `analysis/transition_weighted.py <private output>` for the original weighted coarse transition divergence. Separate C3-P3 from the main summary tables. Keep the prediction cache and any data containing text out of the publication directory.

Words per turn and lexical backchannel rates average call-level measurements. Dialogue-act distribution and divergence use pooled unit counts. The Stanford syntactic ALIGN columns are empty under the original exporter invocation. Pair-level ALIGN data are retained locally, and this directory publishes call means, condition means, and sensitivity tables.

## Workshop decisions still pending

The non-adjacent alignment baseline, first-15-word sensitivity, merged Statement/Opinion divergence, common segmentation, turn-opening backchannels, paired confidence intervals, factorial model, and corpus n-gram overlap remain open shared analysis tasks. The original hand-check supplies a Statement/Opinion confusion table for the original models. C4 remains pending. The draft PR leaves the original project results and shared analysis code in place.
