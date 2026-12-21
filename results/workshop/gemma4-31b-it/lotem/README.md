# Lotem workshop checks for team review

These exploratory results use the same 50 matched IDs and archived Gemma inputs. They are separate from the Phase 1 reproduction. P3 is shown only in the listener comparison. No shared code or input files were edited.

## Segmentation and listener behavior

The existing dialogue-act pipeline uses native SwDA rows for humans and the repository sentence splitter within cleaned generated turns. The comparable alternate segmentation merges consecutive human rows by caller, then runs that same sentence splitter within each human and Gemma turn. The CSVs count units under both routes for the 50 matched human calls. The new common units still need tagging before dialogue-act distances can be recomputed.

For turn position, both corpora use the established eight-form lexicon. A standalone match consumes the whole turn apart from punctuation. A turn-opening match starts the turn and leaves lexical material. Later matches are tracked separately. Each turn is counted in at most one category. These are lexical candidates and can include answers, agreements, or ordinary uses of a word. Review a paired sample manually before treating them as functional backchannels.

Each category is reported both per 100 eligible analyzed turns pooled across calls and as a mean of call-level rates. The paired C3 contrast is P3 minus P1 in events per 100 analyzed turns, averaged over the same 50 IDs. The interval resamples IDs jointly across the pair using 10,000 percentile bootstrap draws and seed 20261215. A zero-width interval when all pairs are zero describes this observed estimator and does not establish an exactly zero population effect.

## Exact overlap

The initial comparison uses 4-, 8-, 12-, and 20-word windows after NFKC normalization, lowercasing, apostrophe normalization, and punctuation removal. Generated turns are concatenated without speaker labels. Each window is counted at most once per reference. The exact two deterministic P2 examples are compared with the same-ID outputs at P0, P1, and P2. A second reference uses the matched Switchboard call. The example windows never cross from one example to the other. Rates divide matching windows by all generated windows for the indicated n. The full-corpus screen compares the 450 main-condition calls with all 1,155 Switchboard calls at n=8, 12, and 20. It found one twelve-word window and no twenty-word window. Manual scrutiny of candidate spans remains pending. Text matches do not establish training-data memorisation.

## Corrected ALIGN

The baseline is the mean cosine among all opposite-speaker pairs at turn lag two or greater, within each call. Subtract it from the opposite-speaker adjacent-pair mean. Full-turn adjacent cosine reproduced the original export within 0.000001 on all 550 calls. The sensitivity clips cleaned turns to 15 whitespace words before original ALIGN preparation. Both variants keep the original reference vocabulary and Google News vectors. The condition summaries average calls equally. The main and listener views keep P3 separate.

## Pending checks
- The original statement/opinion annotation table is available. Its historical counts are 1 of 15 Statement units called Opinion and 7 of 37 Opinion units called Statement. It does not measure Gemma-specific tagger error. Merge the two categories on both sides before recomputing JSD.
- After the existing checkpointed inference completes, evaluate the original label output and the merged-label sensitivity. Then run a separate common-segmentation analysis with the same pinned tagger.
- Agree on the per-call JSD reference and fit the architecture-by-prompt analysis only to P0 through P2, preserving repeated target IDs. Resample target IDs jointly for confidence intervals. Treat the P3 comparison separately.
