# Map Task route scoring: check of the automatic scorer (C1–C4 vs humans)

**Status: the automatic scores are not valid. Do not report them as results.**

## What was run

`python -m maptask.evaluate annotate` on an A40, 14 Dec 2026, code on branch
`claude/nifty-goodall-8oms7j` (Qwen3.5-9B reader, revision `c202236…`, NF4, thinking off).

- Generated: Qwen C1, C2, C3, C4, 32 dialogues each, all annotated.
- Humans: 96 of the 128 HCRC dialogues, spread round-robin over all 16 maps
  (the run was stopped at a fixed time to stay inside the budget).

For each dialogue a fresh model reads the follower's map plus the transcript and draws the
route; `route_deviation` is the mean distance between that drawing and the giver's real
route (0 = perfect). The same model also labels each turn with an HCRC move.

## Results (`evaluate_report_raw.txt`, `route_scores_per_dialogue.csv`)

| Source | n | Route not parsable | Route deviation, mean (median) | Move labels "uncodable" |
|---|---|---|---|---|
| Humans | 96 | 24 | 32.5 (31.4) | 97% |
| C1 | 32 | 3 | 29.7 (29.4) | 82% |
| C2 | 32 | 12 | 27.2 (25.9) | 90% |
| C3 | 32 | 7 | 26.0 (27.3) | 74% |
| C4 | 32 | 6 | 27.2 (24.8) | 84% |

### Chance baselines (same distance measure, no dialogue used)

| Baseline | Route deviation |
|---|---|
| Straight line from start to finish | **22.3** |
| The true route of a *different* map | **31.5** |

## Why the scores are not valid

1. **Below chance.** A straight line from start to finish scores better than every source,
   humans included, and humans score about the same as another map's route. The reader is
   not recovering routes from the dialogues, so the differences between sources are noise.
2. **Many reconstructions fail.** 25% of human and 38% of C2 routes could not be parsed at
   all. Several parsed ones repeat the same few points in a loop.
3. **Move tagging failed.** 74–97% of turns are "uncodable" (the reader's labels could not
   be matched to the turn count), and agreement with the gold human moves is 2.3%.
   The move percentages in the raw report are therefore meaningless.

The generated dialogues in `data/generated_maptask/` were **not** modified; the annotated
copies are kept outside the repo.

## What would make it valid (not done)

- Test the reader on human dialogues first and require it to beat the straight-line baseline.
- Use a stronger reader, or score with simple checks that need no drawing (e.g. does the
  follower mention the landmarks of the route in the right order).
- Tag moves turn by turn (or in small windows) instead of 30 turns at once.
