---
title: "Results review: Elotem's checklist and Qwen3.5-9B C1–C4"
subtitle: "Status on 12 December 2026, for review with Sham"
---

# 1. Summary

**What we have:** 800 new Qwen3.5-9B Switchboard conversations (C1–C4 × P0–P3, 50 each),
64 Map Task dialogues (C1/C2), and every analysis Elotem asked for, except the Map Task
agent runs and the Map Task scoring.

**The five main findings:**

1. **Writing the whole conversation at once (C1) is the most human-like.** C1 is closest to
   human dialogue-act use at every prompt level, for both Vicuna and Qwen, with and without
   merging statement and opinion.
2. **The generation architecture matters more than the prompt.** In one statistical model,
   architecture explains 34% of the variation in dialogue-act distance and the prompt 15%
   (Qwen); for Vicuna, 9% against 2%.
3. **LLMs almost never just listen.** About 24% of human turns are pure listening ("uh-huh",
   "yeah"). The models produce 0–0.1%, in all four architectures, even when the prompt
   explicitly allows it (P3).
4. **LLMs align a little more than humans, but much less than it first looked.** Most of the
   raw alignment gap comes from long turns. After Elotem's correction, a small real gap
   remains (about +0.01 to +0.11), and under the strictest length check it disappears for
   some Qwen conditions.
5. **No memorisation.** Generated conversations share almost no 8-word sequences with
   Switchboard (at or near the level of real calls with each other), and nothing is copied
   from the examples in the P2 prompt.

# 2. Elotem's checklist: status

| # | What Elotem asked | Status |
|---|---|---|
| 1 | Check that alignment isn't just turn length: non-adjacent baseline, subtract it, length check, then decide | **Done**, all four steps (section 4) |
| 2 | Merge statement and opinion; check C1 is still closest and agents still farthest | **Done** (section 5) |
| 3 | Error bars (per-conversation bootstrap) and one stats test with architecture and prompt | **Done**, for Vicuna and Qwen (section 6) |
| 4 | Test the listener gap directly by giving permission for short listening turns | **Done**, for C1–C4 (section 7) |
| 5a | Second domain: Map Task | **Partly done**: maps, prompts, scoring code, C1/C2 generated. Not done: C3/C4, route and move scoring (section 8) |
| 5b | Check for memorisation | **Done** (section 9) |

# 3. Data generated (all in the repo)

| | Switchboard | Map Task |
|---|---|---|
| C1: one model writes the whole conversation | 200 (50 × P0–P3) | 32 |
| C2: one model, turn by turn | 200 | 32 |
| C3: two Qwen agents | 200 | not run |
| C4: Qwen agent (A) and Gemma 4 31B agent (B) | 200 | not run |

- **Prompts:** P0, P1 and P2 are the paper's three prompt levels. P3 is P1 plus one sentence
  allowing a turn that is only a brief listener response (the listener test).
- **Settings:** NF4 quantisation, thinking off, seed 20261115, Diyar's code at commit
  `6793f6c`. All 400 C3/C4 conversations pass Diyar's validation script.
- **Run report:** `reports/qwen35-9b-run.md` (versions, settings, pilot, counts, runtime, cost).
- **Cost of C3/C4:** $19.43 in total (pilot $3.03, C3 $7.75, C4 $8.65). It was more than the
  $14 estimate, mainly because stopped pods waited for free GPUs and one pod idled.

# 4. Item 1 — Is alignment just turn length?

**Why:** LLM turns are much longer than human turns, and long turns look similar to *any*
other turn. So a high alignment score could come from length alone.

**What we did (Elotem's exact steps):**

1. *Baseline:* in each conversation, the similarity between turns of the two speakers that
   are at least 5 turns apart.
2. *Real alignment:* similarity of neighbouring turns minus that baseline.
3. *Length check:* repeated with every turn cut to its first 15 words, and again using only
   pairs of similar length (the shorter turn at least half the longer).

**Result: corrected alignment, LLM minus humans** (positive = LLMs align more):

| | Full turns | First 15 words | Similar-length pairs |
|---|---|---|---|
| Vicuna, all 12 conditions | +0.043 to +0.108 | +0.041 to +0.083 | +0.024 to +0.072 |
| Qwen C1 | +0.076 to +0.081 | +0.068 to +0.070 | P0 +0.027; P1–P3 about +0.01 (not different from humans) |
| Qwen C2 | +0.039 to +0.052 | +0.037 to +0.053 | +0.017 to +0.028 |
| Qwen C3 | +0.049 to +0.060 | +0.033 to +0.042 | P0 +0.019; P1–P3 about +0.01 (not different) |
| Qwen C4 | +0.042 to +0.064 | +0.025 to +0.050 | +0.004 to +0.011 (not different) |

**How to read it:** without correction, LLMs look 0.1–0.4 above humans. After the
correction, the gap is 0.01–0.11. So most of the raw difference was length, but a real part
remains: LLM turns are closer to the previous turn than to the rest of the conversation,
and human turns are not.

**Decision:** keep the alignment figure and report the corrected numbers. Add the caveat
that under the strictest check (similar-length pairs), the extra alignment disappears for
Qwen C1, C3 and C4 at most prompt levels; it holds for every Vicuna condition and for Qwen C2.

**Suggested wording:** "After subtracting a non-adjacent baseline, LLM conversations still
align more than human ones, but the gap is a fraction of the raw one, and for Qwen it
largely disappears when only turns of similar length are compared."

Files: `results_workshop/alignment_baseline/`, script `analysis/alignment_baseline.py`.

# 5. Item 2 — Dialogue acts with statement and opinion merged

**Why:** the tagger separates statements and opinions less reliably than any other pair of
categories. If the main ranking only held because of that split, it would be fragile.

**Distance from human dialogue-act use** (Jensen–Shannon; lower = more human-like),
original / merged:

| Vicuna | P0 | P1 | P2 |
|---|---|---|---|
| C1 | 0.131 / 0.117 | 0.123 / 0.110 | 0.129 / 0.115 |
| C2 | 0.244 / 0.158 | 0.167 / 0.122 | 0.188 / 0.149 |
| C3 | 0.189 / 0.143 | 0.153 / 0.115 | 0.198 / 0.144 |
| C4 | 0.183 / 0.149 | 0.223 / 0.163 | 0.185 / 0.162 |

| Qwen | P0 | P1 | P2 | P3 |
|---|---|---|---|---|
| C1 | 0.100 / 0.081 | 0.057 / 0.057 | 0.038 / 0.038 | 0.054 / 0.053 |
| C2 | 0.208 / 0.170 | 0.161 / 0.142 | 0.152 / 0.140 | 0.120 / 0.107 |
| C3 | 0.179 / 0.148 | 0.123 / 0.120 | 0.111 / 0.105 | 0.104 / 0.100 |
| C4 | 0.177 / 0.148 | 0.110 / 0.104 | 0.104 / 0.097 | 0.095 / 0.089 |

**Result:**

- **C1 is closest at every prompt level, for both models, merged or not.** This part of the
  claim is solid.
- **Which setup is farthest depends on the model.** With Vicuna, the agents (C4) are
  farthest on average and at P1–P2; at P0, C2 and C4 are about equal. With Qwen, C2 is
  farthest and the agents are in between.
- Vicuna C2-P0's distance is not caused by its repeated turns (removing them changes 0.158
  to 0.147). It comes from over-using opinions: 47% of its units, against 14% for humans.
- Qwen is about twice as close to humans as Vicuna (C1 mean about 0.06 vs 0.13).

**Decision:** report that the result holds when statement and opinion are merged, but make
the claim "C1 is closest", not "agents are farthest".

**Suggested wording:** "The result holds even when statement and opinion are merged: C1
remains closest to human dialogue-act use at every prompt level, for both models."

# 6. Item 3 — Error bars and one statistical test

**What we did:** computed the dialogue-act distance *per conversation*, a 95% bootstrap
interval for each condition (10,000 resamples), and one model on the main design (P0–P2):
distance ~ architecture × prompt.

**Qwen, mean distance per conversation [95% CI]** (humans: 0.035 [0.034, 0.036]):

| | P0 | P1 | P2 | P3 |
|---|---|---|---|---|
| C1 | 0.138 [0.121, 0.156] | **0.085** [0.079, 0.091] | **0.065** [0.060, 0.071] | 0.082 [0.074, 0.091] |
| C2 | 0.249 [0.225, 0.275] | 0.229 [0.210, 0.250] | 0.213 [0.196, 0.233] | 0.186 [0.168, 0.205] |
| C3 | 0.225 [0.203, 0.248] | 0.146 [0.136, 0.156] | 0.137 [0.126, 0.148] | 0.128 [0.118, 0.138] |
| C4 | 0.218 [0.199, 0.238] | 0.134 [0.123, 0.145] | 0.125 [0.116, 0.134] | 0.123 [0.113, 0.132] |

**Vicuna, mean distance per conversation [95% CI]:**

| | P0 | P1 | P2 |
|---|---|---|---|
| C1 | 0.224 [0.197, 0.253] | **0.183** [0.163, 0.205] | **0.194** [0.169, 0.222] |
| C2 | 0.325 [0.285, 0.366] | 0.268 [0.237, 0.301] | 0.293 [0.257, 0.332] |
| C3 | 0.299 [0.265, 0.336] | 0.244 [0.215, 0.274] | 0.293 [0.258, 0.329] |
| C4 | 0.264 [0.237, 0.293] | 0.271 [0.244, 0.300] | 0.256 [0.234, 0.278] |

**The statistical test (share of the variation each factor explains):**

| | Qwen (600 conversations) | Vicuna (600 conversations) |
|---|---|---|
| Architecture | **34%** (p < 1e-65) | **9%** (p < 1e-11) |
| Prompt | 15% (p < 1e-33) | 2% (p = 0.006) |
| Architecture × prompt | 2% (p = 0.001) | 1% (p = 0.31, not significant) |
| Same, controlling for conversation length | 32% vs 17% | 9% vs 2% |

**Result:** architecture explains about twice as much as the prompt for Qwen, and about
four to five times as much for Vicuna. This directly supports "architecture matters more
than prompting".

**Note:** per-conversation distances are larger than the pooled ones in section 5, because
a single short conversation has few units and its distribution is noisier. That is why the
model was refitted with conversation length as a control; the conclusion did not change.

Files: `results_workshop/qwen35-9b/da_distance_stats/`, `results/da_distance_stats/`,
script `analysis/da_distance_stats.py`.

# 7. Item 4 — The listener gap

**Why:** in real calls, about a quarter of turns are pure listening. LLMs produce almost
none. A reviewer could say the model simply didn't know it was allowed.

**What we did:** P3 is P1 plus one sentence: *"Whenever someone would really just be
listening while the other person talks, their turn can be nothing more than a brief
listener response of a word or two, and then the other person carries on."* It gives no
example words, so the model is not told what to say. P3 minus P1 isolates the effect of
the permission.

| | Listener-only turns, P1 | Listener-only turns, P3 (permission) |
|---|---|---|
| Humans (Switchboard) | 23.9% | |
| Qwen C1 | 0.0% | 0.1% |
| Qwen C2 | 0.0% | 0.1% |
| Qwen C3 | 0.0% | 0.0% |
| Qwen C4 | 0.0% | 0.0% |

**Result:** even with explicit permission, the models almost never just listen, in all four
architectures, including the agent setups where each speaker really waits for the other.
The gap is not caused by the prompt. This is the cleanest finding of the project.

**Suggested wording:** "About a quarter of human turns are pure listener responses; LLM
conversations contain almost none (≤ 0.1%), in every generation architecture, even when
the prompt explicitly allows such turns."

# 8. Item 5a — Second domain: the Map Task

**Why:** it answers "do the findings only hold for Switchboard chit-chat?". In the Map
Task, one speaker has a route on a map and the other must draw it on a slightly different
map, so they have to communicate to succeed, and success can be measured.

**Done:**

- all 16 maps converted to text and checked by hand;
- prompts where each agent sees only its own map;
- route-reconstruction scoring, with 27 automated tests;
- C1 and C2 generated, 32 dialogues each.

**Finding so far:** turn-by-turn generation (C2) gets stuck. 15% of its turns repeat an
earlier turn almost word for word, 27 of 32 dialogues contain such repeats, and 21 of 32
run to the 126-turn limit instead of finishing. (Map Task instructions naturally repeat some
phrases, so part of this is expected.)

**Not done:**

- **C3/C4**, the only setups where each speaker really doesn't know the other's map. Cost
  about $8 (pilot first), needs a top-up and Diyar's OK.
- **Scoring routes and dialogue moves** for the dialogues we have: about $0.60 on a GPU.

# 9. Item 5b — Memorisation

**Why:** Switchboard is public, so a model may have memorised it, and P2 shows the model two
real excerpts. If the conversations were copied, "human-like" would mean little.

**What we did:** checked every 8-word sequence in the generated conversations against all
1,155 Switchboard calls. As a baseline, the same check on real calls against all other calls.

| | Mean overlap | Max |
|---|---|---|
| Humans (each call vs all other calls) | 0.08% | 0.72% |
| Vicuna, 12 conditions | 0.04–0.41% | 3.8% |
| Qwen C1/C2 | 0.00–0.06% | 2.6% |
| Qwen C3/C4 | 0.01–0.02% | – |
| Copying from the P2 excerpts | 0.00% | 0.00% |

**Result:** the matches are everyday phrases ("what do you think about the idea of"), not
memorised passages. Vicuna is slightly above the human level in some conditions, but still
under half a percent.

**Suggested wording:** "Generated dialogues share almost no 8-word sequences with
Switchboard (at most 0.4%, comparable to the overlap between real calls) and none with the
excerpts shown in the prompt."

# 10. Other findings about the agents (C3/C4)

These come from the quality checks of the 400 new conversations. They are not bugs; they are
part of how far the agents are from human conversation.

| | C3-P0 | C3-P1 | C3-P2 | C3-P3 | C4-P0 | C4-P1 | C4-P2 | C4-P3 |
|---|---|---|---|---|---|---|---|---|
| Turns per conversation | 24.9 | 20.0 | 21.7 | 25.6 | 26.6 | 19.8 | 19.8 | 22.9 |
| Median words per turn | 87 | 69 | 55 | 40 | 99 | 69 | 57 | 46 |
| Turns ending in "?" | 65% | 61% | 53% | 51% | 75% | 60% | 51% | 51% |
| Stage directions ("(Laughs)") | 6.5% | 3.1% | 2.0% | 0.7% | 8.9% | 7.8% | 6.0% | 3.1% |
| Hit the 40-turn limit | 7 | 2 | 2 | 2 | 0 | 0 | 0 | 1 |

For comparison, humans use a median of 6 words per turn and end 6% of turns with a question.

- **Interview style:** the agents end most turns by passing a question back ("What about
  you?"). Humans rarely do.
- **Long, written-style turns:** 40–99 words per turn against 6 for humans.
- **Stage directions:** mostly from Gemma. The shared cleaning code removes them before any
  measurement.
- **Otherwise clean:** no empty turns, no token-cap hits, almost no repeated-turn loops,
  and most conversations end naturally with a goodbye.

# 11. My notes and caveats

1. **The safe main claim is "C1 is closest", not "agents are farthest".** The order of C2,
   C3 and C4 changes between Vicuna and Qwen.
2. **The alignment result is real but small,** and depends on how strictly length is
   matched. Report the corrected numbers, not the raw ones.
3. **ALIGN scores depend on which conversations are processed together.** We found this
   earlier; it should be mentioned as a methods caveat. Elotem's baseline method in section 4
   does not have this problem, because it is computed inside each conversation.
4. **The private raw logs of the C3 run were lost** (the pod was deleted before they were
   backed up). The C3 conversations themselves are complete and validated. This is stated in
   the run report.
5. **Aleen's outputs could not be checked** for completeness, because they are not in the
   shared repo yet.
6. **Branch name:** Diyar's instructions say `sham/qwen35-generation`; our work is on
   `claude/nifty-goodall-8oms7j`, which is already Diyar's pull request 10.
7. **The pilot conversations are kept private** and are not part of the data, as Diyar's
   instructions require.

# 12. Open decisions

1. **Map Task C3/C4:** run them (about $8, after Diyar's OK and a top-up), or report the
   Map Task with C1/C2 only.
2. **Map Task scoring** of routes and dialogue moves: about $0.60.
3. **Pull request into `main`** in Sham's repo, so the commits count on GitHub.
4. **Paper wording:** decide which of the suggested sentences above to use.

# 13. Where everything is

| What | Where |
|---|---|
| Generated conversations | `data/generated_workshop/qwen35-9b/`, `data/generated_maptask/qwen35-9b/` |
| Run report | `reports/qwen35-9b-run.md` |
| Alignment (item 1) | `results_workshop/alignment_baseline/` |
| Dialogue acts, Qwen (item 2) | `results_workshop/qwen35-9b/dialogue_acts/` |
| Error bars and stats (item 3) | `results_workshop/qwen35-9b/da_distance_stats/`, `results/da_distance_stats/` |
| Checklist with evidence | `results_workshop/advisor_checklist.md` |
| Short status PDF for Diyar | `results_workshop/advisor_status_for_diyar.pdf` |
