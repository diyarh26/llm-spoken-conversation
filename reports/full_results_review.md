---
title: "Results review: Elotem's checklist and Qwen3.5-9B C1–C4"
subtitle: "Status on 14 December 2026, for review with Sham"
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
| 5a | Second domain: Map Task | **Mostly done**: C1–C4 generated (32 each) and compared on loops and length. Route and move scoring was run but is not valid (worse than a straight line), so task success is still open (section 8) |
| 5b | Check for memorisation | **Done** (section 9) |
| 6 | Cut human and LLM text into units the same way; label each backchannel standalone vs turn opener | **Done** (section 7, last part) |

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

# How to read sections 4–9

Each item follows the same five steps:

- **Before:** what the paper had or claimed before the check.
- **The problem:** why that was not enough, or what a reviewer could object.
- **What we did:** how we tested it.
- **What we got:** the numbers.
- **Should we report it?** What the result tells us, and how to use it in the paper.

# 4. Item 1 — Is alignment just turn length?

**Before.** The paper measures *alignment*: how much a speaker reuses the meaning and words
of the turn just before. It scores how similar each turn is to the previous one, and the
LLM conversations scored much higher than humans. The paper presented this as "LLMs align
more than people".

**The problem.** LLM turns are much longer than human turns (often 40–100 words against
about 6). Long turns look similar to *any* other turn, because they share many common words
and their average meaning drifts toward "generic English". So the high score could come
from length alone, not from responding to the previous turn. Elotem noticed that the most
"aligned" setups were also the ones with the longest turns.

**What we did** (Elotem's exact steps):

1. *Baseline:* in each conversation, the similarity between turns of the two speakers that
   are at least 5 turns apart. These turns are not responding to each other, so their
   similarity is "background" similarity.
2. *Real alignment:* similarity of neighbouring turns minus that baseline. What is left is
   the extra similarity that comes from answering the previous turn.
3. *Length check:* everything repeated with every turn cut to its first 15 words, and again
   using only pairs of similar length (the shorter turn at least half the longer).

We did this for humans and for every condition, Vicuna and Qwen.

**What we got.** Real alignment, LLM minus humans (positive = LLMs align more):

| | Full turns | First 15 words | Similar-length pairs |
|---|---|---|---|
| Vicuna, all 12 conditions | +0.043 to +0.108 | +0.041 to +0.083 | +0.024 to +0.072 |
| Qwen C1 | +0.076 to +0.081 | +0.068 to +0.070 | P0 +0.027; P1–P3 about +0.01 (not different from humans) |
| Qwen C2 | +0.039 to +0.052 | +0.037 to +0.053 | +0.017 to +0.028 |
| Qwen C3 | +0.049 to +0.060 | +0.033 to +0.042 | P0 +0.019; P1–P3 about +0.01 (not different) |
| Qwen C4 | +0.042 to +0.064 | +0.025 to +0.050 | +0.004 to +0.011 (not different) |

Without the correction, LLMs looked 0.1–0.4 above humans. After it, the gap is 0.01–0.11.
For humans, neighbouring turns are no more similar than distant ones; for LLMs they are a
little more similar.

**Should we report it? Yes, with corrected numbers.**

- *What it tells us:* most of the old alignment gap was an artefact of long turns. A small
  real effect remains: LLM turns echo the previous turn a bit more than people do.
- *How strong:* robust for Vicuna (all 12 conditions, all three versions) and for Qwen C2.
  For Qwen C1, C3 and C4 it mostly disappears under the strictest length check.
- *In the paper:* keep the alignment figure, but replace the raw numbers with the corrected
  ones and add the caveat. This also protects the paper: a reviewer who raises the length
  objection is already answered.

**Suggested wording:** "After subtracting a non-adjacent baseline, LLM conversations still
align more than human ones, but the gap is a fraction of the raw one, and for Qwen it
largely disappears when only turns of similar length are compared."

Files: `results_workshop/alignment_baseline/`, script `analysis/alignment_baseline.py`.

# 5. Item 2 — Dialogue acts with statement and opinion merged

**Before.** One of the paper's main results is about *dialogue acts*: the job each piece of a
turn does. Examples: a statement ("We have two dogs"), an opinion ("Dogs are great
company"), a question, a backchannel ("yeah", "uh-huh"), agreement. For each condition we
count how often each act appears, and measure how far that mix is from the human mix (the
Jensen–Shannon distance: 0 means identical, higher means less human-like). The paper's
result: **C1 (one model writes the whole conversation) is the most human-like**, and the
agents are farthest.

**The problem.** The labels come from an automatic tagger, and its weakest point is telling
a **statement** from an **opinion**. In everyday talk the line is blurry ("it's pretty hot
here in the summer" could be either), and the tagger often mixes them up. So a reviewer
could say: maybe C1 only wins because the tagger mislabels statements and opinions
differently in different conditions, and the ranking is an artefact of the tagger.

**What we did.** We merged the two labels into one category, "statement or opinion", for
both the humans and the LLMs. Then we recomputed every distance and checked whether the
ranking stays the same. (Before merging, our recomputation gives exactly the paper's
published numbers, so the comparison is fair.)

**What we got.** Distance from human dialogue-act use (lower = more human-like),
original / merged:

| Vicuna | P0 | P1 | P2 |
|---|---|---|---|
| C1 | 0.131 / **0.117** | 0.123 / **0.110** | 0.129 / **0.115** |
| C2 | 0.244 / 0.158 | 0.167 / 0.122 | 0.188 / 0.149 |
| C3 | 0.189 / 0.143 | 0.153 / 0.115 | 0.198 / 0.144 |
| C4 | 0.183 / 0.149 | 0.223 / 0.163 | 0.185 / 0.162 |

| Qwen | P0 | P1 | P2 | P3 |
|---|---|---|---|---|
| C1 | 0.100 / **0.081** | 0.057 / **0.057** | 0.038 / **0.038** | 0.054 / **0.053** |
| C2 | 0.208 / 0.170 | 0.161 / 0.142 | 0.152 / 0.140 | 0.120 / 0.107 |
| C3 | 0.179 / 0.148 | 0.123 / 0.120 | 0.111 / 0.105 | 0.104 / 0.100 |
| C4 | 0.177 / 0.148 | 0.110 / 0.104 | 0.104 / 0.097 | 0.095 / 0.089 |

- **C1 is still closest to humans at every prompt level,** for both models, merged or not.
- **All distances get smaller,** because one source of difference is gone. C2 drops the
  most: a big part of its gap was using far too many opinions (Vicuna C2-P0: 47% of its
  units, against 14% for humans). Its repeated turns are not the cause; removing them only
  changes 0.158 to 0.147.
- **"Agents are farthest" only partly holds.** With Vicuna, the agents (C4) are farthest on
  average and at P1–P2; at P0, C2 and C4 are about equal. With Qwen, C2 is farthest and the
  agents are in between.
- Qwen is about twice as close to humans as Vicuna (C1 about 0.06 against 0.13).

**Should we report it? Yes, as a robustness check, and it changes one claim.**

- *What it tells us:* the main result ("C1 is the most human-like") does not depend on the
  tagger's weakest distinction. That makes it robust.
- *What changes:* the claim "agents are farthest" is not robust. It depends on the model
  (true for Vicuna, not for Qwen). The paper should lead with "C1 is closest" and describe
  the order of the others as model-dependent.
- *Extra insight:* part of what makes LLM talk unlike human talk is opinion over-use: the
  models state opinions far more often than people do in casual calls.

**Suggested wording:** "The result holds even when statement and opinion are merged: C1
remains closest to human dialogue-act use at every prompt level, for both models."

# 6. Item 3 — Error bars and one statistical test

**Before.** The paper gave one distance number per condition (all 50 conversations pooled
together), with no error bars and no statistical test. It claimed that "architecture matters
more than prompting" by looking at the numbers.

**The problem.** Without error bars, we can't tell whether a difference between two
conditions is real or just noise from which 50 conversations we happened to get. And
"architecture matters more than prompting" is a claim about two factors at once; it needs a
test that compares them directly.

**What we did.**

1. Computed the dialogue-act distance **per conversation** (not pooled), so each condition
   has 50 values.
2. **Bootstrap 95% interval** for each condition: resample the 50 conversations 10,000 times
   and see how much the average moves.
3. **One statistical model** on the main design (P0–P2): distance ~ architecture × prompt.
   It tells us what share of the differences each factor explains.
4. Refitted the model with conversation length as an extra factor, because short
   conversations give noisier distances.

**What we got.** Qwen, mean distance per conversation [95% interval] (humans: 0.035 [0.034, 0.036]):

| | P0 | P1 | P2 | P3 |
|---|---|---|---|---|
| C1 | 0.138 [0.121, 0.156] | **0.085** [0.079, 0.091] | **0.065** [0.060, 0.071] | 0.082 [0.074, 0.091] |
| C2 | 0.249 [0.225, 0.275] | 0.229 [0.210, 0.250] | 0.213 [0.196, 0.233] | 0.186 [0.168, 0.205] |
| C3 | 0.225 [0.203, 0.248] | 0.146 [0.136, 0.156] | 0.137 [0.126, 0.148] | 0.128 [0.118, 0.138] |
| C4 | 0.218 [0.199, 0.238] | 0.134 [0.123, 0.145] | 0.125 [0.116, 0.134] | 0.123 [0.113, 0.132] |

Vicuna, mean distance per conversation [95% interval]:

| | P0 | P1 | P2 |
|---|---|---|---|
| C1 | 0.224 [0.197, 0.253] | **0.183** [0.163, 0.205] | **0.194** [0.169, 0.222] |
| C2 | 0.325 [0.285, 0.366] | 0.268 [0.237, 0.301] | 0.293 [0.257, 0.332] |
| C3 | 0.299 [0.265, 0.336] | 0.244 [0.215, 0.274] | 0.293 [0.258, 0.329] |
| C4 | 0.264 [0.237, 0.293] | 0.271 [0.244, 0.300] | 0.256 [0.234, 0.278] |

Share of the differences each factor explains:

| | Qwen (600 conversations) | Vicuna (600 conversations) |
|---|---|---|
| Architecture | **34%** (p < 1e-65) | **9%** (p < 1e-11) |
| Prompt | 15% (p < 1e-33) | 2% (p = 0.006) |
| Architecture × prompt | 2% (p = 0.001) | 1% (p = 0.31, not significant) |
| Same, controlling for conversation length | 32% vs 17% | 9% vs 2% |

Per-conversation distances are larger than the pooled ones in section 5, because one short
conversation has few units and is noisier. The ranking and the conclusion are the same.

**Should we report it? Yes, this is the strongest support for the paper's main message.**

- *What it tells us:* C1's interval does not overlap any other architecture at P1 and P2, so
  "C1 is closest" is not noise. And the generation architecture explains about twice as
  much as the prompt for Qwen, and four to five times as much for Vicuna.
- *Practical meaning:* if you want more human-like LLM conversations, **how** you generate
  them (all at once vs turn by turn vs agents) matters more than **what** you write in the
  prompt.
- *Also visible:* better prompts help every architecture (P0 is always worst), so prompting
  matters, just less.

**Suggested wording:** "Architecture explains about twice as much of the variation in
dialogue-act distance as prompting does (Qwen: 34% vs 15% of the variance; Vicuna: 9% vs
2%), and this holds when conversation length is controlled."

Files: `results_workshop/qwen35-9b/da_distance_stats/`, `results/da_distance_stats/`,
script `analysis/da_distance_stats.py`.

# 7. Item 4 — The listener gap

**Before.** The paper observed that LLM conversations have almost no pure listening turns.
In real calls about a quarter of turns are just "uh-huh", "yeah", "right" while the other
person talks. LLMs almost never produce them.

**The problem.** A reviewer could say this is just the prompt's fault: the model was asked to
write a conversation, and nobody told it that a turn can be only "uh-huh". Then the gap
would be about our instructions, not about LLMs.

**What we did.** We added a new prompt, P3: identical to P1 plus one sentence:
*"Whenever someone would really just be listening while the other person talks, their turn
can be nothing more than a brief listener response of a word or two, and then the other
person carries on."* It gives no example words, so the model is not told what to say, only
that it is allowed. Because P3 differs from P1 by only this sentence, P3 minus P1 shows the
effect of the permission alone. We ran it for all four architectures.

**What we got:**

| | Listener-only turns, P1 | Listener-only turns, P3 (permission) |
|---|---|---|
| Humans (Switchboard) | 23.9% | |
| Qwen C1 | 0.0% | 0.1% |
| Qwen C2 | 0.0% | 0.1% |
| Qwen C3 | 0.0% | 0.0% |
| Qwen C4 | 0.0% | 0.0% |

**Should we report it? Yes, it is the cleanest finding of the project.**

- *What it tells us:* the gap is not caused by the prompt. Even with explicit permission,
  the models almost never just listen. It holds in every architecture, including the
  agents, where each speaker really is waiting for the other.
- *Why it matters:* backchannels are a basic part of how people talk on the phone. They show
  the listener is following. LLMs skip this completely: every turn is a "real" turn with
  content. This is a concrete, easy-to-explain difference between LLM and human dialogue.

**Suggested wording:** "About a quarter of human turns are pure listener responses; LLM
conversations contain almost none (≤ 0.1%), in every generation architecture, even when
the prompt explicitly allows such turns."


## Same units for humans and LLMs: standalone backchannels vs turn openers

**Before.** The tagger gives C1 about 9% backchannel units, yet C1 has almost no
listener-only turns. Two numbers that look contradictory.

**The problem.** Human text was cut into Switchboard's own units, LLM text into sentences.
And a tagger can call "Yeah" a backchannel even when the speaker keeps talking.

**What we did** (`analysis/backchannel_position.py`, no tagger needed):

1. *Wrote down the unit rule:* a turn is split into sentences after `.`, `!` or `?` when the
   next word starts with a capital letter. A backchannel unit is a sentence made only of
   listener words (uh-huh, okay, oh, yeah, right, mm-hmm, i see, sure).
2. *Applied the same rule to Switchboard:* human backchannel units go from 21.7%
   (Switchboard units) to 22.3% (our sentences), so the rate barely changes. All numbers
   below use the sentence rule for both sides.
3. *Labelled every turn that starts with a listener word:* **standalone** (the turn is
   nothing more) or **turn opener** (the speaker carries on, e.g. "Yeah, totally. I think…").

**What we got:**

| | Turns starting with a listener word | …standalone | …turn opener | Listener-only turns |
|---|---|---|---|---|
| Humans | 40.7% | **60.7%** | 39.3% | **24.7%** |
| Vicuna C1–C4 | 2–32% | 0–0.4% | **≥ 99.6%** | 0–0.1% |
| Qwen C1–C4 | 9–79% | 0–1.9% | **≥ 98.1%** | 0–0.8% |

**Should we report it? Yes, it explains the contradiction in one table.** LLMs do use
listener words, often more than people (up to 79% of Qwen C2 turns start with one), but
almost always to *open* a longer turn: they react and keep talking. People mostly say them
*alone* and hand the floor back. So the tagger's backchannel share and the near-zero
listener-only turns are consistent. Details: `results_workshop/backchannel_position/`.

# 8. Item 5a — Second domain: the Map Task

**Before.** All results came from one corpus, Switchboard: casual phone calls between
strangers about a given topic.

**The problem.** A reviewer could say the findings only hold for chit-chat. Elotem suggested
a second, very different domain: the HCRC Map Task. One speaker (the giver) has a map with a
route; the other (the follower) has a similar map without the route and must draw it. The
maps differ slightly, so they have to communicate, ask and correct each other. And success
can be measured: how close the drawn route is to the real one.

**What we did:**

- converted all 16 maps to text and checked them by hand;
- wrote prompts where each agent sees only its own map;
- wrote route-reconstruction scoring, with 27 automated tests;
- generated C1 and C2, 32 dialogues each (Qwen).

**What we got: turn-by-turn generation (C2) gets stuck in loops.** A real example (map 12).
It starts normally:

> Giver: keep going west until the caravan park is on your left.
>
> Follower: wait, is the caravan park on my left now?
>
> Giver: no, it's on your right, keep going west past it until you see the old mill on your right.

Then the giver contradicts itself (turns 44–51):

> Giver: … turn north again until you see the old mill on your right.
>
> Giver: no wait, turn south along the meadow…
>
> Giver: no, you are going the wrong way, turn east along the meadow again.
>
> Follower: i am confused, if i turn east i will go back towards the caravan park and the start…

And it ends in a loop until the 126-turn limit:

> Giver: keep going west along the meadow until you see the picket fence on your right
>
> Follower: i'm still going west along the meadow and i'm looking for the picket fence on my right
>
> Giver: keep going west along the meadow until you see the picket fence on your right
>
> Follower: i'm still going west along the meadow and i'm looking for the picket fence on my right
>
> *(the same two lines, again and again)*

| | Repeated turns | Dialogues that hit the 126-turn limit |
|---|---|---|
| Humans (128 real Map Task dialogues) | **0.1%** | — |
| Qwen C1 (whole dialogue at once) | 13.5% | 0 of 32 |
| Qwen C2 (turn by turn) | 17.8% | **21 of 32** |

(The measure counts turns of 8+ words that almost repeat an earlier turn. Humans use many
short turns, so the human number is a little low, but the difference is still huge.)

**Why it happens:**

1. *The model loses track of the route.* It has to remember where the follower is now, and
   it cannot; it contradicts itself and never reaches the finish. In C2 the model sees both
   maps, so this is not a lack of information. It is a failure to keep track of the task.
2. *There is no natural ending.* A phone call ends with "bye". A Map Task dialogue ends when
   the route is done, and a lost model never decides that.
3. *Copying feeds on itself.* LLMs tend to copy what is already in the context. After one
   repeat, the next becomes more likely.
4. *The repeat guard cannot stop it.* In map 12 it re-generated 75 turns, but 67 of the new
   versions were near-copies again and had to be kept. In Switchboard the same guard worked
   (only 2 repeats kept in 400 conversations).

**Could we fix it?** Technically yes: a repetition penalty, stricter rejection of repeats, or
a stop rule. But not for the main results: it would change the decoding settings only for
this condition, so it would no longer be comparable, and it hides the problem rather than
fixing it (the model still does not know where the follower is). If a reviewer asks, a small
extra run with a repetition penalty can be reported as a sensitivity check.

**Should we report it? Yes, as a finding, once the routes are scored.**

- *What it tells us:* in a task that needs keeping track of shared progress, turn-by-turn
  LLM dialogue breaks down: two-thirds of C2 dialogues never finish, and they repeat
  themselves about 150 times more than people do. That extends the Switchboard story (C2 is
  the least human-like) to a task setting.
- *Why it is convincing:* the model sees everything, yet cannot follow a simple route.
- *What it cannot claim yet:* one model and 32 dialogues, and the routes are not scored. The
  route scoring (about $0.60) would show how far off the routes are, not just that the
  dialogues did not end.

**Not done at the time; see the update below:** C3/C4 (now done) and route/move scoring (tried, not valid).

## Update: Map Task C3/C4 and the route-scoring check (14 Dec)

**What we ran.** The agents on the Map Task, 32 dialogues each, same models and settings as
Switchboard: C3 = Qwen giver and Qwen follower; C4 = Qwen giver and Gemma 4 31B follower.
Each agent sees **only its own map**, so this is the only setup with a real information gap.

| | Mean turns | Median words/turn | Repeated turns | Hit the 126-turn limit |
|---|---|---|---|---|
| Humans | ~126 (median) | short | 0.1% | — |
| C1 | 82 | 9 | 13.5% | 0 |
| C2 | 105 | 28 | **17.8%** | **21** |
| C3 | 44 | 49 | **0.2%** | 2 |
| C4 | 34 | 38 | **0.3%** | 1 |

**What it tells us.**

- *The loops are a C1/C2 problem, not a Map Task problem.* Agents that answer each other
  turn by turn almost never repeat, close to humans.
- *The agents end far too early,* with 34–44 long turns against ~126 short human turns.
- *They notice map differences and then paper over them.* Pilot example (C4, map 1):
  "I don't have any baboons on my map… but okay, I'll just mark a spot in the bottom-left
  corner. I'm there. What's next?", and the dialogue still ends "You made it. Great job!"
  Real speakers spend most of the dialogue resolving exactly these differences.

**Lotem's hypothesis** ("agents better on behaviour, all-at-once better on form"):

- *Form:* partly yes. C1 has the shortest, most human-like turns (9 words), but it repeats.
- *Behaviour:* mixed. The agents don't loop and do notice mismatches, but they cover them up
  instead of resolving them.
- *Task success:* **not measurable yet**, see below.

**Route scoring: tried, not valid.** A model read each dialogue plus the follower's map and
drew the route, which was compared with the real route (96 human dialogues + all 128
generated). A straight line from start to finish scores better (22.3) than every source,
humans included (32.5), and another map's true route scores about the same as humans (31.5).
So the reader does not recover routes, and the differences (C1 29.7, C2 27.2, C3 26.0,
C4 27.2) are noise. The move labels failed too (74–97% "uncodable"). Details:
`results_workshop/maptask/README.md`.

**Should we report it?** Report the loop numbers and the agents' turn counts and examples
now. Do **not** report route scores or move percentages until the scorer beats the
straight-line baseline on human dialogues.

# 9. Item 5b — Memorisation

**Before.** The paper compared LLM conversations with Switchboard and concluded how
human-like they are.

**The problem.** Switchboard has been public for decades, so it is probably in the models'
training data. A model might reproduce memorised calls instead of producing new
conversation. And the P2 prompt even shows the model two real Switchboard excerpts, which it
could copy. In either case, "human-like" would partly mean "copied from humans".

**What we did.** We took every sequence of 8 words in each generated conversation and checked
whether it appears anywhere in the 1,155 Switchboard calls. 8 words in a row rarely match by
chance, except for very common phrases. As a baseline, we ran the same check on real calls
against all the other calls, because people also share phrases. Separately, we checked
whether P2 conversations copy from the two excerpts shown in their prompt.

**What we got:**

| | Mean overlap | Max |
|---|---|---|
| Humans (each call vs all other calls) | 0.08% | 0.72% |
| Vicuna, 12 conditions | 0.04–0.41% | 3.8% |
| Qwen C1/C2 | 0.00–0.06% | 2.6% |
| Qwen C3/C4 | 0.01–0.02% | – |
| Copying from the P2 excerpts | 0.00% | 0.00% |

The matches are everyday phrases ("what do you think about the idea of"), not memorised
passages.

**Should we report it? Yes, briefly.**

- *What it tells us:* the models are not reproducing Switchboard, and they do not copy the
  examples in the prompt. So their human-likeness (where it exists) is their own.
- *Nuance:* Vicuna is slightly above the human level in some conditions, but still under
  half a percent and made of common phrases.
- *In the paper:* one or two sentences, or a short table in the appendix. It removes an
  obvious reviewer objection.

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

# 14. To handle: the Map Task C2 loops

**The issue.** In the Map Task, turn-by-turn generation (C2) gets lost and then repeats itself
until it hits the 126-turn limit. 21 of 32 C2 dialogues never finish, and 17.8% of C2 turns
almost repeat an earlier turn, against 0.1% in the 128 real Map Task dialogues.

**Example (map 12).** The giver first contradicts itself:

> Giver: … turn north again until you see the old mill on your right.
>
> Giver: no wait, turn south along the meadow…
>
> Giver: no, you are going the wrong way, turn east along the meadow again.
>
> Follower: i am confused, if i turn east i will go back towards the caravan park and the start…

Then the last turns are the same two lines over and over:

> Giver: keep going west along the meadow until you see the picket fence on your right
>
> Follower: i'm still going west along the meadow and i'm looking for the picket fence on my right
>
> *(repeated until turn 126)*

**A note on the repetition penalty.** None of our runs used one: `repetition_penalty` is
1.0 (off) and there is no n-gram ban, in the published Vicuna run and in all Qwen runs. An
older C2 version used 1.15 plus a 4-word-sequence ban; the team removed it before the final
run (commit `d7426ff`), because it also suppressed the short repeated listener responses the
study measures ("uh-huh", "yeah"). The only protection is the repeat guard described below.

**Why it happens:**

1. The model loses track of where the follower is on the route, even though in C2 it sees
   both maps. So it is a failure to keep track of the task, not a lack of information.
2. There is no natural ending: the dialogue should end when the route is done, and a lost
   model never decides that.
3. LLMs copy what is already in the context, so each repeat makes the next one more likely.
4. The repeat guard can't stop it: in map 12 it re-generated 75 turns, and 67 of the new
   versions were near-copies again.

**Options:**

| Option | Pros | Cons |
|---|---|---|
| **A. Report it as a finding (recommended)** | Honest, comparable with every other condition, and a clear contrast with humans | Needs route scoring to be convincing |
| B. Fix it with a repetition penalty or stricter repeat rejection | Fewer loops | Different decoding settings from every other condition, so not comparable; the model still doesn't know where the follower is |
| C. Add a stop rule after a few repeats | Shorter, cheaper dialogues | Only cuts the dialogue; hides the problem |

**What it can tell us.** In a task that needs keeping track of shared progress, turn-by-turn
LLM dialogue breaks down, even with full information. That extends the Switchboard result
(C2 is the least human-like) to a task setting. It becomes stronger if the agents (C3/C4),
who each see only their own map, also loop, and interesting in another way if they don't.

**To do:**

1. **Score the routes and dialogue moves.** *Tried on 14 Dec, not valid:* the automatic
   reader scores worse than a straight line (see the section 8 update). Needs a better scorer
   before route results can be reported.
2. **Report the loop numbers** next to the human baseline (repeated turns, dialogues that hit
   the limit), with the map 12 example.
3. **Optional, if a reviewer asks:** a small extra C2 run with a repetition penalty, reported
   as a sensitivity check, not as the main result.
4. **C3/C4 for the Map Task: done.** The agents almost never loop (0.2–0.3% repeated turns),
   so the loops come from one model writing both sides (C1/C2), not from the task itself.
5. **Caveat to state:** one model and 32 dialogues; the repeat measure counts only turns of
   8+ words, so the human rate is slightly underestimated.
