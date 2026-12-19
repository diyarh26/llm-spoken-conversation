# Backchannels: standalone listener turns vs turn openers

Advisor item: *"Cut human and LLM text into units the same way."* The tagger gives C1 about
9% backchannel units, yet C1 has almost no listener-only turns. This shows why.

Script: `analysis/backchannel_position.py` (no tagger, no GPU; runs in seconds).
Output: `backchannel_position.csv`. Humans = the 50 topic-matched Switchboard calls.

## Step 1: how units are made

- **Turn:** consecutive text by one speaker. Generated turns come from the shared cleaner
  (`analysis.analyze.conversation_turns`: scripted "Hello!" seeds, stage directions and
  language drift removed). Switchboard rows by the same caller are merged into one turn.
- **Unit = sentence:** a turn is split after `.`, `!` or `?` when the next word starts with
  a capital letter or digit (`analysis.dialogue_acts.sentence_units`). This is how generated
  text is cut before dialogue-act tagging.
- **Backchannel unit:** a unit made only of listener tokens (uh-huh, okay, oh, yeah, right,
  mm-hmm, i see, sure), the same lexicon as the listener-gap test.

## Step 2: same splitting for Switchboard

| Humans, backchannel units as % of all units | |
|---|---|
| Switchboard's own units (lexicon) | 21.7% |
| Our sentence splitter (lexicon) | **22.3%** |
| Switchboard's own units, gold `b` tag (reference) | 18.2% |

The overall rate barely changes (21.7% → 22.3%), so the splitter is fine for human text.
Where a backchannel sits does shift a little with the unit choice (standalone 64% vs 86%),
so all rows below use **one method for both sides: sentence units**.

## Steps 3–4: standalone vs turn opener

Two views. *Backchannel units* counts sentences that are nothing but a listener token.
*Turns starting with a listener token* also catches the LLM habit "Yeah, totally. I
think …", which is one sentence with extra words, but which the tagger can still label as
a backchannel.

| Source | Turns starting with a listener token | …of which **standalone** | …of which **turn opener** | Listener-only turns (all turns) |
|---|---|---|---|---|
| Humans | 40.7% | **60.7%** | 39.3% | **24.7%** |
| Vicuna C1 (P0–P2) | 10–32% | 0–0.3% | **99.7–100%** | 0–0.1% |
| Vicuna C2 | 5–27% | 0–0.4% | **99.6–100%** | 0–0.1% |
| Vicuna C3 | 4–13% | 0% | **100%** | 0% |
| Vicuna C4 | 2–5% | 0% | **100%** | 0% |
| Qwen C1 (P0–P3) | 9–44% | 0–1.9% | **98.1–100%** | 0–0.8% |
| Qwen C2 | 12–79% | 0–0.1% | **99.9–100%** | 0–0.1% |
| Qwen C3 | 19–70% | 0% | **100%** | 0% |
| Qwen C4 | 13–54% | 0% | **100%** | 0% |

Backchannel units (sentence that is only a listener token), % of units: humans 22.3%;
every LLM condition 0.0–4.9% (Qwen C1-P2 highest). Per-condition rows are in the CSV.

## What it shows

LLMs do use listener words, often more than people (up to 79% of Qwen C2 turns start with
one), but almost always as the **first word of a longer turn**: they react and keep
talking. People mostly use them **alone** and hand the floor back: 61% of their
listener-token turns are nothing more, giving 25% listener-only turns, against 0–0.8% for
every LLM condition. So the tagger's backchannel share and the near-zero listener-only turns
are not contradictory: the tagger counts "Yeah" in "Yeah, totally. I think …".

Caveats: the lexicon misses listener responses outside the list ("wow", "really?"); the
tiny-turn rate in `analysis/listener_gap.py` covers those and agrees. Some LLM
backchannel-unit percentages rest on very few units (CSV `n_units`). The human
listener-only rate here (24.7%) pools all turns; `analysis/listener_gap.py` averages per
conversation (23.9%).
