# Run report: Qwen3.5-9B agent conditions (C3 and C4)

**Owner:** Sham Alem
**Assignment** (from `docs/SHAM_INSTRUCTIONS.md`):

| Architecture | ParticipantA | ParticipantB |
|---|---|---|
| C3 (two agents, same model) | Qwen/Qwen3.5-9B | Qwen/Qwen3.5-9B |
| C4 (two agents, different models) | Qwen/Qwen3.5-9B | google/gemma-4-31B-it |

Prompt levels P0, P1 and P2 form the main comparison. P3 (P1 plus the listener-option sentence) is the separate listener test.

The C1/C2 Qwen batch (400 conversations) was generated earlier and is already in this branch. It is not described again here.

## 1. Code and model versions

| Item | Value |
|---|---|
| Generation code | `diyarh26/llm-spoken-conversation` at commit `6793f6cdcb6c7aac1fbe545053f7c519bc8141ce` ("Resume workshop agent runs and align the listener prompt"), used unchanged |
| Source hash recorded in every manifest | `fe67030a4d9bb237a2f0315bf0ceb707e331281e63b973f3fdf0b599fada8d59` (identical in all 8 conditions) |
| Qwen revision | `Qwen/Qwen3.5-9B` @ `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Gemma revision | `google/gemma-4-31B-it` @ `842da3794eaa0b77d5f08bae87a17459d91ff475` (not gated; no Hugging Face token was needed) |

The revisions come from the preflight report (`preflight --owner sham`). They were frozen after the pilot. The production script refused to start if preflight resolved to anything other than the pilot's revisions, and it never had to refuse.

## 2. Environment

| Item | Value |
|---|---|
| Hardware | RunPod Secure Cloud, 1 × NVIDIA A40 (48 GB) per pod, image `runpod/pytorch:2.1.0-cu1320-torch280-ubuntu2404` |
| Pods | Pilot: one pod (EU-SE-1). Production: two pods in parallel, C3 in CA-MTL-1 and C4 in EU-SE-1 |
| Packages (from the manifests) | torch 2.12.0+cu126, transformers 5.12.1, accelerate 1.14.0, bitsandbytes 0.46.1, huggingface-hub 1.33.0 |
| Install recipe | the repository's workshop requirements without torch, `pip install -e .[generation,analysis,dev]`, torch/torchvision cu126 wheels, torchaudio removed. A full `pip freeze` is kept in the private diagnostics. |
| Precision | NF4 (4-bit, bitsandbytes) for both models |
| Thinking / reasoning | off (`--thinking off`). No reasoning text appeared in any spoken turn. |
| Seed policy | run seed `20261115`; each conversation gets its own derived seed (`conversation_seed` in every file) |

Both models were on the same GPU in C4. Observed GPU memory was **30.6 GB** in the pilot and **31 GB** in production, out of 48 GB. Memory for C3 was not recorded.

## 3. Decoding and stopping rules

These are the shared defaults, recorded in every `run_manifest.meta`.

| Setting | Value |
|---|---|
| temperature / top_p / top_k / min_p | 0.8 / 0.95 / 0 (off) / 0.0 |
| max_new_tokens / min_new_tokens | 512 / 2 |
| repetition_penalty / no_repeat_ngram_size | 1.0 (off) / 0 (off) |
| stop_at_sentence | false |
| max_turns | 40 (safety cap only) |

A conversation starts from the two scripted greeting turns and ends when one of these happens:
- **`mutual_closing`**: a farewell is answered by a farewell.
- **`closing`**: one more turn follows a farewell.
- **`empty_turn`**: the model returns nothing, even after one retry.
- **`turn_cap`**: the conversation reaches 40 generated turns.

Two quality guards act on each turn:
- an empty output is retried once;
- a near-verbatim repeat of an earlier turn (token Jaccard ≥ 0.8, at least 8 words) is re-sampled once at a higher temperature.

## 4. Pilot

**Setup:** 5 development IDs × 8 conditions = 40 conversations, on a separate set of IDs from the 50 production IDs. The pilot outputs are kept privately, as the instructions require.

**Outcome:**
- **All 40 conversations completed.** Every speaker used its assigned model.
- **Clean output:**
  - 0 empty turns;
  - 0 token-cap hits;
  - 0 leaked reasoning or speaker labels;
  - 1 loop re-sample (C4-P2).
- **One conversation hit the turn cap** (C3-P0). Reading it showed a normal discussion that was still winding down, not a loop.
- **Timing:**
  - C3: 1.7–3.7 min per conversation;
  - C4: 3.2–6.7 min per conversation.

The pilot showed three behaviours, also seen in production (section 6). They are findings about the models, not pipeline faults:
- turns are long, written-style and often end in a question;
- Gemma sometimes writes stage directions such as "(Laughs)";
- there are no listener-only turns, even under P3.

**Decision:** we kept the production settings exactly as in the pilot, with no prompt or code change.

## 5. Production counts and validation

| Condition | Files | IDs = the 50 target IDs | Models correct |
|---|---|---|---|
| C3-P0 / P1 / P2 / P3 | 50 / 50 / 50 / 50 | yes | yes |
| C4-P0 / P1 / P2 / P3 | 50 / 50 / 50 / 50 | yes | yes |

The shared validation script from `docs/AGENT_RUNS.md` ("Validate and report") passes for all 400 files:
- the file IDs match the target IDs;
- the condition and run ID match the manifest;
- each speaker has the right model;
- every conversation has turns after the seed;
- there are no empty turns.

The script prints `C3-P0 … C4-P3: 50 files checked` for all eight conditions.

Aleen's outputs (`gemma4-31b-it`) are not in the shared repository yet, so the completeness check for them could not be run. It still needs to be done once they are pushed.

## 6. Retries, cap hits and conversation quality

From the files in this branch (turns exclude the two scripted greeting turns):

| Condition | Mean turns | Words/turn (median) | Ending: mutual closing / closing / turn cap | Token-cap hits | Loop re-samples (kept) | Near-repeat turns left | Turns ending in "?" | Stage directions |
|---|---|---|---|---|---|---|---|---|
| C3-P0 | 24.9 | 87 | 27 / 16 / 7 | 0 | 6 (1) | 0.1% | 65% | 6.5% |
| C3-P1 | 20.0 | 69 | 39 / 9 / 2 | 0 | 6 | 0.0% | 61% | 3.1% |
| C3-P2 | 21.7 | 55 | 41 / 7 / 2 | 0 | 7 (1) | 0.1% | 53% | 2.0% |
| C3-P3 | 25.6 | 40 | 38 / 10 / 2 | 0 | 3 | 0.0% | 51% | 0.7% |
| C4-P0 | 26.6 | 99 | 35 / 15 / 0 | 0 | 0 | 0.0% | 75% | 8.9% |
| C4-P1 | 19.8 | 69 | 39 / 11 / 0 | 0 | 2 | 0.0% | 60% | 7.8% |
| C4-P2 | 19.8 | 57 | 40 / 10 / 0 | 0 | 2 | 0.0% | 51% | 6.0% |
| C4-P3 | 22.9 | 46 | 37 / 12 / 1 | 0 | 1 | 0.0% | 51% | 3.1% |

- **No conversation ended with `empty_turn`.** No empty-output retries were needed, and no turn hit the 512-token cap.
- **14 conversations reached the 40-turn cap:** 13 in C3 (7 of them in C3-P0) and 1 in C4. They are kept as they are, and the `ended_by` field marks them.
- **Loops were almost entirely prevented by the guard.** 27 re-samples in 400 conversations, and only two repeats were kept after re-sampling.
- **Listener-only turns:** 0.0% in every C3 and C4 condition, including P3. Humans on the same topics have 23.9%. Measured with `analysis/listener_gap.py`.
- **Stage directions** such as "(Laughs)" or "*sighs*" come mostly from Gemma in C4. The shared cleaner removes them before any metric, so they are reported here and were not silently deleted.

## 7. Runtime and cost

| Item | Value |
|---|---|
| C3 generation time | 428 min (07:52–15:00 UTC, 11 Dec) |
| C4 generation time | 721 min (07:52–19:52 UTC, 11 Dec) |
| Estimate before production | about $13–14 of GPU time |

**Actual RunPod billing (GPU plus disk), from the RunPod billing API:**

| Pod | Amount |
|---|---|
| Pilot pod | $3.03 |
| C3 production pod | $7.75 |
| C4 production pod | $8.65 |
| **Total C3/C4** | **$19.43** |

**Why the cost is higher than the estimate:**
- **The pilot pod idled for about 45 minutes** after the pilot finished.
- **Both production pods stopped themselves** after finishing, as designed, but then could not be restarted, because other users had taken the GPUs on their machines. The results could only be copied off about 12–15 hours later. In the meantime the stopped disks were billed.
- **The C3 pod ran for about 4 hours waiting** after it was restarted on 12 Dec, before its results were copied off (about $2.30).
- **C4's data was recovered with a CPU-only start.**

All pods are now terminated, and no RunPod resources from this run are still billing.

## 8. Private diagnostics

These are the raw prompts and responses, run logs, the preflight report and `pip freeze`. They contain licensed Switchboard excerpts in the P2 prompts, so they are not in this repository. They are backed up privately by Sham, as these files, each verified by SHA-256 after transfer:

| File | Contents | Status |
|---|---|---|
| `pilot_private.tar.xz` | pilot pod `_private/`, 111 entries | backed up |
| `c4_private.tar.xz` | C4 production pod `_private/`, 209 entries | backed up |
| C3 production pod `_private/` | | **lost** |

The C3 production pod was terminated on 12 Dec before its private folder was copied. The 200 C3 conversation files and their manifests are complete and in this branch, so the study data is unaffected. Only the raw C3 diagnostics (raw model outputs before cleaning, per-turn logs) are gone.

## 9. Remaining problems

1. **C3 raw diagnostics are lost** (section 8).
2. **The completeness check for Aleen's outputs is not done yet** (section 5).
3. **The model behaviours in section 6** (long turns, question-ending turns, Gemma stage directions, no listener turns) are part of what the study measures. They are worth noting in the paper's discussion.
4. **The branch name differs from the instructions.** This session can only push to `claude/nifty-goodall-8oms7j`, not `sham/qwen35-generation`. That branch is already the head of pull request diyarh26/llm-spoken-conversation#10.
