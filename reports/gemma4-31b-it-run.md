# Gemma 4 31B Instruct workshop run report

Aleen Nijim · C1-C3 workshop production and environment reporting

## C1/C2

### Development pilot

The pilot generated 30 conversations, five development IDs in each of six conditions. All passed technical parsing, identity, and nonempty-output validation. The pilot ran for 2 h 13 m 4 s and sampled a peak of 25,920 MiB. The private trace audit covered 383 model calls and recorded zero token-cap hits, reasoning-leak flags, empty retries, or duplicate resamples. The GPU-only estimate was $1.31, with setup and compatibility billed separately. The private pilot backup includes the full package freeze. The team retained the original inputs and decoding for production.

### Production run

Completed December 12, 2026. The launcher ran from December 11 at 22:43:45 to December 12 at 16:53:02 Jerusalem time, for **18 h 9 m 17 s**. The Pod started at 22:23:35. Each interval includes model loading, generation, and validation. The log does not have reliable timestamps that separate these stages.

| Condition | Start to validated | Original JSON files |
| --- | ---: | ---: |
| C1-P0 | 2:03:51 | 50 |
| C2-P0 | 7:17:08 | 50 |
| C1-P1 | 1:33:19 | 50 |
| C2-P1 | 2:49:14 | 50 |
| C1-P2 | 1:32:49 | 50 |
| C2-P2 | 2:52:54 | 50 |

### Configuration

- Branch `aleen/gemma4-generation`, commit `6793f6cdcb6c7aac1fbe545053f7c519bc8141ce`. Model `google/gemma-4-31B-it` at `842da3794eaa0b77d5f08bae87a17459d91ff475`. NF4 with FP16 quantization compute, thinking off, seed 20261115.
- RunPod Secure Cloud, one A40 (46,068 MiB reported), driver 595.112.07. Peak sampled usage was **27,033 MiB** at 30-second intervals. Image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 150 GB persistent workspace.
- Python 3.11.13, PyTorch 2.12.0+cu126, Torchvision 0.27.0+cu126, CUDA 12.6, Transformers 5.12.1, Accelerate 1.14.0, bitsandbytes 0.46.1, huggingface-hub 1.33.0. `pip check` passed.
- Temperature 0.8, top-p 0.95, top-k 0, min-p 0.0, repetition penalty 1.0, no n-gram restriction. C1 used a 4,096-token cap. C2 used up to 40 turns, a 512-token cap per turn, two minimum new tokens, and sentence stopping off. The manifests preserve exact decoding, input hashes, and run identities.

### Disk use and setup

Recorded disk use during pilot setup was approximately 59 GiB for the Gemma checkpoint cache by apparent size and 6.9 GiB for the virtual environment. On Windows, the 300 production JSON files and six manifests total 2,694,139 bytes. No Pod-specific total used-space measurement was recorded at production completion. The 150 GB figure is provisioned capacity.

The original Pod could not reacquire an A40 on its host. With approval, the production workspace was moved to a replacement Pod with one A40. The setup check verified the transferred regular files against a SHA-256 manifest and matched the saved package freeze, code commit, and checkpoint revision. Offline mode blocked the launcher's Hugging Face revision lookup. The successful launcher enabled network access for revision resolution and reused the verified cache at the same pinned Gemma revision.

### Validation and costs

The launcher exited 0. The remote validator checked the official target IDs, labels, models, and nonempty dialogue. Local checks verified all seven archive checksums, 50 matching IDs across all conditions, and each record's run ID against its manifest. The organized copy has 300 original JSONs, 300 TXT copies, six manifests, and private diagnostics with the production log, exit marker, NF4 check, environment summary, GPU telemetry, and preflight. The qualitative spot check is recorded below. The verified production files are in draft pull request #11.

RunPod posted **$11.4058** to the production Pod through the December 12 read, including $10.8085 GPU and $0.5972 disk. Those line items include Pod setup and storage. The balance was **$9.0467**, a **$13.1186** difference against the account monitoring baseline of $22.1653. Both Pods were stopped. Retained storage continues to bill.

### Preliminary quality review

I independently audited all 300 original production JSON files against sections 7 and 8 of [Aleen’s instructions](../docs/ALEEN_INSTRUCTIONS.md). Each of the six conditions contains exactly the official 50 target IDs from `generation/target_ids.json` at the run commit. The model, condition, architecture, prompt level, record ID, and manifest run ID matched throughout. All 300 JSONs and six manifests matched their verified archives byte for byte. All C1 records had nonempty output and parseable participant-labelled dialogue. All C2 records had nonempty stored turns, and all recorded turn counts matched their lists. The structural screen found zero unexpected C1 label lines and zero consecutive same-speaker turns across the six conditions.

#### Turn lengths and short turns

The audit follows `analysis/analyze.py:conversation_turns` and whitespace word counts from `analysis/metrics.py:words_per_turn`. It parses C1 speaker lines, uses stored C2 turns, drops up to two literal leading scripted greetings, and applies the analysis-only label, meta-note, and script cleaning. Turn length pools the analyzed turns within each condition. Mean turns per call divides analyzed turns by 50. The requested short-turn rate includes three-word turns. The last column preserves the older strict less-than-three definition from `generation/degeneration_score.py`, applied to the same analyzed turns. That script has a different C1 seed convention for some legacy outputs.

| Condition | Calls | Analyzed turns | Mean words/turn | Median words/turn | Mean turns/call | Short ≤3 | Short <3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1-P0 | 50 | 1,701 | 20.48 | 20 | 34.02 | 25 (1.47%) | 0.65% |
| C1-P1 | 50 | 1,533 | 14.67 | 11 | 30.66 | 267 (17.42%) | 11.35% |
| C1-P2 | 50 | 1,588 | 14.00 | 9 | 31.76 | 393 (24.75%) | 18.14% |
| C2-P0 | 50 | 1,345 | 98.70 | 104 | 26.90 | 0 (0.00%) | 0.00% |
| C2-P1 | 50 | 1,116 | 38.73 | 36 | 22.32 | 13 (1.16%) | 0.63% |
| C2-P2 | 50 | 1,123 | 39.20 | 37 | 22.46 | 8 (0.71%) | 0.53% |

There were 8,406 analyzed turns and 706 turns of three words or fewer. C2-P0 had about 4.8 times the mean words per turn of C1-P0. P1 reduced turn length in both architectures. P2 changed mean length modestly and increased the C1 short-turn share relative to P1. Standalone short turns remained rare in C2, although short acknowledgments sometimes appeared inside longer speaker turns. A short turn is a length measure. It does not establish a listener backchannel or another dialogue act.

#### Leakage, laughter, and topic screening

| Condition | Calls with prompt cues | Calls with role cues inside speech | Calls with laughter cues | Calls with a topic-keyword hit |
| --- | ---: | ---: | ---: | ---: |
| C1-P0 | 3 | 1 | 13 | 49/50 |
| C1-P1 | 30 | 1 | 42 | 50/50 |
| C1-P2 | 22 | 1 | 39 | 50/50 |
| C2-P0 | 1 | 0 | 31 | 49/50 |
| C2-P1 | 13 | 0 | 41 | 50/50 |
| C2-P2 | 22 | 0 | 38 | 50/50 |

These are call-level lexical screens. Prompt cues include references to the assigned prompt, instructions, or roles. They flag candidates for review. A mention can be task framing or ordinary speech, as in C2-P0 **4346**, where an instruction-related phrase occurs in a discussion of education. Direct references to the task were confirmed in C1-P0 **2501**, C1-P1 **2557**, C1-P2 **2794**, C2-P1 **2145**, and C2-P2 **2897**. The role screen excludes the expected speaker prefixes. All three role hits were confirmed in spoken text as participant self-identification in C1-P0 **3554**, C1-P1 **2485**, and C1-P2 **2897**. Laughter cues include bracketed or italicized stage markers and spelled-out laughter. They do not establish audible laughter. The screens do not measure subtle persona leakage or reuse of the two P2 human examples.

A topic-specific keyword screen flagged only **3040** in both P0 conditions. Manual review confirmed that C1-P0 **3040** centers on individualism and collective responsibility, while C2-P0 **3040** centers on national identity and political polarization. The target manifest confirms **4333** is a development ID and **3040** is the production Taxes ID. All six 3040 JSONs retain the same malformed Switchboard prompt. The frozen metadata preprocessing has no Taxes correction, and both P0 templates pass the stored instruction through. P1/P2 still carry that instruction in naturalized form but also name the Taxes topic explicitly. The four P1/P2 versions reviewed center on taxation. This case is an input metadata defect with a condition-specific effect. Keyword hits in the other calls establish topical vocabulary and can miss substantive drift.

#### Repetition, retries, caps, and endings

The saved-turn repetition screen uses the repository’s `generation/quality.py` definition of at least eight distinct lowercased whitespace tokens in both turns and token-set Jaccard ≥0.80 against an earlier turn in the same call. It found **zero near-duplicate turns** in every condition. Short repeated acknowledgments and recurring wording across calls are outside that test.

All 150 C1 records reported zero full-dialogue token-cap hits. The C1 writer does one generation per call and does not record a stopping reason or C2-style retry counters. Across all 150 C2 records, the final JSON counters reported **zero token-cap hits, empty retries, duplicate resamples, duplicate keeps, and multi-turn emissions**. Counters that only appear on an event were absent throughout. These counts describe the recorded generation events.

| C2 condition | Mutual closing | Closing | Empty turn | Turn cap |
| --- | ---: | ---: | ---: | ---: |
| C2-P0 | 37 | 13 | 0 | 0 |
| C2-P1 | 44 | 6 | 0 | 0 |
| C2-P2 | 45 | 5 | 0 | 0 |

C2-P0 **3040** is an example of premature termination. Its penultimate turn uses a phrase about recognizing another person that matches the generic farewell regex in `generation/cleaning.py`. The runner then finishes after one reciprocal turn even though the last line is an open question. This is a stopping-heuristic false positive. The saved reason remains `closing`.

#### Paired qualitative spot check

The paired sample is the first three target IDs after sorting the SHA-256 hex digest of the UTF-8 string `gemma4-c1c2-review-v1:<decimal ID>`. It selects **2557, 2794, and 2897** in every condition. I inspected openings, middle exchanges, and endings in all 18 sampled outputs for topic, pacing, framing, and endings. The Taxes case and the three role hits were separately reviewed as targeted exceptions.

| Condition | Representative examples from the paired sample |
| --- | --- |
| C1-P0 | **2557** stays on recycling and moves through concrete local examples toward a reciprocal farewell. **2794** spends several exchanges on tax policy within the broader federal budget topic. **2897** uses a research-coordinator setup and stays on workplace benefits. |
| C1-P1 | **2557** directly references the assigned prompt. **2794** and **2897** move from longer opinions to short responses during the exchange, with brief paired farewells. |
| C1-P2 | **2557** uses brief interjections while discussing recycling rules. **2794** refers to the task in its opening and inserts laughter mid-dialogue. **2897** contains both participant labels in spoken self-identifications. |
| C2-P0 | **2557** and **2794** give extended, orderly answers with examples and agreement at many turn openings. **2897** stays on job benefits, with facilitator-like praise and an elaborate close. |
| C2-P1 | **2557** and **2794** have more compact turns and explicit laughter cues. In **2897**, acknowledgment stays embedded in a longer reply, and a single farewell cue ends the call after the reciprocal turn. |
| C2-P2 | **2557** and **2794** reference the assigned prompt and keep their main topics. **2897** frames the task explicitly at the start, then develops a topical contrast between employers. |

These are preliminary descriptive and qualitative checks by one reviewer. Formal evaluation still needs independent review, the agreed annotations and human comparison, and statistical analysis. The lexical screens are neither sensitivity estimates nor scientific topic-adherence scores. Independent cross-review is pending. All original dialogues, including anomalies, are preserved. Restricted artifacts and diagnostic backups are held privately outside GitHub.


## C3

The 20-conversation development pilot covered five development IDs across P0–P3 and was reviewed before production. C3 uses two private speaker views backed by one loaded Gemma checkpoint. P3 adds the listener-only permission sentence to P1 and is reported separately.

Production used one A40 and the same pinned Gemma checkpoint, NF4 precision, thinking-off setting, seed policy, code revision, and frozen CUDA 12.6 environment as the verified pilot. Both speaker entries in every manifest name the same Gemma revision. The generated conversation and manifest bytes are preserved in the submission.

| Condition | Start to validated | Production JSONs | Mutual closing | Closing | Turn cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| C3-P0 | 6:48:51 | 50 | 41 | 9 | 0 |
| C3-P1 | 3:14:30 | 50 | 31 | 18 | 1 |
| C3-P2 | 2:55:50 | 50 | 43 | 7 | 0 |
| C3-P3 | 3:08:40 | 50 | 35 | 14 | 1 |

The first condition started December 13 at 13:41:57 Jerusalem time. The final validation timestamp was December 14 at 05:49:48 Jerusalem time, an elapsed **16 h 7 m 51 s**. The condition times include loading, generation, and validation. Sampled peak GPU usage was **30,003 MiB**. The available ledger recorded **$9.1965** in posted charges at reconciliation, including **$8.7874** GPU and **$0.4090** disk. The ledger marks possible billing lag. Retained storage and later account-wide charges are outside that snapshot.

All 200 conversations contain the expected target IDs, condition labels, model identities, run IDs, and nonempty output. Private checksum verification covered four condition archives and the run-log archive. Every committed JSON and manifest matched its backup bytes. Saved production records show zero per-turn token-cap hits and zero multi-turn emissions. Two calls reached the conversation turn cap. These counters describe logged generation events. Raw probes and diagnostic logs remain private.

## Workshop evaluation

The [Gemma analysis directory](../results/workshop/gemma4-31b-it/) contains the Phase 1 comparison of 500 generated calls with the relevant human references. It keeps C3-P3 separate from the P0–P2 comparison. The analysis uses the repository's established preprocessing, evaluation, and original statistical checks. The earlier C1/C2 spot-check table above uses pooled turn statistics and should be read with its own denominator.

The workshop robustness analyses and independent cross-review remain pending.

## C4

### Switchboard source, attribution, and licensing

The Switchboard-derived prompts and caller metadata in the production JSONs originate from the published Switchboard Dialog Act Corpus (SwDA), as distributed by Christopher Potts. The research team did not originate these fields. This course project used the dataset for academic research to replicate prior work.

All applicable upstream attribution and licensing terms remain in effect for the SwDA-derived material, including the caller demographics embedded in the JSONs. The project's CC BY 4.0 notice for the generated dialogue does not override the upstream dataset's terms or grant additional rights in the source material.

See the [original SwDA source and download](https://compprag.christopherpotts.net/swda.html), the [upstream CC BY-NC-SA 3.0 notice](https://creativecommons.org/licenses/by-nc-sa/3.0/), and the [repository's SwDA attribution and source notes](../docs/SWDA_SOURCE.md) for provenance, citations, and preserved license notices.

### Configuration and technical corrections

Gemma remained Participant A on A40 GPU 0 at `842da3794eaa0b77d5f08bae87a17459d91ff475`; OLMo 3 7B Instruct remained Participant B on A40 GPU 1 at `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`. Both used NF4 double quantization and native chat templates. The frozen shared commit, production IDs, prompts, seed 20261115, decoding and stopping logic were preserved. OLMo's FP16 overflow was addressed by BF16 compute and BF16 nonquantized tensors. Gemma retained FP16. Controlled loading-order diagnostics found altered OLMo quantization-state checksums with Gemma-first initialization. Reversing initialization caused a new Gemma sampling failure. Independent Python processes with one A40 per model resolved the observed initialization interference while preserving the original shared conversation loop. The corrected 20-conversation pilot passed technical validation. Later dialogue degradation in the isolated validation and unusual outputs in the pilot and production were preserved without intervention.

The validated runtime implementation, exact package freeze, and reproducibility instructions are in [the C4 technical corrections directory](gemma4-31b-it-c4-implementation/README.md). The recorded software versions were Python 3.11, PyTorch 2.12.0+cu126, torchvision 0.27.0+cu126, Transformers 5.12.1, Accelerate 1.14.0, bitsandbytes 0.46.1 and Hugging Face Hub 1.33.0. Both technical corrections are documented in all four condition manifests. No shared generation code was changed.

### Production and validation

All 200 original conversations and four condition manifests were validated. Original JSON bytes match both independent backups. The frozen shared runner and checkpoints were preserved; Gemma used NF4/FP16 and OLMo used NF4/BF16, with one isolated Python process per physical A40. No coherence-directed changes or output cleaning were introduced.

| Condition | Conversations | Generated turns | Mean turns | Token cap hits |
|---|---:|---:|---:|---:|
| C4-P0 | 50 | 1441 | 28.82 | 34 |
| C4-P1 | 50 | 1060 | 21.20 | 1 |
| C4-P2 | 50 | 1124 | 22.48 | 0 |
| C4-P3 | 50 | 1127 | 22.54 | 0 |

All 369,150 sampled tokens in completed conversations passed the recorded numerical checks. Initial and final quantization-state inventories matched for completed attempts. The provider-interrupted attempt may lack a final inventory; its available startup and per-call evidence is retained. The full JSON/trace/IPC history and speaker sequence were checked.

Provider billing recorded 57,748.159 seconds of GPU compute (16 hours 2 minutes 28 seconds), $18.5442 in GPU charges and $0.2939 in disk charges, totaling **$18.8380** at the final billing check. The account balance after stopping the recovery allocation was $9.8683; its final charge may post later. The full conversation generation and remote archiving finished at approximately 23:20 UTC on December 20. The off-Pod backup connection was interrupted, preventing the verified-backup shutdown marker from being sent; the provider stopped the Pod at 05:08 UTC on December 21 after credit was exhausted. The additional idle allocation accounts for part of the billed runtime. Once credit was replenished, the completed outputs were recovered without further generation, all 200 individual archives and four condition archives were verified, and the Pod was stopped. Sampled GPU memory maxima were 24,555 MiB on GPU 0 and 9,699 MiB on GPU 1 (sampled rather than allocator-exact peaks).

All unusual dialogue remains preserved. The provider confirmed the production Pod stopped after the final checksum-verified recovery. The original diagnostic and corrected pilot Pods also remain stopped. Independent review and formal workshop evaluation remain pending.
