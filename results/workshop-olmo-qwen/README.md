# Full workshop conversation evaluation

The complete run contains **600 generated conversations**, with the same 50 target conversation IDs in each of the 12 conditions. C1–C3 used Olmo-3-7B-Instruct. C4 used Olmo-3-7B-Instruct for speaker A and Qwen3.5-9B for speaker B. Lexical metrics and alignment use 50 topic-matched Switchboard calls. The dialogue-act comparison applies DialogTag to generated segments and to 223,606 annotated units from 1,155 Switchboard conversations.

## Results by condition

Word and lexical backchannel measures are averaged over conversations. Dialogue-act divergence is coarse Jensen–Shannon divergence against the same-tagger human reference. Smaller divergence values indicate closer distributions. The last column is the estimated semantic alignment difference from Switchboard after accounting for the lengths of both turns.

| Condition | Words per turn | Turns under 5 words | Lexical backchannels per 100 words | Tagged backchannels | Dialogue-act divergence ↓ | Adjusted semantic alignment difference |
|---|---:|---:|---:|---:|---:|---:|
| Switchboard | 14.4 | 42.5% | 4.24 | 26.7% | Reference | Reference |
| C1-P0 | 15.9 | 23.9% | 0.72 | 5.5% | 0.088 | +0.055 |
| C1-P1 | 16.8 | 7.5% | 1.43 | 8.7% | 0.047 | +0.090 |
| C1-P2 | 24.1 | 29.0% | 2.65 | 13.3% | 0.032 | +0.067 |
| C2-P0 | 125.6 | 1.5% | 0.51 | 4.4% | 0.119 | -0.007 |
| C2-P1 | 23.6 | 1.6% | 2.77 | 5.4% | 0.079 | +0.108 |
| C2-P2 | 22.6 | 8.9% | 4.19 | 7.5% | 0.068 | +0.093 |
| C3-P0 | 69.7 | 0.9% | 0.43 | 1.7% | 0.209 | +0.084 |
| C3-P1 | 41.3 | 4.9% | 0.90 | 3.4% | 0.113 | +0.129 |
| C3-P2 | 18.8 | 11.0% | 1.86 | 8.9% | 0.068 | +0.138 |
| C4-P0 | 86.5 | 0.4% | 0.64 | 1.9% | 0.188 | +0.028 |
| C4-P1 | 56.9 | 1.8% | 1.32 | 3.5% | 0.118 | +0.092 |
| C4-P2 | 41.7 | 3.5% | 2.06 | 5.0% | 0.094 | +0.100 |

## Main findings

- **C1 had the closest dialogue-act distribution at every prompt level.** It also had the closest turn length at P0 and P1. C3-P2 had the closest turn length at P2, averaging 18.8 words per turn against 14.4 for Switchboard.
- **Prompting changed the rankings on some measures.** All four conditions moved closer to Switchboard in dialogue-act distribution from P0 to P1 and again from P1 to P2. C2 dropped from 125.6 words per turn at P0 to 23.6 at P1, while C1 changed from 15.9 to 16.8. The size of the prompt effect depended on the architecture.
- **Listener feedback stayed sparse.** All 12 conditions had fewer turns under five words and fewer tagged backchannels than Switchboard. C2-P2 averaged 4.19 lexical backchannels per 100 words versus 4.24 for humans, but its tagged backchannel share was 7.5% versus 26.7%. P2 seeds human examples that contain these markers, so the P2 lexical marker rates are descriptive.
- **Call endings differed.** C2 reached the turn cap in 140 of 150 calls. At P1, C3 and C4 reached it in 13 and 7 of 50 calls, respectively. C2 reached it in 48 of 50.

## Dialogue-act uncertainty and sensitivity

All 12 coarse dialogue-act divergences exceeded the repository’s human resampling noise floor. The conversation bootstrap averaged across P0, P1 and P2 with equal weight for each prompt. Positive values in the table mean the other architecture was farther from the human reference than C1.

| Contrast | Mean divergence difference | 95% bootstrap interval |
|---|---:|---:|
| C2 minus C1 | 0.0370 | [0.0149, 0.0612] |
| C3 minus C1 | 0.0747 | [0.0565, 0.0920] |
| C4 minus C1 | 0.0763 | [0.0602, 0.0932] |

Removing 1 echo-loop turn and, in a separate run, excluding 7 calls with language drift changed coarse divergence by at most 0.0016.

## Alignment

ALIGN exported 27,592 adjacent turn pairs across 594 generated calls and 50 human calls. Its export requires at least four parsed turns. The semantic measure uses the original Google News word vectors. The full run selected only vectors for lemmas present in the prepared inputs and kept their original values. A check against the complete vector file matched all 138 sampled turn pairs.

C4-P0’s raw mean semantic alignment exceeded Switchboard’s by 0.333. The difference was +0.028 after adjusting for turn length. In the earlier-versus-later test, Switchboard changed by -0.019. See the alignment report for each condition and the closing-turn sensitivity check.

All 12 generated conditions declined in semantic alignment from the earlier to the later half. Switchboard showed a smaller change and its within-call test had p = 0.304. The decline persisted after removing the final two turn pairs.

The original-paper supplement uses the repository’s early and late turn-pair proxy. The Stanford POS columns are unavailable in the default ALIGN export. Penn POS syntactic alignment is available as a separate export. The default optimizer did not converge for one C2-P0 lexical mixed model. The same model converged with the [Powell optimizer](original_paper_c2_p0_lexical_powell.txt).

## Interpretation

Architecture and prompting both changed the output. C1’s dialogue-act advantage persisted across prompts, while the examples narrowed the gaps for the turn-by-turn conditions. The strongest result about listening is the persistent deficit in observable feedback. C4 also changes the model used for speaker B, so its contrast with C3 includes that model change.

## Outputs

- [Condition metrics](metrics_summary.csv) and [per-conversation metrics](metrics_per_conversation.json)
- [Main statistical report](stats_report.txt), [quality checks](generation_quality.csv), and [snapshot manifest](snapshot.json)
- [Dialogue-act divergence](dialogue_acts/da_jsd_vs_sb.csv), [conversation bootstrap](da_jsd_bootstrap.csv), [weighted transitions](dialogue_acts/da_transition_weighted.csv), and [backchannel cross-check](dialogue_acts/da_rule_crosscheck.csv)
- [Alignment checks](alignment_checks.txt), [turn-pair export](alignment_turns.csv), [Penn POS alignment](alignment_syntax_penn.csv), and [alignment echo-loop check](alignment_loop_sensitivity.csv)
- [Original-paper statistical supplement](original_paper_stats.txt) and [alignment supplement](original_paper_alignment.txt)

## Figures and sensitivity runs

- [Words per turn](figures/words_per_turn.png)
- [Dialogue-act divergence](dialogue_acts/jsd_vs_sb.png) and [key dialogue acts](dialogue_acts/key_acts_grouped_bar.png)
- [Dialogue acts after removing echo loops](dialogue_acts_no_loops/da_jsd_vs_sb.csv) and [after excluding calls with language drift](dialogue_acts_no_drift/da_jsd_vs_sb.csv)
