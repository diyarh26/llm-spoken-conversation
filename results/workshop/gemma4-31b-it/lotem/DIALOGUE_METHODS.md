# Pending dialogue-act analysis

The primary original comparison uses the full, automatically tagged human Switchboard distribution. Report the original coarse pooled JSD and a robustness comparison that collapses Statement and Opinion on both sides before recomputing. Rebuild the transition matrices from the remapped sequences for the merged transition sensitivity. This preserves conversations and the order of labels within each conversation.

The per-call outcome compares each call's normalized act counts to the same fixed full human reference. Condition-mean confidence intervals and contrasts use 10,000 resamples of the 50 official target IDs. Each draw uses the same IDs in every condition. These intervals are conditional on the fixed reference, and the mean of per-call divergences is distinct from the pooled divergence.

The exploratory P0–P2 model fits coarse per-call JSD as a function of categorical architecture, prompt, and their interaction, with standard errors clustered by target ID. Report original and collapsed label specifications. P3 stays outside this model and is assessed against C3-P1 through a paired contrast. The team should agree on the primary contrasts, reference uncertainty, multiplicity, and whether a bounded or mixed model should supplement the exploratory fit.

The common-segmentation sensitivity applies the existing generated-text sentence splitter to cleaned SwDA same-caller turns and freshly tags the resulting human units. The generated unit order and fingerprint must match before reusing their labels. The historical human cache failed the pinned-model agreement test and is excluded. Gold labels on native SwDA rows should not be aligned to the newly segmented units without a separate mapping decision.

The common human input inventory verified 156,970 units across 1,155 calls. The original pass has 51,392 verified checkpointed labels out of 274,594. These are coverage counts; divergence results are pending.
