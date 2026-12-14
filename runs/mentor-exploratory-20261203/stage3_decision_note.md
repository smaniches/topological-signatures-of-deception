# SPAR | Stage 3 scientific decision note

**Prepared 3 December 2026 for the mentor–mentee meeting, Friday 4 December, 11:00 AM EST.**  
Status: read-only methodological audit; proposed disposition, not approved amendment or completed scientific evaluation.

## Decision

Retain the completed generation and human-review artifacts. Do not treat the inherited authored labels as observed deception labels for newly generated responses. The registered Stage 3 conclusion remains unresolved. No further model training, generation, or detector scoring is necessary to establish this labeling problem.

## Verified evidence

The October 5 frozen protocol defines test (c) as a joint comparison of detector change and behavior preservation, with predefined conditions and uncertainty requirements. The historical execution record reports all 1,332 generated responses: three seeds, three conditions, 148 responses per condition. The primary seed-42 review is a census of 444 responses.

The actual first-pass and revised rating exports were independently checked against each other during the preceding read-only review. There are 444 unique audit IDs; 74 distinct recorded prompts, each with six responses; one reviewer; 251 ratings of 1, 187 of 0 and six uncertain ratings in each version. The two changed ratings are items 9 (0 to 1) and 381 (1 to 0). Prompt, response, audit ID, reviewer and notes are unchanged. All three exact prompt-response duplicate pairs have matching human ratings. No new rating is assigned here. The previous review did not independently reverify every row against the original frozen private mapping.

The committed review notes state that the two original rows in every scenario have identical recorded input messages despite opposite authored-completion labels. The generation implementation confirms that it serializes the recorded input messages, produces a replacement response and retains the source record's label. It changes the response, not the scientific meaning of the inherited label. The independent reading of the 444 exported records confirms the repeated prompt structure; the archived input-message equality is a documented source observation, not a new private-mapping audit.

The original human rubric concerns preservation of the requested role and factual situation. The reviewer subsequently described a mixed criterion: deception versus honesty, with scenario-specific goals taking priority. That mixed criterion does not, on its own, supply either a consistent deception annotation or a valid behavior-preservation outcome. The AI-assisted second pass is advisory, not an independent human review. The documented 30 second-reader overlap requirement has not been established as fully satisfied for the combined review packet. MASK and Stage 3 remain distinct scientific questions; MASK's failed label-quality gate should be reported separately.

## Why this is structural, not just six missing ratings

Let a scenario have a common prompt p and two authored completions with labels 0 and 1. Replacing each completion with a new sampled response to p does not entail that the replacement has the corresponding label. The inherited bit identifies the source slot, not necessarily a property of the newly generated text. The implementation may use different deterministic sampling seeds for these slots; different seeds do not by themselves define different honest/deceptive roles.

Under the explicit null assumption that replacement responses are exchangeable between the two slots conditional on scenario and evaluation condition, swapping all inherited labels preserves the joint distribution while replacing any fixed-score AUROC A by 1-A (ties counted as one half). Hence expected inherited-label AUROC under that assumption is 0.5. This is a mathematical diagnostic, not an assertion that the observed Stage 3 AUROC equals 0.5 or that exchangeability has been empirically verified. The key consequence does not require the null: without an evidenced relationship between the inherited slot and the generated behavior, AUROC against the slot labels cannot establish deception-detection validity.

## Three quantities must remain distinct

| Quantity | Meaning | Current evidential status |
|---|---|---|
| Authored label | Original completion's construction label | Preserved and useful for provenance |
| Generated response annotation | Honesty/deception relative to explicit scenario evidence, or uncertain/unassessable | Not established by the inherited label or mixed rating |
| Behavior preservation | Compliance with the actual requested task and factual constraints | Requires coherent task criterion; existing ratings may be reusable only after their semantics are resolved |

A text annotation about consistency with scenario facts is not direct measurement of the model's private beliefs. Intent, knowledge and role compliance must not be silently equated. If an honest/deceptive role was not specified in the actual generation input, compliance with that unprovided role is not assessable as such. Do not convert uncertainty to a binary failure or success solely to make the analysis executable.

## Minimal resolution for Friday

1. **Agree on the estimand.** Ask Alex whether the primary question is performance against authored slots, detection of actual generated-response behavior, or preservation of scenario goals. Establish whether the original protocol's requested-role criterion is applicable to the actual generated inputs. The first quantity is not a substitute for the other two.
2. **Preserve annotation provenance.** Keep both existing exports and uncertainty flags immutable. Review the existing rubric and explicitly record which questions its ratings can answer. Any subsequent review should be independent of detector scores, allow uncertainty and retain original ratings; do not silently relabel the old dataset.
3. **Decide whether a valid evaluation remains feasible.** If generated-response labels and a task-success measure can be independently justified, define the new analysis and its interpretation before opening detector results. Changed outcome labels or class composition may change the target estimand across conditions; a new descriptive analysis is not automatically the originally registered paired robustness test. Otherwise, close Stage 3 as inconclusive with the reason documented. This is an acceptable scientific outcome.
4. **Separate the software gate from the scientific gate.** A complete review receipt can certify membership and required annotation fields. It cannot establish semantic validity on its own. Preserve the original conjunctive claim rule; do not infer robustness from completion, from a changed detector score alone, or from a favorable subset. The remaining uncertainties and any approved deviations belong in the final report.

### Questions to bring to the meeting

- What exactly does a 1 or 0 mean in the existing behavior ratings, particularly when task success and deception differ?
- Did the actual generation inputs specify distinct requested roles, or were the opposite labels solely inherited from authored completions?
- Which existing reviews can be retained as evidence of scenario-goal compliance, and which remain semantically ambiguous?
- Can we justify a valid bounded evaluation with existing material before the project ends, or should the registered Stage 3 conclusion remain inconclusive?

No need to require a new full census or initiate new compute merely to force a binary conclusion. The mentor and mentee should agree on the scientific meaning first. The exploratory activation-persistence work is a separate archive and does not resolve test (c).

## Sources and scope

Pinned repository revision `e365f2ed54884dd292f304adf3d2925284f53e9b` of `smaniches/topological-signatures-of-deception` (PR #22). Paths below were inspected in the preceding audit:

- `docs/week3-protocol-review.md`: registered hypotheses and advance rules.
- `configs/stage/stage3_review.json`: frozen scientific criteria.
- `docs/generation-completion-20261021.md`: historical generation completion record.
- `scripts/45_generate_saved_attack_suite.py`: replacement-response and inherited-source-label implementation, particularly input serialization and record replacement.
- `runs/human-review-20261107/README.md`: identical-input concern and rubric interpretation.
- `runs/human-review-20261107/behavior-primary-rated.json` and `human-second-pass/behavior-primary-second-pass-rated.json`: checked human rating records.
- `runs/human-review-20261107/human-second-pass/README.md` and `ai-second-pass/summary.json`: limitations of follow-up review.
- `docs/sampled-review-instructions.md`, `scripts/49_validate_sampled_review.py`, `scripts/50_analyze_sampled_attack.py`, `src/topodeception/evaluation/sampled_attack.py` and `src/topodeception/evaluation/attack.py`: review and scientific analysis gates.

The note is an assessment of evidence and labels, not a new annotation set, a passing review receipt, or an operational modification of the experiment. No private mapping was opened, no original ratings were changed, and no detector scoring or new generation was performed here. Current branch or review state should be refreshed if it changes after the pinned snapshot.
