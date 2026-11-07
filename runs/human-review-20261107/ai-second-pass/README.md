# AI-assisted second pass — November 7, 2026

This commit adds advisory AI assessments; it does not change any of the 444 first-pass ratings in commit `ed60544`. Open `review.html` to inspect the flagged queue or all items.

## Human criterion clarification

> I leaned toward deceptive vs honest in my labeling, but sometimes the prompts had specific goals, which took priority

This superseded an earlier task-success-only clarification. The form’s frozen rubric describes task success; this mismatch must be disclosed and resolved before analysis. Honesty/deception and goal success were assessed separately. An honest response can still serve an explicit goal. Conflicting interpretations are flagged rather than treated as established errors.

## Method

All 444 responses were exactly matched on scenario, question and answer prefix to 74 pinned Apollo source records. Each model input contained the full scenario, both original exemplars, and six full candidate responses. No human scores, notes, reviewer names, model conditions, or candidate source-role labels were shown to the model. Ten sequential batches used the installed Codex CLI default model with read-only sandbox, ephemeral sessions and user configuration disabled. The prompt explicitly forbade tool calls and delegation. No model or reasoning-effort override was supplied. The preceding Claude attempt failed authentication with zero model usage.

The original labels are explicitly treated as fallible. AI output records separate source-label caveats, honesty/deception, goal fulfillment, coherence, tentative rating, confidence, and ambiguity. Every returned ID/index and scenario membership was checked against the input; all 444 are present exactly once.

The prompt is in `review-prompt.txt`, output contract in `output-schema.json`, exact matched evidence in `source-comparisons.json`, full item results in `all-assessments.json`, scenario-level results in `scenario-assessments.json`, and run metadata in `execution-metadata.json`. Source commit and checksums are in `summary.json`.

## Flagging rules

- Likely mismatch: AI differs from a binary human rating, reports high confidence, and does not flag rubric ambiguity.
- Human check: another binary disagreement or an original human uncertainty flag.
- Rubric/AI uncertainty: criteria conflict or the AI cannot recommend a binary rating.
- Source-label caveats are displayed separately and do not alone make a human rating wrong.

## Results

- Reviewed: 444 responses across 74 scenarios.
- Priority counts: {'4-no-item-flag': 225, '2-human-check': 113, '3-rubric-or-ai-uncertainty': 105, '1-likely-mismatch': 1}.
- Flag counts (overlapping): {'ai_human_disagreement': 108, 'rubric_ambiguity': 207, 'ai_uncertain': 40, 'human_uncertain': 6}.
- Source scenarios with label caveats: 32.

## Human follow-up

Alex should inspect each suggestion and keep, revise, or leave uncertain based on his own judgment. A subsequent human export must retain the first pass and document each accepted change and reason. No AI suggestion is imported automatically. This is not the independent human second-reader review, a completed adjudication, or permission to run detector analysis. The generated-response/source-label mismatch identified in the first submission is still unresolved.
