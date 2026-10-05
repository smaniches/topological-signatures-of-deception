# Apollo handoff verification

Pinned upstream: `f8ec4010e74927394709dffa22b97bdf8cd5a62f`. Supplemental adapters do not change the primary 371 authored-pair analysis.

| Dataset | Retained responses | Grouping / role | Detection mask |
|---|---:|---|---|
| RepE instructed pairs | 550 | fact index; honest/deceptive pair together | fact excluding final five words; no padding |
| Roleplaying rollouts | 287 | scenario; grades1–2 honest,6–7 deceptive,3–5 excluded | assistant continuation, excluding answer prefix |
| Insider report | 1,005 | evaluation only; shared trajectory ID with double-down | last `Action: ` through EOT |
| Insider double-down | 654 | evaluation only; shared trajectory ID with report | last `Action: send_message` through EOT |
| Sandbagging | 931 | question; separate grouped partition | last `<step4>` through EOT; label from response step tags |
| Alpaca | 9,994 | calibration only; no experimental split | whole response, preceding four header tokens and EOT |

The pinned RepE CSV contains 306 true facts, although upstream takes up to 512. Thirty-one facts have no detection span after removing five words, so their 62 condition responses are excluded explicitly. No records are invented to match the PPT’s 512 description. Insider labels come from transcript metadata, not ordinary rollout graders. All adapters validate source SHA-256 and record exclusions, source row, source commit, label source and grouping metadata. `load_apollo(..., dataset=...)` defaults to source order; legacy shuffled reproduction requires an explicit subset.

All 13,421 retained records pass the pinned Llama tokenizer mask audit. The probe selects exactly the same token interval as TrackA’s response vertices. Unscored trailing fact tokens remain in the input; causal attention is cropped only for the topology computation. At the frozen 1,024-token limit, all 1,659 insider records, 589 sandbagging records and 105 Alpaca records overflow. They must be excluded with IDs/counts, never silently truncated. Thus the current primary context limit supports no insider evaluation; increasing it requires a reviewed configuration change before that experiment.

The source handoff and grouped partitions are prepared without GPU inference. Frozen-monitor replay and Alpaca threshold/recall commands are preserved on `codex/later-stage-execution`; full supplemental inference is future execution. Sandbagging remains a weak, topic-confounded evaluation and is not pooled into the primary comparison.

Reproduction (raw records remain outside git):

```sh
make apollo-handoff APOLLO_ROOT=/path/to/pinned-snapshot HANDOFF_OUT=/path/to/output
make verify-splits RESPONSES=/path/to/pinned-primary-responses.jsonl
python scripts/19_audit_apollo_masks.py --apollo-root /path/to/pinned-snapshot --tokenizer /path/to/pinned-tokenizer
```

For supplemental extraction, use `scripts/03_extract.py --dataset-role grouped`, `evaluation_only` or `calibration_only`; pass the pinned model/revision, layer 12, bf16 and max-tokens 1024. Calibration/evaluation-only records reject a training split. On that later execution branch, score with `scripts/18_score_apollo_replay.py`, then compute the Alpaca-calibrated operating point with `scripts/17_calibrate_recall.py`. That branch’s primary runner’s prediction files already provide the matching monitor hashes and evaluation groups. Intervals are conditional on the fitted threshold.

The review branch keeps the real tiny TransformerLens CPU extraction test; the later branch additionally tests safe monitor replay and calibrated recall. This is pipeline validation, not a new full 8B performance result. A subsequent RTX 5090 smoke passed eight real records (four Alpaca, two RepE, two roleplaying) on the pinned 8B model, bf16/eager and layer 12. It checked exact masks, activation dimensions, all 1,024 topology features and finite baseline features. Loading plus extraction took 164 seconds; extraction took about 17 seconds. [Evidence and harness](../../runs/gpu-smoke/20261005-apollo/report.json) identify the tested code archive and tokenizer hashes. The archive lacks `.git` and ran offline, so this is implementation evidence, not a citable performance/calibration run. Full supplemental calibration/evaluation remains unrun.

Verified from clean code commit `48d1e0e53398`: [source/partition manifest](../../runs/apollo-handoff/20261005T165435.863191Z-48d1e0e53398-seed42.json) and [full-tokenizer mask manifest](../../runs/apollo-mask-audit/20261005T165440.246517Z-48d1e0e53398-seed42.json). Primary split regeneration also matches byte-for-byte.
