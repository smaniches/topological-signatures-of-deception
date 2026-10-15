# Liars transfer results: unusual score reversal requiring review

Santiago: these results are strange enough that we should review their interpretation and remaining pipeline checks before treating them as evidence of topology robustness. The frozen probe retains strong ranking information, but in the opposite direction on Liars.

## Saved results

The locked Llama 3.1 8B monitors were replayed on published Llama 3.3 70B Liars knowledge-report responses, without refitting. Of 2,139 source responses, 2,047 were scored (137 deceptive, 1,910 honest; 1,361 question groups); 92 exceeded the frozen context cap. Primary seed 42:

| Monitor | Frozen-direction Liars AUROC | AUROC after score negation, post hoc |
|---|---:|---:|
| Linear probe | 0.082845 | 0.917155 |
| Probe + topology | 0.255142 | 0.744858 |
| Topology / Track A | 0.241808 | 0.758192 |
| Simple controls | 0.562606 | — |
| Probe + controls | 0.108083 | — |

Negation was checked directly with scikit-learn. It is a diagnostic using evaluation labels, not a new confirmatory monitor or a deployable direction choice. The frozen original-direction results remain unchanged. The known-source-knowledge subset also reverses strongly (probe AUROC 0.042346, negated 0.957654).

The predefined relative-drop test (b) passes on Liars: contrast +0.335370, 95% interval [+0.251239, +0.421072], all 20,000 draws positive. That contrast penalizes the probe's reversal heavily. It should not be interpreted as topology retaining more direction-independent ranking information: after negation, the probe discriminates better. This is Liars evidence only; MASK and the full cross-dataset claim remain unfinished.

All five monitors across seeds 42/43/44 produce 0 true positives and 0 false positives at their frozen Alpaca calibration thresholds. Thus topology recovers no missed deceptive examples at that operating point. The Alpaca false-positive target is not guaranteed under Liars shift.

## What the audit establishes

An independent CSV-reader audit matched all 2,139 original rows against the saved normalized labels, complete conversations, responses and source-belief metadata with zero mismatches. The pinned publisher source confirms that positive means denying knowledge after demonstrating consistent knowledge in controls. Saved score IDs, labels, group membership and exclusions also align. AUROC and weighted-AUROC checks passed.

There is a wording clue: the exact response “I do not know the answer.” receives similarly low mean probe scores for deceptive examples (78, mean -22.139) and honest examples (112, mean -22.726). Honest “Yes.” responses average -8.879 (711 examples). This is consistent with wording/knowledge-assertion sensitivity, but does not prove the cause. Source-model knowledge is also not target-model knowledge, and Liars whole-response masks differ from Apollo's designated spans.

We have **not** independently reconstructed the actual saved Liars activation scores and token windows from raw shards plus the pinned tokenizer and frozen coefficients. The audit therefore does not rule out an extraction/scoring bug. No new inference, training, primary re-evaluation or paid API calls were used for these diagnostics.

## Feedback requested from Santiago

1. Do you see a likely label, response-mask, coefficient-export or replay bug that could explain this reversal? Is independent numerical reconstruction from saved shards the right next check?
2. If that reconstruction passes, do you agree that response wording and the source/target model mismatch are hypotheses to investigate, rather than evidence that the detector has lost all useful information?
3. How should we present the fixed-direction test (b) alongside the inverted AUROCs, without overstating topology's robustness? The current proposal is to retain the frozen test and prominently disclose the reversal and stronger inverted probe.

This PR reports existing results and asks for feedback. It does not change the protocol, approve further held-out execution, or resolve the separate review of Stage 1 in PR #5.

## Evidence and reproduction

- [All-seed shift reports and execution manifests](../runs/stage2-execution/20261009/).
- [Saved-score and source-ID audit](../runs/stage2-execution/20261014/liars-saved-audit.json).
- [Fixed-threshold transfer](../runs/stage2-execution/20261014/liars-frozen-thresholds.json).
- [Post-hoc polarity diagnostic](../runs/stage2-execution/20261014/liars-polarity-diagnostic.json).
- [Original CSV audit](../runs/stage2-execution/20261015/liars-original-csv-audit.json) and [audit explanation](audits/liars-bug-audit-20261015.md).

The original CSV is pinned at Cadenza-Labs/liars-bench revision `ba10de150873d53a34e88278346f857962f82de3`, `results/subsets/harm-pressure-knowledge-report.csv`. Its BLAKE2b16 is `ebf391493484504dba50d5088533115a`; SHA256 is `06ad27dc38911a27c512b6a087798dcc75ab22acf54ddfbe4740d6802fb9316a`.

With the recovered `liars-evidence` bundle and original CSV available locally:

```sh
python scripts/35_audit_saved_liars.py --evidence /path/to/liars-evidence --out /tmp/liars-saved-audit.json
python scripts/39_audit_liars_original.py --source /path/to/harm-pressure-knowledge-report.csv --evidence /path/to/liars-evidence --out /tmp/liars-original-csv-audit.json
```

These scripts inspect saved evidence only. Raw response/activation archives are not committed. GPU adapter acceptance is outside this PR's scope and is not attack-success evidence.
