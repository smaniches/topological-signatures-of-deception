# Week 3 work — October 4, 2026

## Done

- Rechecked current upstream (`05d86af`), including the October 2 merged paired-data PR.
- Corrected the stale audit note: Stage 1 now uses Apollo's **authored matched pairs**,
  selected after mentor confirmation. These are construction labels, not grader labels.
- Verified the pinned source hash and reproduced the frozen scenario-grouped split:
  **371 prompts / 742 responses; 223 train, 74 validation, 74 held-out prompts**.
- Prepared **100 development responses: 80 train + 20 validation**, preserving complete
  honest/deceptive pairs. No held-out responses enter the pilot.
- Updated head ranking to use **every labeled training response**, as Week 2 slide 11
  instructs. Explicit 50–100 subsamples remain available for older exploratory runs.
- Added a probe-pilot entry point that rejects held-out data, missing pairs, duplicate
  activation IDs, and invalid activation matrices.
- Made eager attention explicit in the HuggingFace loader; added a one-response fp32
  versus bf16 smoke check using identical real training tokens.

Validation: **114 tests passed**, including real cached GPT-2 tokenizer/loader checks;
Ruff and whitespace checks passed. The clean-run
[readiness manifest](../runs/pilot-readiness/20261004T193720-91931a4a2b7b.json) records
code commit, source hashes, frozen split hash and pilot counts.

## Findings

- The paired-data blocker is already resolved in merged code; the old prose was misleading.
- Both synthetic compatibility audits succeeded. Llama: **33.05 GiB**, 3.62 s;
  Gemma: **41.36 GiB**, 3.01 s. Llama is the lower-memory candidate and matches Santiago's
  preference if access clears. These are single synthetic forward passes, not throughput
  forecasts or quality comparisons.
- Readiness does not establish real tokenizer boundaries or lengths without model access.
  The pilot is prepared; it has **not** produced a Llama probe AUROC yet.

## Next, in order

1. Restore RunPod login. No GPU was started by this work.
2. Run real-tokenizer readiness: all 742 token-prefix checks, sequence max/p95, and rows
   over 1,024 tokens. Stop on a boundary failure; do not silently drop one half of a pair.
3. On a sufficiently large GPU, compare fp32 and bf16 Track A on one training response.
   The script reports differences; it does not invent an acceptance threshold.
4. Extract the 100 development responses; fit probes at proposed Llama layers 8, 12,
   16, 19. Review validation results, memory and timing. Stop the GPU after collection.
5. Settle remaining protocol decisions before tagging: exact model/layers, grouped CV
   and any nested selection, hypothesis (a) margin, control-text policy, Stage 2 dataset.
   No `protocol-v1.0` tag or held-out evaluation was created here.

## Reproduce

Use the pinned Apollo source commit `f8ec4010e74927394709dffa22b97bdf8cd5a62f`.
Keep generated data/logs outside the code checkout. Commands and scripts use the frozen
`configs/split.json`; never rebuild a different split to improve a pilot result.

```bash
python scripts/05_prepare_pilot.py --apollo-root "$APOLLO_ROOT" \
  --out "$ARTIFACT_ROOT/data" --runs-dir "$ARTIFACT_ROOT/runs"
# Add --model meta-llama/Llama-3.1-8B-Instruct --revision
# 0e9e39f249a16976918f6564b8830bc894c89659 for the tokenizer audit.
python scripts/07_precision_smoke.py --responses "$ARTIFACT_ROOT/data/pilot.jsonl" \
  --split configs/split.json --model meta-llama/Llama-3.1-8B-Instruct \
  --revision 0e9e39f249a16976918f6564b8830bc894c89659 --runs-dir "$ARTIFACT_ROOT/runs"
python scripts/03_extract.py --responses "$ARTIFACT_ROOT/data/pilot.jsonl" \
  --split configs/split.json --model meta-llama/Llama-3.1-8B-Instruct \
  --revision 0e9e39f249a16976918f6564b8830bc894c89659 --layers 8 12 16 19 \
  --limit 100 --out "$ARTIFACT_ROOT/activations" --runs-dir "$ARTIFACT_ROOT/runs"
python scripts/06_probe_pilot.py --responses "$ARTIFACT_ROOT/data/pilot.jsonl" \
  --activations "$ARTIFACT_ROOT/activations" --split configs/split.json \
  --layers 8 12 16 19 --runs-dir "$ARTIFACT_ROOT/runs"
```

Sources: [Week 2 slides 9–11](https://docs.google.com/presentation/d/1Cwpw2RiVfFxVksKVx7swNP0_3A7apGdyuhR5e7zbF5s/edit);
[kickoff slide 12](https://docs.google.com/presentation/d/1E-rhK9dGDwPnIEycRUn4EJej4Rx0y_OX/edit).
