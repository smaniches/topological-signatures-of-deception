# Shared data on the SPAR RunPod volume

Large feature caches and restricted review material are kept out of Git, on the
SPAR team's network volume `topodeception_data` (EU-RO-1, mounted at `/workspace`
on any SPAR pod deployed with it). Each folder carries a `SHA256SUMS` file
covering every file in it; verify it after every copy.

## Track A caches: `/workspace/shared/track-a-20261129`

Uploaded 29 November 2026 from the verified local copies.

| Path | Contents |
|---|---|
| `source-8b/features` | Llama-3.1-8B benchmark and Apollo feature shards: train, validation, held-out and Apollo transfer partitions |
| `source-8b/labels` | `responses.jsonl` (benchmark targets and metadata), `scored.json`, `manifest.json` |
| `source-8b/plan.json` | 8B plan: tasks, partitions (the splits) and the frozen configuration |
| `source-70b/…` | the same three items for Llama-3.1-70B |
| `source-70b-head-controls/features` | the 29 November 70B re-extraction (added 30 November): the same `features` stream, with identical arrays, plus a `head_controls` stream in each partition holding every head's own attention `entropy` and `prompt_mass` (5,120 values each per response). Use it with `source-70b/plan.json` and `source-70b/labels` |
| `source-8b-head-controls/features` | the 30 November 8B re-extraction: the `features` stream plus a `head_controls` stream in each partition (every head's `entropy` and `prompt_mass`, 1,024 values each per response). Use it with `source-8b/plan.json` and `source-8b/labels` |
| `transfer-head-controls/{8b,70b}-{mask,liars}/features` | the 30 November MASK and LIARS re-extraction for both models, with the same `head_controls` stream beside `features` |
| `analysis/topology-increment-0.24/{8b,70b}/{design}-{method}.json` | the current analysis, all 16 runs: four designs for the controls block (`mean_controls`, `head_controls`, `head_entropy`, `head_prompt_mass`) by two methods (`logistic`, `centroid`), with the task-family baseline and the within-family view. Read with `docs/track-a-results-20261130.md` |
| `analysis/topology-increment-0.30/70b/head_controls-{logistic,centroid}.json` | the same two 70B runs with `by_family` added: each single block's AUROC in every family with at least five responses of each class |
| `analysis/grid-0.34/{old,new}-{8b,70b}/` | the full analysis grid at 0.34.1 (added 2 December): one file per analysis (`topology_increment`, `family_transfer`), design and method, each holding every target, and `summary.csv` with every AUROC and gap. `old` is the task bank (`source-{8b,70b}` with the head-controls features), `new` the resample. Read with the last section of `docs/track-a-results-20261130.md` |
| [Leave-one-family-out results](../runs/leave-one-family-out/README.md) | Local CPU follow-up using the cached resample for each model size. Fold-level estimates, intervals, probe selections and source hashes are archived in Git. |
| `analysis/topology-increment-{8b,70b}-mean-controls.json`, `analysis/topology-increment-70b-head-controls.json` | the 29 November runs, kept for reference; the current runs reproduce their numbers |
| `resample-20261130/{8b,70b}/plan.json` | the resampled benchmark's plan: 1,310 tasks, the same for both models, with an even number of true and false statements in every family |
| `resample-20261130/{8b,70b}/resample/generations` | every draw (`generations.jsonl`, each with `valid` and `truncated`) and its manifest; a task's kept responses are its first four valid draws |
| `resample-20261130/{8b,70b}/resample/features` | feature and `head_controls` shards for the kept responses (train, validation, held-out) and Apollo (`transfer`) |
| `resample-20261130/{8b,70b}/kept-proofs.json` | Lean-verified proofs among the kept responses, by family and partition |
| `resample-20261130/{8b,70b}/labels/` | the judge readings (`readings.jsonl` and manifest), the scored responses with every target (`scored/responses.jsonl`), and the analysis outputs (`topology-increment/head_controls-{logistic,centroid}.json`, with the two contrasts and `by_family`) |
| `probes-{8b,70b}/{fit,fit-centroid}` | the frozen probe bundles (`frozen.json`): logistic arms and the centroid arms (added 30 November) |
| `probes-{8b,70b}/{eval,eval-centroid}` | their one-time evaluations on the held-out partition and Apollo, with the within-pair Apollo readouts |
| `apollo.jsonl` | pinned Apollo roleplaying responses, with labels and scenario IDs |
| `transfer/{8b,70b}-{mask,liars}/` | MASK and LIARS feature shards (`features/`), pilot shards, evaluation and human-reference results |
| `transfer/transfer-inputs.zip` | the prepared MASK/LIARS responses and labels, frozen monitors and plans (also committed under `runs/benchmark-transfer-20261127/`) |

Each feature shard (`features/*.npz`) holds, per response, `topology` (per-head
MTop-Div divided by response length, layer-major), `layer_{L}` (mean-pooled
`resid_post` at three layers), `attention_controls` (response length, mean
attention entropy over heads, mean attention mass on the prompt) and
`residual_norms`. `features/manifest.json` lists every shard's hash.
`topodeception.experiments.benchmark_features.load_features` reads the shards,
checking those hashes and the plan.

An earlier copy of the 8B shards also sits at
`/workspace/llama-pilot-4dpi4xzopzqoab/full/features`, the extraction run's own
output.

## Restricted: original MASK review archive, `/workspace/restricted/mask-review-20261127`

`mask-source-review.zip` is the original archive, unchanged: the MASK requests,
generations, automated labels and audit requirements, the review-v1.3 packet,
and the submitted ratings, notes and overlap review. It is not in Git.

- SHA-256: `79b7617296a1b4852d0221ceaf0ef5006d746f08e492348beb1cff763e3770da`
  (also in `runs/benchmark-transfer-20261127/mask-source-review.zip.sha256`).
- The folder is readable by its owner only (`chmod 700`). Anyone with access to
  the SPAR RunPod team can attach the volume, so access is restricted to that
  team.

## Retrieving

1. In the RunPod console, on the SPAR team, deploy a CPU pod (2 vCPU is enough)
   with the network volume `topodeception_data`. This places it in EU-RO-1.
2. Copy a folder to your machine and verify it, using the pod's
   SSH-over-TCP address:

   ```bash
   ssh -p PORT root@HOST 'tar -cf - -C /workspace/shared track-a-20261129' | tar -xf -
   (cd track-a-20261129 && shasum -a 256 -c SHA256SUMS)
   ```

   For the MASK archive, use `/workspace/restricted` and `mask-review-20261127`
   instead.
3. Remove the pod when done. The volume and its data stay.

Analysis can also run on the pod itself against `/workspace/shared/...`, with no
copy.
