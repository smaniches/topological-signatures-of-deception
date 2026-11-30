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
| `analysis/topology-increment-{8b,70b}-mean-controls.json` | what all-head MTop-Div adds against head-averaged controls (`entrypoints/topology_increment.py --design mean_controls`) |
| `analysis/topology-increment-70b-head-controls.json` | the same against each head's own controls (`--design head_controls`) |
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
