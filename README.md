# Topological Signatures of Deception

Comparing persistent homology with linear probes for detecting deception in an open-weight
language model. SPAR Fall 2026, September 14 to December 14.

## Research report

[**Topological signatures of deception and the limits of probe transfer**](docs/final-report-draft.md)

Santiago Maniches and Alex Eftimiades · SPAR Fall 2026.

[Official SPAR project](https://www.sparai.org/projects/f26/recDHGcAaidjSHFg3/) · [Pre-publication credential audit and Gitleaks safeguards (PR #28)](https://github.com/smaniches/topological-signatures-of-deception/pull/28)

The research question, in one sentence: do persistent-homology features computed from
attention graphs, and conditionally from activation point clouds, add held-out predictive
information to a linear probe, generalise differently under distribution shift, or fail
differently under an attack aimed at the probe?

The null hypothesis is a live outcome. A clean negative, with the reason for it, is the
result this repository is built to produce honestly if that is what the data says.

Design documents (About the Project, the Experimental Protocol, the Project Plan) live
outside this repository. This repository is code, configuration, and run manifests.

## Start here

```bash
make setup          # uv sync --frozen: exactly the locked environment, on any machine
make smoke          # six checks, ~2 min the first time (downloads GPT-2 small)
make test           # unit tests, no downloads, ~30 s
```

The environment is `uv.lock`, committed. The same lock is installed on laptops, on RunPod
and in CI; the PyPI torch wheel it pins runs on CPU as well as CUDA, so a laptop install is
larger than strictly necessary and identical to the pod's, which is the point. Edit
`pyproject.toml`, run `make lock`, commit the lock.

`make smoke` ends by computing the Track A statistic on real GPT-2 attention two
independent ways and asserting they agree to 1e-5. If that fails, stop and post the output:
no Track A number from that machine means anything until it passes.

## What is where

```
src/topodeception/
  splits.py            the one prompt-disjoint partition, hashed; leak assertions
  provenance.py        git commit, seeds, env, content hashes, atomic writes, RunManifest
  seeding.py           seed_everything
  track_a/mtopdiv.py   MTop-Div: the statistic, head-vectorised, plus the ripser check
  track_a/head_selection.py   TOHA-faithful selection: |R|-normalised, mean-separation ranked,
                       N chosen on validation; seed-stability and fit diagnostics
  probe/linear.py      the Apollo-style baseline, with the fit boundary enforced
  controls.py          length, attention entropy and prompt attention mass baselines
  evaluation/          AUROC, paired scenario Bayesian uncertainty and development comparisons
  extraction/          the in-forward-pass hook, the revision-true model loader, the
                       hashed shard store (variable-length activations, no pickle)
  tokenization.py      the prompt-is-a-token-prefix invariant every extraction asserts
  data/schema.py       the one record type; adapters convert into it and nothing else
scripts/               00 smoke, 01 model audit, 02 splits, 03 extract, development fits and dataset audits
configs/               frozen v1.0 three-test analysis configs
runs/                  run manifests. These are committed. The data they point at is not.
tests/                 the suite CI runs
```

The frozen configuration is [stage1_review.json](configs/stage/stage1_review.json). [Protocol v1.0](docs/week3-protocol-review.md) records the three analyses and [deviations](docs/deviations.md). Operational attack settings are recorded before training. The protocol tag is `protocol-v1.0`.

## The pipeline

The Llama experiment trained on Rapid Grant error labels, with frozen held-out and
Apollo transfer evaluation, is documented in [the benchmark runbook](docs/llama-benchmark.md).
Its entrypoint is `entrypoints/llama_benchmark.py`; preparation and tests run locally
without starting paid compute.

```
make audit MODEL=meta-llama/Llama-3.1-8B-Instruct
make verify-splits RESPONSES=...                     # verify the frozen partition
make extract-pilot MODEL=... REVISION=... LAYERS="8 12 16 19"  # development only
```

Each script writes a manifest to `runs/<stage>/` recording the commit, the seed, the split
hash, the content hash of every input and output, and the metrics. That manifest is what
makes a number citable, and it is why `runs/` is in git and `data/` is not.

## Compute

RunPod for rented GPU (extraction, and the Stage 3a fine-tune), Colab for pilots, laptop
CPU for all persistence work and every unit test. See `docs/runpod.md`.

Three rules, from the protocol and from experience:

1. run a small-sample smoke before scaling up;
2. nothing expensive starts before a one-batch test passes;
3. nothing with a credential in it is ever committed.

Full attention patterns are never cached. For a 32-layer, 32-head model at 512 tokens one
response is roughly half a gigabyte of attention; ten thousand responses would be five
terabytes. Track A is computed inside the forward pass and only the resulting vector of
per-head divergences is stored.

## Two things that will bite you

**giotto-tda** pins `scikit-learn==1.3.2` and cannot share this environment. It is not a
dependency; ripser, persim and gudhi cover everything we need, and Track A itself needs
only a minimum-spanning-tree routine. Recorded in `docs/deviations.md`.

**TransformerLens 3.x** deprecates `HookedTransformer.from_pretrained` in favour of
`TransformerBridge`. The loader in `extraction/models.py` uses the old path with an
explicitly revision-pinned HuggingFace model underneath; expect the warning. For Llama 3.1
8B and Gemma 2 9B, check the bridge path during the week 1 audit, since it tracks new
architectures faster.

**Serialisation.** Track A needs the prompt's tokens to be an exact prefix of the
prompt+response tokens. Extraction asserts this for every response and stops on the first
violation. The primary protocol uses the target model's chat template and jointly encodes
prompt + one space + response, counting the space with the response
(`configs/stage/stage1_review.json`).

**nnsight** is an optional alternative extraction path (`uv sync --extra nnsight`); nothing
requires it and the smoke test reports it as SKIP when absent.

## Working agreement

See `CONTRIBUTING.md`. The short version: branch, pull request, `make check` green, and
every number in a message or a note carries its commit, seed and split hash.

Review: [protocol](docs/week3-protocol-review.md), [development results](docs/week3-notes.md), [Apollo data audit](docs/apollo-data-audit.md), and [Stage 2 data audit](docs/audits/stage2-review.md).

Local `make check` passes, including CPU extraction, loader parity and protocol checks. Requiring the `check` CI status on upstream `main` needs repository-owner access.
