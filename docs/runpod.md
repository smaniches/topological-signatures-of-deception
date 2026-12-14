# RunPod

Rented GPU for the two things that need one: activation extraction over the full dataset,
and the Stage 3a probe-targeted fine-tune. Everything else (persistence, evaluation, the
whole unit suite) runs on a laptop CPU, and pilots run on Colab.

Team account: "SPAR - Persistent Homology vs Linear Probes". Billing is the SPAR compute
grant, which is restricted to computation. The grant is smaller than requested, so the
standing rule is the cheapest option that finishes the job.

## Pod shape

A single 48 GB card (A6000 or L40S) holds an 8B model in bf16 with room for attention
patterns at 1024 tokens. An A100 80 GB is worth it only for the LoRA fine-tune, and only
after a pilot has measured the memory. Start with community cloud and spot pricing;
extraction is restartable by design, because shards are written incrementally and the
manifest records what is already done.

Attach a persistent volume and point `TOPODECEPTION_DATA_ROOT` at it. A pod without a
volume loses every shard when it stops, and re-extraction is the most expensive mistake
available in this project.

## First five minutes on a fresh pod

```bash
git clone <repo-url> && cd topological-signatures-of-deception
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH
make setup            # uv sync --frozen: installs exactly uv.lock, nothing resolved on the pod
cp .env.example .env  # set HF_TOKEN and TOPODECEPTION_DATA_ROOT=/workspace/topodeception
make test             # ~30 s, catches a broken install before a GPU hour is spent
make smoke            # ~2 min
nvidia-smi
```

`uv.lock` is the environment. If a package needs to change, edit `pyproject.toml`, run
`make lock` on a laptop, commit the new lock, and only then pull it on the pod. A pod that
resolves its own dependencies is a pod whose numbers cannot be reproduced.

Then, in order, and never skipping the pilot:

```bash
make audit MODEL=meta-llama/Llama-3.1-8B-Instruct
make extract-pilot MODEL=... LAYERS="12 16 20"    # 100 responses
# read the manifest, check responses/s and peak memory, then run the full extraction
```

## Cost discipline

Stop the pod the moment a job finishes; an idle pod bills at the same rate as a busy one.
Estimate before you start: responses per second from the pilot manifest, times the number
of responses, times the hourly rate. If the estimate is more than a few dollars, put it in
the channel before starting it.

Do not store model weights on the persistent volume when the HuggingFace cache can be
re-downloaded for free. Store shards, manifests, and nothing else.

## Chat interface

The authenticated MCP bridge for ChatGPT lives in
[`services/runpod_interface`](../services/runpod_interface/README.md). It includes
an AWS Lambda/Cognito deployment template, resource allowlists, and offline security
tests. The bridge is deployed; credential onboarding and live Runpod verification remain.
See that README for connection steps and limitations.
