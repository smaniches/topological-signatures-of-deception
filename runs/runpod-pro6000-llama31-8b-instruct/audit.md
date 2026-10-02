# Llama 3.1 8B Instruct compatibility audit

Completed on 2026-10-02 using the existing RunPod RTX PRO 6000 Blackwell Server Edition environment. The Pod was stopped after completion and collection of the artifacts.

Manifest: [20261002T180838-3d00d5946b27.json](../model-audit/20261002T180838-3d00d5946b27.json).

## Reproduction

Clean research code commit: `3d00d5946b2727c340eb68b9e9d7c876350beed9`.
Model and tokenizer: `meta-llama/Llama-3.1-8B-Instruct`, pinned to
`0e9e39f249a16976918f6564b8830bc894c89659`.

Run from that clean checkout, with an authorized HF token supplied privately:

```bash
HF_HOME=/tmp/llama-audit-hf-cache .venv/bin/python scripts/01_model_audit.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --revision 0e9e39f249a16976918f6564b8830bc894c89659 \
  --dtype bfloat16 \
  --runs-dir /workspace/topodeception/llama-audit-20261002
```

Keep logs and generated outputs outside the checkout during execution so they do not mark the run's provenance as dirty. Seed 42; one random-token sequence of 512 tokens, with 256 prompt tokens. No dataset split applies to this synthetic compatibility check.

## Results

The process exited successfully (code 0), with no manifest notes:

| Check | Result |
| --- | --- |
| Attention hooks | 32 of 32 layers |
| Pattern shape per layer | `[32, 512, 512]` |
| Divergence features | 1,024 |
| Chat template | Present |
| Peak allocated GPU memory | 33.05 GiB |
| Extraction time | 3.62 seconds |
| Cached model load time | 41.9 seconds |

This validates the existing model loader and Track A extraction path. It is not a real-prompt throughput benchmark, model quality evaluation, or the 100-response extraction pilot. PyTorch peak allocated memory is reset after model loading; it is not a full process or host-memory peak. TransformerLens emitted its reduced-precision warning recommending `from_pretrained_no_processing`; the audit retained the project's existing loading path.

## Recorded environment

The manifest records Python 3.12.3, PyTorch 2.14.0+cu130, CUDA 13.0,
NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, ripser 0.6.15, and gudhi 3.13.0.
The existing persistent virtual environment was reused without dependency changes.
The manifest does not record a TransformerLens or transformers package version;
no new complete package inventory was captured for this run.

The initial exploratory run's output directory made the checkout dirty. It was moved outside the checkout, and this final run was repeated with clean code and the pinned model revision. Only the clean final manifest is included here. Model weights, credentials, and raw logs are excluded from Git.
