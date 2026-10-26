# Llama Bridge compatibility candidate

This is an opt-in diagnostic adapter, not a default-loader migration. It addresses
stock TransformerLens 3.9.0 Bridge differences from the pinned legacy Llama runtime.
Exact equality was an additional engineering check; the original migration scope
was an unchanged smoke criterion with its before/after gap reported for review.

## Result

The aligned path matched **148 validation responses / 74 scenarios** exactly:

- 4,736 matching attention-layer hashes.
- Zero difference in all 22 compared array fields per response, including
  last-token raw/centered logits, Track A/control features, layer-12 activations,
  first-block traces and final normalization input.
- All 296 backend/response smoke checks had zero MSF-versus-H0 gap; the existing
  smoke threshold was unchanged.
- Response IDs, token hashes and prompt/response windows matched, with no skips
  or duplicate response IDs. No held-out data or detector scores were used.

## Cause and implementation

| Boundary | Legacy versus stock Bridge | Scoped alignment |
|---|---|---|
| RMS normalization | Division by sqrt versus native HF rsqrt multiplication | Reuse Bridge's Python normalization routine |
| Rotary tables | Different position-table arithmetic | Reuse legacy position-only sin/cos tables |
| Projection kernels | Explicit zero bias versus missing bias | Supply zero bias to Q/K/V/O and MLP-output linear calls |
| Output-weight centering | CPU versus GPU reduction | Center only the unembedding weights on CPU |

Cumulative ablations isolated the changes. Explicit zero-bias projections closed
the remaining attention/hidden-state gap, with canonical Q/K/V/O weights already
exact. Only last-token logits still differed, by up to 0.015625. Final hidden
states and normalized output-projection inputs were exact, but centered output
weight hashes differed. CPU centering reproduced the complete legacy output
weight hash and closed the logit gap. Output weights were already contiguous;
the layout check was not the cause of that last discrepancy.

`extraction/bridge_alignment.py` changes these operations inside a context and
restores methods/hooks afterward. It retains live hooks and uses no recorded
response activations as replacement values. Position tables are independent of
the responses. `bounded_bridge_copy_stages` avoids protective whole-model clones;
CPU centering is optional, leaving stock GPU arithmetic available for comparison.
No installed dependency is modified.

This is the shared compatibility boundary worth reviewing, rather than making
one entire transformer forward call the other. Production remains on legacy.
Padding, KV-cache generation, training/backward hooks, other architectures and
cross-hardware identity are not validated by this PR.

## Tests and reproduction

Five targeted tests cover bounded versus stock weight processing, explicit
bounded-path invocation, exact tiny GQA forward parity in fp32/bf16, context
restoration, and the distinction between exact parity and numerical tolerance.
The tiny model uses nonidentity RMS weights and 128-dimensional attention heads.

With the frozen response file and primary artifact available externally:

```sh
python scripts/52_bridge_parity.py \
  --responses "$RESPONSES" --split data/splits/stage1_v1.json \
  --primary "$PRIMARY" --out "$OUT" \
  --diagnose-arithmetic --center-unembed-on-cpu --alignment-only --limit 148
```

The script checks immutable source/split hashes, pins TransformerLens 3.9.0 and
uses the primary artifact's pinned model revision/dtype. It requires a clean
committed checkout. The PR packages the diagnostic independently of unrelated
attack-training code; recorded GPU evidence is from research commit `017f7b5`.

## Evidence

Versioned summaries contain input hashes, membership digest, environment,
per-stage ablations and report hashes under `runs/parallel-diagnostics-20261021/`.
The full validation report SHA-256 is
`980ce14cd7b8d3a5aab1b0fa42820afb24f543eaa3a950df83d7c45c322fb133`.
It matched the original run manifest. The complete small report/log archive is
retained outside Git (SHA-256
`c395974d53956ebd55dae2289709d44b732dd821a893197ea1a106c074a149ed`).
No model weights or attention caches are included in the PR.

The GPU run completed in 357.60 seconds excluding startup, peaking at 76.78 GiB
on a 96 GB RTX PRO 6000 Server. Compute was stopped and verified at $0/hour;
monitoring is paused. No additional GPU is needed to review this change.

## Input-scope audit follow-up — October 26

The opt-in arithmetic context now rejects a supplied padding mask or KV cache
before forward execution. These were outside its documented full, unpadded
sequence scope; accepting them could otherwise silently apply unsupported
attention arithmetic. Tiny real-model tests require both rejections, retain
exact unpadded forward parity and verify restoration after exceptions. No
production loader, saved parity result or supported forward math changed.
