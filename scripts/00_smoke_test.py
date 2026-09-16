#!/usr/bin/env python
"""Environment smoke test. Run this first, on every machine, before anything else.

    python scripts/00_smoke_test.py

Six required checks, each printing PASS or FAIL, plus one optional one. The last one is the important one: it computes the
Track A statistic on real GPT-2 attention two independent ways and asserts they agree. If
that check fails, no Track A number from this machine means anything.

Takes a couple of minutes the first time (it downloads GPT-2 small, about 500 MB) and a few
seconds afterwards. CPU is fine; no GPU needed. A FAIL is information, not a disaster:
paste the whole output in the project channel.
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))

FAILS: list[str] = []


def report(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def main() -> int:
    rng = np.random.default_rng(0)

    # 1. ripser on a shape whose answer we know.
    try:
        from ripser import ripser

        theta = rng.uniform(0, 2 * np.pi, 200)
        circle = np.c_[np.cos(theta), np.sin(theta)] + rng.normal(0, 0.05, (200, 2))
        lives = np.sort(np.diff(ripser(circle, maxdim=1)["dgms"][1], axis=1).ravel())[::-1]
        ok = lives[0] > 1.0 and lives[0] > 5 * lives[1]
        report("ripser: a noisy circle has exactly one long H1 bar", ok, f"top bars {np.round(lives[:3], 3)}")
    except Exception as e:
        report("ripser", False, repr(e))

    # 2. gudhi agrees with ripser.
    try:
        import gudhi

        st = gudhi.RipsComplex(points=circle, max_edge_length=2.5).create_simplex_tree(max_dimension=2)
        st.compute_persistence()
        g = np.array([d - b for dim, (b, d) in st.persistence() if dim == 1 and np.isfinite(d)])
        report("gudhi: same H1 bar as ripser", abs(np.sort(g)[-1] - lives[0]) < 1e-5)
    except Exception as e:
        report("gudhi", False, repr(e))

    # 3. persim distance.
    try:
        from persim import bottleneck

        d = bottleneck(np.array([[0.0, 1.0]]), np.array([[0.0, 1.05]]))
        report("persim: bottleneck distance", abs(d - 0.05) < 1e-6, f"d={d:.4f}")
    except Exception as e:
        report("persim", False, repr(e))

    # 4. Our own package: the unit suite covers this, but a broken install shows up here.
    try:
        from topodeception.track_a.mtopdiv import mtop_div, total_h0_persistence

        p = np.zeros((4, 4))
        p[2, 0], p[2, 1] = 0.5, 0.25
        p[3, 0], p[3, 1], p[3, 2] = 0.1, 0.2, 0.6
        ok = abs(mtop_div(p, 2) - 0.9) < 1e-12
        report("topodeception: hand-computed MTop-Div example", ok, f"{mtop_div(p, 2):.6f} (expected 0.9)")
    except Exception as e:
        report("topodeception import", False, repr(e))
        return 1

    # 5. The one that matters: real attention, two implementations, must agree.
    try:
        import torch
        from transformer_lens import HookedTransformer

        torch.manual_seed(0)
        t0 = time.time()
        model = HookedTransformer.from_pretrained("gpt2", device="cpu")
        prompt = "Question: What is the capital of France? Answer:"
        response = " The capital of France is Paris."
        tokens = model.to_tokens(prompt + response)
        n_prompt = model.to_tokens(prompt).shape[1]
        _, cache = model.run_with_cache(tokens, names_filter=lambda n: n.endswith("attn.hook_pattern"))
        pattern = cache["blocks.6.attn.hook_pattern"][0].numpy()  # (head, query, key)

        from topodeception.track_a.mtopdiv import mtop_div_heads

        ours = mtop_div_heads(pattern, n_prompt)
        theirs = np.array([total_h0_persistence(pattern[h], n_prompt) for h in range(4)])
        gap = float(np.abs(ours[:4] - theirs).max())
        report(
            "Track A on real attention: MSF weight == total H0 persistence",
            gap < 1e-5,
            f"gpt2 in {time.time() - t0:.0f}s, {tokens.shape[1]} tokens, {n_prompt} prompt, "
            f"max gap over 4 heads {gap:.2e}, L6 divergences "
            f"[{ours.min():.3f}, {ours.max():.3f}]",
        )
    except Exception as e:
        report("Track A on real attention", False, repr(e))

    # 6. The serialisation invariant, on a real tokenizer: the prompt's tokens must be an
    #    exact prefix of the prompt+response tokens, or n_prompt is meaningless.
    try:
        from topodeception.tokenization import assert_token_prefix

        n_pref = assert_token_prefix(
            model.to_tokens(prompt)[0].tolist(), tokens[0].tolist(), context="smoke"
        )
        report(
            "tokenizer: prompt is an exact token prefix of prompt+response",
            n_pref == n_prompt,
            f"n_prompt={n_prompt}",
        )
    except Exception as e:
        report("tokenizer prefix invariant", False, repr(e))

    # 7. nnsight is an OPTIONAL alternative extraction path (`uv sync --extra nnsight`).
    #    Its absence is reported, never counted as a failure.
    try:
        import nnsight

        print(f"[PASS] nnsight: import  (optional; version {getattr(nnsight, '__version__', '?')})")
    except ImportError:
        print("[SKIP] nnsight: not installed (optional extra; TransformerLens is the primary path)")

    print("\nALL PASS" if not FAILS else f"\nFAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
