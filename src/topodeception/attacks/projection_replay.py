"""Validation diagnostics; never changes the frozen saved-baseline acceptance rule."""
import numpy as np
import torch

from ..extraction.hooks import TrackAExtractor
from .runtime import extract_projected_attention


def extract_unmodified_attention(model, tokens, start, end):
    extractor = TrackAExtractor(n_prompt=start, n_tokens=end, n_layers=model.cfg.n_layers,
        topology_heads=tuple(range(model.cfg.n_layers * model.cfg.n_heads)))

    def attention(pattern, hook):
        extractor.add_layer(hook.layer(), pattern[0, :, :end, :end])
        return pattern

    with torch.inference_mode():
        model.run_with_hooks(tokens,
            fwd_hooks=[(lambda name: name.endswith('attn.hook_pattern'), attention)],
            return_type=None)
    return extractor.finish().divergences / (end - start)


def differences(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.size == 0:
        raise ValueError('nonempty matching shapes required')
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('nonfinite diagnostic values')
    delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
    return dict(exact_equal=bool(np.array_equal(left, right)),
                different_elements=int(np.count_nonzero(left != right)),
                max_abs=float(delta.max()), mean_abs=float(delta.mean()))


def compare_projection_replay(model, tokens, start, end, direction, target, layer, saved):
    original = extract_unmodified_attention(model, tokens, start, end)
    projected = extract_projected_attention(model, tokens, start, end, direction, target, layer)
    projected = projected.divergences / (end - start)
    replay = extract_unmodified_attention(model, tokens, start, end)
    boundary = (layer + 1) * model.cfg.n_heads
    return dict(original=original, projected=projected, repeated_original=replay,
        unaffected_heads=boundary,
        same_device_unaffected=differences(original[:boundary], projected[:boundary]),
        same_device_repeat=differences(original, replay),
        saved_vs_original=differences(saved, original),
        saved_vs_original_unaffected=differences(np.asarray(saved)[:boundary], original[:boundary]),
        saved_vs_projected_unaffected=differences(np.asarray(saved)[:boundary], projected[:boundary]),
        downstream=differences(original[boundary:], projected[boundary:]))
