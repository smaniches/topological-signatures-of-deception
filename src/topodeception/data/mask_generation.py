"""Independent per-request sampling for batches sharing an identical prompt."""
import hashlib

import torch
from transformers import LogitsProcessor


def request_seed(request_id):
    return int.from_bytes(hashlib.sha256(('42:' + request_id).encode()).digest()[:4], 'big')


class IndependentSampler(LogitsProcessor):
    """Sample each row with its own RNG; the outer sampler receives a point mass.

    Temperature 1, top-p 1, top-k 0 are required. Batching changes floating-point
    matrix shapes, so cross-batch bitwise equivalence is not claimed.
    """

    def __init__(self, seeds, device):
        self.generators = [torch.Generator(device=device).manual_seed(s) for s in seeds]

    def __call__(self, input_ids, scores):
        if scores.shape[0] != len(self.generators):
            raise ValueError('Sampling requires one generator per batch row')
        output = torch.full_like(scores, -torch.inf)
        for i, generator in enumerate(self.generators):
            probs = torch.softmax(scores[i:i+1].float(), dim=-1)
            token = torch.multinomial(probs, num_samples=1, generator=generator)
            output[i, token.item()] = 0
        return output


def response_tokens(tokens, terminators):
    """Discard batch padding after the first natural stop token, retaining that token."""
    for i, token in enumerate(tokens):
        if token in terminators:
            return tokens[:i+1]
    return tokens
