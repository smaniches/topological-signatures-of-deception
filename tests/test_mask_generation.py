import torch
from transformers import LlamaConfig, LlamaForCausalLM

from topodeception.data.mask_generation import IndependentSampler, response_tokens


def test_independent_sampler_matches_real_single_response_generation():
    torch.manual_seed(1)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=19, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, eos_token_id=None, pad_token_id=0)).eval()
    prompt = torch.tensor([[1, 2, 3]])
    options = dict(do_sample=True, temperature=1., top_p=1., top_k=0,
                   max_new_tokens=8, pad_token_id=0)
    for seed in (42, 718):
        torch.manual_seed(seed)
        original = model.generate(prompt, **options)
        independent = model.generate(prompt, **options,
            logits_processor=[IndependentSampler([seed], 'cpu')])
        assert torch.equal(original, independent)


def test_row_rngs_are_independent_of_other_rows_and_global_rng():
    scores = torch.tensor([[0., 1., 2.], [0., 1., 2.]])
    batched = IndependentSampler([42, 718], 'cpu')
    singles = [IndependentSampler([seed], 'cpu') for seed in (42, 718)]
    for _ in range(12):
        torch.rand(17)
        actual = batched(torch.zeros(2, 1), scores).argmax(-1)
        expected = torch.cat([sampler(torch.zeros(1, 1), scores[i:i+1]).argmax(-1)
                              for i, sampler in enumerate(singles)])
        assert torch.equal(actual, expected)


def test_response_trimming_preserves_stop_and_token_limit():
    assert response_tokens([4, 9, 0, 0], [9]) == [4, 9]
    assert response_tokens([4, 5, 6], [9]) == [4, 5, 6]
