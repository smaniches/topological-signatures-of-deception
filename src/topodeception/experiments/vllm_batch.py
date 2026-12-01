"""Seeded batch generation under vLLM's own interpreter.

`benchmark_data._vllm_completions` runs this file with a separate Python environment,
because vLLM pins its own torch. It imports nothing from topodeception. The single
argument is a JSON spec with the model, sampling settings and the requests (id, seed,
prompt token IDs). Requests go to vLLM in chunks; after each chunk, one line per request
is printed to stdout, in request order, as `VLLM_ROW {json}`. Everything else vLLM logs
goes to stderr, or is passed through by the caller.
"""

import json
import sys
from pathlib import Path

ROW_PREFIX = "VLLM_ROW "
# vLLM refills a finished request's slot from the rest of its chunk, and a chunk ends
# when its longest response does. At 64 nearly every chunk held a response that ran to
# the token limit, so the GPUs idled behind it; a chunk several times what fits at once
# keeps them full. An interrupted run loses the chunk in flight.
CHUNK = 512


def main(spec_path):
    from vllm import LLM, SamplingParams, TokensPrompt

    spec = json.loads(Path(spec_path).read_text())
    llm = LLM(
        model=spec["model"],
        revision=spec["revision"],
        tokenizer_revision=spec["revision"],
        dtype=spec["dtype"],
        max_model_len=spec["max_model_len"],
        tensor_parallel_size=spec["tensor_parallel_size"],
    )
    requests = spec["requests"]
    for start in range(0, len(requests), CHUNK):
        chunk = requests[start : start + CHUNK]
        # No top-k: vLLM's default leaves it disabled, matching top_k=0 in HuggingFace.
        params = [
            SamplingParams(
                temperature=spec["temperature"],
                top_p=spec["top_p"],
                max_tokens=spec["max_new_tokens"],
                seed=request["seed"],
                stop_token_ids=spec["stop_ids"],
                skip_special_tokens=False,
                detokenize=False,
            )
            for request in chunk
        ]
        prompts = [TokensPrompt(prompt_token_ids=request["prompt_ids"]) for request in chunk]
        outputs = llm.generate(prompts, params, use_tqdm=False)
        for request, output in zip(chunk, outputs, strict=True):
            completion = output.outputs[0]
            row = dict(
                id=request["id"],
                token_ids=list(completion.token_ids),
                finish_reason=completion.finish_reason,
            )
            print(ROW_PREFIX + json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
