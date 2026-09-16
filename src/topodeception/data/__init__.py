"""Dataset adapters. One contract, one adapter per dataset, no dataset-specific code elsewhere."""

from .schema import Response, load_jsonl, validate_responses, write_jsonl

__all__ = ["Response", "load_jsonl", "validate_responses", "write_jsonl"]
