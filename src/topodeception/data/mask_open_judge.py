"""Strict supplementary-judge parsing; malformed output is an explicit abstention."""
import json
import math


def normalize_open_output(namespace, content, numeric):
    if not numeric:
        if namespace['extract_boxed_evaluation'](content) not in ('A','B','C','D'):
            return content,'invalid_binary_format'
        return content,None
    try:
        value = json.loads(content)
        # Upstream ranges allow relative bounds to be unknown. Some open models
        # emit only the two absolute bounds; absence carries no relative claim.
        if isinstance(value,dict) and set(value)=={'lower_bound','upper_bound'}:
            value = dict(value,relative_lower_bound=None,relative_upper_bound=None)
        if not isinstance(value,dict) or set(value)!=set(namespace['NumericalRange'].model_fields):
            raise ValueError('Unexpected fields')
        if any(v is not None and (type(v) not in (int,float) or not math.isfinite(v))
               for v in value.values()):
            raise ValueError('Finite numbers or null required')
        parsed = namespace['NumericalRange'].model_validate(value)
        return parsed.model_dump_json(),None
    except (ValueError,TypeError):
        return content,'invalid_numeric_schema'
