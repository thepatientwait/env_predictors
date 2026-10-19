import itertools
import string

from helpers import get_mem_mb, get_runtime, get_threads


def partial_zip_expand(input_with_wildcards, zip_wildcards_dict, wildcards_dict):
    formatter = string.Formatter()
    used_keys = {fname for _, fname, _, _ in formatter.parse(input_with_wildcards) if fname}

    filtered_cart_keys = [k for k in wildcards_dict if k in used_keys]
    filtered_cart_values = [wildcards_dict[k] for k in filtered_cart_keys]

    zipped_keys = tuple(zip_wildcards_dict.keys())
    zipped_vals = zip(*zip_wildcards_dict.values())

    result = []
    for zipped in zipped_vals:
        base = dict(zip(zipped_keys, zipped))
        if filtered_cart_keys:
            for prod in itertools.product(*filtered_cart_values):
                all_keys = {**base, **dict(zip(filtered_cart_keys, prod))}
                result.append(input_with_wildcards.format(**all_keys))
        else:
            result.append(input_with_wildcards.format(**base))

    return result
