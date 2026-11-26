"""Loaded as sitecustomize only in an unscored, eager SGLang capture server."""

import functools
import importlib.abc
import importlib.machinery
import inspect
import json
import os
import sys
from pathlib import Path

MODULE = "sglang.kernels.ops.attention.decode_attention"
DIRECTORY = Path(__file__).parent


def instrument(function):
    import torch

    seen = set()
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        if len(seen) < 4 and (DIRECTORY / "armed").exists():
            params = signature.bind(*args, **kwargs)
            params.apply_defaults()
            values = params.arguments
            q = values["q"]
            key = (q.shape[0], q.shape[-1])
            if key not in seen and not torch.cuda.is_current_stream_capturing():
                seen.add(key)
                case = {}
                for name, value in values.items():
                    if isinstance(value, torch.Tensor):
                        desc = {"shape": list(value.shape), "stride": list(value.stride()),
                                "dtype": str(value.dtype).split(".")[-1]}
                        if name in {"kv_indptr", "kv_indices", "num_kv_splits"}:
                            count = int(values["kv_indptr"][key[0]].item()) if name == "kv_indices" else (
                                key[0] + int(name == "kv_indptr"))
                            desc["values"] = value[:count].tolist()
                        elif value.numel() == 1:
                            desc["values"] = value.flatten().tolist()
                        case[name] = desc
                    elif value is None or isinstance(value, (bool, float, int)):
                        case[name] = value
                    else:
                        break
                else:
                    filename = f"case-{os.getpid()}-{key[0]}-{key[1]}.json"
                    (DIRECTORY / filename).write_text(json.dumps(case))
        return function(*args, **kwargs)
    return wrapped


class CaptureFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None:
            return None
        load = spec.loader.exec_module

        def execute(module):
            load(module)
            module.decode_attention_fwd = instrument(module.decode_attention_fwd)

        spec.loader.exec_module = execute
        return spec


sys.meta_path.insert(0, CaptureFinder())
