import importlib


def get_class(path):
    mod, _, name = path.rpartition(".")
    return getattr(importlib.import_module(mod), name)
