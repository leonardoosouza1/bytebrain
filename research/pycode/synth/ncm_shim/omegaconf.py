"""Minimal stand-in for omegaconf (not installed; pip downloads need owner OK). Covers only what the NCM eval path
uses: OmegaConf.load/create, attribute + item access, .get, assignment, ** unpacking. Missing attribute ->
AttributeError, like OmegaConf >= 2.1 (so getattr(cfg, k, default) behaves the same)."""
import yaml


class DictConfig(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    def __setattr__(self, k, v):
        self[k] = wrap(v)


class ListConfig(list):
    pass


def wrap(x):
    if isinstance(x, dict) and not isinstance(x, DictConfig):
        return DictConfig({k: wrap(v) for k, v in x.items()})
    if isinstance(x, list) and not isinstance(x, ListConfig):
        return ListConfig(wrap(v) for v in x)
    return x


class OmegaConf:
    @staticmethod
    def load(path):
        with open(path) as f:
            return wrap(yaml.safe_load(f))

    @staticmethod
    def create(obj):
        return wrap(obj)
