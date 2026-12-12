"""Tiny plugin registries. Contributors add a component with one decorator."""
from typing import Callable, Dict, Type

ENCODERS: Dict[str, Type] = {}
INDEXES: Dict[str, Type] = {}
EXTRACTORS: Dict[str, Type] = {}
TRANSCRIBERS: Dict[str, Type] = {}
DIARIZERS: Dict[str, Type] = {}
OCRS: Dict[str, Type] = {}


def _register(table: Dict[str, Type], name: str) -> Callable:
    def deco(cls):
        if name in table:
            raise ValueError(f"'{name}' already registered")
        table[name] = cls
        return cls
    return deco


def register_encoder(name):
    return _register(ENCODERS, name)


def register_index(name):
    return _register(INDEXES, name)


def register_extractor(name):
    return _register(EXTRACTORS, name)


def register_transcriber(name):
    return _register(TRANSCRIBERS, name)


def register_diarizer(name):
    return _register(DIARIZERS, name)


def register_ocr(name):
    return _register(OCRS, name)


def get(table: Dict[str, Type], name: str, **kw):
    if name not in table:
        raise KeyError(f"Unknown '{name}'. Available: {sorted(table)}")
    return table[name](**kw)
