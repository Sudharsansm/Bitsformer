"""Named building blocks. Register your own encoder or head, then use it by name in ``build_model``.

encoder: factory(config) -> nn.Module with forward(inputs) -> (latents (B, L, d), real (B, L) bool)
head:    factory(config) -> nn.Module with forward(latents, real, labels=None, **extra) -> TaskOutput
"""
from __future__ import annotations


class Registry:
    def __init__(self, kind: str):
        self.kind, self._items = kind, {}

    def register(self, name: str, factory=None):
        def add(f):
            if name in self._items and self._items[name] is not f:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            self._items[name] = f
            return f

        return add if factory is None else add(factory)

    def create(self, name: str, config):
        if name not in self._items:
            raise ValueError(f"unknown {self.kind} {name!r}; registered: {sorted(self._items)}. "
                             "Import and register your own before loading.")
        return self._items[name](config)

    def names(self) -> list:
        return sorted(self._items)

    def __contains__(self, name):
        return name in self._items


ENCODERS = Registry("encoder")
HEADS = Registry("head")
register_encoder = ENCODERS.register
register_head = HEADS.register
