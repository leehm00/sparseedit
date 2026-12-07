# SPDX-License-Identifier: Apache-2.0
"""Frozen encoder parameter storage across stages of a serial FLUX request."""

from contextlib import ExitStack, contextmanager
from functools import wraps

import torch


def request_encoder_mode(preferred, *, dummy_run):
    if preferred not in ("resident", "pinned_host"):
        raise ValueError("FLUX encoder residency must be resident or pinned_host")
    return "resident" if dummy_run else preferred


class EncoderStorage:
    """Bind immutable encoder tensors while preserving ties and nonpersistent buffers."""

    def __init__(self, encoders, store, *, excluded=()):
        locations = []
        by_identity = {}
        host = []
        total_bytes = 0
        seen_modules = {id(module) for module in excluded}
        for encoder in encoders:
            for module in encoder.modules():
                if id(module) in seen_modules:
                    continue
                seen_modules.add(id(module))
                for registry in (module._parameters, module._buffers):
                    for name, tensor in registry.items():
                        if tensor is None:
                            continue
                        identity = id(tensor)
                        if identity not in by_identity:
                            by_identity[identity] = len(host)
                            host.append(self._move(tensor, store))
                            total_bytes += tensor.numel() * tensor.element_size()
                        locations.append((registry, name, by_identity[identity]))
        self._locations = tuple(locations)
        self._host = tuple(host)
        self.total_bytes = total_bytes
        self._bind(self._host)

    @staticmethod
    def _move(tensor, move):
        placed = move(tensor)
        if isinstance(tensor, torch.nn.Parameter):
            return torch.nn.Parameter(placed, requires_grad=tensor.requires_grad)
        return placed

    def _bind(self, tensors):
        for registry, name, index in self._locations:
            registry[name] = tensors[index]

    @contextmanager
    def activated(self, move):
        self._bind(tuple(self._move(tensor, move) for tensor in self._host))
        try:
            yield
        finally:
            self._bind(self._host)



class LayerwiseEncoderStorage:
    """Stage the embedding and one transformer block at a time."""

    def __init__(self, encoder, layers, store):
        layers = tuple(layers)
        subtrees = [set(layer.modules()) for layer in layers]
        excluded = set().union(*subtrees)
        root = set(encoder.modules()) - excluded
        seen = set()
        for subtree in [root, *subtrees]:
            tensors = {
                id(tensor) for module in subtree
                for tensor in (*module.parameters(recurse=False), *module.buffers(recurse=False))
            }
            if seen & tensors:
                raise ValueError("layerwise encoder parameters or buffers are shared across staging groups")
            seen.update(tensors)
        self._root = EncoderStorage((encoder,), store, excluded=excluded)
        self._layers = [(layer, EncoderStorage((layer,), store)) for layer in layers]
        self.total_bytes = self._root.total_bytes + sum(state.total_bytes for _, state in self._layers)

    @staticmethod
    def _with_weights(forward, storage, move):
        @wraps(forward)
        def wrapped(*args, **kwargs):
            with storage.activated(move):
                return forward(*args, **kwargs)

        return wrapped

    @contextmanager
    def activated(self, move):
        with self._root.activated(move), ExitStack() as restore:
            for layer, storage in self._layers:
                original = layer.forward
                if "forward" in vars(layer):
                    restore.callback(setattr, layer, "forward", original)
                else:
                    restore.callback(delattr, layer, "forward")
                layer.forward = self._with_weights(original, storage, move)
            yield
