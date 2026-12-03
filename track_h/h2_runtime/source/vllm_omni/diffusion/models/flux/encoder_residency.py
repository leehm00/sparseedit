# SPDX-License-Identifier: Apache-2.0
"""Frozen encoder parameter storage across stages of a serial FLUX request."""

from contextlib import contextmanager

import torch


class EncoderStorage:
    """Bind immutable encoder tensors while preserving ties and nonpersistent buffers."""

    def __init__(self, encoders, store):
        locations = []
        by_identity = {}
        host = []
        total_bytes = 0
        seen_modules = set()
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
