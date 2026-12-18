# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The host's view of the prebuilt step objects: the layout constants the host tables and buffers must agree on with them.

The prebuilt objects (``prebuilt/``) carry the step kernels; the host builds the pointer tables, scratch and receive buffers
they read. Every size, offset and name list that agreement needs is recorded in ``prebuilt/manifest.json`` (``abi_constants``)
by the exporter, from the very source the objects were built from, so constants and objects cannot drift. This module
exposes them under the names the host uses: ``dims`` (model / deployment dimensions), ``K[<module>]`` (per-kernel
constants), ``device`` (receive-buffer offsets), ``WP`` (the build knobs the host reads) and ``RECV_HALF``.

Importing it never fails; the first constant read does, with ``MonoUnsupported`` when the manifest is missing or was built
for another TP (the deployment then serves the native path).
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

from atom.mono.runtime.consensus import MonoUnsupported

PREBUILT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prebuilt")


def _deployment_tp() -> int:
    """The serving config's ``tensor_parallel_size``; 4 where no config is set (offline tools, tests)."""
    from atom.config import peek_current_atom_config

    cfg = peek_current_atom_config()
    return 4 if cfg is None else int(cfg.tensor_parallel_size)


TP = _deployment_tp()

_C: dict | None = None


def constants() -> dict:
    """The manifest's ``abi_constants`` for this deployment's TP (read once)."""
    global _C
    if _C is None:
        path = os.path.join(PREBUILT_DIR, "manifest.json")
        try:
            with open(path) as f:
                block = json.load(f).get("abi_constants")
        except (OSError, ValueError) as ex:
            raise MonoUnsupported(f"prebuilt objects: no usable {path}: {ex}") from ex
        if not block or int(block.get("tp", 0)) != TP:
            raise MonoUnsupported(
                f"prebuilt objects: abi constants are for TP{(block or {}).get('tp')}, deployment is TP{TP}"
            )
        _C = block
    return _C


def _ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    return d


class _Lazy:
    """A namespace read from ``constants()[section]`` on first attribute access."""

    def __init__(self, *path: str) -> None:
        self.__dict__["_path"], self.__dict__["_ns"] = path, None

    def __getattr__(self, name):
        ns = self.__dict__["_ns"]
        if ns is None:
            d = constants()
            for p in self.__dict__["_path"]:
                d = d[p]
            ns = self.__dict__["_ns"] = _ns(d)
        try:
            return getattr(ns, name)
        except AttributeError:
            raise MonoUnsupported(
                f"prebuilt objects: abi constant {'.'.join(self.__dict__['_path'])}.{name} is not in the manifest"
            ) from None


class _Kernels:
    """``K[name]``: the constants of one kernel module, with the few derived forms the host calls."""

    def __init__(self) -> None:
        self._k: dict = {}

    def __getitem__(self, name):
        if name not in self._k:
            ns = _Lazy("kernels", name)
            if name == "step":
                ns = _Step(ns)
            self._k[name] = ns
        return self._k[name]


class _Step:
    def __init__(self, ns) -> None:
        self._ns = ns

    def _plog_extra(self, T):
        try:
            return getattr(self._ns.plog_extra_by_rows, str(int(T)))
        except AttributeError:
            raise MonoUnsupported(f"prebuilt objects: abi constant plog_extra_by_rows has no entry for {int(T)} rows") from None

    def __getattr__(self, name):
        if name == "stop_off":
            return lambda rows=None: self._ns.STOP_OFF
        if name == "plog_extra":
            return self._plog_extra
        if name == "IXR_OFF":
            try:
                return self._ns.IXR_OFF
            except MonoUnsupported:
                constants()  # a missing manifest still refuses; only the absent key reads as None
                return None
        return getattr(self._ns, name)


K = _Kernels()
dims = _Lazy("dims")
device = _Lazy("device")
WP = _Lazy("plan")


def recv_half() -> int:
    """Bytes of a parity half of the receive buffer (the TP slices and the tail)."""
    return int(constants()["rows"]["RECV_HALF"])


def lflags_switches(layer: int, nl: int, ndr: int) -> int:
    """The same-code switch bits of layer-table row ``layer`` (a table recorded at export for this plan)."""
    tab = constants()["plan"]["lflags"]
    assert (nl, ndr) == (constants()["plan"]["NL"], constants()["plan"]["NDR"])
    return int(tab[layer])


def knob_env_names() -> list[str]:
    """The environment names of every build knob and switch (``prebuilt_co.plan_key``)."""
    return list(constants()["plan"]["env_names"])


def rs_rows(tr: int, owner: int, tp: int, rows_per_request: int = 6) -> tuple[int, int]:
    """(idx-dedup rank split) rank ``owner``'s rows of the indexer chain: (first row, row count). Requests go to the ranks
    in contiguous runs, the lower ranks taking the extra ones; every row is on exactly one rank."""
    nreq = tr // rows_per_request
    cnt = [-(-(nreq - p) // tp) for p in range(tp)]
    return rows_per_request * sum(cnt[:owner]), rows_per_request * cnt[owner]


def available() -> bool:
    """Whether the manifest's constants can be read for this deployment (``unavailable_reason`` says why not)."""
    try:
        constants()
        return True
    except MonoUnsupported:
        return False


def unavailable_reason() -> str:
    try:
        constants()
        return ""
    except MonoUnsupported as ex:
        return str(ex)
