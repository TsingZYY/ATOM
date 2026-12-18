# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250/config.py: the KV / index format-pair refusal (CPU only; loaded by path, siblings stubbed)."""

import importlib.util
import os
import sys
import types

import pytest

CONFIG_PY = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "atom",
    "models",
    "deepseek_v41",
    "mono",
    "gfx1250",
    "config.py",
)
PKG = "atom.models.deepseek_v41.mono.gfx1250"


@pytest.fixture(scope="module")
def cfg():
    saved = {}
    try:
        importlib.import_module(PKG)
    except (
        ImportError
    ):  # the package __init__ chain needs the full runtime: stand in for the empty package chain
        parts = PKG.split(".")
        for i in range(2, len(parts) + 1):
            name = ".".join(parts[:i])
            saved[name] = sys.modules.get(name)
            m = types.ModuleType(name)
            m.__path__ = []
            sys.modules[name] = m

    def stub(name, **attrs):
        saved[name] = sys.modules.get(name)
        sys.modules[name] = types.SimpleNamespace(**attrs)

    stub(f"{PKG}.device_query", blocks_per_cu=None)
    stub(f"{PKG}.abi", TP=4, dims=types.SimpleNamespace(MAX_REQ=16, CL=16))
    stub(
        "atom.mono.runtime.deployment",
        common_refusals=lambda *a, **k: [],
        first_refusal=lambda checks: next((w for ok, w in checks if not ok), None),
    )
    # ``from pkg import name`` reads the attribute of the parent package first
    for name in ("device_query", "abi"):
        setattr(sys.modules[PKG], name, sys.modules[f"{PKG}.{name}"])
    spec = importlib.util.spec_from_file_location(
        "_gfx1250_config_under_test", CONFIG_PY
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    for name, old in saved.items():
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old


@pytest.mark.parametrize("kv", ["fp4", "bf16"])
def test_supported_pairs_pass(cfg, kv):
    assert cfg.format_pair_refusal(kv, "fp4", "natural") is None


@pytest.mark.parametrize(
    "kv,idx",
    [("bf16", "fp8"), ("fp4", "fp8"), ("fp8", "fp4"), ("fp8", "fp8")],
)
def test_other_pairs_refused_with_a_readable_reason(cfg, kv, idx):
    why = cfg.format_pair_refusal(kv, idx, "natural")
    assert f"kv cache {kv} + index cache {idx}" in why
    assert "no prebuilt objects" in why
    assert "{" not in why


def test_fp4_index_needs_natural_layout(cfg):
    assert "natural" in cfg.format_pair_refusal("fp4", "fp4", "shuffled")
    assert cfg.format_pair_refusal("fp4", "fp4", None) is not None


def test_tp_is_tp4_only(cfg):
    assert cfg.SUPPORTED_TP == (4,)
