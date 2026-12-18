# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250/abi.py: constants read through the prebuilt loader (manifest), refusals (CPU only; loaded by path, atom.config stubbed)."""

import importlib.util
import json
import os
import sys
import types

import pytest

from atom.mono.runtime import prebuilt_co
from atom.mono.runtime.consensus import MonoUnsupported

ABI_PY = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "atom",
    "models",
    "deepseek_v41",
    "mono",
    "gfx1250",
    "abi.py",
)

BLOCK = {
    "tp": 4,
    "dims": {"H": 7168, "NL": 40},
    "device": {"RECV_OFF": 64},
    "rows": {"RECV_HALF": 4096},
    "kernels": {
        "step": {"STOP_OFF": 128, "plog_extra_by_rows": {"6": 3, "12": 5}},
        "tail": {"TAIL_N": 9},
    },
    "plan": {
        "NL": 3,
        "NDR": 1,
        "lflags": [1, 2, 4],
        "env_names": ["K_B", "K_A"],
        "SW": 2,
    },
}


@pytest.fixture(autouse=True)
def fake_flydsl(monkeypatch):
    # the constants come through the prebuilt loader, which checks the FlyDSL version the manifest names
    prebuilt_co._CACHE.clear()
    monkeypatch.setitem(sys.modules, "flydsl", types.SimpleNamespace(__version__="9.9"))


def _write_manifest(tmp_path, block):
    data = {
        "schema": 1,
        "kind": "atom-gfx1250-co",
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
        "objects": [],
    }
    if block is not None:
        data["abi_constants"] = block
    (tmp_path / "manifest.json").write_text(json.dumps(data))


def _load(tmp_path, monkeypatch, block=BLOCK, tp=4, manifest=True):
    cfg = None if tp is None else types.SimpleNamespace(tensor_parallel_size=tp)
    monkeypatch.setitem(
        sys.modules,
        "atom.config",
        types.SimpleNamespace(peek_current_atom_config=lambda: cfg),
    )
    if manifest:
        _write_manifest(tmp_path, block)
    spec = importlib.util.spec_from_file_location("abi_under_test", ABI_PY)
    abi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(abi)
    monkeypatch.setattr(abi, "PREBUILT_DIR", str(tmp_path))
    return abi


@pytest.fixture
def abi(tmp_path, monkeypatch):
    return _load(tmp_path, monkeypatch)


def test_import_never_fails_without_manifest(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False)
    assert not mod.available()
    assert "no usable" in mod.unavailable_reason()


def test_deployment_tp(tmp_path, monkeypatch):
    assert _load(tmp_path, monkeypatch, tp=None).TP == 4
    assert _load(tmp_path, monkeypatch, tp=8).TP == 8


def test_constants_sections(abi):
    assert abi.available() and abi.unavailable_reason() == ""
    assert abi.dims.H == 7168 and abi.dims.NL == 40
    assert abi.device.RECV_OFF == 64
    assert abi.WP.SW == 2
    assert abi.K["tail"].TAIL_N == 9
    assert abi.recv_half() == 4096
    assert abi.K["tail"] is abi.K["tail"]


def test_step_derived_forms(abi):
    step = abi.K["step"]
    assert step.stop_off() == 128 and step.stop_off(6) == 128
    assert step.plog_extra(12) == 5 and step.plog_extra("6") == 3
    assert step.IXR_OFF is None
    with pytest.raises(MonoUnsupported, match="plog_extra_by_rows"):
        step.plog_extra(7)


def test_step_ixr_off_present(tmp_path, monkeypatch):
    block = json.loads(json.dumps(BLOCK))
    block["kernels"]["step"]["IXR_OFF"] = 17
    assert _load(tmp_path, monkeypatch, block).K["step"].IXR_OFF == 17


def test_missing_constant_refused(abi):
    with pytest.raises(MonoUnsupported, match=r"dims\.MISSING is not in the manifest"):
        _ = abi.dims.MISSING
    with pytest.raises(MonoUnsupported, match=r"kernels\.tail\.NOPE"):
        _ = abi.K["tail"].NOPE
    with pytest.raises(MonoUnsupported, match=r"plan\.NOPE"):
        _ = abi.WP.NOPE


def test_missing_section_refused(tmp_path, monkeypatch):
    block = {k: v for k, v in BLOCK.items() if k != "device"}
    mod = _load(tmp_path, monkeypatch, block)
    with pytest.raises(KeyError):
        _ = mod.device.RECV_OFF


def test_missing_kernel_module_refused(abi):
    with pytest.raises(KeyError):
        _ = abi.K["nokernel"].X


def test_missing_manifest_refused(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False)
    with pytest.raises(MonoUnsupported, match="no usable"):
        _ = mod.dims.H
    with pytest.raises(MonoUnsupported):
        mod.recv_half()


def test_corrupt_manifest_refused(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False)
    (tmp_path / "manifest.json").write_text("{nope")
    assert not mod.available()


@pytest.mark.parametrize("block", [None, {}])
def test_no_abi_block_refused(tmp_path, monkeypatch, block):
    mod = _load(tmp_path, monkeypatch, block)
    with pytest.raises(MonoUnsupported, match="abi constants"):
        _ = mod.dims.H


def test_other_tp_refused(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, tp=8)
    with pytest.raises(MonoUnsupported, match="TP4, deployment is TP8"):
        _ = mod.dims.H
    assert not mod.available()


def test_failed_read_not_cached(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False)
    assert not mod.available()
    _write_manifest(tmp_path, BLOCK)
    assert mod.available() and mod.dims.H == 7168


def test_lflags_switches(abi):
    assert [abi.lflags_switches(i, 3, 1) for i in range(3)] == [1, 2, 4]
    with pytest.raises(AssertionError):
        abi.lflags_switches(0, 4, 1)


def test_knob_env_names(abi):
    assert abi.knob_env_names() == ["K_B", "K_A"]


@pytest.mark.parametrize(
    "tr, tp",
    [(6, 4), (12, 4), (18, 4), (24, 4), (48, 4), (96, 4), (30, 8), (96, 8), (6, 1)],
)
def test_rs_rows_partition(abi, tr, tp):
    spans = [abi.rs_rows(tr, p, tp) for p in range(tp)]
    assert sum(c for _, c in spans) == tr
    pos = 0
    for first, cnt in spans:
        assert first == pos and cnt % 6 == 0
        pos += cnt
    counts = [c for _, c in spans]
    assert counts == sorted(counts, reverse=True)


def test_rs_rows_small(abi):
    assert [abi.rs_rows(6, p, 4) for p in range(4)] == [(0, 6), (6, 0), (6, 0), (6, 0)]
    assert abi.rs_rows(10, 0, 2, rows_per_request=2) == (0, 6)


def test_reads_no_environment(tmp_path, monkeypatch):
    seen = []

    class Env(dict):
        def __getitem__(self, k):
            seen.append(k)
            return super().__getitem__(k)

        def get(self, k, default=None):
            seen.append(k)
            return super().get(k, default)

        def __contains__(self, k):
            seen.append(k)
            return super().__contains__(k)

    mod = _load(tmp_path, monkeypatch)
    monkeypatch.setattr(os, "environ", Env(PATH="/x"))
    mod.dims.H, mod.K[
        "step"
    ].stop_off(), mod.recv_half(), mod.knob_env_names(), mod.available()
    assert seen == []


def test_module_source_has_no_env_access():
    with open(ABI_PY) as f:
        src = f.read()
    assert "os.environ" not in src and "getenv" not in src
