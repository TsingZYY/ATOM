# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""atom/mono/runtime/prebuilt_co.py: manifest checks, build-key lookup, digests, refusals (CPU only, flydsl stubbed)."""

import hashlib
import io
import json
import lzma
import multiprocessing
import os
import sys
import tarfile
import threading
import types

import pytest

from atom.mono.runtime import prebuilt_co
from atom.mono.runtime.consensus import MonoUnsupported

OBJ = b"object bytes"
KEY = {"tp": 4, "TR": 6, "rank": 0, "part": "target", "plan_key": "X="}


def _entry(name="a", build_key=None, obj=OBJ, **over):
    ent = {
        "name": name,
        "file": f"{name}.o",
        "o_bytes": len(obj),
        "o_md5": hashlib.md5(obj).hexdigest(),
        "o_sha256": hashlib.sha256(obj).hexdigest(),
        "build_key": dict(KEY if build_key is None else build_key),
        "gate": {"build_gate": "pass"},
    }
    ent.update(over)
    return ent


def _write(tmp_path, objects=None, **over):
    objects = [_entry()] if objects is None else objects
    for o in objects:
        (tmp_path / o["file"]).write_bytes(OBJ)
    data = {
        "schema": 1,
        "kind": "atom-gfx1250-co",
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
        "abi_constants": {"tp": 4},
        "objects": objects,
    }
    data.update(over)
    (tmp_path / "manifest.json").write_text(json.dumps(data))
    return str(tmp_path)


@pytest.fixture(autouse=True)
def fake_flydsl(monkeypatch):
    prebuilt_co._CACHE.clear()
    loaded = []
    compiler = types.SimpleNamespace(
        load_module=lambda p: loaded.append(p) or ("module", p)
    )
    monkeypatch.setitem(
        sys.modules,
        "flydsl",
        types.SimpleNamespace(__version__="9.9", compiler=compiler),
    )
    monkeypatch.setitem(sys.modules, "flydsl.compiler", compiler)
    return loaded


def _manifest(tmp_path, **over):
    return prebuilt_co.load_manifest(_write(tmp_path, **over))


# manifest


def test_manifest_parse(tmp_path):
    man = _manifest(tmp_path)
    assert man.abi_constants == {"tp": 4}
    assert [o["name"] for o in man.objects] == ["a"]
    assert prebuilt_co.load_manifest(str(tmp_path)) is man


@pytest.mark.parametrize(
    "over, match",
    [
        ({"schema": 2}, "schema"),
        ({"kind": "other"}, "kind"),
        ({"toolchain": {"flydsl_version": "1.0"}}, "flydsl"),
        ({"toolchain": {}}, "flydsl"),
        ({"target": {"arch": "gfx950"}}, "gfx950"),
        ({"target": {}}, "built for"),
    ],
)
def test_manifest_mismatch_refused(tmp_path, over, match):
    with pytest.raises(MonoUnsupported, match=match):
        _manifest(tmp_path, **over)


def test_flydsl_absent_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "flydsl", None)
    with pytest.raises(MonoUnsupported, match="flydsl"):
        _manifest(tmp_path)


def test_missing_manifest_refused(tmp_path):
    with pytest.raises(MonoUnsupported, match="no usable"):
        prebuilt_co.load_manifest(str(tmp_path))


def test_corrupt_manifest_refused(tmp_path):
    (tmp_path / "manifest.json").write_text("{not json")
    with pytest.raises(MonoUnsupported, match="no usable"):
        prebuilt_co.load_manifest(str(tmp_path))


def test_refused_manifest_not_cached(tmp_path):
    d = _write(tmp_path, schema=2)
    with pytest.raises(MonoUnsupported):
        prebuilt_co.load_manifest(d)
    _write(tmp_path)
    assert prebuilt_co.load_manifest(d).objects


# find


def _multi(tmp_path):
    objs = [
        _entry("t6r0"),
        _entry("t6r1", {**KEY, "rank": 1}),
        _entry("t12r0", {**KEY, "TR": 12}),
        _entry("d6r0", {**KEY, "part": "draft"}),
        _entry("p6r0", {**KEY, "part": "prep"}),
        _entry("p6r0b", {**KEY, "part": "prep", "prep": "tail"}),
        _entry("p6r0c", {**KEY, "part": "prep", "prep": "head"}),
        _entry("tp8", {**KEY, "tp": 8}),
    ]
    return _manifest(tmp_path, objects=objs)


@pytest.mark.parametrize(
    "key, name",
    [
        ({"tp": 4, "TR": 6, "rank": 0, "part": "target"}, "t6r0"),
        ({"tp": 4, "TR": 6, "rank": 1, "part": "target"}, "t6r1"),
        ({"tp": 4, "TR": 12, "rank": 0, "part": "target"}, "t12r0"),
        ({"tp": 4, "TR": 6, "rank": 0, "part": "draft"}, "d6r0"),
        ({"tp": 8, "TR": 6, "rank": 0, "part": "target"}, "tp8"),
        ({"tp": 4, "TR": 6, "rank": 0, "part": "prep", "prep": "tail"}, "p6r0b"),
        ({"tp": 4, "TR": 6, "rank": 0, "part": "prep", "prep": "head"}, "p6r0c"),
        ({"tp": 4, "TR": 6, "rank": 0, "part": "target", "plan_key": "X="}, "t6r0"),
    ],
)
def test_find_by_key(tmp_path, key, name):
    assert _multi(tmp_path).find(**key)["name"] == name


@pytest.mark.parametrize(
    "key",
    [
        {"tp": 2, "TR": 6, "rank": 0, "part": "target"},
        {"tp": 4, "TR": 7, "rank": 0, "part": "target"},
        {"tp": 4, "TR": 6, "rank": 3, "part": "target"},
        {"tp": 4, "TR": 6, "rank": 0, "part": "verify"},
        {"tp": 4, "TR": 6, "rank": 0, "part": "target", "plan_key": "X=1"},
        {"tp": 4, "TR": 6, "rank": 0, "part": "target", "extra": "field"},
        {"tp": 4, "TR": 6, "rank": 0, "part": "prep", "prep": "other"},
    ],
)
def test_find_mismatch_refused(tmp_path, key):
    with pytest.raises(MonoUnsupported, match="0 entries"):
        _multi(tmp_path).find(**key)


def test_find_ambiguous_refused(tmp_path):
    man = _multi(tmp_path)
    with pytest.raises(MonoUnsupported, match="3 entries"):
        man.find(tp=4, TR=6, rank=0, part="prep")


def test_find_duplicate_refused(tmp_path):
    man = _manifest(tmp_path, objects=[_entry("a"), _entry("b")])
    with pytest.raises(MonoUnsupported, match="2 entries"):
        man.find(**KEY)


def test_find_without_objects_refused(tmp_path):
    with pytest.raises(MonoUnsupported):
        _manifest(tmp_path, objects=[]).find(**KEY)


def test_find_entry_without_build_key(tmp_path):
    ent = _entry()
    del ent["build_key"]
    with pytest.raises(MonoUnsupported):
        _manifest(tmp_path, objects=[ent]).find(**KEY)


# gate


@pytest.mark.parametrize(
    "gate", [{"build_gate": "scratch"}, {"build_gate": "fail"}, {}, None]
)
def test_gate_refused(tmp_path, gate):
    man = _manifest(tmp_path)
    ent = _entry()
    ent["gate"] = gate
    with pytest.raises(MonoUnsupported, match="build gate"):
        man.gate(ent)


def test_gate_missing_refused(tmp_path):
    man = _manifest(tmp_path)
    ent = _entry()
    del ent["gate"]
    with pytest.raises(MonoUnsupported, match="build gate"):
        man.gate(ent)


def test_gate_pass(tmp_path):
    man = _manifest(tmp_path)
    man.gate(man.find(**KEY))


# load


def test_load_ok(tmp_path, fake_flydsl):
    man = _manifest(tmp_path)
    assert man.load(man.find(**KEY)) == ("module", str(tmp_path / "a.o"))
    assert fake_flydsl == [str(tmp_path / "a.o")]


def test_load_without_sha256_ok(tmp_path):
    ent = _entry()
    del ent["o_sha256"]
    man = _manifest(tmp_path, objects=[ent])
    assert man.load(man.find(**KEY))


def test_load_missing_object_refused(tmp_path, fake_flydsl):
    man = _manifest(tmp_path)
    os.remove(tmp_path / "a.o")
    with pytest.raises(MonoUnsupported, match="missing"):
        man.load(man.find(**KEY))
    assert not fake_flydsl


def test_load_entry_without_file_refused(tmp_path):
    man = _manifest(tmp_path)
    ent = dict(man.find(**KEY))
    del ent["file"]
    with pytest.raises(MonoUnsupported, match="missing"):
        man.load(ent)


def test_load_md5_mismatch_refused(tmp_path, fake_flydsl):
    man = _manifest(tmp_path)
    ent = man.find(**KEY)
    (tmp_path / "a.o").write_bytes(b"other bytes!")
    with pytest.raises(MonoUnsupported, match="md5"):
        man.load(ent)
    assert not fake_flydsl


def test_load_md5_missing_refused(tmp_path):
    ent = _entry()
    del ent["o_md5"]
    with pytest.raises(MonoUnsupported, match="md5"):
        _manifest(tmp_path, objects=[ent]).load(ent)


def test_load_size_mismatch_refused(tmp_path):
    ent = _entry(o_bytes=len(OBJ) + 1)
    with pytest.raises(MonoUnsupported, match="size"):
        _manifest(tmp_path, objects=[ent]).load(ent)


def test_load_sha256_mismatch_refused(tmp_path):
    ent = _entry(o_sha256="0" * 64)
    with pytest.raises(MonoUnsupported, match="sha256"):
        _manifest(tmp_path, objects=[ent]).load(ent)


def test_load_failure_refused(tmp_path, monkeypatch):
    def boom(path):
        raise RuntimeError("bad triple")

    monkeypatch.setattr(sys.modules["flydsl.compiler"], "load_module", boom)
    man = _manifest(tmp_path)
    with pytest.raises(MonoUnsupported, match="load failed: RuntimeError: bad triple"):
        man.load(man.find(**KEY))


# plan_key / source_present


def test_plan_key_follows_environment(monkeypatch):
    monkeypatch.delenv("K_A", raising=False)
    monkeypatch.setenv("K_B", "1")
    assert prebuilt_co.plan_key(["K_B", "K_A"]) == "K_A=|K_B=1"
    assert prebuilt_co.plan_key([]) == ""


def test_plan_key_reads_only_named_knobs(monkeypatch):
    seen = []

    class Env(dict):
        def get(self, k, default=None):
            seen.append(k)
            return super().get(k, default)

        def __getitem__(self, k):
            seen.append(k)
            return super().__getitem__(k)

    monkeypatch.setattr(os, "environ", Env(K_A="x", OTHER="y"))
    assert prebuilt_co.plan_key(["K_A"]) == "K_A=x"
    assert seen == ["K_A"]


def test_source_present(monkeypatch):
    assert prebuilt_co.source_present("json")
    assert not prebuilt_co.source_present("no_such_pkg_1217")
    assert not prebuilt_co.source_present("no_such_pkg_1217.sub")
    assert not prebuilt_co.source_present("")


# no environment reads outside plan_key


def test_loader_reads_no_environment(tmp_path, monkeypatch):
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

    d = _write(tmp_path)
    monkeypatch.setattr(os, "environ", Env(PATH="/x"))
    man = prebuilt_co.load_manifest(d)
    ent = man.find(**KEY)
    man.gate(ent)
    man.load(ent)
    prebuilt_co.source_present("json")
    assert seen == []


def test_module_source_has_no_env_access():
    # plan_key (the build knobs) and _cache_bases (the standard XDG_CACHE_HOME), nothing else
    with open(prebuilt_co.__file__) as f:
        src = f.read()
    assert src.count("os.environ") == 2 and "getenv" not in src
    assert src.count("XDG_CACHE_HOME") >= 1


# solid archive (schema 2): unpack to the cache, verify, refuse, concurrent unpackers

NAMES = ["t6r0", "t6r1", "t12r0", "d6r0"]


def _tar_xz(files, extra=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in files:
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tar.addfile(ti, io.BytesIO(data))
        if extra:
            extra(tar)
    return lzma.compress(buf.getvalue(), preset=6)


def _objs():
    return {n: OBJ + n.encode() * 100 for n in NAMES}


def _write_archive(tmp_path, blob=None, objs=None, arch_over=None, **over):
    """A schema 2 prebuilt directory under tmp_path/pb; the cache is tmp_path/cache."""
    objs = _objs() if objs is None else objs
    d = tmp_path / "pb"
    d.mkdir(exist_ok=True)
    if blob is None:
        blob = _tar_xz(sorted((f"{n}.o", b) for n, b in objs.items()))
    (d / "objects.tar.xz").write_bytes(blob)
    entries = [
        _entry(n, {**KEY, "rank": i}, obj=b) for i, (n, b) in enumerate(objs.items())
    ]
    arch = {
        "file": "objects.tar.xz",
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    arch.update(arch_over or {})
    data = {
        "schema": 2,
        "kind": "atom-gfx1250-co",
        "archive": arch,
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
        "abi_constants": {"tp": 4},
        "objects": entries,
    }
    data.update(over)
    (d / "manifest.json").write_text(json.dumps(data))
    return str(d)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path / "cache" / "atom" / "gfx1250_co"


def _leftovers(cache):
    return sorted(p for p in os.listdir(cache) if not p.endswith(".lock"))


def test_archive_unpacks_once_and_loads(tmp_path, cache, fake_flydsl):
    man = prebuilt_co.load_manifest(_write_archive(tmp_path))
    assert not cache.exists()  # nothing is unpacked before the first load
    ent = man.find(**{**KEY, "rank": 2})
    assert man.load(ent) == ("module", str(cache / man._key / "t12r0.o"))
    assert _leftovers(cache) == [man._key] and len(man._key) == 16
    assert sorted(os.listdir(cache / man._key)) == sorted(f"{n}.o" for n in NAMES)
    assert (cache / man._key / "t6r1.o").read_bytes() == _objs()["t6r1"]
    # a new process (cleared memo) reuses the directory: the archive is not read again
    os.remove(tmp_path / "pb" / "objects.tar.xz")
    prebuilt_co._CACHE.clear()
    man2 = prebuilt_co.load_manifest(str(tmp_path / "pb"))
    assert man2.load(man2.find(**KEY))[1] == str(cache / man._key / "t6r0.o")


def test_archive_key_follows_manifest(tmp_path, cache):
    a = prebuilt_co.load_manifest(_write_archive(tmp_path))
    prebuilt_co._CACHE.clear()
    objs = _objs()
    objs["t6r0"] += b"!"
    b = prebuilt_co.load_manifest(_write_archive(tmp_path, objs=objs))
    assert a._key != b._key


def test_archive_member_digest_refused(tmp_path, cache):
    objs = _objs()
    blob = _tar_xz(sorted((f"{n}.o", b) for n, b in objs.items()))
    objs["t6r1"] = objs["t6r1"][:-1] + b"X"  # manifest digests describe other bytes
    bad = _tar_xz(sorted((f"{n}.o", b) for n, b in objs.items()))
    d = _write_archive(tmp_path, blob=blob)
    man = prebuilt_co.load_manifest(d)
    (tmp_path / "pb" / "objects.tar.xz").write_bytes(bad)
    man.archive["sha256"] = hashlib.sha256(bad).hexdigest()
    man.archive["bytes"] = len(bad)
    with pytest.raises(MonoUnsupported, match="md5 differs"):
        man.load(man.find(**KEY))
    assert _leftovers(cache) == []  # nothing half-unpacked stays


@pytest.mark.parametrize("what", ["sha", "size", "missing", "garbage"])
def test_archive_file_refused(tmp_path, cache, what):
    over = {"sha": {"sha256": "0" * 64}, "size": {"bytes": 5}}.get(what)
    blob = b"not an xz stream" if what == "garbage" else None
    d = _write_archive(tmp_path, blob=blob, arch_over=over)
    if what == "missing":
        os.remove(tmp_path / "pb" / "objects.tar.xz")
    man = prebuilt_co.load_manifest(d)
    with pytest.raises(MonoUnsupported):
        man.load(man.find(**KEY))
    assert not cache.exists() or _leftovers(cache) == []


def _plain(tar, name="x.o", typ=tarfile.REGTYPE, link=""):
    ti = tarfile.TarInfo(name)
    ti.type, ti.linkname = typ, link
    tar.addfile(ti, io.BytesIO(b""))


@pytest.mark.parametrize(
    "extra, match",
    [
        (lambda t: _plain(t, "stray.o"), "unexpected archive member"),
        (lambda t: _plain(t, "../evil.o"), "unexpected archive member"),
        (lambda t: _plain(t, "t6r0.o"), "unexpected archive member"),  # twice
    ],
)
def test_archive_unexpected_member_refused(tmp_path, cache, extra, match):
    blob = _tar_xz(sorted((f"{n}.o", b) for n, b in _objs().items()), extra)
    man = prebuilt_co.load_manifest(_write_archive(tmp_path, blob=blob))
    with pytest.raises(MonoUnsupported, match=match):
        man.load(man.find(**KEY))
    assert _leftovers(cache) == []
    assert not (tmp_path / "evil.o").exists()


def test_archive_symlink_member_refused(tmp_path, cache):
    files = sorted((f"{n}.o", b) for n, b in _objs().items() if n != "t6r0")
    blob = _tar_xz(files, lambda t: _plain(t, "t6r0.o", tarfile.SYMTYPE, "/etc/passwd"))
    man = prebuilt_co.load_manifest(_write_archive(tmp_path, blob=blob))
    with pytest.raises(MonoUnsupported, match="unexpected archive member"):
        man.load(man.find(**KEY))


def test_archive_missing_member_refused(tmp_path, cache):
    blob = _tar_xz(sorted((f"{n}.o", b) for n, b in _objs().items() if n != "d6r0"))
    man = prebuilt_co.load_manifest(_write_archive(tmp_path, blob=blob))
    with pytest.raises(MonoUnsupported, match="lacks 1 of 4"):
        man.load(man.find(**KEY))
    assert _leftovers(cache) == []


def test_archive_entry_file_must_be_plain_name(tmp_path, cache):
    d = _write_archive(tmp_path)
    m = json.loads((tmp_path / "pb" / "manifest.json").read_text())
    m["objects"][0]["file"] = "../t6r0.o"
    (tmp_path / "pb" / "manifest.json").write_text(json.dumps(m))
    man = prebuilt_co.load_manifest(d)
    with pytest.raises(MonoUnsupported, match="plain name"):
        man.load(man.objects[1])


def test_schema_and_archive_must_agree(tmp_path, cache):
    d = _write_archive(tmp_path, schema=1)
    with pytest.raises(MonoUnsupported, match="schema 1"):
        prebuilt_co.load_manifest(d)
    d = _write_archive(tmp_path, schema=2, archive=None)
    with pytest.raises(MonoUnsupported, match="schema 2"):
        prebuilt_co.load_manifest(d)


def test_damaged_cache_is_unpacked_again(tmp_path, cache):
    man = prebuilt_co.load_manifest(_write_archive(tmp_path))
    man.object_dir()
    victim = cache / man._key / "t6r1.o"
    victim.write_bytes(b"short")
    os.mkdir(cache / (man._key + ".tmpDEAD"))  # a crashed unpacker's leftover
    prebuilt_co._CACHE.clear()
    man2 = prebuilt_co.load_manifest(str(tmp_path / "pb"))
    assert man2.load(man2.find(**{**KEY, "rank": 1}))[1] == str(victim)
    assert victim.read_bytes() == _objs()["t6r1"]
    assert _leftovers(cache) == [man._key]


def test_unwritable_cache_falls_back_to_temp(tmp_path, monkeypatch, fake_flydsl):
    (tmp_path / "file").write_text("x")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "file"))  # not a directory
    monkeypatch.setattr(prebuilt_co.tempfile, "gettempdir", lambda: str(tmp_path / "t"))
    os.mkdir(tmp_path / "t")
    man = prebuilt_co.load_manifest(_write_archive(tmp_path))
    path = man.load(man.find(**KEY))[1]
    assert path.startswith(str(tmp_path / "t")) and os.path.isfile(path)


def test_unusable_cache_everywhere_refused(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("x")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "file"))
    monkeypatch.setattr(
        prebuilt_co.tempfile, "gettempdir", lambda: str(tmp_path / "file")
    )
    man = prebuilt_co.load_manifest(_write_archive(tmp_path))
    with pytest.raises(MonoUnsupported, match="cannot unpack"):
        man.load(man.find(**KEY))


def test_threads_unpack_once(tmp_path, cache, monkeypatch):
    man = prebuilt_co.load_manifest(_write_archive(tmp_path))
    calls, real = [], prebuilt_co._extract
    monkeypatch.setattr(prebuilt_co, "_extract", lambda *a: calls.append(1) or real(*a))
    out = []
    ts = [
        threading.Thread(target=lambda: out.append(man.object_dir())) for _ in range(8)
    ]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(calls) == 1 and len(set(out)) == 1 and len(out) == 8


def _child(d, log, q):
    real = prebuilt_co._extract

    def counted(*a):
        with open(log, "a") as f:
            f.write("x\n")
        return real(*a)

    prebuilt_co._extract = counted
    try:
        man = prebuilt_co.load_manifest(d)  # every process has its own manifest object
        ent = man.find(**KEY)
        q.put(man.load(ent)[1])
    except BaseException as ex:  # noqa: BLE001 (reported to the parent)
        q.put(repr(ex))


def test_processes_unpack_once(tmp_path, cache):
    d, log = _write_archive(tmp_path), str(tmp_path / "log")
    ctx = multiprocessing.get_context("fork")
    q = ctx.Queue()
    ps = [ctx.Process(target=_child, args=(d, log, q)) for _ in range(6)]
    [p.start() for p in ps]
    got = [q.get(timeout=60) for _ in ps]
    [p.join(60) for p in ps]
    assert len(set(got)) == 1 and os.path.isfile(got[0]), got
    # one unpacker, the others waited on the lock
    assert (tmp_path / "log").read_text().count("x") == 1
    assert len(_leftovers(cache)) == 1


# index + archive holding the manifest (schema 3, the shipped layout)


def _write_packed(tmp_path, objs=None, man_over=None, idx_over=None, first=True):
    """A schema 3 directory under tmp_path/pb: index.json + objects.tar.xz (manifest.json first, then the objects)."""
    objs = _objs() if objs is None else objs
    entries = [
        _entry(n, {**KEY, "rank": i}, obj=b) for i, (n, b) in enumerate(objs.items())
    ]
    man = {
        "schema": 3,
        "kind": "atom-gfx1250-co",
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
        "abi_constants": {"tp": 4},
        "objects": entries,
    }
    man.update(man_over or {})
    raw = json.dumps(man).encode()
    files = sorted((f"{n}.o", b) for n, b in objs.items())
    files = (
        [("manifest.json", raw)] + files if first else files + [("manifest.json", raw)]
    )
    blob = _tar_xz(files)
    d = tmp_path / "pb"
    d.mkdir(exist_ok=True)
    (d / "objects.tar.xz").write_bytes(blob)
    idx = {
        "schema": 3,
        "kind": "atom-gfx1250-co",
        "archive": {
            "file": "objects.tar.xz",
            "format": "tar.xz",
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "members": len(files),
        },
        "manifest": {
            "file": "manifest.json",
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
    }
    idx.update(idx_over or {})
    (d / "index.json").write_text(json.dumps(idx))
    return str(d)


def test_packed_unpacks_and_loads(tmp_path, cache, fake_flydsl):
    d = _write_packed(tmp_path)
    man = prebuilt_co.load_manifest(d)
    assert man.abi_constants == {"tp": 4} and len(man.objects) == len(NAMES)
    ent = man.find(**{**KEY, "rank": 2})
    root = man.object_dir()
    assert man.load(ent) == ("module", os.path.join(root, "t12r0.o"))
    assert (
        os.path.basename(root)
        == hashlib.sha256(
            (tmp_path / "pb" / "objects.tar.xz").read_bytes()
        ).hexdigest()[:16]
    )
    assert sorted(os.listdir(root)) == sorted(
        ["manifest.json"] + [f"{n}.o" for n in NAMES]
    )
    assert _leftovers(cache) == [os.path.basename(root)]


def test_packed_reuses_the_cache(tmp_path, cache):
    d = _write_packed(tmp_path)
    root = prebuilt_co.load_manifest(d).object_dir()
    prebuilt_co._CACHE.clear()
    calls = []
    real = prebuilt_co._extract
    prebuilt_co._extract = lambda *a: calls.append(1) or real(*a)
    try:
        assert prebuilt_co.load_manifest(d).object_dir() == root
    finally:
        prebuilt_co._extract = real
    assert calls == []


@pytest.mark.parametrize(
    "idx_over",
    [
        {"archive": {"file": "objects.tar.xz", "sha256": "0" * 64}},
        {"archive": {"file": "objects.tar.xz", "sha256": "0" * 64, "bytes": 5}},
        {"archive": {"file": "gone.tar.xz", "sha256": "0" * 64}},
        {"archive": None},
        {"manifest": {"file": "manifest.json", "sha256": "0" * 64}},
        {"manifest": {"file": "other.json", "sha256": "0" * 64}},
        {"toolchain": {"flydsl_version": "1.0"}},
        {"target": {"arch": "gfx950"}},
        {"schema": 4},
        {"kind": "other"},
    ],
)
def test_packed_index_refused(tmp_path, cache, idx_over):
    with pytest.raises(MonoUnsupported):
        prebuilt_co.load_manifest(_write_packed(tmp_path, idx_over=idx_over))
    assert not cache.exists() or _leftovers(cache) == []


def test_packed_archive_member_count_checked(tmp_path, cache):
    d = _write_packed(tmp_path)
    idx = json.loads((tmp_path / "pb" / "index.json").read_text())
    idx["archive"]["members"] += 1
    (tmp_path / "pb" / "index.json").write_text(json.dumps(idx))
    with pytest.raises(MonoUnsupported, match="schema/kind/members"):
        prebuilt_co.load_manifest(d)


@pytest.mark.parametrize(
    "man_over, match",
    [
        ({"schema": 2}, "schema/kind/members"),
        ({"archive": {"file": "x"}}, "schema/kind/members"),
        ({"toolchain": {"flydsl_version": "1.0"}}, "flydsl"),
    ],
)
def test_packed_inner_manifest_refused(tmp_path, cache, man_over, match):
    # the index records the sha256 of exactly these (inconsistent) bytes, so only the inner checks can refuse
    with pytest.raises(MonoUnsupported, match=match):
        prebuilt_co.load_manifest(_write_packed(tmp_path, man_over=man_over))


def test_packed_manifest_must_be_first_and_recorded(tmp_path, cache):
    with pytest.raises(MonoUnsupported, match="first archive member"):
        prebuilt_co.load_manifest(_write_packed(tmp_path, first=False))
    idx = {"manifest": {"file": "manifest.json", "sha256": "1" * 64}}
    with pytest.raises(MonoUnsupported, match="first archive member"):
        prebuilt_co.load_manifest(_write_packed(tmp_path, idx_over=idx))
    assert not cache.exists() or _leftovers(cache) == []


def test_packed_member_digest_refused(tmp_path, cache):
    # an object whose bytes differ from its manifest entry (the manifest and the index are consistent with each other)
    objs = _objs()
    entries = [
        _entry(n, {**KEY, "rank": i}, obj=b) for i, (n, b) in enumerate(objs.items())
    ]
    entries[1]["o_md5"] = "0" * 32
    d = _write_packed(tmp_path, objs=objs, man_over={"objects": entries})
    with pytest.raises(MonoUnsupported, match="md5 differs"):
        prebuilt_co.load_manifest(d)
    assert _leftovers(cache) == []


def test_packed_damaged_cache_is_unpacked_again(tmp_path, cache):
    d = _write_packed(tmp_path)
    root = prebuilt_co.load_manifest(d).object_dir()
    with open(os.path.join(root, "manifest.json"), "ab") as f:
        f.write(b" ")
    prebuilt_co._CACHE.clear()
    man = prebuilt_co.load_manifest(d)
    assert man.object_dir() == root
    index = json.loads((tmp_path / "pb" / "index.json").read_text())
    with open(os.path.join(root, "manifest.json"), "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == index["manifest"]["sha256"]
    assert _leftovers(cache) == [os.path.basename(root)]


def test_index_wins_over_manifest_and_schema2_still_loads(tmp_path, cache):
    d2 = _write_archive(tmp_path)
    prebuilt_co._CACHE.clear()
    assert prebuilt_co.load_manifest(
        d2
    ).archive  # schema 2: manifest.json beside the archive
    prebuilt_co._CACHE.clear()
    d3 = _write_packed(tmp_path)  # same directory now has index.json too
    assert d2 == d3 and not prebuilt_co.load_manifest(d3).archive
