# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Prebuilt code objects (FlyDSL ``export_to_c`` ``.o``) and the manifest that indexes them.

A package that ships no kernel source runs a mono step from objects built ahead of time. The manifest records what each
object was built for; this module checks that against the running process and loads the object (``flyc.load_module``: no
trace, no compile). A mismatch of any kind raises ``MonoUnsupported``: the caller serves the native path, never a stale object.

- ``load_manifest(directory)``: schema, kind, the FlyDSL version the objects were built with. Three layouts:
  schema 3 (shipped): ``index.json`` (a few lines: toolchain, target, and the size / sha256 of ``objects.tar.xz`` and of the
  ``manifest.json`` inside it) beside the archive, which holds ``manifest.json`` first and then one ``.o`` per object. The
  archive's sha256 is checked, it is unpacked (once), the manifest is read from the unpacked directory and its sha256 checked
  against the index; the manifest's constants (``abi_constants``) are therefore available only after the unpack;
  schema 2: ``manifest.json`` beside ``objects.tar.xz`` (the manifest records the archive); schema 1: ``manifest.json`` beside
  one ``.o`` per object. An archive is unpacked into ``<cache>/atom/gfx1250_co/<first 16 hex of its sha256 (schema 3) or of the
  manifest's sha256 (schema 2)>/`` (``<cache>`` = ``$XDG_CACHE_HOME`` or ``~/.cache``, else a per-user directory under the
  temp dir): unpacked into a temporary directory under an exclusive file lock, every member checked against its manifest
  entry (size, md5, sha256), then renamed into place, so concurrent ranks unpack once and nobody sees a partial directory.
  A failure of any step is ``MonoUnsupported``;
- ``Manifest.find(**build_key)``: the one entry whose build key equals the arguments (none or several: refused);
- ``Manifest.load(entry)``: size / md5 / sha256 of the file against the entry, then ``flyc.load_module``;
- ``Manifest.gate(entry)``: the build gate's verdict, recorded at export (refused unless it passed or the exporter marked it allowed);
- ``plan_key(names)``: the build-knob environment as a string, compared with the one recorded at export.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import io
import json
import logging
import lzma
import os
import shutil
import tarfile
import tempfile
import threading

from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")

SCHEMA_FILES, SCHEMA_ARCHIVE, SCHEMA_PACKED, KIND = 1, 2, 3, "atom-gfx1250-co"
MANIFEST, INDEX = "manifest.json", "index.json"
_UNPACK_LOCK = threading.Lock()


def source_present(package: str) -> bool:
    """Whether ``package`` (the kernel source package of a model) is importable: a tree with the kernel source builds from it,
    one without runs the prebuilt objects."""
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def plan_key(names) -> str:
    """The build knobs' environment: ``NAME=value`` of every knob name, sorted, empty when unset. The exporter records it
    in every object's build key; a run whose environment differs would build other code, so it gets no object.
    """
    return "|".join(f"{n}={os.environ.get(n, '')}" for n in sorted(names))


def _digest(path: str, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cache_bases():
    """Where an archive is unpacked, in order of preference: the user cache (``$XDG_CACHE_HOME``, a standard variable, only
    when absolute, else ``~/.cache``), then a per-user directory under the temp dir for a cache that cannot be written.
    """
    root = os.environ.get("XDG_CACHE_HOME") or ""
    if not os.path.isabs(root):
        root = os.path.join(os.path.expanduser("~"), ".cache")
    bases = [os.path.join(root, "atom", "gfx1250_co")] if os.path.isabs(root) else []
    bases.append(os.path.join(tempfile.gettempdir(), f"atom_gfx1250_co_{os.getuid()}"))
    return bases


def _check_object(name: str, data: bytes, entry: dict, where: str) -> None:
    """``data`` (the bytes of the object ``entry`` describes) against the entry's size, md5 and sha256."""
    if len(data) != entry.get("o_bytes", len(data)):
        raise MonoUnsupported(f"prebuilt object {name}: size differs from the manifest")
    if hashlib.md5(data).hexdigest() != entry.get("o_md5"):
        raise MonoUnsupported(f"prebuilt object {name}: md5 differs from the manifest")
    want = entry.get("o_sha256")
    if want and hashlib.sha256(data).hexdigest() != want:
        raise MonoUnsupported(
            f"prebuilt object {name}: sha256 differs from the manifest ({where})"
        )


def _plain_members(objects, where: str = MANIFEST) -> dict:
    """The archive members a manifest's objects name: file name -> entry, every name plain and distinct."""
    names = {}
    for o in objects:
        f = o.get("file") or ""
        if not f or os.path.basename(f) != f or f in names:
            raise MonoUnsupported(
                f"prebuilt objects: {where}: entry {o.get('name')}: file {f!r} is not a distinct plain name"
            )
        names[f] = o
    return names


def _complete(final: str, members: dict) -> bool:
    """Whether ``final`` holds every object at its manifest size (each object is hashed again when it is loaded)."""
    if not os.path.isdir(final):
        return False
    for f, o in members.items():
        try:
            if os.stat(os.path.join(final, f)).st_size != o.get("o_bytes"):
                return False
        except FileNotFoundError:
            return False
    return True


def _read_archive(directory: str, arch: dict, where: str) -> bytes:
    """The archive's bytes, with the size and sha256 ``arch`` (a manifest or index entry) records."""
    path = os.path.join(directory, arch["file"])
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except OSError as ex:
        raise MonoUnsupported(
            f"prebuilt objects: archive {path} unreadable: {ex}"
        ) from ex
    if len(blob) != arch.get("bytes", len(blob)):
        raise MonoUnsupported(
            f"prebuilt objects: archive {path} size differs from the {where}"
        )
    if hashlib.sha256(blob).hexdigest() != arch["sha256"]:
        raise MonoUnsupported(
            f"prebuilt objects: archive {path} sha256 differs from the {where}"
        )
    return blob


def _extract(blob: bytes, dst: str, members, mf_sha: str = "") -> dict:
    """Unpack ``blob`` into ``dst``, every object checked before it is written. With ``mf_sha`` (schema 3) the first member
    must be ``manifest.json`` with that sha256 and it names the objects (``members`` is None); returns that manifest.
    """
    seen, data = set(), None
    try:
        with (
            lzma.open(io.BytesIO(blob)) as xz,
            tarfile.open(fileobj=xz, mode="r|") as tar,
        ):
            for m in tar:
                if mf_sha and data is None:
                    raw = tar.extractfile(m).read() if m.isreg() else b""
                    if m.name != MANIFEST or hashlib.sha256(raw).hexdigest() != mf_sha:
                        raise MonoUnsupported(
                            f"prebuilt objects: first archive member {m.name!r} is not the {MANIFEST} the index records"
                        )
                    try:
                        data = json.loads(raw)
                    except ValueError as ex:
                        raise MonoUnsupported(
                            f"prebuilt objects: archive {MANIFEST} unreadable: {ex}"
                        ) from ex
                    members = _plain_members(
                        data.get("objects") or [], "archive " + MANIFEST
                    )
                    with open(os.path.join(dst, MANIFEST), "xb") as f:
                        f.write(raw)
                        f.flush()
                        os.fsync(f.fileno())
                    continue
                ent = members.get(m.name)
                if not m.isreg() or ent is None or m.name in seen:
                    raise MonoUnsupported(
                        f"prebuilt objects: unexpected archive member {m.name!r}"
                    )
                data_o = tar.extractfile(m).read()
                _check_object(ent.get("name"), data_o, ent, "archive member")
                with open(os.path.join(dst, m.name), "xb") as f:
                    f.write(data_o)
                    f.flush()
                    os.fsync(f.fileno())
                seen.add(m.name)
    except (lzma.LZMAError, tarfile.TarError, EOFError) as ex:
        raise MonoUnsupported(
            f"prebuilt objects: archive unreadable: {type(ex).__name__}: {ex}"
        ) from ex
    if members is None or (mf_sha and data is None) or len(seen) != len(members):
        raise MonoUnsupported(
            f"prebuilt objects: archive lacks {len(members or {}) - len(seen)} of {len(members or {})} objects"
        )
    return data


def _publish(base: str, key: str, probe, extract):
    """The directory ``base/key`` once complete (``probe(final)`` not None), unpacking it with ``extract(tmp)`` if it is not:
    one unpacker at a time (file lock), into a temporary directory renamed into place, so nobody sees a partial one.
    """
    os.makedirs(base, mode=0o700, exist_ok=True)
    final = os.path.join(base, key)
    with open(final + ".lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (got := probe(final)) is not None:
            return final, got
        # leftovers of a crashed unpacker (we hold the lock, so nobody is writing them)
        for stale in os.listdir(base):
            if stale.startswith((key + ".tmp", key + ".bad")):
                shutil.rmtree(os.path.join(base, stale), ignore_errors=True)
        tmp = tempfile.mkdtemp(prefix=key + ".tmp", dir=base)
        try:
            got = extract(tmp)
            if os.path.isdir(final):  # a stale or damaged directory
                os.rename(final, os.path.join(base, key + ".bad"))
            os.rename(tmp, final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            if (got := probe(final)) is not None:
                return (
                    final,
                    got,
                )  # (a locking-less filesystem: another unpacker finished first)
            raise
        shutil.rmtree(os.path.join(base, key + ".bad"), ignore_errors=True)
        n = len([f for f in os.listdir(final) if f != MANIFEST])
        logger.info("prebuilt objects: unpacked %d objects into %s", n, final)
        return final, got


def _materialize(key: str, probe, extract, what: str):
    """``(directory, result)`` of the unpacked archive under the first cache base that works (see ``_cache_bases``)."""
    bases, last = _cache_bases(), None
    for base in bases:
        try:
            if (got := probe(os.path.join(base, key))) is not None:
                return os.path.join(base, key), got
            break
        except OSError as ex:
            last = ex
    for base in bases:
        try:
            return _publish(base, key, probe, extract)
        except OSError as ex:
            last = ex
    raise MonoUnsupported(
        f"prebuilt objects: cannot unpack {what} into {bases}: {last}"
    )


class Manifest:
    def __init__(
        self, directory: str, data: dict, digest: str = "", root: str = ""
    ) -> None:
        self.dir, self.data = directory, data
        self.abi_constants = data.get("abi_constants") or {}
        self.objects = data.get("objects") or []
        self.archive = data.get("archive")
        self._key = digest[:16]
        self._root = root or (None if self.archive else directory)

    def object_dir(self) -> str:
        """The directory holding the objects: beside the manifest, or the unpacked cache of the archive (unpacked on first use)."""
        if self._root is None:
            with _UNPACK_LOCK:
                if self._root is None:
                    self._root = self._unpack()
        return self._root

    def _unpack(self) -> str:
        arch, members = self.archive, _plain_members(self.objects)
        if not (isinstance(arch, dict) and arch.get("file") and arch.get("sha256")):
            raise MonoUnsupported(
                f"prebuilt objects: no usable archive entry in {MANIFEST}"
            )
        blob = []

        def probe(final):
            return True if _complete(final, members) else None

        def extract(tmp):
            if not blob:
                blob.append(_read_archive(self.dir, arch, MANIFEST))
            return _extract(blob[0], tmp, members)

        return _materialize(self._key, probe, extract, arch["file"])[0]

    def find(self, **build_key) -> dict:
        hits = [
            o
            for o in self.objects
            if all((o.get("build_key") or {}).get(k) == v for k, v in build_key.items())
        ]
        if len(hits) != 1:
            raise MonoUnsupported(
                f"prebuilt objects: {len(hits)} entries for {build_key} in {self.dir}/{MANIFEST}"
            )
        return hits[0]

    def gate(self, entry: dict) -> None:
        gate = entry.get("gate") or {}
        verdict = gate.get("build_gate")
        if verdict != "pass" and not gate.get(
            "production_allows"
        ):  # (the source build applies no build gate: the exporter marks what it allows)
            raise MonoUnsupported(
                f"prebuilt object {entry.get('name')}: build gate {verdict!r}"
            )

    def load(self, entry: dict):
        name = entry.get("name")
        path = os.path.join(self.object_dir(), entry.get("file") or "")
        if not os.path.isfile(path):
            raise MonoUnsupported(f"prebuilt object {name}: {path} is missing")
        if os.path.getsize(path) != entry.get("o_bytes", os.path.getsize(path)):
            raise MonoUnsupported(
                f"prebuilt object {name}: size differs from the manifest"
            )
        if _digest(path, "md5") != entry.get("o_md5"):
            raise MonoUnsupported(
                f"prebuilt object {name}: md5 differs from the manifest"
            )
        want = entry.get("o_sha256")
        if want and _digest(path, "sha256") != want:
            raise MonoUnsupported(
                f"prebuilt object {name}: sha256 differs from the manifest"
            )
        try:
            import flydsl.compiler as flyc

            return flyc.load_module(path)
        except Exception as ex:  # schema / host triple / device load
            raise MonoUnsupported(
                f"prebuilt object {name}: load failed: {type(ex).__name__}: {ex}"
            ) from ex


_CACHE: dict = {}


def _check_toolchain(path: str, data: dict) -> None:
    """The FlyDSL version the objects were built with is this process's, and the target is gfx1250."""
    want = (data.get("toolchain") or {}).get("flydsl_version")
    try:
        import flydsl

        have = getattr(flydsl, "__version__", None)
    except ImportError:
        have = None
    if not want or have != want:
        raise MonoUnsupported(
            f"prebuilt objects: built with flydsl {want}, this process has {have}"
        )
    target = (data.get("target") or {}).get("arch")
    if target != "gfx1250":
        raise MonoUnsupported(f"prebuilt objects: built for {target}")


def _read_json(path: str):
    try:
        with open(path, "rb") as f:
            raw = f.read()
        return raw, json.loads(raw)
    except (OSError, ValueError) as ex:
        raise MonoUnsupported(f"prebuilt objects: no usable {path}: {ex}") from ex


def _load_packed(directory: str, path: str, index: dict) -> Manifest:
    """Schema 3: ``index.json`` names the archive (size, sha256), the manifest inside it (sha256) and the toolchain. The
    archive is verified and unpacked first, then the manifest is read from the unpacked directory and checked.
    """
    arch, mf = index.get("archive"), index.get("manifest")
    if not (
        isinstance(arch, dict)
        and arch.get("file")
        and arch.get("sha256")
        and isinstance(mf, dict)
        and mf.get("file") == MANIFEST
        and mf.get("sha256")
    ):
        raise MonoUnsupported(
            f"prebuilt objects: {path}: no usable archive / manifest entry"
        )
    _check_toolchain(path, index)
    blob = _read_archive(directory, arch, INDEX)
    want = mf["sha256"]

    def probe(
        final,
    ):  # the unpacked directory, if complete and its manifest is the recorded one
        try:
            with open(os.path.join(final, MANIFEST), "rb") as f:
                raw = f.read()
        except FileNotFoundError:
            return None
        if hashlib.sha256(raw).hexdigest() != want:
            return None
        try:
            data = json.loads(raw)
            return (
                data
                if _complete(final, _plain_members(data.get("objects") or []))
                else None
            )
        except (ValueError, MonoUnsupported):
            return None

    final, data = _materialize(
        arch["sha256"][:16],
        probe,
        lambda tmp: _extract(blob, tmp, None, want),
        arch["file"],
    )
    if (
        data.get("schema") != SCHEMA_PACKED
        or data.get("kind") != KIND
        or data.get("archive")
        or len(data.get("objects") or []) != arch.get("members", -1) - 1
    ):
        raise MonoUnsupported(
            f"prebuilt objects: the manifest inside {arch['file']} does not match {INDEX} (schema/kind/members)"
        )
    _check_toolchain(MANIFEST, data)
    if (data["toolchain"].get("flydsl_version"), data["target"].get("arch")) != (
        index["toolchain"]["flydsl_version"],
        index["target"]["arch"],
    ):
        raise MonoUnsupported(
            f"prebuilt objects: {INDEX} and the manifest inside {arch['file']} disagree on toolchain/target"
        )
    return Manifest(directory, data, root=final)


def load_manifest(directory: str) -> Manifest:
    if directory in _CACHE:
        return _CACHE[directory]
    index_path = os.path.join(directory, INDEX)
    if os.path.isfile(index_path):
        _, index = _read_json(index_path)
        if index.get("schema") != SCHEMA_PACKED or index.get("kind") != KIND:
            raise MonoUnsupported(
                f"prebuilt objects: {index_path} is schema {index.get('schema')} kind {index.get('kind')!r} (schema {SCHEMA_PACKED} / {KIND} expected)"
            )
        _CACHE[directory] = man = _load_packed(directory, index_path, index)
        return man
    path = os.path.join(directory, MANIFEST)
    raw, data = _read_json(path)
    schema = data.get("schema")
    if (
        schema not in (SCHEMA_FILES, SCHEMA_ARCHIVE)
        or data.get("kind") != KIND
        or (schema == SCHEMA_ARCHIVE) != bool(data.get("archive"))
    ):
        raise MonoUnsupported(
            f"prebuilt objects: {path} is schema {schema} kind {data.get('kind')!r} with"
            f"{'' if data.get('archive') else 'out'} an archive (schema {SCHEMA_FILES} / {KIND} loose objects, or schema {SCHEMA_ARCHIVE} with an archive, expected)"
        )
    _check_toolchain(path, data)
    _CACHE[directory] = man = Manifest(directory, data, hashlib.sha256(raw).hexdigest())
    return man
