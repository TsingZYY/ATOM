# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Prebuilt code objects (FlyDSL ``export_to_c`` ``.o``) and the manifest that indexes them.

A package that ships no kernel source runs a mono step from objects built ahead of time. ``manifest.json`` (beside the
objects) records what each object was built for; this module checks that against the running process and loads the object
(``flyc.load_module``: no trace, no compile). A mismatch of any kind raises ``MonoUnsupported``: the caller serves the
native path, never a stale object.

- ``load_manifest(directory)``: schema, kind, the FlyDSL version the objects were built with;
- the objects sit either beside the manifest as one ``.o`` each (schema 1) or in one solid ``objects.tar.xz`` whose size and
  sha256 the manifest records (schema 2, the shipped layout). The archive is unpacked once, on the first ``Manifest.load``,
  into ``<cache>/atom/gfx1250_co/<first 16 hex of the manifest's sha256>/`` (``<cache>`` = ``$XDG_CACHE_HOME`` or ``~/.cache``,
  else a per-user directory under the temp dir): unpacked into a temporary directory under an exclusive file lock, every
  member checked against its manifest entry (size, md5, sha256), then renamed into place, so concurrent ranks unpack once and
  nobody sees a partial directory. A failure of any step is ``MonoUnsupported``;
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

SCHEMA_FILES, SCHEMA_ARCHIVE, KIND = 1, 2, "atom-gfx1250-co"
MANIFEST = "manifest.json"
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


class Manifest:
    def __init__(self, directory: str, data: dict, digest: str = "") -> None:
        self.dir, self.data = directory, data
        self.abi_constants = data.get("abi_constants") or {}
        self.objects = data.get("objects") or []
        self.archive = data.get("archive")
        self._key = digest[:16]
        self._root = None if self.archive else directory

    def object_dir(self) -> str:
        """The directory holding the objects: beside the manifest, or the unpacked cache of the archive (unpacked on first use)."""
        if self._root is None:
            with _UNPACK_LOCK:
                if self._root is None:
                    self._root = self._unpack()
        return self._root

    def _members(self) -> dict:
        names = {}
        for o in self.objects:
            f = o.get("file") or ""
            if not f or os.path.basename(f) != f or f in names:
                raise MonoUnsupported(
                    f"prebuilt objects: entry {o.get('name')}: file {f!r} is not a distinct plain name"
                )
            names[f] = o
        return names

    def _unpack(self) -> str:
        arch, members = self.archive, self._members()
        if not (isinstance(arch, dict) and arch.get("file") and arch.get("sha256")):
            raise MonoUnsupported(
                f"prebuilt objects: no usable archive entry in {MANIFEST}"
            )
        bases = _cache_bases()
        last = None
        for base in bases:
            try:
                if (done := self._complete(base, members)) is not None:
                    return done
                break
            except OSError as ex:
                last = ex
        blob = self._read_archive(arch)
        for base in bases:
            try:
                return self._unpack_into(base, blob, members)
            except OSError as ex:
                last = ex
        raise MonoUnsupported(
            f"prebuilt objects: cannot unpack {arch['file']} into {bases}: {last}"
        )

    def _complete(self, base: str, members: dict):
        final = os.path.join(base, self._key)
        if not os.path.isdir(final):
            return None
        for f, o in members.items():  # (each object is hashed again when it is loaded)
            try:
                if os.stat(os.path.join(final, f)).st_size != o.get("o_bytes"):
                    return None
            except FileNotFoundError:
                return None
        return final

    def _read_archive(self, arch: dict) -> bytes:
        path = os.path.join(self.dir, arch["file"])
        try:
            with open(path, "rb") as f:
                blob = f.read()
        except OSError as ex:
            raise MonoUnsupported(
                f"prebuilt objects: archive {path} unreadable: {ex}"
            ) from ex
        if len(blob) != arch.get("bytes", len(blob)):
            raise MonoUnsupported(
                f"prebuilt objects: archive {path} size differs from the manifest"
            )
        if hashlib.sha256(blob).hexdigest() != arch["sha256"]:
            raise MonoUnsupported(
                f"prebuilt objects: archive {path} sha256 differs from the manifest"
            )
        return blob

    def _unpack_into(self, base: str, blob: bytes, members: dict) -> str:
        os.makedirs(base, mode=0o700, exist_ok=True)
        final = os.path.join(base, self._key)
        with open(final + ".lock", "a+") as lock:
            # one unpacker at a time; the others find the finished directory
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (done := self._complete(base, members)) is not None:
                return done
            # leftovers of a crashed unpacker (we hold the lock, so nobody is writing them)
            for stale in os.listdir(base):
                if stale.startswith((self._key + ".tmp", self._key + ".bad")):
                    shutil.rmtree(os.path.join(base, stale), ignore_errors=True)
            tmp = tempfile.mkdtemp(prefix=self._key + ".tmp", dir=base)
            try:
                self._extract(blob, tmp, members)
                if os.path.isdir(final):  # a stale or damaged directory
                    os.rename(final, os.path.join(base, self._key + ".bad"))
                os.rename(tmp, final)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                if (done := self._complete(base, members)) is not None:
                    return done  # (a locking-less filesystem: another unpacker finished first)
                raise
            shutil.rmtree(os.path.join(base, self._key + ".bad"), ignore_errors=True)
            logger.info(
                "prebuilt objects: unpacked %d objects into %s", len(members), final
            )
            return final

    @staticmethod
    def _extract(blob: bytes, dst: str, members: dict) -> None:
        seen = set()
        try:
            with (
                lzma.open(io.BytesIO(blob)) as xz,
                tarfile.open(fileobj=xz, mode="r|") as tar,
            ):
                for m in tar:
                    ent = members.get(m.name)
                    if not m.isreg() or ent is None or m.name in seen:
                        raise MonoUnsupported(
                            f"prebuilt objects: unexpected archive member {m.name!r}"
                        )
                    data = tar.extractfile(m).read()
                    _check_object(ent.get("name"), data, ent, "archive member")
                    with open(os.path.join(dst, m.name), "xb") as f:
                        f.write(data)
                        f.flush()
                        os.fsync(f.fileno())
                    seen.add(m.name)
        except (lzma.LZMAError, tarfile.TarError, EOFError) as ex:
            raise MonoUnsupported(
                f"prebuilt objects: archive unreadable: {type(ex).__name__}: {ex}"
            ) from ex
        if len(seen) != len(members):
            raise MonoUnsupported(
                f"prebuilt objects: archive lacks {len(members) - len(seen)} of {len(members)} objects"
            )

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


def load_manifest(directory: str) -> Manifest:
    if directory in _CACHE:
        return _CACHE[directory]
    path = os.path.join(directory, MANIFEST)
    try:
        with open(path, "rb") as f:
            raw = f.read()
        data = json.loads(raw)
    except (OSError, ValueError) as ex:
        raise MonoUnsupported(f"prebuilt objects: no usable {path}: {ex}") from ex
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
    _CACHE[directory] = man = Manifest(directory, data, hashlib.sha256(raw).hexdigest())
    return man
