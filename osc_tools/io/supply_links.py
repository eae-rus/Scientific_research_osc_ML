"""Rebuildable, read-only index of complete inventory groups. No metadata inference."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import re
from struct import unpack_from
from pathlib import PurePosixPath


@dataclass(frozen=True, order=True, slots=True)
class Origin:
    supply: str
    root: str
    paths: tuple
    version: str


@dataclass(frozen=True, slots=True)
class Version:
    kind: str
    slots: tuple
    main: str
    legacy: str
    cfg: tuple


class SupplyIndex:
    def __init__(self):
        self.versions = {}
        self.origins = defaultdict(set)
        self.by_main = defaultdict(set)
        self.by_h = defaultdict(set)

    def add(self, supply, root, group):
        kind = group["kind"]
        parts = group["components"]
        slots = tuple(sorted((p["role"], p["size"], p["sha256"]) for p in parts))
        if not slots or any(
            size <= 0 or not re.fullmatch("[0-9a-f]{64}", sha) for _, size, sha in slots
        ):
            raise ValueError("invalid component")
        vid = hashlib.sha256(json.dumps([kind, slots]).encode()).hexdigest()
        if kind == "ekra-dfr":
            names = sorted((PurePosixPath(p["path"]).name, p["sha256"]) for p in parts)
            vid = hashlib.sha256(json.dumps(["dfr-folder", names]).encode()).hexdigest()
        if group.get("component_id", vid) != vid:
            raise ValueError("component_id mismatch")
        role = {"pair": ".dat", "parma": ".do", "ndr": "f0"}.get(kind, slots[0][0])
        primary = [p for p in parts if p["role"] == role]
        cfg = tuple(h for r, _, h in slots if r == ".cfg")
        if kind == "pair" and (len(primary) != 1 or len(cfg) != 1):
            raise ValueError("expected one CFG and one DAT")
        main, h = (
            (primary[0]["sha256"], primary[0]["md5"]) if len(primary) == 1 else ("", "")
        )
        version = Version(kind, slots, main, h, cfg)
        if self.versions.setdefault(vid, version) != version:
            raise ValueError("inconsistent hashes")
        paths = tuple(
            sorted(
                (p["role"], tuple(p["chain"]), p["path"], p["sha256"]) for p in parts
            )
        )
        self.origins[vid].add(Origin(supply, root, paths, vid))
        if main:
            self.by_main[kind, main].add(vid)
        if h:
            self.by_h[h].add(vid)
        return vid

    def alternatives(self, vid):
        v = self.versions[vid]
        for other in sorted(
            (self.by_main.get((v.kind, v.main), set()) | self.by_h.get(v.legacy, set()))
            - {vid}
        ):
            w = self.versions[other]
            if (v.kind, v.main) != (w.kind, w.main):
                yield other, "legacy_only"
            elif v.cfg != w.cfg:
                yield other, "different_cfg"
            else:
                yield other, "different_components"

    def release_pair(self, legacy, cfg_sha256, dat_sha256):
        """Resolve an existing CFG/DAT pair, never a replacement or an event ID.

        Return (reason, exact version or None, all candidates). Extra components
        require separate evidence. A legacy name alone cannot select a version.
        """
        if not legacy or not all(
            re.fullmatch("[0-9a-f]{64}", h) for h in (cfg_sha256, dat_sha256)
        ):
            raise ValueError("expected a release name and two SHA-256 digests")
        named = self.by_h.get(legacy, set())
        same_dat = self.by_main.get(("pair", dat_sha256), set())
        candidates = tuple(sorted(named | same_dat))
        matching = [v for v in same_dat if self.versions[v].cfg == (cfg_sha256,)]
        if matching:
            if len(matching) != 1 or len(self.versions[matching[0]].slots) != 2:
                return "check_sidecars", None, candidates
            version = matching[0]
            if version not in named:
                return "different_key", None, candidates
            reason = "matching_variant" if len(candidates) > 1 else "exact_pair"
            return reason, version, candidates
        if same_dat:
            return "dat_only", None, candidates
        if named:
            return "one_by_H" if len(named) == 1 else "several_by_H", None, candidates
        return "release_only", None, candidates

    def plan(self, defaults):
        """Existing defaults are explicitly keyed by version. Keep their original paths."""
        for vid in sorted(self.versions):
            yield (
                vid,
                sorted(self.origins[vid]),
                defaults.get(vid),
                list(self.alternatives(vid)),
            )


def brs_shape(data):
    """Screen only the two layouts supported by BreslerReader and BreslerFpReader."""
    if len(data) >= 192 and data[:4] == bytes((2, 12, 7, 6)) and data[4] != 11:
        n, offset = unpack_from("<ii", data, 8)
        rate, na = unpack_from("<H6xH", data, 174)
        if offset < 192 + 13 * na or offset + 2 * na * n > len(data):
            raise ValueError("invalid BRS size")
    elif len(data) >= 140 and data[:4] == bytes((10, 8, 20, 3)):
        (offset,) = unpack_from("<I", data, len(data) - 4)
        if (
            not 4 <= offset <= len(data) - 140
            or data[offset : offset + 4] != data[:4]
            or data[offset + 7] != 2
        ):
            raise ValueError("unsupported FP header")
        rate, n, na = unpack_from("<Ii48xi", data, offset + 32)
    else:
        raise ValueError("unsupported BRS")
    if min(rate, n, na) <= 0:
        raise ValueError("invalid BRS shape")
    return na, n, rate
