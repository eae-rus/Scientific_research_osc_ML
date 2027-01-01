"""Private, lossless-by-position CSV exports from explicit named pairs."""

import csv
import json
from collections.abc import Iterable, Iterator, Mapping
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from osc_tools.core.channels import channel_map
from osc_tools.core.comtrade_custom import Comtrade

from .cfg import Configuration, parse_cfg, validate_projection
from .comtrade_pair import _inspect_dat, _read_pair, pair_paths


def read_signals(
    cfg_bytes, dat, encoding, *, rows=None, projection=None, original=None
):
    return _decode(cfg_bytes, dat, encoding, rows, projection, original).record


class _Decoded(NamedTuple):
    cfg: Configuration
    record: Comtrade
    clock: dict
    ticks: np.ndarray


def _decode(cfg_bytes, dat, encoding, rows, projection, original):
    cfg = parse_cfg(cfg_bytes, encoding, sequential=False)
    if projection is not None:
        _verify_projection(cfg, projection, original)
    if rows is not None:
        _validate_rows(cfg, rows, projection)
    clock, ticks = _inspect_dat(cfg, dat)
    rec = _read_pair(cfg, dat)
    if rec.total_samples != clock["samples"]:
        raise ValueError("reader sample mismatch")
    return _Decoded(cfg, rec, clock, ticks)


def columns_for(rows):
    return channel_map(
        *(
            [r["final"].strip() for r in rows if r["kind"] == kind]
            for kind in ("A", "D")
        ),
        reserved_names={"version"},
    )


def pair_record(path, version, *, encoding="utf-8-sig", original=None, positions=None):
    """Describe a full pair or a verified analog projection of an original CFG."""
    path = Path(path).resolve(strict=True)
    dat = path.with_suffix(".dat")
    if not dat.exists():
        _, dat = pair_paths(path)
    cfg = path.read_bytes()
    parsed = parse_cfg(cfg, encoding, sequential=False)
    projection = None
    if original is not None:
        original = Path(original).resolve(strict=True)
        raw = original.read_bytes()
        projection = {
            "path": str(original),
            "sha256": sha256(raw).hexdigest(),
            "positions": list(positions) if positions is not None else None,
        }
        _verify_projection(
            parsed, projection, parse_cfg(raw, encoding, sequential=False)
        )
    elif positions is not None:
        raise ValueError("projection needs original CFG")
    rows = list(_channel_rows(parsed, projection))
    result = {
        "version": version,
        "output": str(path),
        "encoding": encoding,
        "rows": rows,
        "cfg_hash": sha256(cfg).hexdigest(),
        "dat_hash": sha256(dat.read_bytes()).hexdigest(),
    }
    if dat.name != path.with_suffix(".dat").name:
        result["dat_path"] = str(dat)
    if projection is not None:
        result["projection"] = projection
    return result


def _fields(cfg):
    return [
        line.rstrip("\r\n").split(",")
        for line in cfg.lines[2 : 2 + cfg.analog + cfg.digital]
    ]


def _verify_projection(cfg, projection, full):
    validate_projection(
        _fields(cfg), cfg.analog, _fields(full), full.analog, projection["positions"]
    )


def _channel_rows(cfg, projection=None):
    for i, fields in enumerate(_fields(cfg)):
        kind, pos = ("A", i + 1) if i < cfg.analog else ("D", i - cfg.analog + 1)
        yield {
            "kind": kind,
            "position": pos,
            "source_position": projection["positions"][i]
            if projection and kind == "A"
            else pos,
            "number": fields[0],
            "final": fields[1],
            "ps": fields[12].strip() if len(fields) == 13 else "",
        }


def _validate_rows(cfg, rows, projection):
    if cfg.analog + cfg.digital != len(rows):
        raise ValueError("incomplete channel map")
    for fields, row in zip(_channel_rows(cfg, projection), rows, strict=True):
        if any(row.get(key) != value for key, value in fields.items()):
            raise ValueError("channel map differs from named pair")


def _original_cfg(item):
    projection = item["projection"]
    raw = Path(projection["path"]).read_bytes()
    if sha256(raw).hexdigest() != projection["sha256"]:
        raise ValueError("original CFG changed")
    return parse_cfg(raw, item["encoding"], sequential=False)


def _projected_rows(item, original):
    """Keep original order and suffixes, even after removal of an earlier duplicate."""
    by_source = {(r["kind"], r["source_position"]): r for r in item["rows"]}
    rows = []
    for source in _channel_rows(original):
        key = source["kind"], source["position"]
        row = by_source.get(key, dict(source, position=None))
        rows.append(dict(row, source_number=source["number"]))
    return rows


def _layout(
    records: list[dict], exclusions: Mapping | None, *, digital_only: bool = False
) -> tuple[list[str], list[dict], dict, dict]:
    """Plan the ordered union of columns and the complete ledger before opening DAT."""
    if type(digital_only) is not bool:
        raise ValueError("expected boolean digital_only")
    exclusions = dict(exclusions or {})
    if not records:
        raise ValueError("expected records")
    if any(
        not isinstance(reason, str) or not reason.strip()
        for reason in exclusions.values()
    ):
        raise ValueError("missing exclusion reason")
    header = dict.fromkeys(["version", "Time"])
    ledger = []
    selected = {}
    originals = {}
    for item in records:
        version = item["version"]
        if not isinstance(version, str) or not version.strip() or version in selected:
            raise ValueError("missing or repeated version")
        keep = selected[version] = {}
        projection = item.get("projection")
        if projection is not None:
            original = _original_cfg(item)
            originals[version] = original
            rows = _projected_rows(item, original)
        else:
            rows = item["rows"]
        columns = columns_for(rows)
        seen = set()
        for row in rows:
            pos = row["source_position"]
            key = version, row["kind"], pos
            if type(pos) is not int or pos < 1 or key in seen:
                raise ValueError("invalid source position")
            seen.add(key)
            coord = row["kind"], row["position"]
            source = row["kind"], pos
            if source not in columns:
                raise ValueError("invalid channel map coordinate")
            column = columns[source]
            if "column" in row and row["column"] != column:
                raise ValueError("column differs from channel map")
            reason = (
                "absent from projection"
                if projection and row["position"] is None
                else exclusions.pop(key, "")
            )
            if digital_only:
                if row["kind"] == "A":
                    reason = reason or "digital only"
                else:
                    column = f"D__{pos}"
            ledger.append(
                dict(
                    row,
                    version=version,
                    column=column,
                    included=not reason,
                    exclusion=reason,
                )
            )
            if not reason:
                keep[column] = coord
                header[column] = None
    if exclusions:
        raise ValueError("unknown exclusion")
    return list(header), ledger, selected, originals


def _verified_bytes(item: dict) -> tuple[bytes, bytes]:
    path = Path(item["output"])
    dat_path = Path(item.get("dat_path", path.with_suffix(".dat")))
    if (
        dat_path.name.casefold() != path.with_suffix(".dat").name.casefold()
        or dat_path.parent != path.parent
    ):
        raise ValueError("invalid DAT path")
    cfg, dat = path.read_bytes(), dat_path.read_bytes()
    if (sha256(cfg).hexdigest(), sha256(dat).hexdigest()) != (
        item["cfg_hash"],
        item["dat_hash"],
    ):
        raise ValueError("named pair changed")
    return cfg, dat


def _require_original(item: dict, version: str) -> None:
    if item["version"] != version or item.get("projection") is not None:
        raise ValueError("expected original analog pair for the declared version")


def verify_original(item: dict, version: str) -> dict:
    """Check the original A coordinate system and return a path-independent cache key."""
    _require_original(item, version)
    _verified_bytes(item)
    return {key: item[key] for key in ("cfg_hash", "dat_hash", "encoding")}


def read_original(item: dict, version: str) -> Comtrade:
    _require_original(item, version)
    return _read_record(item, {}).record


def _read_record(item: dict, originals: dict) -> _Decoded:
    cfg, dat = _verified_bytes(item)
    return _decode(
        cfg,
        dat,
        item["encoding"],
        rows=item["rows"],
        projection=item.get("projection"),
        original=originals.get(item["version"]),
    )


def _read_batch(
    records: list[dict], originals: dict, ledger: list[dict], digital_only: bool
) -> Iterator[tuple[str, _Decoded]]:
    """Attach the checked normal state without re-reading CFG or changing input rows."""
    digital = {}
    if digital_only:
        digital = {(r["version"], r["position"]): r for r in ledger if r["kind"] == "D"}
    for item in records:
        version = item["version"]
        decoded = _read_record(item, originals)
        if digital_only:
            cfg = decoded.cfg
            for pos in range(1, cfg.digital + 1):
                entry = digital[version, pos]
                state = cfg.lines[1 + cfg.analog + pos].rstrip("\r\n").split(",")[-1]
                if entry.get("y", state) != state:
                    raise ValueError(f"normal state mismatch for {version} D{pos}")
                entry["y"] = state
        yield version, decoded
        del decoded


def export_csv(
    records: Iterable[dict],
    destination: str | Path,
    *,
    exclusions: Mapping | None = None,
    digital_only: bool = False,
) -> list[dict]:
    """Write samples plus an inclusion ledger. Exclusions map physical keys to reasons."""
    destination = Path(destination)
    records = list(records)
    if destination.exists() or destination.is_symlink():
        raise ValueError("expected a new destination")
    header, ledger, selected, originals = _layout(
        records, exclusions, digital_only=digital_only
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "csv"
        folder.mkdir()
        with (folder / "samples.csv").open("x", newline="", encoding="utf8") as out:
            writer = csv.writer(out)
            writer.writerow(header)
            signal_names = header[2:]
            for version, decoded in _read_batch(
                records, originals, ledger, digital_only
            ):
                rec = decoded.record
                del decoded
                arrays = {}
                for name, (kind, pos) in selected[version].items():
                    arrays[name] = (rec.analog if kind == "A" else rec.status)[pos - 1]
                signals = [arrays.get(name) for name in signal_names]
                for i, time in enumerate(rec.time):
                    writer.writerow(
                        [
                            version,
                            time,
                            *(a[i] if a is not None else "" for a in signals),
                        ]
                    )
        with (folder / "positions.jsonl").open("x", encoding="utf8") as out:
            for entry in ledger:
                print(json.dumps(entry, ensure_ascii=False), file=out)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        folder.rename(destination)
    return ledger
