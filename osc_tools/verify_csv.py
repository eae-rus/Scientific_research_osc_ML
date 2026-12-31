"""Check final CSV samples and positions against a private 002 batch, read-only."""

import argparse
import csv
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import zip_longest
from pathlib import Path, PurePosixPath, PureWindowsPath


def compare_csv_layout(before, after, *, delimiter=","):
    """Compare historical consumer headers and ordered (file_name, sample) keys.

    Read raw headers before a dataframe reader can rename duplicates. Values and
    labels are deliberately outside this comparison. Row numbers start at one
    after the header. Memory grows with the number of files, not samples.
    """

    def open_rows(stream):
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        header = next(reader, [])
        if any(header.count(name) != 1 for name in ("file_name", "sample")):
            raise ValueError("need exactly one file_name and sample column")
        return header, reader

    def keys(header, reader, counts):
        file_index, sample_index = header.index("file_name"), header.index("sample")
        for number, row in enumerate(reader, 1):
            if len(row) != len(header) or not row[file_index] or not row[sample_index]:
                raise ValueError(f"invalid consumer row {number}")
            counts[row[file_index]] += 1
            yield row[file_index], row[sample_index]

    left, right = Counter(), Counter()
    first = None
    differences = 0
    with (
        Path(before).open(encoding="utf-8-sig", newline="") as source,
        Path(after).open(encoding="utf-8-sig", newline="") as target,
    ):
        old, old_rows = open_rows(source)
        new, new_rows = open_rows(target)
        pairs = zip_longest(keys(old, old_rows, left), keys(new, new_rows, right))
        for number, (a, b) in enumerate(pairs, 1):
            if a != b:
                differences += 1
                if first is None:
                    first = {"row": number, "before": a, "after": b}
    a_cols, b_cols = Counter(old), Counter(new)
    return {
        "same_header": old == new,
        "removed": dict(a_cols - b_cols),
        "added": dict(b_cols - a_cols),
        "duplicates_before": {k: v for k, v in a_cols.items() if v > 1},
        "duplicates_after": {k: v for k, v in b_cols.items() if v > 1},
        "rows_before": left.total(),
        "rows_after": right.total(),
        "missing_by_file": dict(left - right),
        "extra_by_file": dict(right - left),
        "key_mismatches": differences,
        "first_mismatch": first,
    }


def _check_ledger(path, expected):
    with path.open(encoding="utf8") as stream:
        for line, entry in enumerate(expected, 1):
            raw = stream.readline()
            if not raw:
                raise ValueError(f"missing position at line {line}")
            actual = json.loads(raw)
            if json.dumps(actual, sort_keys=True) != json.dumps(entry, sort_keys=True):
                raise ValueError(
                    f"position mismatch at line {line}: {entry['version']} "
                    f"{entry['kind']}{entry['source_position']}"
                )
        if stream.readline():
            raise ValueError("extra positions")


def verify_csv(
    records: Iterable[dict],
    folder: str | Path,
    *,
    exclusions: Mapping | None = None,
    clocks: bool = False,
    digital_only: bool = False,
) -> dict:
    """Compare every exported field to the reader, without loading the CSV into memory."""
    from .io.position_csv import _layout, _read_batch

    records = list(records)
    folder = Path(folder)
    header, ledger, _, originals = _layout(
        records, exclusions, digital_only=digital_only
    )
    by_version = {item["version"]: {} for item in records}
    for entry in ledger:
        if entry["included"]:
            by_version[entry["version"]][entry["column"]] = entry
    timing = {}
    total = values = 0
    with (folder / "samples.csv").open(encoding="utf8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != header:
            raise ValueError("CSV header mismatch")
        for version, decoded in _read_batch(records, originals, ledger, digital_only):
            record = decoded.record
            if clocks:
                timing[version] = _timing(decoded)
            del decoded
            columns = by_version[version]
            # Look up the physical coordinates independently of the writer's array list.
            expected = {"Time": record.time}
            for name, entry in columns.items():
                channels = record.analog if entry["kind"] == "A" else record.status
                expected[name] = channels[entry["position"] - 1]
            for sample in range(record.total_samples):
                row = next(reader, None)
                if row is None or len(row) != len(header) or row[0] != version:
                    raise ValueError(
                        f"CSV row mismatch for {version}, sample {sample + 1}"
                    )
                for index in range(1, len(header)):
                    name = header[index]
                    signal = expected.get(name)
                    value = "" if signal is None else str(signal[sample])
                    if row[index] != value:
                        channel = columns.get(name)
                        label = (
                            f"{channel['kind']}{channel['source_position']}"
                            if channel
                            else repr(name)
                        )
                        raise ValueError(
                            f"CSV value mismatch for {version}, sample {sample + 1}, {label}"
                        )
            total += record.total_samples
            values += record.total_samples * len(columns)
        if next(reader, None) is not None:
            raise ValueError("extra CSV rows")
    _check_ledger(folder / "positions.jsonl", ledger)
    return {
        **({"clocks": timing} if clocks else {}),
        "versions": len(records),
        "samples": total,
        "values": values,
        "positions": len(ledger),
        "excluded": sum(not r["included"] for r in ledger),
    }


def _timing(decoded):
    """Keep ideal CFG time, serialized reader time and DAT ticks distinct."""
    import numpy as np

    cfg, rec, audit, ticks = decoded
    tick_us = cfg.multiplier * 10 ** (6 - cfg.precision)
    delta = np.abs(ticks * tick_us - np.asarray(rec.time, dtype=float) * 1e6)
    index = int(delta.argmax())
    if not np.isfinite(delta[index]) or not np.isfinite(audit["max_error_ticks"] or 0):
        raise ValueError("non-finite clock difference")
    return {
        **audit,
        "tick_us": tick_us,
        "max_reader_error_us": float(delta[index]),
        "reader_error_sample": index + 1,
    }


def compare_projection(original, projected):
    """Compare digital samples and clocks by position, without claiming event identity.

    Supply two pair_record descriptions. The projected record must refer to
    the original CFG and carry an explicit map of retained analog positions.
    """
    from fractions import Fraction

    import numpy as np

    from .io.position_csv import _read_record

    projection = projected.get("projection")
    if (
        not projection
        or "projection" in original
        or projection["sha256"] != original["cfg_hash"]
        or Path(projection["path"]).resolve() != Path(original["output"]).resolve()
    ):
        raise ValueError("projection needs the specified original pair")
    source = _read_record(original, {})
    copy = _read_record(projected, {projected["version"]: source.cfg})
    samples = source.record.total_samples
    if samples != copy.record.total_samples:
        raise ValueError("different sample counts, cannot compare by position")

    def difference(before, after):
        changed = np.not_equal(before, after)
        count = int(np.count_nonzero(changed))
        return {
            "different": count,
            "first_sample": int(changed.argmax()) + 1 if count else None,
        }

    digital = []
    for position, (before, after) in enumerate(
        zip(source.record.status, copy.record.status, strict=True), 1
    ):
        result = difference(before, after)
        if result["different"]:
            digital.append({"position": position, **result})
    ticks = difference(source.ticks, copy.ticks)
    ticks["max_abs_delta"] = None

    def tick_scale(cfg):
        return Fraction(str(cfg.multiplier)) / 10**cfg.precision

    same_scale = tick_scale(source.cfg) == tick_scale(copy.cfg)
    if same_scale:
        # Order before unsigned subtraction to cover the full signed ASCII range.
        high = np.maximum(source.ticks, copy.ticks).view(np.uint64)
        low = np.minimum(source.ticks, copy.ticks).view(np.uint64)
        ticks["max_abs_delta"] = int((high - low).max())
    return {
        "original": original["version"],
        "projected": projected["version"],
        "samples": samples,
        "digital_positions": source.cfg.digital,
        "digital_mismatches": digital,
        "ticks": ticks,
        "same_tick_scale": same_scale,
        "same_rates": source.cfg.rates == copy.cfg.rates,
        "same_delay": source.cfg.delay_ns == copy.cfg.delay_ns,
    }


def verify_batch(folder: str | Path, *, clocks: bool = False) -> dict:
    """Use only files inside this batch. Recorded absolute paths may refer to another PC."""
    from .io.inventory import _group

    folder = Path(folder).resolve(strict=True)
    inventory = json.loads((folder / "inventory.json").read_text(encoding="utf8"))
    profile = inventory.get("csv_profile", "wide")
    if profile not in ("wide", "digital"):
        raise ValueError("unknown CSV profile")
    records = inventory["records"]
    outputs = {}
    for index, item in enumerate(records, 1):
        relative = Path("named", str(index), "record.cfg")
        if (
            item["pair"] != index
            or PureWindowsPath(item["output"]).parts[-3:] != relative.parts
            or "dat_path" in item
            or "projection" in item
        ):
            raise ValueError(f"invalid 002 output for pair {index}")
        outputs[item["version"]] = (index, item["output"], item["dat_hash"])
        path = folder / relative
        for component in (path, path.with_suffix(".dat")):
            if not component.resolve(strict=True).is_relative_to(folder):
                raise ValueError("pair outside batch")
        item["output"] = str(path)

    statuses = Counter()
    linked = set()
    paths = set()
    for decision in inventory["decisions"]:
        status = decision["status"]
        statuses[status] += 1
        if status != "copied":
            if "pair" in decision or "output" in decision or status == "ready":
                raise ValueError("unpublished occurrence in batch")
            continue
        version = decision["version"]
        components = decision["components"]
        stem = PurePosixPath(decision["path"]).with_suffix("")
        for part in components:
            path = PurePosixPath(part["path"])
            if (
                path.parent != stem.parent
                or path.stem.casefold() != stem.name.casefold()
                or path.suffix.lower() != part["role"]
            ):
                raise ValueError(f"invalid occurrence path for {version}")
        group = _group("pair", components)
        roles = {part["role"]: part for part in components}
        if (
            not group["complete"]
            or group.get("component_id") != version
            or len(roles) != len(components)
            or roles[".cfg"]["path"] != decision["path"]
            or roles[".dat"]["path"] != decision["dat"]
            or decision["path"] in paths
        ):
            raise ValueError(f"invalid occurrence components for {version}")
        paths.add(decision["path"])
        dat = roles[".dat"]["sha256"]
        if outputs.get(version) != (decision["pair"], decision["output"], dat):
            raise ValueError(f"occurrence mismatch for {version}")
        linked.add(version)
    if linked != set(outputs):
        raise ValueError("unlinked batch record")
    return {
        **verify_csv(
            records, folder / profile, clocks=clocks, digital_only=profile == "digital"
        ),
        **({"csv_profile": profile} if profile == "digital" else {}),
        "occurrences": dict(statuses),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "batch", type=Path, help="002 folder produced with --wide or --digital-only"
    )
    parser.add_argument(
        "--clocks",
        action="store_true",
        help="report DAT ticks against CFG and reader time",
    )
    args = parser.parse_args(argv)
    try:
        result = verify_batch(args.batch, clocks=args.clocks)
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "polars"}:
            raise
        parser.error("install osc-tools-preprocessing[signals] for DAT processing")
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
