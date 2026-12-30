"""Check final CSV samples and positions against a private 002 batch, read-only."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path, PureWindowsPath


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


def verify_csv(records, folder, *, exclusions=None):
    """Compare every exported field to the reader, without loading the CSV into memory."""
    from .io.position_csv import _layout, _read_record

    records = list(records)
    folder = Path(folder)
    header, ledger, _, originals = _layout(records, exclusions)
    _check_ledger(folder / "positions.jsonl", ledger)
    by_version = {item["version"]: {} for item in records}
    for entry in ledger:
        if entry["included"]:
            by_version[entry["version"]][entry["column"]] = entry
    total = values = 0
    with (folder / "samples.csv").open(encoding="utf8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != header:
            raise ValueError("CSV header mismatch")
        for item in records:
            version = item["version"]
            record = _read_record(item, originals)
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
    return {
        "versions": len(records),
        "samples": total,
        "values": values,
        "positions": len(ledger),
        "excluded": sum(not r["included"] for r in ledger),
    }


def verify_batch(folder):
    """Use only files inside this batch. Recorded absolute paths may refer to another PC."""
    folder = Path(folder).resolve(strict=True)
    inventory = json.loads((folder / "inventory.json").read_text(encoding="utf8"))
    records = inventory["records"]
    outputs = {}
    for index, item in enumerate(records, 1):
        relative = Path("named", str(index), "record.cfg")
        if (
            item["pair"] != index
            or PureWindowsPath(item["output"]).parts[-3:] != relative.parts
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
    for decision in inventory["decisions"]:
        status = decision["status"]
        statuses[status] += 1
        if status != "copied":
            if "pair" in decision or "output" in decision or status == "ready":
                raise ValueError("unpublished occurrence in batch")
            continue
        version = decision["version"]
        (dat,) = [p["sha256"] for p in decision["components"] if p["role"] == ".dat"]
        if outputs.get(version) != (decision["pair"], decision["output"], dat):
            raise ValueError(f"occurrence mismatch for {version}")
        linked.add(version)
    if linked != set(outputs):
        raise ValueError("unlinked batch record")
    return {**verify_csv(records, folder / "wide"), "occurrences": dict(statuses)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="002 folder produced with --wide")
    args = parser.parse_args(argv)
    try:
        result = verify_batch(args.batch)
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "polars"}:
            raise
        parser.error("install osc-tools-preprocessing[signals] for DAT processing")
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
