"""002. Inspect source pairs or publish a verified private batch."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from osc_tools.io.frequencies import frequency_inventory
from osc_tools.io.inventory import system_path
from osc_tools.io.position_csv import columns_for, export_csv, read_signals

from .name_stage import apply_batch, preview_bytes


def run_002(
    source: str | Path,
    codes: tuple[dict, dict] | tuple[dict, dict, bool],
    *,
    destination: str | Path | None = None,
    allow_cp1251: bool = False,
    supply: str | None = None,
    profile: str | None = None,
    wide: bool = False,
    digital_only: bool = False,
) -> dict:
    """Without destination, perform the same validation without creating any files."""
    if type(digital_only) is not bool or (digital_only and wide):
        raise ValueError("choose one CSV profile")
    if digital_only and destination is None:
        raise ValueError("digital CSV requires a destination")
    if wide and destination is None:
        raise ValueError("wide CSV requires a destination")
    root = system_path(source).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    if destination is not None:
        target = system_path(destination).resolve()
        if (
            Path(destination).is_symlink()
            or target.is_relative_to(root)
            or root.is_relative_to(target)
            or target.exists()
        ):
            raise ValueError("expected a new disjoint destination")
    decisions = []
    records, plans = {}, []
    representatives = set()
    for row in frequency_inventory(
        root, indexed=True, include_cfg=True, allow_cp1251=allow_cp1251
    ):
        decisions.append(row)
        if row["status"] != "ready":
            continue
        version = row["version"]
        cfg = row.pop("cfg_bytes")
        if version in records:
            # The inventory has already hashed every component of this occurrence.
            row["pair"] = records[version]["pair"]
            continue
        path = root / row["path"]
        dat_path = root / row["dat"]
        encoding = row.get("encoding", "utf-8-sig")
        try:
            dat = dat_path.read_bytes()
            parts = {part["role"]: part["sha256"] for part in row["components"]}
            plan = preview_bytes(
                path, cfg, dat, codes, dat_path=dat_path, profile=profile
            )
            if (plan.cfg_hash, plan.dat_hash) != (parts[".cfg"], parts[".dat"]):
                raise ValueError("changed after inventory")
            read_signals(plan.result, dat, encoding, rows=plan.rows)
        except (ValueError, OSError, OverflowError) as exc:
            row.update(status="deferred", detail=str(exc))
            continue
        representatives.add(row["path"])
        plans.append(plan)
        columns = columns_for(plan.rows)
        for channel in plan.rows:
            channel["column"] = columns[channel["kind"], channel["position"]]
        records[version] = {
            "pair": len(plans),
            "version": version,
            "encoding": encoding,
            "rows": plan.rows,
            "cfg_hash": sha256(plan.result).hexdigest(),
            "dat_hash": plan.dat_hash,
        }
        row["pair"] = records[version]["pair"]
    result = {
        "root": str(root),
        "supply": supply,
        "decisions": decisions,
        "records": list(records.values()),
    }
    if destination is None:
        return result
    for row in decisions:
        if "pair" in row:
            for part in row["components"]:
                if row["path"] in representatives and part["role"] in (".cfg", ".dat"):
                    continue
                if (
                    sha256((root / part["path"]).read_bytes()).hexdigest()
                    != part["sha256"]
                ):
                    raise ValueError("component changed after inventory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp) / "review"
        outputs = apply_batch(plans, folder / "named")
        if (wide or digital_only) and records:
            staged = [
                dict(record, output=str(output))
                for record, output in zip(records.values(), outputs, strict=True)
            ]
            if digital_only:
                result["csv_profile"] = "digital"
                export_csv(staged, folder / "digital", digital_only=True)
            else:
                export_csv(staged, folder / "wide")
        for record, output in zip(records.values(), outputs, strict=True):
            record["output"] = str(target / output.relative_to(folder))
        for row in decisions:
            if "pair" in row:
                row.update(status="copied", output=records[row["version"]]["output"])
        (folder / "inventory.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
        )
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        folder.rename(target)
    return result
