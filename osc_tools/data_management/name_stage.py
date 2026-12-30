"""08c. Immutable CFG/DAT previews and explicit publication to a fresh copy."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .cfg_names import (
    approved_digital,
    cable_triples,
    digital_proposal,
    digital_target,
    plan_names,
)
from .reviewed_names import RULE, verify_snapshot

__all__ = [
    "Preview",
    "apply_batch",
    "apply_copy",
    "approved_digital",
    "cable_triples",
    "dictionary",
    "digital_proposal",
    "digital_target",
    "plan_cfg",
    "plan_names",
    "preview",
    "preview_batch",
    "preview_bytes",
    "profile",
]


def dictionary(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        result = {}
        for row in csv.DictReader(stream):
            key = row["Key"]
            if key in result or None in row or row["universal_code"] is None:
                raise ValueError("ambiguous dictionary row")
            result[key] = row["universal_code"]
    return result


APPROVED = "12b8944aabf4f9852e0eea2afc158125f138f2fcdc7332a7608614ec8ece1a26"
BASIS = "656da6c01c1d78f2f2ef591472a4bbdb026899cb23fc4a4e49f273323027474c"


def profile(analog, digital, response, decisions=None):
    verify_snapshot(analog, digital, response)
    if decisions is not None:
        path = Path(decisions)
        if (
            sha256(path.read_bytes()).hexdigest() != APPROVED
            or sha256(path.with_name("V3.csv").read_bytes()).hexdigest() != BASIS
        ):
            raise ValueError("changed V3-5..8 basis")
    return dictionary(analog), dictionary(digital), decisions is not None


def plan_cfg(data, analog, digital, approved=False, *, profile=None, **options):
    if approved and profile not in (None, "08c.2"):
        raise ValueError("conflicting profiles")
    return plan_names(
        data,
        analog,
        digital,
        profile=profile if profile is not None else ("08c.2" if approved else RULE),
        **options,
    )


@dataclass(frozen=True)
class Preview:
    path: Path
    cfg_hash: str
    dat_hash: str
    result: bytes
    rows: list
    dat_path: Path | None = None


def preview(path, codes, *, dat_path=None, **options):
    path = Path(path)
    cfg = path.read_bytes()
    dat = (dat_path or path.with_suffix(".dat")).read_bytes()
    return preview_bytes(path, cfg, dat, codes, dat_path=dat_path, **options)


def preview_bytes(path, cfg, dat, codes, *, dat_path=None, **options):
    result, rows = plan_cfg(cfg, *codes, **options)
    if (
        options.get("original") is None
        and plan_cfg(result, *codes, **options)[0] != result
    ):
        raise ValueError("second pass differs")
    return Preview(
        path,
        sha256(cfg).hexdigest(),
        sha256(dat).hexdigest(),
        result,
        rows,
        dat_path,
    )


def apply_copy(plan, destination):
    """Never interpret a filename from a CSV or replace a source pair."""
    cfg = plan.path.read_bytes()
    dat = (plan.dat_path or plan.path.with_suffix(".dat")).read_bytes()
    if (
        sha256(cfg).hexdigest() != plan.cfg_hash
        or sha256(dat).hexdigest() != plan.dat_hash
    ):
        raise ValueError("pair changed after preview")
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=False)
    for suffix, content in ((".dat", dat), (".cfg", plan.result)):
        with (target / ("record" + suffix)).open("xb") as out:
            out.write(content)
    return target / "record.cfg"


def preview_batch(paths, codes, folder):
    """Write inert JSONL so keys remain exact strings, including leading spaces."""
    import json

    from osc_tools.core.channels import channel_map

    plans, skipped = [], []
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "positions.jsonl").open("x", encoding="utf8") as report:
        for path in paths:
            try:
                item = preview(path, codes)
            except (ValueError, OSError) as exc:
                skipped.append((str(path), str(exc)))
                continue
            columns = channel_map(
                *(
                    [r["final"].strip() for r in item.rows if r["kind"] == kind]
                    for kind in ("A", "D")
                )
            )
            output_hash = sha256(item.result).hexdigest()
            for row in item.rows:
                column = columns[row["kind"], row["position"]]
                entry = dict(
                    **row,
                    column=column,
                    cfg=item.cfg_hash,
                    dat=item.dat_hash,
                    output=output_hash,
                    pair=len(plans) + 1,
                )
                print(json.dumps(entry, ensure_ascii=False), file=report)
            plans.append(item)
    (folder / "skipped.json").write_text(
        json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return plans, skipped


def apply_batch(plans, destination):
    """The directory is new, and its numbering is the preview report's pair field."""
    from tempfile import TemporaryDirectory

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    outputs = []
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "batch"
        staged.mkdir()
        for i, item in enumerate(plans, 1):
            path = apply_copy(item, staged / str(i))
            if (
                path.read_bytes() != item.result
                or sha256(path.with_suffix(".dat").read_bytes()).hexdigest()
                != item.dat_hash
            ):
                raise ValueError("copy verification failed")
            outputs.append(destination / str(i) / path.name)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        staged.rename(destination)
    return outputs
