"""Read-only COMTRADE frequency classification, independent of signal readers."""

from hashlib import sha256
from pathlib import Path

from .cfg import parse_cfg
from .inventory import inventory, system_path


def _frequencies(cfg, threshold):
    if cfg.sections != 1 or not 0 <= threshold <= 0.5:
        return (0, 0)
    values = cfg.network, cfg.rates[0][0]
    if any(
        round(v) <= 0 or (v != round(v) and abs(v - round(v)) >= threshold)
        for v in values
    ):
        return (0, 0)
    return tuple(round(v) for v in values)


def extract_frequencies(
    file_path: str, threshold: float = 0.1, isPrintMessege: bool = False
) -> tuple:
    """Return a positive integer pair or the legacy missing-input sentinel (0, 0)."""
    try:
        return _frequencies(parse_cfg(Path(file_path).read_bytes()), threshold)
    except (OSError, ValueError) as exc:
        if isPrintMessege:
            print(type(exc).__name__)
        return (0, 0)


def frequency_inventory(
    source_dir,
    threshold=0.1,
    *,
    hashes=False,
    allow_cp1251=False,
    indexed=False,
    include_cfg=False,
):
    """Yield private per-occurrence decisions. Never infer frequencies from directories."""
    root = system_path(source_dir)
    hashes = hashes or indexed
    for event in inventory(root, {"hashes": hashes}, hash_kinds={"pair"}):
        if event["event"] == "error":
            yield {"status": event["error"], "path": event["path"]}
            continue
        if event["event"] != "group" or event["kind"] != "pair":
            continue
        parts = event["components"]
        if not event["complete"]:
            yield {"status": event["status"], "path": parts[0]["path"]}
            continue
        roles = {part["role"]: part for part in parts}
        cfg, dat = roles[".cfg"], roles[".dat"]
        item = {"path": cfg["path"], "dat": dat["path"], "status": "ready"}
        if indexed:
            item.update(version=event["component_id"], components=parts)
        try:
            raw = (root / cfg["path"]).read_bytes()
            if hashes and sha256(raw).hexdigest() != cfg["sha256"]:
                yield dict(item, status="changed")
                continue
            try:
                info = parse_cfg(raw, sequential=not indexed)
            except UnicodeDecodeError:
                if not allow_cp1251 or raw.startswith(b"\xef\xbb\xbf"):
                    raise
                info = parse_cfg(raw, "cp1251", sequential=not indexed)
                item["encoding"] = "cp1251"
        except UnicodeDecodeError:
            item["status"] = "encoding"
        except ValueError:
            item["status"] = "structure"
        except OSError:
            item["status"] = "io"
        else:
            network, rate = _frequencies(info, threshold)
            item.update(network=network, rate=rate, sections=info.sections)
            if not info.sections:
                item["status"] = "zero_rates"
            elif info.sections > 1:
                item["status"] = "multiple_rates"
            elif not rate:
                item["status"] = "non_integer"
            if include_cfg and item["status"] == "ready":
                item["cfg_bytes"] = raw
            if hashes:
                item["md5"] = dat["md5"]
        yield item
