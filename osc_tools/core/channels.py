"""Stable one-based channel coordinates, independent of the signal reader."""


def channel_map(
    analog, digital=(), *, time="Time", style="comtrade", reserved_names=()
):
    """Keep original names reserved even when a generated suffix collides."""
    if style not in ("comtrade", "native", "filter"):
        raise ValueError("unknown column style")
    reserved = set(analog) | set(digital)
    used = {time, *reserved_names}
    columns = {}
    counts = {}
    for kind, names in (("A", analog), ("D", digital)):
        for i, name in enumerate(names):
            column = name
            if column in used:
                base = f"{name}_{i}" if kind == "A" else f"{name}_status_{i}"
                suffix = counts.get(name, 0)
                while True:
                    if style == "filter":
                        column = f"{name}_dup{suffix + 1}"
                    elif style == "native":
                        label = "analog" if kind == "A" else "status"
                        column = f"{name}_{label}_{i}_{suffix}"
                    else:
                        column = base if not suffix else f"{base}_{suffix}"
                    suffix += 1
                    if column not in used and column not in reserved:
                        break
                if style == "filter":
                    counts[name] = suffix
            columns[kind, i + 1] = column
            used.add(column)
    return columns
