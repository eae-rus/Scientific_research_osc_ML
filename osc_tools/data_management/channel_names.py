"""Pure operations on already identified COMTRADE channel rows."""


def replace_channel_name(row: str, old: str, new: str) -> str:
    """Replace an exact channel ID, preserving every other field and line ending.

    Caller selects the channel row. This is neither a CFG parser nor a phase rule.
    """
    if not old or not new or any(c in old + new for c in ",\r\n"):
        raise ValueError("Expected two non-empty single-field names")
    number, name, tail = row.split(",", 2)
    if not number.strip().isdigit() or "," not in tail:
        raise ValueError("Expected a channel row")
    return f"{number},{new},{tail}" if name == old else row
