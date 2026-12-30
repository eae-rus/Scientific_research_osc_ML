"""Reviewed exceptions to v4.1 for the 08c copy profile. Positions are one-based."""

from hashlib import sha256
from pathlib import Path

RULE = "08c.1"
RESPONSE = "e65a227b0ecec17b4b20f81ec6bb4628dfcd9bf3c48f1fc5b5e09770ef6af0cd"
ANALOG = "f4e7b5fb82a2071ed6116744aa81bb69a8100b2d737ddd326c1d551fe4cfc12d"
DIGITAL = "6c9170ead044ce5ede313431b1a4ddbf6bce7771d0f6da2ab5641b39f0b5102a"
AMPS = {"A", "А", "kA", "кА"}
VOLTS = {"V", "В", "kV", "кВ"}


def verify_snapshot(analog, digital, response):
    # The notes are part of the decision, not just the four selected letters.
    for path, expected in ((analog, ANALOG), (digital, DIGITAL), (response, RESPONSE)):
        if sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed 08c basis: {Path(path).name}")


def reviewed_names(source):
    """Return position -> (name, reason). Do not infer phase order for other currents."""
    names = [s[0].strip() for s in source]
    phases = [s[1].strip() for s in source]
    units = [s[3].strip() for s in source]
    changes = {}
    for current in ("AC", "ABC"):
        layout = []
        targets = []
        for section in (1, 2):
            layout.extend([f"IВ{section}СШ"] * len(current))
            targets.extend(f"I | Bus-{section} | phase: {p}" for p in current)
            if len(current) == 3:
                layout.append(f"UВ{section}СШ")
                targets.append(f"U | BusBar-{section} | phase: AB")
            layout.extend([f"U{section}СШ"] * 4)
            targets.extend(f"U | BusBar-{section} | phase: {p}" for p in "ABCN")
        if (
            names == layout
            and not any(phases)
            and all(
                u in (AMPS if n.startswith("I") else VOLTS)
                for n, u in zip(names, units)
            )
        ):
            return {i: (name, "В3-1") for i, name in enumerate(targets, 1)}

    if (
        names[:8] == ["iA", "iB", "iC", "iN", "vA", "vB", "vC", "vGnd"]
        and not any(phases[:8])
        and source[3][2].strip() == "4"
        and all(u in AMPS for u in units[:4])
        and all(u in VOLTS for u in units[4:8])
    ):
        changes[4] = ("I | Bus-1 | phase: N", "В3-2")
    for i, name in enumerate(names):
        if not phases[i] and name == "In" and units[i] in AMPS:
            changes[i + 1] = ("I | Bus-1 | phase: N", "author-1386")
        if not phases[i] and name == "Un" and units[i] in VOLTS:
            changes[i + 1] = ("U | BusBar-1 | phase: N", "author-1387")
        if phases[i] in ("A", "B", "C", "AB") and units[i] in VOLTS:
            if name.replace(" ", "") == f"UB1СШ{phases[i][0]}СКЗH1":
                changes[i + 1] = (
                    f"U | CableLine-1 | phase: {phases[i]}",
                    "author-712-715",
                )
        if name == "IN Sensible" and not phases[i] and units[i] in AMPS:
            # Keep the physical channel separate even when the ordinary IN is absent.
            changes[i + 1] = (source[i][0], "В3-3")
        if name in ("IВ1СШ", "IВ2СШ") and not phases[i]:
            changes[i + 1] = (source[i][0], "В3-1:unresolved")

    expected = (
        "Ua1 Ub1 Uc1 UaСШ Ia1 Ib1 Ic1 UbСШ Ua2 Ub2 Uc2 Резерв Ia2 Ib2 Ic2 UcСШ"
    ).split()
    if names == expected and all(
        u in (AMPS if n.startswith("I") else VOLTS) for n, u in zip(names, units)
    ):
        for group in (list("ABC"), [""] * 3):
            if phases == group + list("AABCB") + group + [""] + list("ABCC"):
                for section, start in ((1, 1), (2, 9)):
                    for pos, ph in enumerate("ABC", start):
                        changes[pos] = (
                            f"U | CableLine-{section} | phase: {ph}",
                            "В3-4",
                        )
                for pos, ph in zip((4, 8, 16), "ABC"):
                    changes[pos] = (f"U | BusBar-1 | phase: {ph}", "В3-4")
    return changes
