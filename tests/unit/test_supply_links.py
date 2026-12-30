from hashlib import sha256, md5
import pytest
from struct import pack_into
from osc_tools.io.supply_links import SupplyIndex, brs_shape


def test_brs_candidate_shapes():
    classic = bytearray(320)
    classic[:4] = bytes((2, 12, 7, 6))
    pack_into("<ii", classic, 8, 10, 240)
    pack_into("<H6xH", classic, 174, 1600, 3)
    assert brs_shape(classic) == (3, 10, 1600)
    with pytest.raises(ValueError):
        brs_shape(classic[:299])
    fp = bytearray(340)
    fp[:4] = fp[200:204] = bytes((10, 8, 20, 3))
    fp[207] = 2
    pack_into("<I", fp, 336, 200)
    pack_into("<Ii48xi", fp, 232, 1200, 5, 2)
    assert brs_shape(fp) == (2, 5, 1200)
    fp[200] = 0
    with pytest.raises(ValueError):
        brs_shape(fp)


def pair(path, dat=b"data", cfg=b"cfg", extra=None):
    parts = [(".dat", dat), (".cfg", cfg)]
    if extra:
        parts.append((".hdr", extra))
    return dict(
        kind="pair",
        components=[
            dict(
                path=path + r,
                role=r,
                size=len(b),
                chain=[],
                sha256=sha256(b).hexdigest(),
                md5=md5(b).hexdigest(),
            )
            for r, b in parts
        ],
    )


def test_rebuild():
    network = r"\\pc\old\device"
    rows = [
        ("old", pair(network)),
        ("new", pair("copy")),
        ("new", pair("variant", cfg=b"new")),
    ]
    meta = dict(
        path=network, nominal=110, label="checked", stored=md5(b"data").hexdigest()
    )

    def build(events):
        index = SupplyIndex()
        for wave, g in events:
            index.add(wave, "root", g)
        original = next(
            k
            for k, v in index.versions.items()
            if sha256(b"cfg").hexdigest() in v.cfg and v.legacy == meta["stored"]
        )
        return list(index.plan({original: meta}))

    initial = build(rows)
    assert len(initial) == 2 and sum(len(x[1]) for x in initial) == 3
    assert [x[2] for x in initial if x[2]] == [meta]
    assert all(x[3][0][1] == "different_cfg" for x in initial)
    assert build(reversed(rows * 2)) == initial
    third = [
        ("third", pair(network, b"saved")),
        ("third", pair("converted", b"converted", b"converted")),
        ("third", pair("alias")),
    ]
    expanded = build(rows + third)
    assert len(expanded) == 4 and sum(len(x[1]) for x in expanded) == 6
    assert build(third + rows) == expanded
    assert build(rows) == initial


def test_sidecar_and_id():
    i = SupplyIndex()
    v = i.add("one", "a", pair("x", extra=b"a"))
    w = i.add("one", "a", pair("x", extra=b"b"))
    assert list(i.alternatives(v)) == [(w, "different_components")]
    with pytest.raises(ValueError, match="component_id"):
        i.add("two", "b", dict(pair("x"), component_id=v))


def test_dfr_folder_names():
    i = SupplyIndex()

    def folder(path):
        return dict(pair(path), kind="ekra-dfr")

    v = i.add("old", "a", folder("a/name"))
    assert v == i.add("new", "b", folder("b/name"))
    assert v != i.add("new", "b", folder("b/other"))
