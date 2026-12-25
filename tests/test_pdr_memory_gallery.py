import numpy as np

from osc_tools.pdr.expert_labels import read_comtrade_1999_ascii
from scripts.visualization.pdr_memory_gallery import export_copy


def test_export_preserves_original_and_adds_paired_channels(tmp_path):
    source = tmp_path / "input.cfg"
    source.write_bytes(
        b"test,1,1999\r\n2,1A,1D\r\n1,IA,A,,A,1,0,0,-10,10,1,1,S\r\n"
        b"1,expert__VALID,,,0\r\n50\r\n1\r\n1000,3\r\n"
        b"01/01/2000,00:00:00.000000\r\n01/01/2000,00:00:00.000000\r\nASCII\r\n1\r\n"
    )
    source.with_suffix(".dat").write_bytes(
        b"1,0,2,0\r\n2,1000,3,1\r\n3,2000,4,1\r\n"
    )
    target = tmp_path / "result.cfg"
    original = read_comtrade_1999_ascii(source)
    export_copy(source, target, {"H123_memory": np.array([-1, 0, 1])})
    result = read_comtrade_1999_ascii(target)
    np.testing.assert_array_equal(result.analog["IA"], original.analog["IA"])
    np.testing.assert_array_equal(result.timestamps_us, original.timestamps_us)
    np.testing.assert_array_equal(result.digital["expert__VALID"], [0, 1, 1])
    np.testing.assert_array_equal(result.digital["H123_memory__VALID"], [0, 1, 1])
    np.testing.assert_array_equal(result.digital["H123_memory__FWD"], [0, 0, 1])
    assert list(read_comtrade_1999_ascii(source).digital) == ["expert__VALID"]
