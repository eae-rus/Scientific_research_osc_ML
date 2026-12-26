"""Small disposable M0 workload. Run as python -m scripts.benchmark_preprocessing."""
import io
import json
import platform
import statistics
import tempfile
import time
import tracemalloc
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from osc_tools.data_management import processing, renaming
from osc_tools.data_management.channel_names import replace_channel_name
from osc_tools.data_management.search import SearchOscillograms
from osc_tools.io.oscillogram import iter_oscillograms

COUNT = 32
REPEATS = 5
ROW = "1,н-к,N,цепь-н-к,A,1,0,0,-1,1,1,1,S"
RULES = [("н-", "N"), ("Nк", "N")]


def pair(root, index=0, rows=(ROW,)):
    cfg = root / f"sample{index}.cfg"
    stamp = "01/01/2000,00:00:00.000000"
    lines = ["TEST,DEMO,1999", f"{len(rows)},{len(rows)}A,0D", *rows,
             "50", "1", "1000,1", stamp, stamp, "ASCII", "1"]
    cfg.write_text("\n".join(lines) + "\n", encoding="utf8")
    cfg.with_suffix(".dat").write_bytes(
        ("1,0" + f",{index % 2}" * len(rows) + "\r\n").encode()
    )
    return cfg


def operations(src, dst, files):
    search = SearchOscillograms()
    yield "discover", lambda: len(list(iter_oscillograms(src))), COUNT
    yield "copy", lambda: search.copy_new_oscillograms(src, dst), 2
    yield "repeat", lambda: search.copy_new_oscillograms(src, dst), 0
    yield "frequency", lambda: sum(
        processing.extract_frequencies(f) == (50, 1000) for f in files
    ), COUNT
    yield "scan", lambda: len(renaming.find_and_fix_russian_chars_in_cfg(
        src)["files_with_russian"]), COUNT
    yield "exact_in_memory", lambda: sum(
        replace_channel_name(ROW, "н-к", "N") != ROW for _ in files
    ), COUNT
    yield "cascade", lambda: sum(renaming.find_and_fix_russian_chars_in_cfg(
        src, replacement_rules=RULES)["replacements_made"].values()), COUNT * 4


def main():
    results = {}
    for _ in range(REPEATS):
        with tempfile.TemporaryDirectory() as temp:
            src, dst = Path(temp) / "source", Path(temp) / "out"
            src.mkdir()
            files = [pair(src, i) for i in range(COUNT)]
            for name, run, expected in operations(src, dst, files):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    tracemalloc.start()
                    try:
                        start = time.perf_counter_ns()
                        value = run()
                        elapsed = time.perf_counter_ns() - start
                        peak = tracemalloc.get_traced_memory()[1]
                    finally:
                        tracemalloc.stop()
                if value != expected:
                    raise RuntimeError(f"{name}: {value} != {expected}")
                results.setdefault(name, []).append((elapsed, peak, value))
            if len(list(dst.rglob("*.cfg"))) != 2 or len(list(dst.rglob("*.dat"))) != 2:
                raise RuntimeError("Unexpected output pair count")
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          pairs=COUNT, repeats=REPEATS, operations={
        name: dict(median_ms=round(statistics.median(times) / 1e6, 3),
                   peak_bytes=max(peaks), result=values[0])
        for name, samples in results.items()
        for times, peaks, values in [zip(*samples)]
    }), indent=2))


if __name__ == "__main__":
    main()
