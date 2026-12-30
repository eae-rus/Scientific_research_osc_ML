"""Trace 08а analog positions through section selection, Polars and CSV."""
import csv
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

from osc_tools.core.comtrade_custom import Comtrade
from osc_tools.io.comtrade_parser import ComtradeParser
from .voltage_sources import CONFIG, OUT
from .analog_review import DEST, read, write


def main():
    parser = ComtradeParser(".")
    assert parser.analog_names == json.loads(Path(CONFIG["dictionaries"][0]).read_text("utf-8-sig"))
    allowed = set().union(*parser.analog_names_dict.values())
    audit = []
    for digest, layout in groupby(read(OUT/"layout-check.csv"), key=lambda r: r["sha256"]):
        rows = list(layout)
        record = Comtrade()
        record._analog_channel_ids = [r["final"].strip() for r in rows]
        record._total_samples, record._time_values = 1, [0]
        record._analog_values = [[int(r["position"])] for r in rows]
        frame = record.to_dataframe()
        assert frame.width == len(rows)+1
        mapping = record.dataframe_channel_map()
        out = parser.split_buses(frame, "check.cfg", record)
        positions = {}
        for line in csv.DictReader(out.write_csv().splitlines()):
            for column, value in line.items():
                if column=="file_name" or not value:
                    continue
                assert value not in positions
                positions[value] = line["file_name"][6:],column
        for r,name in zip(rows,record.analog_channel_ids):
            pos=r["position"]
            col=mapping["A",int(pos)]
            section,short=positions.get(pos,("",""))
            if name in allowed:
                assert short
            audit.append(dict(sha256=digest,hash=r["key"],position=pos,source=r["source_key"],
                              proposal=r["proposal"],name=name,frame=col,section=section,csv=short,
                              result="outside_JSON" if not short else "duplicate" if col!=name else "regular"))
    write("consumer.csv",audit)
    print(Counter(r["result"] for r in audit))
    print("outside",Counter(r["name"].split("|")[0].strip() for r in audit if not r["csv"]).most_common(5))


if __name__=="__main__":
    main()

