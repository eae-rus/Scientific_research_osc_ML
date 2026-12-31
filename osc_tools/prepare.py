"""Preview complete COMTRADE pairs or write a private 002 batch."""

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="folder of full original pairs")
    parser.add_argument(
        "--output", type=Path, help="new folder, omit for read-only preview"
    )
    csv_mode = parser.add_mutually_exclusive_group()
    csv_mode.add_argument(
        "--digital-only", action="store_true", help="export physical D positions only"
    )
    csv_mode.add_argument(
        "--wide", action="store_true", help="include samples and the position ledger"
    )
    parser.add_argument("--analog", type=Path, help="analog dictionary CSV")
    parser.add_argument("--digital", type=Path, help="digital dictionary CSV")
    parser.add_argument(
        "--response",
        type=Path,
        help="verified 08c.1 response (requires both dictionaries)",
    )
    parser.add_argument(
        "--decisions", type=Path, help="verified 08c.2 decisions (requires --response)"
    )
    parser.add_argument("--allow-cp1251", action="store_true")
    parser.add_argument("--supply", help="source label, independent of version")
    args = parser.parse_args(argv)
    if args.digital_only and not args.output:
        parser.error("--digital-only requires --output")
    if args.wide and not args.output:
        parser.error("--wide requires --output")
    if args.decisions and not args.response:
        parser.error("--decisions requires --response")
    if args.response and not (args.analog and args.digital):
        parser.error("--response requires --analog and --digital")

    try:
        from .data_management.name_stage import dictionary, profile
        from .data_management.pipeline import run_002

        if args.response:
            codes = profile(args.analog, args.digital, args.response, args.decisions)
            rule = "08c.2" if args.decisions else "08c.1"
        else:
            codes = tuple(
                dictionary(path) if path else {} for path in (args.analog, args.digital)
            )
            rule = "dictionary"
        batch = run_002(
            args.source,
            codes,
            profile=rule,
            destination=args.output,
            wide=args.wide,
            digital_only=args.digital_only,
            allow_cp1251=args.allow_cp1251,
            supply=args.supply,
        )
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "polars"}:
            raise
        parser.error("install osc-tools-preprocessing[signals] for DAT processing")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(batch, ensure_ascii=True))
    return 0 if batch["records"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
