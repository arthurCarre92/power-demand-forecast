"""Command-line entry point: ``power-forecast <stage>`` or ``python -m power_forecast <stage>``."""

from __future__ import annotations

import argparse
import logging
import sys
import time

from power_forecast import pipeline
from power_forecast.config import DEFAULT_CONFIG, load_settings

STAGES = ["ingest", "transform", "features", "backtest", "train"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="power-forecast", description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"], help="pipeline stage to run")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to pipeline.yaml")
    parser.add_argument("--force", action="store_true", help="re-download bronze extracts")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    settings = load_settings(args.config)
    stages = STAGES if args.stage == "all" else [args.stage]

    for stage in stages:
        t0 = time.perf_counter()
        logging.getLogger("power_forecast").info("=== stage %s ===", stage)
        if stage == "ingest":
            pipeline.stage_ingest(settings, force=args.force)
        else:
            getattr(pipeline, f"stage_{stage}")(settings)
        logging.getLogger("power_forecast").info(
            "=== stage %s done in %.1fs ===", stage, time.perf_counter() - t0
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
