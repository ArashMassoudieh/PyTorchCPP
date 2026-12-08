#!/usr/bin/env python3
"""Verify synthetic checkpoints through the real CLI in fresh processes; never fit.
Usage: test_daily_checkpoint_reload.py DAILY_METHODS_CLI FIXTURES_DIRECTORY
Fixtures are created by test_daily_checkpoint.cpp with zero optimizer steps.
"""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    binary, fixtures = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="daily_reload_") as tmp:
        for method in ("ffn", "ffn_hybrid", "lstm", "lstm_hybrid"):
            output = Path(tmp) / f"{method}.csv"
            command = [str(binary), "--reload", str(fixtures / f"{method}.pt"), str(fixtures / "synthetic.csv"), str(output)]
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, result.stderr
            with output.open() as handle, (fixtures / f"{method}_expected.csv").open() as expected:
                assert list(csv.DictReader(handle)) == list(csv.DictReader(expected)), method
            command[2] = str(fixtures / f"{method}_bad1.pt")
            command[4] = str(Path(tmp) / f"{method}_bad.csv")
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
            assert result.returncode != 0 and not Path(command[4]).exists(), method
    print("PASS four fresh-process exact reloads and four CLI corruption rejections; no fitting")


if __name__ == "__main__":
    main()
