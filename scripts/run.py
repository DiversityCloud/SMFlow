#!/usr/bin/env python3
"""Preview the released training settings, or train a new model with --train.

    python scripts/run.py --dataset video
    python scripts/run.py --dataset steam --data-dir /path/to/steam_v9 --train

Training starts from scratch. It does not require a saved checkpoint.
"""

import argparse
import os
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True
from _common import ROOT, add_dataset_options, configuration, new_output


def arguments(config):
    """Encode all supported options and check the resulting original parser values."""
    from main import parse_args

    argv = []
    for key, value in config.items():
        if value is False or value is None:
            continue
        argv.append("--" + key)
        if value is not True:
            argv.extend(map(str, value if isinstance(value, list) else [value]))
    previous = sys.argv
    try:
        sys.argv = ["main.py", *argv]
        parsed = vars(parse_args())
    finally:
        sys.argv = previous
    if parsed != config:
        raise ValueError("Configuration does not match the training argument parser")
    return argv


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_options(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Start full training")
    mode.add_argument("--dry-run", action="store_true", help="Check inputs and preview only (default)")
    options = parser.parse_args()
    try:
        config = configuration(options)
        output = new_output(options.dataset, "train", create=False)
        config["output_dir"] = output.relative_to(ROOT).as_posix()
        command = [sys.executable, "-B", "src/main.py", *arguments(config)]
    except (OSError, KeyError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print("Working directory:", ROOT)
    print("Command:", subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command))
    if not options.train:
        print("Preview only. All five inputs are present. Use --train to start training.")
        return 0
    output.mkdir(parents=True, exist_ok=False)
    print("New training directory:", output, flush=True)
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
