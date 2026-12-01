"""Set benchmark input and model paths from the command line."""

import argparse
from pathlib import Path


def configure(namespace, options):
    parser = argparse.ArgumentParser(description="Run evaluation on a local benchmark manifest.")
    for name in options.values():
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = vars(parser.parse_args())
    resolved = {}
    for variable, option in options.items():
        path = args[option.replace("-", "_")].expanduser().resolve()
        if option == "output":
            if path.exists():
                parser.error(f"choose a new output file: {path}")
        elif not path.exists():
            parser.error(f"--{option} does not exist: {path}")
        resolved[variable] = str(path)
    Path(resolved["OUTPUT_FILE"]).parent.mkdir(parents=True, exist_ok=True)
    namespace.update(resolved)
