"""Launch a recorded BB4 training recipe with separately supplied artifacts."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


SCRIPTS_DIR = Path(__file__).resolve().parent
RECIPE_PATH = SCRIPTS_DIR.parent / "recipes" / "bb4.json"


def main():
    recipes = json.loads(RECIPE_PATH.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=recipes)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--name", required=True, help="Output name for the new training run.")
    parser.add_argument("--reference-bucket", required=True)
    parser.add_argument("--warm-start-bucket", help="Bucket holding the TD16 checkpoint.")
    args = parser.parse_args()

    recipe = recipes[args.recipe]
    manifest = json.loads(args.manifest.read_text())
    if manifest["event"] != recipe["event"]:
        parser.error(f"{args.recipe} needs a manifest for {recipe['event']}")
    include_event = recipe.get("include_event")
    if include_event and include_event not in manifest.get("source_events", []):
        parser.error(f"{args.recipe} needs a manifest that includes {include_event}")

    trainer_options = recipe["trainer_options"]
    if trainer_options["--initialization"] == "td16" and not args.warm_start_bucket:
        parser.error("--warm-start-bucket is required for TD16 initialization")
    command = [
        sys.executable, "-u", str(SCRIPTS_DIR / "train_bb1_three_pointer.py"),
        "--manifest", str(args.manifest),
        "--workdir", str(args.workdir),
        "--name", args.name,
        "--reference-bucket", args.reference_bucket,
        "--reference-key", recipe["reference_key"],
    ]
    for option, value in trainer_options.items():
        command.extend([option, value])
    if args.warm_start_bucket:
        command.extend(["--warm-start-bucket", args.warm_start_bucket])
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
