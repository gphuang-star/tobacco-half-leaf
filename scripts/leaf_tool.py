"""Entry point usable both inside a checkout and in the standalone skill."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys

COMMANDS = ("gui", "analyze", "prepare", "serve", "import-project", "merge-datasets", "inspect", "train", "predict")


def runtime_root():
    skill = Path(__file__).resolve().parents[1]
    embedded = skill / "assets" / "runtime"
    if (embedded / "src" / "app.py").exists():
        return embedded
    for parent in skill.parents:
        if (parent / "src" / "app.py").exists() and (parent / "training" / "cli.py").exists():
            return parent
    raise SystemExit("Runtime missing. Install the standalone skill ZIP or run tools/install_skill.py from the complete repository.")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("command", choices=COMMANDS)
        parser.add_argument("args", nargs=argparse.REMAINDER)
        parser.print_help()
        return
    command, args = sys.argv[1], sys.argv[2:]
    if command not in COMMANDS:
        raise SystemExit(f"Unknown command: {command}")
    root = runtime_root()
    if command == "gui":
        script = root / "src" / "app.py"
    elif command == "analyze":
        script = root / "src" / "cli.py"
        if "--folder" in args:
            index = args.index("--folder")
            if index + 1 >= len(args):
                raise SystemExit("--folder requires a directory")
            folder = Path(args[index + 1]).expanduser().resolve()
            if not folder.is_dir():
                raise SystemExit(f"Not a folder: {folder}")
            images = [str(p) for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}]
            if not images:
                raise SystemExit("No supported images in folder root (subfolders are not scanned)")
            args = args[:index] + images + args[index + 2:]
    elif command == "serve":
        script = root / "training" / "server.py"
    else:
        script = root / "training" / "cli.py"
        args = [command] + args
    raise SystemExit(subprocess.call([sys.executable, str(script), *args]))


if __name__ == "__main__":
    main()
