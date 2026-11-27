"""Portable local annotation and continued-training command line."""
import argparse
import json
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "import-project", "merge-datasets", "inspect", "train", "predict"))
    # Route subcommand --help to its full argument parser.
    if not args or args[0] in ("-h", "--help"):
        p.print_help()
        return 0
    cmd = p.parse_args(args[:1]).command
    if cmd == "train":
        from train import main as run
    elif cmd == "predict":
        from predict import main as run
    elif cmd == "import-project":
        from import_project import main as run
    elif cmd == "merge-datasets":
        from merge_datasets import main as run
    else:
        q = argparse.ArgumentParser(prog="cli.py " + cmd)
        if cmd == "inspect":
            q.add_argument("dataset")
            a = q.parse_args(args[1:])
            from trainer import inspect_dataset
            print(json.dumps(inspect_dataset(a.dataset), ensure_ascii=True, indent=2))
            return 0
        q.add_argument("source")
        q.add_argument("output")
        q.add_argument("--max-side", type=int, default=2048)
        q.add_argument("--recursive", action="store_true")
        a = q.parse_args(args[1:])
        from prepare_dataset import prepare
        report = prepare(a.source, a.output, a.max_side, a.recursive)
        print(json.dumps({"images": len(report["images"]), "errors": report["errors"], "dataset_id": report["dataset_id"]}, ensure_ascii=True))
        return 1 if report["errors"] else 0
    return run(args[1:])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
