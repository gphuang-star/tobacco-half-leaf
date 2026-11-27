"""Train a new local CPU model from reviewed annotation data."""
import argparse
import json
from trainer import train_dataset


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", help="Directory containing dataset.json")
    p.add_argument("output", help="Parent directory for a new model version")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trees", type=int, default=80)
    p.add_argument("--max-depth", type=int, default=14)
    p.add_argument("--validation-fraction", type=float, default=.2)
    p.add_argument("--samples-per-image", type=int, default=8000)
    p.add_argument("--samples-per-head", type=int, default=200000)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    def progress(update):
        print(json.dumps(update, ensure_ascii=True), flush=True)
    report = train_dataset(args.dataset, args.output, progress=progress, seed=args.seed,
                           trees=args.trees, max_depth=args.max_depth,
                           validation_fraction=args.validation_fraction,
                           max_samples_per_image=args.samples_per_image,
                           max_samples_per_head=args.samples_per_head)
    print(json.dumps({key: report[key] for key in ("status", "output_dir", "report_path", "validation_status", "heads")},
                     ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
