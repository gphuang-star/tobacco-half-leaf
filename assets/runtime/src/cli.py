"""Optional local command line batch analysis; results are always unreviewed."""
import argparse
from pathlib import Path

from leaf_analysis import AnalysisSettings, analyze, load_rgb
from export_results import export_batch


def main():
    parser = argparse.ArgumentParser(description="烟草半叶病斑药效分析（自动候选，需人工复核）")
    parser.add_argument("images", nargs="+", help="单叶照片路径")
    parser.add_argument("--output", default="results", help="导出根目录")
    parser.add_argument("--sensitivity", type=float, default=0)
    parser.add_argument("--min-spot-area", type=int, default=12)
    parser.add_argument("--midrib", nargs=4, type=float, metavar=("BASE_X", "BASE_Y", "TIP_X", "TIP_Y"),
                        help="叶基与叶尖原图坐标，指定后应用于全部图片；通常每张不同，请逐图运行")
    parser.add_argument("--swap-ck", action="store_true")
    args = parser.parse_args()
    settings = AnalysisSettings(sensitivity=args.sensitivity, min_spot_area=args.min_spot_area)
    midrib = [args.midrib[:2], args.midrib[2:]] if args.midrib else None
    side = "left" if args.swap_ck else "right"
    records = []
    for filename in args.images:
        rgb = load_rgb(filename)
        result = analyze(rgb, settings, midrib=midrib, ck_side=side)
        records.append(dict(path=str(Path(filename).resolve()), rgb=rgb, result=result,
                            settings=settings, reviewed=False, ck_side=side, midrib=result.midrib,
                            leaf_override=None, lesion_override=None))
        m = result.metrics
        print(f"{Path(filename).name}: CK={m['ck_lesion_px']} px2, treatment={m['treatment_lesion_px']} px2, "
              f"枯斑抑制率={m['efficacy_percent']}% [UNREVIEWED]")
    print(export_batch(records, args.output))


if __name__ == "__main__":
    main()
