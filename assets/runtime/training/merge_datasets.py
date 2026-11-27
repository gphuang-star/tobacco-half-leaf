"""Combine old/new local annotation projects into a NEW dataset directory."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

from import_project import _inside, _json, _validate


def merge(datasets, output):
    output = Path(output).expanduser().resolve()
    roots = [Path(value).expanduser().resolve() for value in datasets]
    if len(roots) < 2:
        raise ValueError("请提供至少两个数据集目录。")
    if output.exists():
        raise ValueError("合并目标已存在，请使用新的目录。")
    # Validate duplicate identities before writing, so a label conflict never
    # silently wins due to input order or a filename collision.
    selected, seen, duplicates = [], {}, 0
    for number, root in enumerate(roots, 1):
        manifest = _json(root / "dataset.json")
        if manifest.get("schema") != "tobacco-training-dataset-v1":
            raise ValueError("仅支持本工具的数据集目录。")
        for row in manifest["images"]:
            row = copy.deepcopy(row)
            old_id = row["id"]
            source = _inside(root, row.get("image_path", f"images/{old_id}.jpg"), "images")
            image_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            ann = root / "annotations" / f"{old_id}.json"
            metadata = _json(ann) if ann.exists() else None
            masks, mask_hashes = {}, {}
            if metadata is not None:
                for head in ("lesion", "glare"):
                    path = _inside(root, metadata.get("mask_files", {}).get(head, f"masks/{old_id}_{head}.png"), "masks")
                    masks[head] = path
                    mask_hashes[head] = hashlib.sha256(path.read_bytes()).hexdigest()
            identity = (image_hash, mask_hashes, None if metadata is None else
                        {key: metadata.get(key) for key in ("reviewed", "leaf_group_id", "label_source", "annotation_source", "preannotation")})
            source_hash = str(row.get("sha256", ""))
            if source_hash in seen:
                if seen[source_hash] != identity:
                    raise ValueError("同一原图在多个工程中的图像或标注冲突，请先选择正确版本后再合并：" + str(row.get("filename", old_id)))
                duplicates += 1
                continue
            seen[source_hash] = identity
            new_id = f"m{number:02d}_{source_hash}"
            selected.append((row, metadata, source, masks, new_id, image_hash))
    output.mkdir(parents=True)
    rows = []
    for row, metadata, source, masks, new_id, image_hash in selected:
        relative = f"images/{new_id}{source.suffix.lower()}"
        target = output / relative
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source, target)
        old_id = row["id"]
        row.update(id=new_id, image_id=new_id, imported_image_id=old_id, image_path=relative, working_sha256=image_hash)
        if metadata is not None:
            metadata.update(image_id=new_id, working_sha256=image_hash, mask_files={})
            for head, path in masks.items():
                mask_relative = f"masks/{new_id}_{head}.png"
                (output / "masks").mkdir(exist_ok=True)
                shutil.copy2(path, output / mask_relative)
                metadata["mask_files"][head] = mask_relative
            (output / "annotations").mkdir(exist_ok=True)
            (output / "annotations" / f"{new_id}.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        rows.append(row)
    digest = hashlib.sha256("\n".join(sorted(seen)).encode()).hexdigest()[:24]
    manifest = dict(schema="tobacco-training-dataset-v1", dataset_id=digest, dataset_name="merged-annotations",
                    source_directory="merged-local-projects", merged_from=[str(p) for p in roots],
                    images=rows, grouping_note="Preserved declared leaf groups; same physical leaf across datasets must share a group ID.")
    (output / "dataset.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _validate(output)
    return dict(dataset=str(output), image_count=len(rows), identical_duplicates_skipped=duplicates, source_datasets_unchanged=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("datasets", nargs="+")
    args = parser.parse_args(argv)
    print(json.dumps(merge(args.datasets, args.output), ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
