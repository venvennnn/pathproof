"""Add pixel digests to verified caches. Run with python -m scripts.backfill_pixel_hashes."""

from collections import Counter
from functools import cache
import json
from pathlib import Path
import subprocess

from src.manifest import sha256_file, sha256_pixels


@cache
def committed_image_hashes(path: Path) -> tuple[str, str] | None:
    if not path.is_file():
        return None
    if subprocess.run(
        ["git", "cat-file", "-e", f"HEAD:{path.as_posix()}"], stderr=subprocess.DEVNULL
    ).returncode:
        return None
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], check=False).returncode:
        return None
    return sha256_file(path), sha256_pixels(path)


def main() -> None:
    totals: Counter[str] = Counter()
    for model in sorted(Path("runs").iterdir()):
        if not model.is_dir() or model.name == "demo_baseline":
            continue
        counts: Counter[str] = Counter()
        for path in sorted(model.glob("*.json")):
            original = path.read_text(encoding="utf-8")
            record = json.loads(original)
            metadata = record.get("metadata", {})
            task_id = record.get("task_id", "")
            hashes = committed_image_hashes(Path("output/images") / f"{task_id}.png") if Path(task_id).name == task_id else None
            if hashes is None or hashes[0] != metadata.get("image_sha256"):
                counts["skipped"] += 1
                continue
            if "image_pixel_sha256" in metadata:
                counts["skipped"] += 1
                continue

            metadata["image_pixel_sha256"] = hashes[1]
            pending = path.with_suffix(".tmp")
            pending.write_text(json.dumps(record, indent=2) + ("\n" if original.endswith("\n") else ""), encoding="utf-8")
            pending.replace(path)
            counts["backfilled"] += 1
        totals.update(counts)
        print(f"{model.name}: backfilled {counts['backfilled']}, skipped {counts['skipped']}")
    print(f"Total: backfilled {totals['backfilled']}, skipped {totals['skipped']}")


if __name__ == "__main__":
    main()
