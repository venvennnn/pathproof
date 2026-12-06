"""Deterministic SHA-256 manifest builder and verifier."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import List, Tuple

from PIL import Image

from src.schema import Manifest, ManifestEntry

DATASET_PATTERNS = (
    "images/*.png",
    "tasks/*.json",
    "suites.json",
    "ground_truth.json",
    "rejection_log.json",
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_pixels(path: Path) -> str:
    """Hash RGB dimensions and pixels independently of PNG encoding."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        digest = hashlib.sha256(f"{rgb.width}x{rgb.height}".encode())
        digest.update(rgb.tobytes())
    return digest.hexdigest()


def record_dataset_check(output_dir: Path, check: str, **counts: int) -> None:
    """Bind a successful check to the dataset manifest it covered."""
    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file() and verify_determinism(manifest_path, output_dir)[0]:
        evidence = {"manifest_sha256": sha256_file(manifest_path), **counts}
        (output_dir / f"{check}.json").write_text(json.dumps(evidence), encoding="utf-8")


def get_git_commit() -> str:
    """Return short git commit hash if inside a git repo, else 'uncommitted'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def _collect_dataset_files(output_dir: Path) -> List[Path]:
    files: List[Path] = []
    for pat in DATASET_PATTERNS:
        files.extend(output_dir.glob(pat))
    # Sort deterministically by posix relative path
    return sorted({p for p in files if p.is_file()}, key=lambda p: p.relative_to(output_dir).as_posix())


def build_manifest(
    output_dir: Path,
    seed: int,
    num_suites: int,
    manifest_path: Path | None = None,
    *,
    tier: str = "standard",
) -> Manifest:
    """Build deterministic SHA-256 manifest over all generated dataset files."""
    entries: List[ManifestEntry] = []
    for p in _collect_dataset_files(output_dir):
        rel = p.relative_to(output_dir).as_posix()
        entries.append(
            ManifestEntry(
                path=rel,
                sha256=sha256_file(p),
                size_bytes=p.stat().st_size,
                pixel_sha256=sha256_pixels(p) if p.suffix == ".png" else None,
            )
        )
    manifest = Manifest(
        seed=seed,
        num_suites=num_suites,
        tier=tier,
        git_commit=get_git_commit(),
        files=entries,
    )
    target = manifest_path or (output_dir / "manifest.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest.model_dump(mode="json", exclude={"tier"} if tier == "standard" else None), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest


def verify_determinism(
    expected_manifest_path: Path,
    regenerated_dir: Path,
    *,
    compare_pixels: bool = False,
) -> Tuple[bool, List[str]]:
    """Compare every file in regenerated_dir against expected_manifest.json SHA-256 hashes."""
    expected = Manifest.model_validate_json(
        expected_manifest_path.read_text(encoding="utf-8")
    )
    mismatches: List[str] = []

    expected_map = {entry.path: entry for entry in expected.files}
    regen_files = {
        p.relative_to(regenerated_dir).as_posix(): p
        for p in _collect_dataset_files(regenerated_dir)
    }

    for rel, entry in sorted(expected_map.items()):
        if rel not in regen_files:
            mismatches.append(f"missing:{rel}")
            continue
        if compare_pixels and rel.endswith(".png"):
            if entry.pixel_sha256 is None:
                mismatches.append(f"missing_pixel_hash:{rel}")
                continue
            exp_hash = entry.pixel_sha256
            got_hash = sha256_pixels(regen_files[rel])
        else:
            exp_hash = entry.sha256
            got_hash = sha256_file(regen_files[rel])
        if got_hash != exp_hash:
            mismatches.append(f"hash_mismatch:{rel}:expected={exp_hash[:12]}:got={got_hash[:12]}")

    for rel in sorted(regen_files.keys()):
        if rel not in expected_map:
            mismatches.append(f"unexpected_extra:{rel}")

    return len(mismatches) == 0, mismatches
