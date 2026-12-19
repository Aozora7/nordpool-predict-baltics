"""Static GitHub Pages site assembler."""

import shutil
from pathlib import Path


def build_site(
    site_dir: str | Path,
    output_dir: str | Path,
    dest_dir: str | Path,
    *,
    allow_missing_data: bool = False,
) -> Path:
    """Assemble static site assets and published zone JSON files into dest_dir."""
    site_path = Path(site_dir).resolve()
    out_path = Path(output_dir).resolve()
    dest_path = Path(dest_dir).resolve()

    if not site_path.is_dir():
        raise FileNotFoundError(f"Site source directory not found: {site_path}")
    if dest_path in (site_path, out_path):
        raise ValueError(f"Destination directory must be separate from source dirs: {dest_path}")

    index_file = out_path / "index.json"
    if not index_file.exists() and not allow_missing_data:
        raise FileNotFoundError(
            f"Prediction index not found at {index_file}; run predictions first or pass "
            "--allow-missing-data"
        )

    if dest_path.exists():
        shutil.rmtree(dest_path)
    dest_path.mkdir(parents=True, exist_ok=True)

    # Copy all static site files including dotfiles (CNAME, .nojekyll)
    for item in site_path.iterdir():
        target = dest_path / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    # Copy published prediction JSONs, excluding any local backtest* directories
    if index_file.exists():
        shutil.copy2(index_file, dest_path / "index.json")
        for child in sorted(out_path.iterdir()):
            if not child.is_dir() or child.name.startswith("backtest"):
                continue
            json_files = sorted(p for p in child.iterdir() if p.is_file() and p.suffix == ".json")
            if not json_files:
                continue
            zone_dest = dest_path / child.name
            zone_dest.mkdir(parents=True, exist_ok=True)
            for jf in json_files:
                shutil.copy2(jf, zone_dest / jf.name)

    return dest_path
