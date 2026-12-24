"""Reproducible downloader for public 3GPP .docx specs and optional HF benchmarks.

Saves downloaded archives and extracted files under data/raw/ (gitignored) and records
source URL, filename, release, and SHA-256 hash in data/raw/manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

THREE_GPP_SPECS = {
    "38.300": "https://www.3gpp.org/ftp/Specs/archive/38_series/38.300/",
    "38.331": "https://www.3gpp.org/ftp/Specs/archive/38_series/38.331/",
    "38.211": "https://www.3gpp.org/ftp/Specs/archive/38_series/38.211/",
    "23.501": "https://www.3gpp.org/ftp/Specs/archive/23_series/23.501/",
    "23.502": "https://www.3gpp.org/ftp/Specs/archive/23_series/23.502/",
}

RELEASE_PREFIX = {
    "17": "h",
    "18": "i",
    "19": "j",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_latest_spec_zip(html_listing: str, spec_code: str, release: str) -> Optional[str]:
    """Find the latest matching 3GPP ZIP filename (e.g. 38300-h80.zip) from an FTP index page."""
    prefix = RELEASE_PREFIX.get(release)
    if not prefix:
        raise ValueError(f"Unsupported release '{release}'. Supported: {sorted(RELEASE_PREFIX)}")
    compact = spec_code.replace(".", "")
    pattern = re.compile(rf'href="[^"]*?({compact}-{prefix}[0-9a-zA-Z]+\.zip)"', re.IGNORECASE)
    matches = sorted(set(pattern.findall(html_listing)))
    return matches[-1] if matches else None


def extract_docx_from_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Verify ZIP integrity and safely extract .docx/.doc files without path traversal."""
    extracted: list[Path] = []
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f"Corrupt member in {zip_path.name}: {bad}")
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_name = Path(info.filename).name
            if not member_name.lower().endswith((".docx", ".doc")):
                continue
            target = (dest_root / member_name).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe ZIP member path: {info.filename}")
            with zf.open(info, "r") as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted.append(target)
    return extracted


def load_manifest(manifest_path: Path) -> dict:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"updated_utc": "", "files": []}


def record_manifest_entry(manifest: dict, entry: dict) -> None:
    files = [f for f in manifest.get("files", []) if f.get("filename") != entry.get("filename")]
    files.append(entry)
    files.sort(key=lambda x: x.get("filename", ""))
    manifest["files"] = files
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()


def download_3gpp_spec(
    spec_code: str,
    release: str,
    output_dir: Path,
    manifest: dict,
    timeout: float = 60.0,
) -> bool:
    base_url = THREE_GPP_SPECS.get(spec_code)
    if not base_url:
        print(f"[SKIP] Unknown spec '{spec_code}'. Available: {', '.join(sorted(THREE_GPP_SPECS))}")
        return False

    print(f"Checking 3GPP TS {spec_code} (Rel-{release}): {base_url}")
    try:
        listing = httpx.get(base_url, timeout=timeout, follow_redirects=True)
        listing.raise_for_status()
    except httpx.HTTPError as exc:
        print(
            f"[MANUAL] Could not list {base_url} ({exc.__class__.__name__}). "
            f"Download the latest {spec_code.replace('.', '')}-{RELEASE_PREFIX.get(release, '')}*.zip manually into {output_dir}."
        )
        return False

    zip_name = select_latest_spec_zip(listing.text, spec_code, release)
    if not zip_name:
        print(f"[WARN] No Rel-{release} ZIP found for TS {spec_code} at {base_url}")
        return False

    zip_url = base_url + zip_name
    zip_path = output_dir / zip_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if not zip_path.exists():
        print(f"  Downloading {zip_url} ...")
        try:
            with httpx.stream("GET", zip_url, timeout=timeout, follow_redirects=True) as resp:
                resp.raise_for_status()
                with zip_path.open("wb") as fh:
                    for chunk in resp.iter_bytes():
                        fh.write(chunk)
        except httpx.HTTPError as exc:
            zip_path.unlink(missing_ok=True)
            print(f"[MANUAL] Download failed ({exc.__class__.__name__}). Open manually: {zip_url}")
            return False
    else:
        print(f"  Already downloaded: {zip_path.name}")

    try:
        extracted = extract_docx_from_zip(zip_path, output_dir)
    except (zipfile.BadZipFile, ValueError) as exc:
        print(f"[ERROR] Failed extracting {zip_path.name}: {exc}")
        return False

    record_manifest_entry(
        manifest,
        {
            "source_url": zip_url,
            "filename": zip_path.name,
            "spec": f"TS {spec_code}",
            "release": f"Rel-{release}",
            "sha256": sha256_file(zip_path),
            "extracted_files": [p.name for p in extracted],
        },
    )
    print(f"  OK: extracted {[p.name for p in extracted]}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public 3GPP specification archives.")
    parser.add_argument(
        "--specs",
        nargs="+",
        default=["38.300:17", "38.300:18", "38.331:17", "23.501:17"],
        help="Spec:Release pairs, e.g. 38.300:17 38.300:18",
    )
    parser.add_argument("--out-dir", default="data/raw/3gpp", help="Destination folder.")
    parser.add_argument("--manifest", default="data/raw/manifest.json", help="Manifest JSON path.")
    parser.add_argument(
        "--benchmark",
        choices=["tspec-llm", "teleqna"],
        default=None,
        help="Optional benchmark download hint/loader (requires 'datasets' package).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    manifest_path = Path(args.manifest)
    manifest = load_manifest(manifest_path)

    succeeded = 0
    for item in args.specs:
        if ":" not in item:
            print(f"[ERROR] Invalid spec format '{item}'. Expected CODE:RELEASE (e.g. 38.300:17).")
            continue
        code, rel = item.split(":", 1)
        if download_3gpp_spec(code.strip(), rel.strip(), out_dir, manifest):
            succeeded += 1

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone: {succeeded}/{len(args.specs)} spec archive(s) ready. Manifest: {manifest_path}")

    if args.benchmark:
        print(
            f"\nTo download '{args.benchmark}', install the optional dependency first:\n"
            "  pip install datasets huggingface-hub\n"
            "Then verify the exact public dataset ID and license on Hugging Face Hub before running "
            "scripts/build_benchmark_set.py."
        )


if __name__ == "__main__":
    main()
