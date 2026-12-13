"""Upload a file or a directory to an HF bucket and verify every file landed with its size; exits non-zero if not.
Needs only huggingface_hub, so the job runs it from its own small environment, apart from Halo's packages.

Run: python bucket_upload.py <bucket id> <local file or dir> <remote path> [--last <file name uploaded last>]
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi


def local_files(source: Path, remote: str) -> dict[str, Path]:
    """Remote path of each local file under source (or of source itself)."""
    if source.is_file():
        return {remote: source}
    return {f"{remote}/{p.relative_to(source).as_posix()}": p for p in sorted(source.rglob("*")) if p.is_file()}


def missing_or_short(api: HfApi, bucket: str, files: dict[str, Path], remote: str) -> list[str]:
    """Remote paths that are absent or whose size differs from the local file."""
    landed = {
        f.path: f.size for f in api.list_bucket_tree(bucket, prefix=remote, recursive=True) if hasattr(f, "size")
    }
    return [path for path, local in files.items() if landed.get(path) != local.stat().st_size]


def upload(bucket: str, source: Path, remote: str, last: str | None) -> list[str]:
    """Upload, the file named `last` in a second batch; returns the paths still missing after the upload."""
    api = HfApi()
    files = local_files(source, remote)
    first = [(str(p), r) for r, p in files.items() if Path(r).name != last]
    final = [(str(p), r) for r, p in files.items() if Path(r).name == last]
    for batch in (first, final):
        if batch:
            api.batch_bucket_files(bucket, add=batch)
    return missing_or_short(api, bucket, files, remote)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bucket")
    parser.add_argument("source", type=Path)
    parser.add_argument("remote")
    parser.add_argument("--last")
    args = parser.parse_args()
    missing = upload(args.bucket, args.source, args.remote.strip("/"), args.last)
    if missing:
        sys.exit(f"{len(missing)} files did not land in {args.bucket}/{args.remote}, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
