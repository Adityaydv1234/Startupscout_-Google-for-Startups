"""Download embedding files from Cloudflare R2 at startup if not present locally."""

import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _r2_client():
    import boto3
    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT_URL"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def ensure_embeddings(filenames: list[str]) -> None:
    """Download any missing embedding files from R2. No-op if already present."""
    missing = [f for f in filenames if not (DATA_DIR / f).exists()]
    if not missing:
        return

    bucket = os.environ.get("R2_BUCKET", "nichefind")
    print(f"Downloading {len(missing)} embedding file(s) from R2 bucket '{bucket}' ...")
    client = _r2_client()

    for filename in missing:
        dest = DATA_DIR / filename
        print(f"  ↓ {filename}")
        client.download_file(bucket, filename, str(dest))
        print(f"  ✓ {filename} ({dest.stat().st_size / 1e6:.1f} MB)")
