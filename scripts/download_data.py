"""Download the ECUST-FD dataset into data/ecustfd.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --dir data/ecustfd

The script only fetches the three label CSVs plus the images; nothing is trained here.
If Hugging Face is unreachable from your network (e.g. WinError 10060), download the
files manually from https://huggingface.co/datasets/ai5labsOfficial/ecustfd and drop
annotations.csv, portions.csv, food_types.csv and the images/ folder into --dir.
"""
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=os.path.join("data", "ecustfd"),
                        help="target directory (default: data/ecustfd)")
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("Missing dependency: pip install huggingface_hub")

    target = os.path.abspath(args.dir)
    os.makedirs(target, exist_ok=True)

    print(f"Downloading ai5labsOfficial/ecustfd -> {target}")
    snapshot_download(
        repo_id="ai5labsOfficial/ecustfd",
        repo_type="dataset",
        local_dir=target,
    )

    images = os.path.join(target, "images")
    if not os.path.isdir(images):
        sys.exit(f"Download finished but {images} is missing. Check the repo layout.")

    n = len(os.listdir(images))
    print(f"Done. {n} images in {images}")

    expected = {"annotations.csv", "portions.csv", "food_types.csv"}
    missing = [f for f in expected if not os.path.isfile(os.path.join(target, f))]
    if missing:
        print("WARNING, missing label files:", ", ".join(sorted(missing)))
    else:
        print("All three label files are present.")


if __name__ == "__main__":
    main()