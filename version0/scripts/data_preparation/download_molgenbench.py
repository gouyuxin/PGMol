"""下载 MolGenBench Version 4（Zenodo record 20233505）。

只下载，不自动建 LMDB。压缩包约 5.01 GiB（5381684964 字节）。
支持断点续传：中断后原命令再跑即可。

  conda activate paflow
  cd /home/gouyuxin/PAFlow_bond9
  python scripts/data_preparation/download_molgenbench.py
  python scripts/data_preparation/download_molgenbench.py --unzip

解压后建 LMDB：

  python scripts/data_preparation/build_molgenbench_lmdb.py \\
    --src /home/gouyuxin/PAFlow_bond9/data/MolGenBench_Version4
"""

import argparse
import os
import subprocess
import sys
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

URL = (
    "https://zenodo.org/records/20233505/files/"
    "MolGenBench_Version4.zip?download=1"
)
EXPECTED_BYTES = 5381684964


def download(url, dest, expected_bytes):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.isfile(dest) and os.path.getsize(dest) == expected_bytes:
        print(f"already complete: {dest} ({expected_bytes} bytes)")
        return
    cmd = [
        "curl",
        "-L",
        "-C", "-",
        "--retry", "8",
        "--retry-delay", "5",
        "--retry-all-errors",
        "-o", dest,
        url,
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    got = os.path.getsize(dest)
    if got != expected_bytes:
        raise SystemExit(
            f"size mismatch: got {got}, expected {expected_bytes}. "
            "Re-run the same command to resume."
        )
    print(f"downloaded {dest} ({got} bytes)")


def unzip(zip_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print(f"unzip {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    print(f"extracted to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=URL)
    parser.add_argument(
        "--dest",
        default=os.path.join(ROOT, "data", "MolGenBench_Version4.zip"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(ROOT, "data", "MolGenBench_Version4"),
    )
    parser.add_argument("--expected-bytes", type=int, default=EXPECTED_BYTES)
    parser.add_argument("--unzip", action="store_true", help="下载完成后解压")
    args = parser.parse_args()

    download(args.url, args.dest, args.expected_bytes)
    if args.unzip:
        unzip(args.dest, args.out_dir)
        print(
            "next:\n"
            f"  python scripts/data_preparation/build_molgenbench_lmdb.py "
            f"--src {args.out_dir}"
        )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
