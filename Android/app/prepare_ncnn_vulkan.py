import argparse
import hashlib
import shutil
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile


NCNN_VULKAN_VERSION = "20261020"
NCNN_VULKAN_URL = (
    f"https://github.com/Tencent/ncnn/releases/download/{NCNN_VULKAN_VERSION}/"
    f"ncnn-{NCNN_VULKAN_VERSION}-android-vulkan.zip"
)
NCNN_VULKAN_SHA256 = "6e0c5f9b397faf32b923de2ef6210af9bf375851869dceff06a8005331981086"
SUPPORTED_ABIS = ("arm64-v8a", "x86_64")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, 4):
        try:
            with urlopen(url, timeout=180) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            tmp.replace(target)
            return
        except (URLError, HTTPException, OSError):
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2 * attempt)


def is_ready(sdk_root: Path, abis: tuple[str, ...]) -> bool:
    return all(
        (sdk_root / abi / "lib" / "cmake" / "ncnn" / "ncnnConfig.cmake").is_file()
        and (sdk_root / abi / "lib" / "libncnn.a").is_file()
        for abi in abis
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="准备官方预编译 ncnn-android-vulkan SDK。")
    parser.add_argument("output_dir", type=Path, help="解压目标目录（包含 ncnn-<ver>-android-vulkan）")
    parser.add_argument("--cache", type=Path, help="zip 缓存目录")
    parser.add_argument("--abi", choices=("universal", *SUPPORTED_ABIS), default="universal")
    args = parser.parse_args()

    abis = SUPPORTED_ABIS if args.abi == "universal" else (args.abi,)
    sdk_dir_name = f"ncnn-{NCNN_VULKAN_VERSION}-android-vulkan"
    sdk_root = args.output_dir / sdk_dir_name
    if is_ready(sdk_root, abis):
        return

    cache_dir = args.cache or (args.output_dir / ".upstream")
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / f"{sdk_dir_name}.zip"

    if not archive.is_file() or sha256_file(archive) != NCNN_VULKAN_SHA256:
        download(NCNN_VULKAN_URL, archive)
        actual = sha256_file(archive)
        if actual != NCNN_VULKAN_SHA256:
            archive.unlink(missing_ok=True)
            raise ValueError(f"ncnn-android-vulkan SHA-256 校验失败：got {actual}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefixes = tuple(f"{sdk_dir_name}/{abi}/" for abi in abis)
    with ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if not info.filename.startswith(prefixes):
                continue
            dest = args.output_dir / info.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    if not is_ready(sdk_root, abis):
        raise RuntimeError(f"解压后缺少 ncnn-android-vulkan 目标架构文件：{abis}")


if __name__ == "__main__":
    main()
