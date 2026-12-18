"""Fetch only the OXTS (GPS/IMU) files of KITTI raw "extract" drives (see docs/data.md).

Log in at https://www.cvlibs.net/datasets/kitti/raw_data.php and accept the terms first. Then:

    python -I scripts/fetch_kitti.py ~/Documents/Code/datasets/kitti --list     # sizes only, writes nothing
    python -I scripts/fetch_kitti.py ~/Documents/Code/datasets/kitti

A drive's zip is 6-10 GB of images and lidar around some tens of MB of OXTS text. The server accepts HTTP range
requests, so this reads the zip's directory and then only the blocks that hold OXTS members. ``zipfile`` checks every
member's CRC. A drive is written to a temporary folder and renamed when complete, so an interrupted run leaves no
half drive; drives already present are skipped. Only names that match the exact OXTS pattern are written.
"""

import argparse
import io
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path

BASE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"  # the host of KITTI's own download script
DRIVES = (
    "2011_09_30_drive_0020",
    "2011_09_30_drive_0027",
    "2011_09_30_drive_0033",
    "2011_09_30_drive_0034",
    "2011_10_03_drive_0042",
)
DRIVE_RE = re.compile(r"\d{4}_\d{2}_\d{2}_drive_\d{4}")
BLOCK = 1 << 20
CACHED_BLOCKS = 16


class HttpFile(io.RawIOBase):
    """A read-only, seekable view of a URL, fetched in whole blocks with range requests."""

    def __init__(self, url: str, block: int = BLOCK):
        self.url, self.block, self.pos, self.fetched = url, block, 0, 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        return self.pos

    def _block(self, i: int) -> bytes:
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        start, end = i * self.block, min((i + 1) * self.block, self.size)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 206:  # 200 would be the whole zip
                raise RuntimeError(f"{self.url}: the server ignored the range request (status {r.status})")
            data = r.read()
        if len(data) != end - start:
            raise RuntimeError(f"{self.url}: short read at {start}")
        self.fetched += len(data)
        self.cache[i] = data
        if len(self.cache) > CACHED_BLOCKS:
            self.cache.popitem(last=False)
        return data

    def readinto(self, buf) -> int:
        n = max(0, min(len(buf), self.size - self.pos))
        done = 0
        while done < n:
            i, off = divmod(self.pos, self.block)
            part = self._block(i)[off : off + n - done]
            buf[done : done + len(part)] = part
            done += len(part)
            self.pos += len(part)
        return done


def oxts_members(z: zipfile.ZipFile, drive: str) -> list[zipfile.ZipInfo]:
    """The drive's OXTS files in archive order; raises if any of the three kinds is missing."""
    root = re.escape(f"{drive[:10]}/{drive}_extract/oxts/")
    pattern = re.compile(root + r"(dataformat\.txt|timestamps\.txt|data/\d{10}\.txt)")
    found = sorted((i for i in z.infolist() if pattern.fullmatch(i.filename)), key=lambda i: i.header_offset)
    names = {Path(i.filename).name for i in found}
    if not {"dataformat.txt", "timestamps.txt"} <= names or len(names) < 3:
        raise RuntimeError(f"{drive}: OXTS files missing from the archive")
    return found


def transfer_bytes(members: list[zipfile.ZipInfo], block: int) -> int:
    """Upper estimate of what fetching ``members`` transfers: the distinct blocks they touch."""
    blocks: set[int] = set()
    for i in members:
        end = i.header_offset + 30 + 2 * len(i.filename) + 128 + i.compress_size
        blocks.update(range(i.header_offset // block, end // block + 1))
    return len(blocks) * block


def fetch_drive(drive: str, out: Path, base_url: str, max_mb: float, list_only: bool) -> None:
    target = out / drive[:10] / f"{drive}_extract" / "oxts"
    if target.exists():
        print(f"{drive}: already there, skipped", flush=True)
        return
    remote = HttpFile(f"{base_url}/{drive}/{drive}_extract.zip")
    with zipfile.ZipFile(remote) as z:
        members = oxts_members(z, drive)
        need, unpacked = transfer_bytes(members, remote.block) / 1e6, sum(i.file_size for i in members) / 1e6
        print(f"{drive}: {len(members) - 2} samples, {unpacked:.0f} MB unpacked, about {need:.0f} MB to fetch "
              f"(full zip {remote.size / 1e9:.1f} GB)", flush=True)  # fmt: skip
        if list_only:
            return
        if need > max_mb:
            raise RuntimeError(f"{drive}: needs {need:.0f} MB, over --max-mb {max_mb:.0f}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".oxts-", dir=target.parent))
        try:
            (tmp / "data").mkdir()
            for i in members:
                rel = i.filename.split("/oxts/", 1)[1]
                with z.open(i) as src, open(tmp / rel, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            tmp.chmod(0o755)
            tmp.rename(target)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"{drive}: done, {remote.fetched / 1e6:.0f} MB transferred", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--drives", nargs="+", default=list(DRIVES), metavar="YYYY_MM_DD_drive_NNNN")
    ap.add_argument("--list", action="store_true", help="read the zip directories and print sizes; write nothing")
    ap.add_argument("--max-mb", type=float, default=500.0, help="refuse a drive that needs more than this")
    ap.add_argument("--base-url", default=BASE_URL)
    args = ap.parse_args()
    for drive in args.drives:
        if not DRIVE_RE.fullmatch(drive):
            ap.error(f"not a drive name: {drive}")
    for drive in args.drives:
        fetch_drive(drive, args.out.expanduser(), args.base_url, args.max_mb, args.list)
    return 0


if __name__ == "__main__":
    sys.exit(main())
