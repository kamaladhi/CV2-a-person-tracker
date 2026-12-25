"""Download MOT17 preview videos and verify dimensions/FPS against seqinfo.ini.

Run from the repository root:
    python eval/download_data.py
"""

from __future__ import annotations

import configparser
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
VIDEOS_DIR = DATA_DIR / "videos"
TRAIN_DIR = DATA_DIR / "train"

SEQUENCES = ["04", "09", "11", "13"]
BASE_URL = "https://motchallenge.net/sequenceVideos/MOT17-{seq}-FRCNN-raw.webm"


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    tmp.replace(dest)
    print(f"[ok] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")


def read_seqinfo(seq: str) -> dict[str, str]:
    ini = TRAIN_DIR / f"MOT17-{seq}-FRCNN" / "seqinfo.ini"
    if not ini.exists():
        raise FileNotFoundError(f"Missing {ini}. Extract MOT17Labels.zip into data/ first.")
    parser = configparser.ConfigParser()
    parser.read(ini)
    return dict(parser["Sequence"])


def verify_videos() -> None:
    try:
        import cv2
    except ImportError:
        print("[warn] OpenCV not installed yet; skipping video metadata verification.")
        return

    print("\nSequence | seqinfo (WxH @ fps, N)      | webm (WxH @ fps, N)         | scale (x, y)")
    print("-" * 88)
    for seq in SEQUENCES:
        info = read_seqinfo(seq)
        sw, sh = int(info["imwidth"]), int(info["imheight"])
        sfps, sn = float(info["framerate"]), int(info["seqlength"])
        vpath = VIDEOS_DIR / f"MOT17-{seq}-FRCNN-raw.webm"
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            print(f"MOT17-{seq} | FAILED to open {vpath}")
            continue
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vfps = cap.get(cv2.CAP_PROP_FPS)
        vn = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        sx = sw / vw if vw else 0.0
        sy = sh / vh if vh else 0.0
        print(
            f"MOT17-{seq} | {sw}x{sh} @ {sfps:.1f}, {sn:4d}    | "
            f"{vw}x{vh} @ {vfps:.1f}, {vn:4d}    | ({sx:.3f}, {sy:.3f})"
        )


def main() -> None:
    for seq in SEQUENCES:
        url = BASE_URL.format(seq=seq)
        dest = VIDEOS_DIR / f"MOT17-{seq}-FRCNN-raw.webm"
        download_file(url, dest)
    verify_videos()


if __name__ == "__main__":
    main()
