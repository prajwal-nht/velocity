#!/usr/bin/env python3
"""
Video Rotation Utility
======================

This script iterates over all video files in a given directory, displays the
middle frame of each video for manual orientation selection, then writes a new
rotated copy of the video to *output/<input_dir_name>/*.

Key‑bindings while the preview window is focused:
    a – rotate 270° (counter‑clockwise)
    s – rotate 0°   (no rotation)
    d – rotate 90°  (clockwise)
    w – rotate 180°

Usage
-----
    python video_rotation_tool.py /path/to/videos

Dependencies
------------
    pip install opencv-python

The output videos are written using the MP4V codec (".mp4" extension kept).
If you prefer another codec/extension, adjust the FOURCC and filename logic.
"""

from __future__ import annotations

import os
import sys
import cv2
import pathlib
from typing import Dict

# Map pressed keys to rotation angles (degrees)
ROTATIONS: Dict[int, int] = {
    ord("s"): 0,
    ord("a"): 90,  # clockwise
    ord("w"): 180,
    ord("d"): 270,  # counter‑clockwise
}


def display_middle_frame(cap: cv2.VideoCapture) -> int | None:
    """Seek to the middle frame, show it, and return the pressed key code."""
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count == 0:
        return None
    mid_index = frame_count // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_index)

    ok, frame = cap.read()
    if not ok:
        return None

    cv2.imshow("Middle frame – press a/s/d/w", frame)
    key = cv2.waitKey(0) & 0xFF  # wait indefinitely for key press
    cv2.destroyAllWindows()
    return key


def rotate_frame(frame: cv2.Mat, angle: int) -> cv2.Mat:
    """Return *frame* rotated by *angle* degrees."""
    if angle == 0:
        return frame
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported rotation angle: {angle}")


def process_video(src: pathlib.Path, angle: int, dst_dir: pathlib.Path) -> None:
    """Rotate *src* by *angle*° and write result to *dst_dir* with same filename."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        print(f"⚠️  Could not open {src}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30  # default to 30 FPS

    # Swap dimensions for 90°/270° rotations
    out_size = (height, width) if angle in (90, 270) else (width, height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    dst_path = dst_dir / src.name
    writer = cv2.VideoWriter(str(dst_path), fourcc, fps, out_size)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(rotate_frame(frame, angle))

    cap.release()
    writer.release()
    print(f"✅ Saved: {dst_path.relative_to(pathlib.Path.cwd())}")


def main(input_dir: str | os.PathLike) -> None:
    in_dir = pathlib.Path(input_dir).expanduser().resolve()
    if not in_dir.is_dir():
        sys.exit(f"{in_dir} is not a directory")

    # Prepare output directory
    out_dir = pathlib.Path("output") / in_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect common video extensions (add more as needed)
    video_files = [p for p in in_dir.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
    if not video_files:
        sys.exit("No video files found in the specified directory.")

    vid_dict = {}

    for vid in video_files:
        print(f"\n▶ Processing {vid.name}")
        cap = cv2.VideoCapture(str(vid))
        key = display_middle_frame(cap) if cap.isOpened() else None
        cap.release()

        angle = ROTATIONS.get(key)
        if angle is None:
            print("⏭️  Skipped (unrecognised key – press a/s/d/w)")
            continue
        vid_dict[vid] = angle

    for vid, angle in vid_dict.items():
        process_video(vid, angle, out_dir)

    print("\nAll done.")


if __name__ == "__main__":
    input_dir = 'example_data/squat'
    main(input_dir)
