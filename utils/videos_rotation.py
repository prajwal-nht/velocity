from __future__ import annotations

import cv2
import sys
from pathlib import Path
from typing import Iterable, Mapping

from tqdm import tqdm


# --------------------------------------------------------------------------- #
#                              Public interface                                #
# --------------------------------------------------------------------------- #
def rotate_videos_interactively(
        in_dir: str | Path,
        out_dir: str | Path,
        video_exts: Iterable[str] = (".mp4", ".avi", ".mov", ".mkv"),
        window_scale: float = 0.6,
        overwrite: bool = False,
) -> None:
    """
    Show the middle frame of each video in *in_dir*, let the user press a key to
    choose the rotation, then save the rotated video to *out_dir*.

    Parameters
    ----------
    in_dir : str | Path
        Directory containing the videos to process.
    out_dir : str | Path
        Where rotated videos will be written (same base filename).
    video_exts : Iterable[str], default ('.mp4', '.avi', '.mov', '.mkv')
        Video-file extensions to include (case-insensitive).
    window_scale : float, default 0.6
        Resize factor for the preview window (1.0 = original resolution).
    overwrite : bool, default False
        If True and the output file exists, it will be replaced.

    Keys recognised during preview
    ------------------------------
    • **s** → 0°   (no rotation)
    • **w** → 180°
    • **d** → 90°  CW
    • **a** → 270° CCW
    """

    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rotation_map: Mapping[int, int | None] = {
        ord("s"): None,  # keep as-is
        ord("w"): cv2.ROTATE_180,
        ord("d"): cv2.ROTATE_90_CLOCKWISE,
        ord("a"): cv2.ROTATE_90_COUNTERCLOCKWISE,
    }

    video_paths = sorted(
        p for p in in_dir.iterdir() if p.suffix.lower() in {e.lower() for e in video_exts}
    )

    if not video_paths:
        print(f"No videos with extensions {video_exts} found in {in_dir}")
        return

    for vp in video_paths:
        choice = _show_preview_and_get_choice(vp, window_scale, rotation_map)
        if choice is None and choice not in rotation_map.values():
            print(f"Skipped {vp.name} (no valid key pressed)")
            continue

        dst = out_dir / vp.name
        if dst.exists() and not overwrite:
            print(f"❗ {dst} exists – use overwrite=True to replace.  Skipping.")
            continue

        _rotate_and_write_video(vp, dst, choice)
        print(f"✅ Saved → {dst.relative_to(out_dir.parent)}")


# --------------------------------------------------------------------------- #
#                        —–––  helper functions  ––––                         #
# --------------------------------------------------------------------------- #
def _show_preview_and_get_choice(
        video_path: Path,
        scale: float,
        rotation_map: Mapping[int, int | None],
) -> int | None:
    """Open the video, grab the middle frame, show it, wait for a key."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"⚠️  Cannot open {video_path}")
        return None

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mid_idx = frame_count // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
    ok, frame = cap.read()
    cap.release()

    if not ok:
        print(f"⚠️  Failed to read middle frame of {video_path}")
        return None

    # Resize for display if large
    if scale != 1.0:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    win_name = f"Preview: {video_path.name} – press s / w / d / a  (ESC = skip)"
    cv2.imshow(win_name, frame)
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyWindow(win_name)

    # ESC or unknown key → skip
    return rotation_map.get(key, None if key == 27 else -1)


def _rotate_and_write_video(src: Path, dst: Path, rotate_code: int | None) -> None:
    """Stream the video, rotate each frame, and write the result."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise IOError(f"Cannot reopen {src}")

    # Source properties
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Choose output dimensions
    if rotate_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        out_w, out_h = height, width  # swap
    else:
        out_w, out_h = width, height

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # widely supported
    writer = cv2.VideoWriter(str(dst), fourcc, fps, (out_w, out_h))

    if not writer.isOpened():
        cap.release()
        raise IOError(f"Cannot create writer for {dst}")

    with tqdm(total=frame_count, unit="f", desc=src.name, leave=False) as pbar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if rotate_code is not None:
                frame = cv2.rotate(frame, rotate_code)
            writer.write(frame)
            pbar.update(1)

    cap.release()
    writer.release()
    # Flush to disk
    cv2.destroyAllWindows()


if __name__ == "__main__":
    rotate_videos_interactively(
        in_dir='example_data/clean',
        out_dir='example_data/clean_rotated',
        overwrite=True,
    )
