#!/usr/bin/env python3
"""
Connect to the WebSocket relay as a consumer and optionally record
a fixed number of seconds of JPEG frames to disk.

Usage:
    # Print live FPS stats (ctrl-c to stop):
    python frame_tap.py

    # Record 10 seconds of frames:
    python frame_tap.py --record 10

    # Custom relay URL:
    python frame_tap.py --url ws://192.168.1.5:8765
"""

import argparse
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import websockets


async def run(url: str, record_secs: float | None):
    consumer_url = url.rstrip("/")
    if "?" not in consumer_url:
        consumer_url += "?role=consumer"
    elif "role=" not in consumer_url:
        consumer_url += "&role=consumer"

    print(f"[frame_tap] connecting to {consumer_url}")

    async with websockets.connect(consumer_url, max_size=10 * 1024 * 1024) as ws:
        print("[frame_tap] connected — waiting for frames...")

        frame_count = 0
        first_frame_time = None
        recording = record_secs is not None
        out_dir = None
        timestamps: list[dict] = []

        if recording:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = Path(__file__).resolve().parent.parent / "recordings" / stamp
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"[frame_tap] recording {record_secs}s to {out_dir}")

        stat_interval = 2.0
        last_stat_time = time.monotonic()
        stat_frames = 0

        async for message in ws:
            if not isinstance(message, bytes):
                continue

            now = time.monotonic()

            if first_frame_time is None:
                first_frame_time = now

            elapsed = now - first_frame_time
            frame_count += 1
            stat_frames += 1

            if now - last_stat_time >= stat_interval:
                fps = stat_frames / (now - last_stat_time)
                print(
                    f"[frame_tap] {fps:.1f} fps | "
                    f"frames={frame_count} | "
                    f"elapsed={elapsed:.1f}s | "
                    f"frame_size={len(message) / 1024:.0f}KB"
                )
                stat_frames = 0
                last_stat_time = now

            if recording and out_dir is not None:
                fname = f"frame_{frame_count:06d}.jpg"
                (out_dir / fname).write_bytes(message)
                timestamps.append(
                    {"frame": frame_count, "elapsed_s": round(elapsed, 4), "size": len(message)}
                )

                if elapsed >= record_secs:
                    print(f"[frame_tap] recording complete: {frame_count} frames in {elapsed:.1f}s")
                    avg_fps = frame_count / elapsed if elapsed > 0 else 0
                    meta = {
                        "total_frames": frame_count,
                        "duration_s": round(elapsed, 2),
                        "avg_fps": round(avg_fps, 1),
                        "relay_url": consumer_url,
                        "recorded_at": datetime.now().isoformat(),
                        "frames": timestamps,
                    }
                    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
                    print(f"[frame_tap] saved to {out_dir}")

                    _stitch_video(out_dir, frame_count, avg_fps)
                    return

            if not recording:
                pass  # keep printing stats until ctrl-c


def _stitch_video(out_dir: Path, total_frames: int, avg_fps: float):
    """Combine saved JPEG frames into an MP4 video."""
    video_path = out_dir / "recording.mp4"
    print(f"[frame_tap] stitching {total_frames} frames into {video_path.name}...")

    first = cv2.imread(str(out_dir / "frame_000001.jpg"))
    if first is None:
        print("[frame_tap] warning: could not read first frame, skipping video")
        return

    h, w = first.shape[:2]
    fps = max(1.0, avg_fps)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))

    for i in range(1, total_frames + 1):
        frame_path = out_dir / f"frame_{i:06d}.jpg"
        img = cv2.imread(str(frame_path))
        if img is not None:
            writer.write(img)

    writer.release()
    size_mb = video_path.stat().st_size / (1024 * 1024)
    print(f"[frame_tap] video saved: {video_path} ({size_mb:.1f} MB, {w}x{h} @ {fps:.0f} fps)")


def main():
    parser = argparse.ArgumentParser(description="Tap into the frame relay stream")
    parser.add_argument(
        "--url",
        default="ws://localhost:8765",
        help="WebSocket relay URL (default: ws://localhost:8765)",
    )
    parser.add_argument(
        "--record",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Record this many seconds of frames, then exit",
    )
    args = parser.parse_args()

    try:
        asyncio.run(run(args.url, args.record))
    except KeyboardInterrupt:
        print("\n[frame_tap] stopped")


if __name__ == "__main__":
    main()
