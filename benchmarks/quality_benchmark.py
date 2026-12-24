"""Compare how closely each descriptor mode reproduces target frames.

A continuous block of source frames is held out of the database and used as
targets, so no target can simply match itself.

Usage:
    python benchmarks/quality_benchmark.py --frames data/images/input
"""
import argparse
import contextlib
import io
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / "src/database"), str(ROOT_DIR / "src/tests/proto")]

import build_database  # noqa: E402
import stitch  # noqa: E402
from src.common import list_image_files  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", default=str(ROOT_DIR / "data/images/input"))
    parser.add_argument("--chunk", nargs=2, type=int, default=(40, 40), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--target-size", nargs=2, type=int, default=(1440, 1080), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--targets", type=int, default=30, help="Number of held-out frames to quilt")
    parser.add_argument("--modes", nargs="+", default=["sift", "tile", "frame"],
                        choices=build_database.DESCRIPTOR_TYPES)
    args = parser.parse_args()
    chunk_width, chunk_height = args.chunk

    names = list_image_files(args.frames)
    start, stop = len(names) * 2 // 5, len(names) * 3 // 5
    held_out = names[start:stop][::max(1, (stop - start) // args.targets)][:args.targets]

    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        database_frames = work / "frames"
        database_frames.mkdir()
        for name in names[:start] + names[stop:]:
            shutil.copy(Path(args.frames) / name, database_frames / name)

        targets = []
        for name in held_out:
            image = cv2.resize(cv2.imread(str(Path(args.frames) / name)), tuple(args.target_size),
                               interpolation=cv2.INTER_CUBIC)
            targets.append(work / f"target_{name}")
            cv2.imwrite(str(targets[-1]), image)

        print(f"{len(names) - (stop - start)} database frames, {len(targets)} targets, "
              f"{chunk_width}x{chunk_height} chunks")
        print(f"{'mode':<8}{'vectors':>10}{'build_s':>10}{'ms/frame':>10}{'pixel_err':>11}")
        for mode in args.modes:
            output = work / mode
            output.mkdir()
            began = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                index, frame_ids, mapping = build_database.buildDatabase(
                    database_frames, output_dir=output, descriptor_type=mode,
                    chunk_width=chunk_width, chunk_height=chunk_height)
            build_seconds = time.perf_counter() - began
            config = stitch.resolveQueryConfig(output, {})
            config.update(chunk_width=chunk_width, chunk_height=chunk_height)

            cache = {}
            began = time.perf_counter()
            for number, target in enumerate(targets, start=1):
                with contextlib.redirect_stdout(io.StringIO()):
                    stitch.processTargetImage(target, index, np.array(frame_ids), np.array(mapping),
                                              str(database_frames), number, output,
                                              thumbnail_cache=cache, **config)
            milliseconds = (time.perf_counter() - began) * 1000 / len(targets)

            # Mean absolute grayscale difference, 0 (identical) to 255
            error = np.mean([
                cv2.absdiff(cv2.imread(str(target), 0),
                            cv2.imread(str(output / f"quilted_frame{number:04d}.png"), 0)).mean()
                for number, target in enumerate(targets, start=1)
            ])
            print(f"{mode:<8}{index.ntotal:>10}{build_seconds:>10.1f}{milliseconds:>10.0f}{error:>11.1f}")


if __name__ == "__main__":
    main()
