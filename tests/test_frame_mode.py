import json

import cv2
import numpy as np
import pytest

import build_database
import stitch


def _shapeFrame(kind, size=(96, 72)):
    """Black/white frames that differ only in shape, not in average color."""
    width, height = size
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    if kind == "left":
        frame[:, :width // 2] = 255
    elif kind == "right":
        frame[:, width // 2:] = 255
    elif kind == "top":
        frame[:height // 2] = 255
    else:
        frame[height // 2:] = 255
    return frame


KINDS = ["bottom", "left", "right", "top"]  # sorted, matching frame_ids order


@pytest.fixture
def frame_database(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    for kind in KINDS:
        cv2.imwrite(str(frames / f"{kind}.png"), _shapeFrame(kind))
    index, frame_ids, mapping = build_database.buildDatabase(frames, output_dir=tmp_path, descriptor_type="frame")
    return tmp_path, frames, index, frame_ids, mapping


def test_database_holds_one_exact_vector_per_frame(frame_database):
    directory, _, index, frame_ids, mapping = frame_database

    assert index.ntotal == len(KINDS)
    assert mapping == [0, 1, 2, 3]
    metadata = json.loads((directory / "database_meta.json").read_text())
    assert metadata == {"descriptor_type": "frame", "index_type": "flat", "thumb_size": 8}


@pytest.mark.parametrize("chunk", [(48, 36), (24, 18)])
def test_each_chunk_gets_the_frame_that_looks_like_it(frame_database, chunk):
    """One database serves any chunk size: a target assembled from shrunken
    source frames is reproduced exactly."""
    directory, frames, index, frame_ids, mapping = frame_database
    chunk_width, chunk_height = chunk
    tiles = [cv2.resize(_shapeFrame(kind), chunk, interpolation=cv2.INTER_AREA) for kind in KINDS]
    target = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite(str(directory / "target.png"), target)

    stitch.processTargetImage(directory / "target.png", index, frame_ids, mapping, str(frames), 1, directory,
                              chunk_width=chunk_width, chunk_height=chunk_height,
                              descriptor_type="frame", thumb_size=8)

    np.testing.assert_array_equal(cv2.imread(str(directory / "quilted_frame0001.png")), target)


class TestResolveQueryConfig:
    def test_uses_what_the_database_was_built_with(self, frame_database):
        directory = frame_database[0]
        config = stitch.resolveQueryConfig(directory, {"QUILT_CHUNK_WIDTH": "48"})
        assert config == {"descriptor_type": "frame", "thumb_size": 8, "chunk_width": 48, "chunk_height": 72}

    def test_rejects_a_contradicting_environment_variable(self, frame_database):
        with pytest.raises(ValueError, match="contradicts the database"):
            stitch.resolveQueryConfig(frame_database[0], {"QUILT_DESCRIPTOR_TYPE": "sift"})

    def test_database_without_metadata_falls_back_to_defaults(self, tmp_path):
        config = stitch.resolveQueryConfig(tmp_path, {})
        assert config == {"descriptor_type": "sift", "chunk_width": 96, "chunk_height": 72, "thumb_size": 4}


def test_chunk_size_that_does_not_divide_the_image_is_cropped(tmp_path):
    cv2.imwrite(str(tmp_path / "frame.png"), np.full((50, 50, 3), 90, dtype=np.uint8))

    quilted = stitch.quiltImage([(96, 48, "frame.png", 1)], str(tmp_path), (72, 100, 3), 96, 72)

    np.testing.assert_array_equal(quilted[48:, 96:], np.full((24, 4, 3), 90, dtype=np.uint8))


class TestParallelFailuresAreReported:
    """Both of these previously hung forever instead of raising."""

    def test_missing_database_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="build_database"):
            stitch.processTargetImagesParallel(tmp_path, tmp_path / "missing.bin", tmp_path / "ids.npy",
                                               tmp_path / "map.npy", tmp_path, tmp_path / "out")

    def test_worker_that_cannot_start(self, tmp_path):
        cv2.imwrite(str(tmp_path / "target.png"), _shapeFrame("top"))
        for name in ("index.bin", "ids.npy", "map.npy"):
            (tmp_path / name).write_bytes(b"not a database")

        with pytest.raises(Exception, match="process pool"):
            stitch.processTargetImagesParallel(tmp_path, tmp_path / "index.bin", tmp_path / "ids.npy",
                                               tmp_path / "map.npy", tmp_path, tmp_path / "out", num_workers=2)


def test_frame_is_the_default_descriptor_type(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    cv2.imwrite(str(frames / "top.png"), _shapeFrame("top"))

    build_database.buildDatabase(frames, output_dir=tmp_path)

    assert stitch.resolveQueryConfig(tmp_path, {})["descriptor_type"] == "frame"
