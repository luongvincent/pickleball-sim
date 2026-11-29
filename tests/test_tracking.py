"""Tracker checks: the pixel->meter math, and end-to-end on the synthetic video."""
import numpy as np

from tracking import make_synthetic
from tracking.track import pixel_to_world, track_video
import config as cfg


def test_pixel_to_world_handles_tilted_camera():
    """Camera rolled 30 deg: the clicked stick defines the axes, so world coords come out right."""
    a = np.radians(30)
    ex = np.array([np.cos(a), -np.sin(a)])  # world +x in the image (v points down)
    up = np.array([-np.sin(a), -np.cos(a)]) # world +y in the image
    p0, px_per_m = np.array([100.0, 500.0]), 250.0
    clicks = [p0, p0 + 2.0 * px_per_m * ex]  # a 2 m stick
    world = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.2], [-0.3, 0.4]])
    pixels = p0 + px_per_m * (world[:, :1] * ex + world[:, 1:] * up)
    assert np.allclose(pixel_to_world(pixels, clicks, known_length=2.0), world, atol=1e-9)


def test_tracker_recovers_synthetic_trajectory(tmp_path):
    video = str(tmp_path / "synthetic.mp4")
    # perspective=1: this tests the tracker itself, not the deliberate perspective error
    truth = make_synthetic.make(video, str(tmp_path / "truth.csv"), perspective=1.0)
    rows, _, fps = track_video(video, make_synthetic.stick_clicks(), known_length=1.0)

    assert fps == cfg.SYNTH_FPS
    assert len(rows) == len(truth)  # ball found in every frame
    frame = np.rint(rows[:, 0] * fps).astype(int)
    rmse = np.sqrt(np.mean((rows[:, 1:] - truth[frame, 1:]) ** 2))
    # 1 px = 3.3 mm at this scale; blob centroids are sub-pixel even with noise + mp4 compression.
    assert rmse < 2e-3, f"RMSE {rmse * 1000:.2f} mm"
