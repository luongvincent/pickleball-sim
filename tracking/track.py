"""Track a yellow ball in a fixed-camera video and export (t, x, y) in meters.

Pipeline per frame:
  1. BGR -> HSV. Hue separates "yellow" from everything else far better than RGB does,
     and is fairly stable when lighting brightness changes (that mostly moves V, not H).
  2. Threshold to a binary mask (config.TRACK_HSV_LOW/HIGH), then a 3x3 morphological "open"
     (erode then dilate) to delete isolated noise pixels.
  3. Take the largest yellow blob; its centroid (from image moments) is the ball center.
     Averaging over all blob pixels gives sub-pixel precision.
  4. Pixels -> meters from the two points you click on frame 1: both ends of a stick of known
     length lying on the court in the plane of the throw. The first click is the origin
     (and defines y = 0, the court surface), the line to the second click is the +x axis, and
     known_length / pixel_distance is the scale. Using the clicked line as the axis also
     corrects a slightly tilted camera.

Assumptions: a fixed camera looking straight at the throw plane (side-on), so one scale applies
everywhere. A ball thrown nearer to or farther from the camera than the stick appears
bigger/smaller and moves too fast/slow: that's a perspective error this doesn't correct.

Run from the repo root:
  python -m tracking.track VIDEO [--length 1.0] [--fps 240] [--clicks u0,v0,u1,v1]
Without --clicks, a window opens on frame 1: click the left stick end, then the right one.
Output: results/phase3_tracking/tracks/<video name>.csv (+ a .png plot).
"""
import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

import config as cfg


def detect(frame):
    """Ball center in pixels (u, v), or None if no yellow blob is big enough."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(cfg.TRACK_HSV_LOW), np.array(cfg.TRACK_HSV_HIGH))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    # shortcut: largest blob wins; if other yellow things are in frame (tennis balls, shirts),
    # pick the blob nearest the previous detection instead.
    blob = max(contours, key=cv2.contourArea)
    m = cv2.moments(blob)
    if m["m00"] < cfg.TRACK_MIN_AREA_PX:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def pixel_to_world(uv, clicks, known_length):
    """Map pixel coords (n, 2) to meters (n, 2) using the two clicked stick ends."""
    p0, p1 = np.asarray(clicks[0], float), np.asarray(clicks[1], float)
    ex = (p1 - p0) / np.linalg.norm(p1 - p0)  # +x direction in the image
    ey = np.array([ex[1], -ex[0]])            # +y (up) = ex rotated 90 deg (image v points down)
    scale = known_length / np.linalg.norm(p1 - p0)  # meters per pixel
    d = np.asarray(uv, float) - p0
    return scale * np.stack([d @ ex, d @ ey], axis=1)


def pick_clicks(frame):
    """Let the user click the two stick ends on the first frame."""
    win = "Click LEFT stick end, then RIGHT end (Esc to cancel)"
    view = frame.copy()
    pts = []

    def on_mouse(event, u, v, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((u, v))
            cv2.drawMarker(view, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)  # resizable, so big phone frames fit on screen
    cv2.setMouseCallback(win, on_mouse)
    while len(pts) < 2:
        cv2.imshow(win, view)
        if cv2.waitKey(20) == 27:
            raise SystemExit("cancelled")
    cv2.imshow(win, view)
    cv2.waitKey(400)
    cv2.destroyWindow(win)
    return pts


def track_video(path, clicks=None, known_length=1.0, fps=None):
    """Returns (rows, clicks, fps): rows is an (n, 3) array of t, x, y for frames with a detection."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"can't open video: {path}")
    fps = fps or cap.get(cv2.CAP_PROP_FPS)
    if not fps:
        raise SystemExit("video doesn't report a frame rate: pass the capture rate with --fps")
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"video has no frames: {path}")
    clicks = clicks or pick_clicks(frame)

    t_list, uv_list = [], []
    k = 0
    while ok:
        uv = detect(frame)
        if uv is not None:
            t_list.append(k / fps)
            uv_list.append(uv)
        ok, frame = cap.read()
        k += 1
    cap.release()
    if not uv_list:
        raise SystemExit("ball never detected: check the HSV range in config.py")
    xy = pixel_to_world(np.array(uv_list), clicks, known_length)
    return np.column_stack([t_list, xy]), clicks, fps


def save(rows, out_csv):
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    np.savetxt(out_csv, rows, delimiter=",", header="t,x,y", comments="", fmt="%.6f")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.5))
    a.plot(rows[:, 1], rows[:, 2], ".", ms=2)
    a.set_xlabel("x (m)"); a.set_ylabel("y (m)"); a.set_aspect("equal"); a.set_title("path")
    b.plot(rows[:, 0], rows[:, 1], ".", ms=2, label="x")
    b.plot(rows[:, 0], rows[:, 2], ".", ms=2, label="y")
    b.set_xlabel("t (s)"); b.set_ylabel("m"); b.legend(); b.set_title("position vs time")
    fig.tight_layout()
    fig.savefig(out_csv.replace(".csv", ".png"), dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--length", type=float, default=1.0, help="real distance between clicks (m)")
    ap.add_argument("--fps", type=float, default=None,
                    help="CAPTURE frame rate. Slow-mo files often report the playback rate (30) "
                         "instead of the capture rate (240): pass --fps 240 then.")
    ap.add_argument("--clicks", default=None, help="u0,v0,u1,v1 to skip clicking (reruns, tests)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    clicks = None
    if args.clicks:
        c = [float(s) for s in args.clicks.split(",")]
        clicks = [(c[0], c[1]), (c[2], c[3])]
    rows, clicks, fps = track_video(args.video, clicks, args.length, args.fps)
    if fps < 100:
        print(f"WARNING: fps = {fps:.0f}. If this is slow-mo, pass the capture rate with --fps.")
    out = args.out or os.path.join("results", "phase3_tracking", "tracks",
                                   os.path.splitext(os.path.basename(args.video))[0] + ".csv")
    save(rows, out)
    print(f"fps={fps:.1f}  detections={len(rows)}  "
          f"clicks={clicks[0][0]:.0f},{clicks[0][1]:.0f},{clicks[1][0]:.0f},{clicks[1][1]:.0f}")
    print(f"saved {out} and {out.replace('.csv', '.png')}")


if __name__ == "__main__":
    main()
