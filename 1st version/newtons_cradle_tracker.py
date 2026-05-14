"""
Newton's Cradle Ball Tracker
============================
Analyzes a MOV/MP4 video of a Newton's cradle experiment.

Detects and tracks 5 silver balls against a brown cardboard background,
computes positions, velocities, kinetic + potential energies, and plots
total mechanical energy over time.

Usage
-----
python newtons_cradle_tracker.py --video path/to/video.mov \
    [--ball_mass 0.066]         # kg per ball (default 66 g, standard steel cradle)
    [--string_length 0.18]      # m (pivot-to-center, default 18 cm)
    [--calib_diameter_px 0]     # px; if 0, auto-estimated from first frame
    [--ball_diameter_m 0.025]   # m (default 25 mm, standard cradle ball)
    [--skip_frames 1]           # process every N-th frame (1 = all)
    [--preview]                 # show live preview window
    [--output_dir results]      # folder for CSV + plots

Dependencies
------------
pip install opencv-python-headless numpy scipy matplotlib pandas tqdm
"""

import argparse
import csv
import os
import sys
import warnings
from collections import deque
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")          # headless; change to "TkAgg" for GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from tqdm import tqdm

# ── Physical constants ────────────────────────────────────────────────────────
G = 9.81   # m/s²

# ── Colour detection parameters (tuned for silver balls on brown cardboard) ──
# Silver balls appear as bright, high-value, low-saturation regions.
# We work in HSV and also in greyscale.
SILVER_LOW_V  = 160   # min V in HSV
SILVER_HIGH_S = 60    # max S in HSV (low saturation = grey/silver)

# Brown background hue range (HSV)  — used to build a BACKGROUND mask and
# subtract it, leaving only bright metallic objects.
BROWN_H_LOW  = 10
BROWN_H_HIGH = 25


# ─────────────────────────────────────────────────────────────────────────────
# 1. DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def build_ball_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Returns a binary mask isolating silver/metallic balls.

    Strategy:
      1. Convert to HSV.
      2. Keep pixels with HIGH value (bright) AND LOW saturation (grey/silver).
      3. Morphological clean-up.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Silver: bright & unsaturated
    mask_silver = cv2.inRange(
        hsv,
        np.array([0,   0,   SILVER_LOW_V]),
        np.array([180, SILVER_HIGH_S, 255])
    )
    # Remove the chrome frame (also bright & unsaturated but thin & rectangular)
    # — handled later by shape filtering on contours.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask_silver, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask = cv2.morphologyEx(mask,        cv2.MORPH_CLOSE, kernel, iterations=3)
    return mask


def detect_balls_hough(frame_bgr: np.ndarray,
                       expected_radius_px: int,
                       mask: np.ndarray | None = None) -> list[tuple[int, int, int]]:
    """
    Detect circles using Hough transform.
    Returns list of (cx, cy, r).
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if mask is not None:
        gray = cv2.bitwise_and(gray, gray, mask=mask)
    # Blur to reduce noise from reflections
    gray = cv2.GaussianBlur(gray, (9, 9), 2)

    r_min = max(5, int(expected_radius_px * 0.6))
    r_max = int(expected_radius_px * 1.5)

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(expected_radius_px * 1.8),   # balls nearly touching
        param1=80,
        param2=25,
        minRadius=r_min,
        maxRadius=r_max,
    )
    if circles is None:
        return []
    circles = np.round(circles[0]).astype(int)
    return [(c[0], c[1], c[2]) for c in circles]


def detect_balls_contour(frame_bgr: np.ndarray,
                         mask: np.ndarray,
                         expected_radius_px: int) -> list[tuple[int, int, int]]:
    """
    Fallback: find circles via contour analysis on the silver mask.
    Returns list of (cx, cy, r).
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    balls = []
    area_min = np.pi * (expected_radius_px * 0.5) ** 2
    area_max = np.pi * (expected_radius_px * 1.6) ** 2

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (area_min < area < area_max):
            continue
        # Circularity filter
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity < 0.55:   # relaxed for motion-blurred frames
            continue
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        balls.append((int(cx), int(cy), int(r)))
    return balls


def detect_balls(frame_bgr: np.ndarray,
                 expected_radius_px: int) -> list[tuple[int, int, int]]:
    """
    Combined detector: try Hough first; fall back to contour method.
    Returns up to 5 (cx, cy, r) tuples sorted left-to-right.
    """
    mask = build_ball_mask(frame_bgr)
    circles = detect_balls_hough(frame_bgr, expected_radius_px, mask)

    if len(circles) < 3:   # Hough struggled — use contour fallback
        circles = detect_balls_contour(frame_bgr, mask, expected_radius_px)

    if not circles:
        return []

    # Keep best 5 by circularity / size proximity to expected
    circles = sorted(circles, key=lambda c: abs(c[2] - expected_radius_px))[:5]
    # Sort left to right
    circles = sorted(circles, key=lambda c: c[0])
    return circles


# ─────────────────────────────────────────────────────────────────────────────
# 2. CALIBRATION — pixels → metres
# ─────────────────────────────────────────────────────────────────────────────

def estimate_scale(circles: list[tuple[int, int, int]],
                   ball_diameter_m: float) -> float:
    """
    Returns metres-per-pixel using the median detected radius.
    """
    if not circles:
        raise ValueError("No circles detected for calibration.")
    radii = [c[2] for c in circles]
    median_r_px = float(np.median(radii))
    return (ball_diameter_m / 2.0) / median_r_px   # m/px


# ─────────────────────────────────────────────────────────────────────────────
# 3. TRACKING — assign detections to 5 persistent tracks
# ─────────────────────────────────────────────────────────────────────────────

class BallTracker:
    """
    Maintains 5 persistent ball tracks sorted by x-position.
    Uses nearest-neighbour assignment with a max-distance gate.
    Fills missing detections by linear interpolation of last known positions.
    """

    def __init__(self, n_balls: int = 5):
        self.n = n_balls
        self.positions: list[deque] = [deque() for _ in range(n_balls)]
        self.frame_ids: list[deque] = [deque() for _ in range(n_balls)]
        self._last_known: list[tuple[float, float] | None] = [None] * n_balls

    def update(self, frame_id: int,
               detections: list[tuple[int, int, int]],
               max_dist_px: float = 80.0):
        """
        Assign detections to tracks.
        detections: list of (cx, cy, r) sorted left-to-right.
        """
        if not detections:
            # Carry forward last known positions (gap — will be interpolated)
            return

        dets_xy = np.array([(d[0], d[1]) for d in detections], dtype=float)

        if all(p is None for p in self._last_known):
            # First frame: assign by x-order
            n_assign = min(len(dets_xy), self.n)
            for i in range(n_assign):
                self._last_known[i] = (dets_xy[i, 0], dets_xy[i, 1])
                self.positions[i].append((dets_xy[i, 0], dets_xy[i, 1]))
                self.frame_ids[i].append(frame_id)
            return

        # Build cost matrix: track × detection
        known = [p for p in self._last_known if p is not None]
        known_idx = [i for i, p in enumerate(self._last_known) if p is not None]

        if not known:
            return

        cost = np.full((self.n, len(dets_xy)), np.inf)
        for ti, ki in enumerate(known_idx):
            for di, dxy in enumerate(dets_xy):
                dist = np.hypot(dxy[0] - known[ti][0], dxy[1] - known[ti][1])
                cost[ki, di] = dist

        # Greedy assignment (works well for ≤5 balls)
        assigned_tracks = set()
        assigned_dets   = set()
        pairs = []
        flat_idx = np.argsort(cost.ravel())
        for idx in flat_idx:
            ti, di = divmod(int(idx), len(dets_xy))
            if ti in assigned_tracks or di in assigned_dets:
                continue
            if cost[ti, di] > max_dist_px:
                break
            pairs.append((ti, di))
            assigned_tracks.add(ti)
            assigned_dets.add(di)

        for ti, di in pairs:
            xy = (float(dets_xy[di, 0]), float(dets_xy[di, 1]))
            self._last_known[ti] = xy
            self.positions[ti].append(xy)
            self.frame_ids[ti].append(frame_id)

    def get_dataframe(self, fps: float, scale: float,
                      string_length_m: float) -> pd.DataFrame:
        """
        Returns a tidy DataFrame with columns:
        frame, time, ball, x_px, y_px, x_m, y_m, vx, vy, speed, KE, PE, E
        """
        rows = []
        for ball_id in range(self.n):
            fids = list(self.frame_ids[ball_id])
            pos  = list(self.positions[ball_id])
            if not fids:
                continue
            for f, (xp, yp) in zip(fids, pos):
                rows.append({
                    "frame": f,
                    "ball":  ball_id,
                    "x_px":  xp,
                    "y_px":  yp,
                })

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows).sort_values(["frame", "ball"]).reset_index(drop=True)
        df["time"] = df["frame"] / fps

        # Pixel → metres (x horizontal; y vertical, positive up)
        # We need a pivot_y reference. Use the first-frame y of each ball as
        # the equilibrium (hanging rest) position.
        eq_y = {}
        first_frame = df["frame"].min()
        for b in range(self.n):
            sub = df[(df["ball"] == b) & (df["frame"] == first_frame)]
            if not sub.empty:
                eq_y[b] = float(sub["y_px"].iloc[0])
            else:
                eq_y[b] = float(df[df["ball"] == b]["y_px"].mean())

        df["x_m"] = df["x_px"] * scale
        # Height above equilibrium: in image coords, y increases downward,
        # so a displaced ball has SMALLER y_px → y_m > 0
        df["h_m"] = df.apply(lambda r: (eq_y[r["ball"]] - r["y_px"]) * scale, axis=1)

        # ── Velocities via Savitzky-Golay differentiation ────────────────────
        vx_list = np.zeros(len(df))
        vy_list = np.zeros(len(df))

        for b in range(self.n):
            mask_b = df["ball"] == b
            idx    = df.index[mask_b]
            if len(idx) < 7:
                continue
            t_b  = df.loc[idx, "time"].values
            x_b  = df.loc[idx, "x_m"].values
            h_b  = df.loc[idx, "h_m"].values

            # Need uniform time grid for SavGol; resample if frames were skipped
            dt   = np.diff(t_b)
            win  = min(21, len(t_b) if len(t_b) % 2 == 1 else len(t_b) - 1)
            win  = max(win, 5) if win >= 5 else 5
            if win % 2 == 0:
                win -= 1
            try:
                vx_b = savgol_filter(x_b, window_length=win, polyorder=3, deriv=1, delta=float(np.mean(dt)))
                vy_b = savgol_filter(h_b, window_length=win, polyorder=3, deriv=1, delta=float(np.mean(dt)))
            except Exception:
                vx_b = np.gradient(x_b, t_b)
                vy_b = np.gradient(h_b, t_b)

            vx_list[idx] = vx_b
            vy_list[idx] = vy_b

        df["vx"]    = vx_list
        df["vy"]    = vy_list
        df["speed"] = np.sqrt(df["vx"]**2 + df["vy"]**2)

        # ── Energies ─────────────────────────────────────────────────────────
        # We don't know mass exactly. Use BALL_MASS_KG from config (passed in).
        # KE = ½ m v²,  PE = m g h
        # Returned values are in Joules (per ball).
        # Mass is attached later in the calling code via df["mass"].
        df["KE"] = 0.5 * df.get("mass", 1.0) * df["speed"]**2
        df["PE"] = df.get("mass", 1.0) * G * df["h_m"].clip(lower=0)
        df["E"]  = df["KE"] + df["PE"]

        return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. MAIN PROCESSING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def process_video(video_path: str,
                  ball_mass: float,
                  string_length: float,
                  ball_diameter_m: float,
                  calib_diameter_px: int,
                  skip_frames: int,
                  preview: bool,
                  output_dir: str) -> pd.DataFrame:

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {video_path}")

    fps        = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[INFO] Video: {width}×{height} @ {fps:.1f} fps, {total_frames} frames")
    print(f"[INFO] Duration: {total_frames/fps:.1f} s")

    # ── Estimate ball radius in pixels from first frame ──────────────────────
    # Read the first few frames to get a stable detection for calibration.
    calib_circles = []
    for _ in range(min(30, total_frames)):
        ret, frame = cap.read()
        if not ret:
            break
        # Rough initial radius: assume ~5 balls span ~40% of frame width
        rough_r = int(width * 0.04)
        circles = detect_balls(frame, rough_r)
        if len(circles) >= 4:
            calib_circles = circles
            break

    if calib_diameter_px > 0:
        expected_radius_px = calib_diameter_px // 2
    elif calib_circles:
        expected_radius_px = int(np.median([c[2] for c in calib_circles]))
    else:
        expected_radius_px = int(width * 0.04)
        warnings.warn("Could not auto-detect balls in first frames; using rough radius estimate.")

    print(f"[INFO] Expected ball radius: {expected_radius_px} px")

    scale = (ball_diameter_m / 2.0) / expected_radius_px   # m/px
    print(f"[INFO] Scale: {scale*1000:.3f} mm/px  ({1/scale:.1f} px/m)")

    # ── Reset to beginning ────────────────────────────────────────────────────
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    tracker  = BallTracker(n_balls=5)
    frame_id = 0

    pbar = tqdm(total=total_frames // skip_frames, desc="Processing frames", unit="fr")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % skip_frames == 0:
            circles = detect_balls(frame, expected_radius_px)
            tracker.update(frame_id, circles, max_dist_px=expected_radius_px * 2.5)

            if preview:
                vis = frame.copy()
                for (cx, cy, r) in circles:
                    cv2.circle(vis, (cx, cy), r,     (0, 255, 0), 2)
                    cv2.circle(vis, (cx, cy), 3,     (0, 0, 255), -1)
                cv2.imshow("Newton's Cradle Tracker", cv2.resize(vis, (1280, 720)))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            pbar.update(1)

        frame_id += 1

    pbar.close()
    cap.release()
    if preview:
        cv2.destroyAllWindows()

    # ── Build DataFrame ───────────────────────────────────────────────────────
    df = tracker.get_dataframe(fps / skip_frames, scale, string_length)
    if df.empty:
        sys.exit("[ERROR] No ball tracks built. Check detection parameters.")

    # Apply mass
    df["mass"] = ball_mass
    df["KE"]   = 0.5 * ball_mass * df["speed"]**2
    df["PE"]   = ball_mass * G * df["h_m"].clip(lower=0)
    df["E"]    = df["KE"] + df["PE"]

    return df, fps, scale


# ─────────────────────────────────────────────────────────────────────────────
# 5. EXPORT & PLOTS
# ─────────────────────────────────────────────────────────────────────────────

BALL_COLORS = ["#E63946", "#457B9D", "#2A9D8F", "#E9C46A", "#F4A261"]
BALL_LABELS = ["Ball 1 (leftmost)", "Ball 2", "Ball 3", "Ball 4", "Ball 5 (rightmost)"]


def save_csv(df: pd.DataFrame, output_dir: str):
    path = Path(output_dir) / "ball_tracking.csv"
    df.to_csv(path, index=False, float_format="%.6f")
    print(f"[SAVED] {path}")


def plot_positions(df: pd.DataFrame, output_dir: str):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for b in range(5):
        sub = df[df["ball"] == b]
        if sub.empty:
            continue
        axes[0].plot(sub["time"], sub["x_m"] * 100,
                     color=BALL_COLORS[b], lw=1.2, alpha=0.85,
                     label=BALL_LABELS[b])
        axes[1].plot(sub["time"], sub["h_m"] * 100,
                     color=BALL_COLORS[b], lw=1.2, alpha=0.85)

    axes[0].set_ylabel("Horizontal position x (cm)", fontsize=11)
    axes[1].set_ylabel("Height above rest h (cm)", fontsize=11)
    axes[1].set_xlabel("Time (s)", fontsize=11)
    axes[0].set_title("Ball Positions over Time", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path = Path(output_dir) / "positions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[SAVED] {path}")


def plot_velocities(df: pd.DataFrame, output_dir: str):
    fig, ax = plt.subplots(figsize=(14, 5))
    for b in range(5):
        sub = df[df["ball"] == b]
        if sub.empty:
            continue
        ax.plot(sub["time"], sub["speed"],
                color=BALL_COLORS[b], lw=1.2, alpha=0.85,
                label=BALL_LABELS[b])
    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_ylabel("Speed (m/s)", fontsize=11)
    ax.set_title("Ball Speeds over Time", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(output_dir) / "velocities.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[SAVED] {path}")


def plot_energies(df: pd.DataFrame, output_dir: str):
    """
    Two-panel figure:
      Top: KE, PE, E per ball (stacked lines)
      Bottom: TOTAL mechanical energy over time (the key physics plot)
    """
    # Per-ball energies
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    for b in range(5):
        sub = df[df["ball"] == b].copy()
        if sub.empty:
            continue
        axes[0].plot(sub["time"], sub["E"] * 1000,
                     color=BALL_COLORS[b], lw=1.5, alpha=0.8,
                     label=BALL_LABELS[b])

    axes[0].set_ylabel("Mechanical energy per ball (mJ)", fontsize=11)
    axes[0].set_title("Per-Ball Mechanical Energy  (KE + PE)", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    # Total energy
    total = (
        df.groupby("frame")[["KE", "PE", "E", "time"]]
        .agg({"KE": "sum", "PE": "sum", "E": "sum", "time": "first"})
        .reset_index()
    )

    axes[1].fill_between(total["time"], total["KE"] * 1000, alpha=0.35,
                         color="#457B9D", label="Total KE")
    axes[1].fill_between(total["time"], total["PE"] * 1000, alpha=0.35,
                         color="#E9C46A", label="Total PE")
    axes[1].plot(total["time"], total["E"] * 1000,
                 color="#E63946", lw=2.2, label="Total E (KE+PE)", zorder=5)

    # Smooth total energy trend
    if len(total) > 30:
        win = min(61, len(total) if len(total) % 2 == 1 else len(total) - 1)
        if win >= 5:
            E_smooth = savgol_filter(total["E"].values * 1000, win, 3)
            axes[1].plot(total["time"], E_smooth,
                         color="black", lw=1.5, ls="--", alpha=0.6,
                         label="E (smoothed trend)")

    axes[1].set_xlabel("Time (s)", fontsize=11)
    axes[1].set_ylabel("Total mechanical energy (mJ)", fontsize=11)
    axes[1].set_title("Total Mechanical Energy over Time  ← key physics plot",
                      fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    path = Path(output_dir) / "energies.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[SAVED] {path}")
    return total


def plot_energy_decay(total: pd.DataFrame, output_dir: str):
    """
    Fit exponential decay to total energy envelope (energy loss = damping).
    E(t) = E0 * exp(-γ t)
    """
    from scipy.optimize import curve_fit

    def exp_decay(t, E0, gamma):
        return E0 * np.exp(-gamma * t)

    t = total["time"].values
    E = total["E"].values * 1000  # mJ

    try:
        popt, _ = curve_fit(exp_decay, t, E, p0=[E.max(), 0.01],
                            bounds=([0, 0], [np.inf, 10]))
        E0_fit, gamma_fit = popt
        tau = 1.0 / gamma_fit
        print(f"[FIT] Energy decay: E0 = {E0_fit:.2f} mJ, γ = {gamma_fit:.4f} s⁻¹, τ = {tau:.1f} s")
    except Exception as e:
        print(f"[WARN] Exponential fit failed: {e}")
        E0_fit, gamma_fit, tau = None, None, None

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(t, E, color="#457B9D", lw=1.5, alpha=0.7, label="Total E (measured)")
    if E0_fit is not None:
        t_fine = np.linspace(t.min(), t.max(), 2000)
        ax.plot(t_fine, exp_decay(t_fine, E0_fit, gamma_fit),
                color="#E63946", lw=2, ls="--",
                label=rf"Fit: $E_0 e^{{-\gamma t}}$,  $\gamma$={gamma_fit:.4f} s⁻¹,  $\tau$={tau:.1f} s")

    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_ylabel("Total mechanical energy (mJ)", fontsize=11)
    ax.set_title("Energy Dissipation — Exponential Fit", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(output_dir) / "energy_decay.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[SAVED] {path}")


def generate_summary_report(df: pd.DataFrame,
                             total: pd.DataFrame,
                             fps: float,
                             scale: float,
                             ball_mass: float,
                             ball_diameter_m: float,
                             string_length: float,
                             output_dir: str):
    """
    Writes a human-readable summary .txt report.
    """
    path = Path(output_dir) / "summary.txt"
    lines = [
        "=" * 60,
        "NEWTON'S CRADLE — TRACKING ANALYSIS REPORT",
        "=" * 60,
        "",
        f"  Video FPS          : {fps:.2f}",
        f"  Scale              : {scale*1000:.4f} mm/px",
        f"  Ball diameter      : {ball_diameter_m*1000:.1f} mm",
        f"  String length      : {string_length*100:.1f} cm",
        f"  Ball mass          : {ball_mass*1000:.1f} g",
        f"  Total frames proc. : {df['frame'].nunique()}",
        f"  Duration           : {df['time'].max():.2f} s",
        "",
        "-" * 60,
        "PER-BALL STATISTICS",
        "-" * 60,
    ]
    for b in range(5):
        sub = df[df["ball"] == b]
        if sub.empty:
            continue
        vmax = sub["speed"].max()
        emax = sub["E"].max() * 1000
        hmax = sub["h_m"].max() * 100
        lines += [
            f"  Ball {b+1}:  v_max = {vmax:.3f} m/s  |  E_max = {emax:.2f} mJ  |  h_max = {hmax:.1f} cm"
        ]

    e0   = total["E"].iloc[:10].mean() * 1000
    efin = total["E"].iloc[-10:].mean() * 1000
    lines += [
        "",
        "-" * 60,
        "TOTAL ENERGY",
        "-" * 60,
        f"  Initial total E : {e0:.2f} mJ",
        f"  Final total E   : {efin:.2f} mJ",
        f"  Energy retained : {100*efin/e0:.1f} %" if e0 > 0 else "",
        "",
        "=" * 60,
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[SAVED] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Newton's Cradle Ball Tracker — OpenCV-based analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video",           required=True,  help="Path to input MOV/MP4 video")
    parser.add_argument("--ball_mass",       type=float, default=0.066,   help="Mass per ball (kg)")
    parser.add_argument("--string_length",   type=float, default=0.18,    help="String length pivot-to-centre (m)")
    parser.add_argument("--ball_diameter_m", type=float, default=0.025,   help="Ball diameter (m)")
    parser.add_argument("--calib_diameter_px", type=int, default=0,       help="Known ball diameter in px (0=auto)")
    parser.add_argument("--skip_frames",     type=int,   default=1,       help="Process every N-th frame")
    parser.add_argument("--preview",         action="store_true",         help="Show live preview window")
    parser.add_argument("--output_dir",      default="results",           help="Output directory for plots/CSV")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print("\n🎱 Newton's Cradle Tracker — starting…\n")

    df, fps, scale = process_video(
        video_path        = args.video,
        ball_mass         = args.ball_mass,
        string_length     = args.string_length,
        ball_diameter_m   = args.ball_diameter_m,
        calib_diameter_px = args.calib_diameter_px,
        skip_frames       = args.skip_frames,
        preview           = args.preview,
        output_dir        = args.output_dir,
    )

    print("\n[INFO] Generating outputs…")
    save_csv(df, args.output_dir)
    plot_positions(df, args.output_dir)
    plot_velocities(df, args.output_dir)
    total = plot_energies(df, args.output_dir)
    plot_energy_decay(total, args.output_dir)
    generate_summary_report(df, total, fps, scale,
                             args.ball_mass, args.ball_diameter_m,
                             args.string_length, args.output_dir)

    print(f"\n✅ Done! All results saved to: {args.output_dir}/\n")


if __name__ == "__main__":
    main()
