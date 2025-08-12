import numpy as np
import math
import csv
import cv2

def render_stroke(stroke, W, H, out_png, thickness=1):
    """
    render stroke to image
    """
    canvas = np.full((H,W,3), 255, np.uint8)
    for i in range(1, len(stroke)):
        x0, y0 = stroke[i-1]
        x1, y1 = stroke[i]
        cv2.line(canvas, (int(x0), int(y0)), (int(x1), int(y1)), 
                 (0,0,0), thickness, lineType=cv2.LINE_AA)
    cv2.imwrite(out_png, canvas)
    return canvas

def render_contours(paths, W, H, out_png):
    """
    render multiple contours with different colors for debugging
    """
    canvas = np.full((H,W,3), 255, np.uint8)
    colors = [(255,0,0), (0,255,0), (0,0,255), (255,255,0), (255,0,255), (0,255,255)]
    for i, path in enumerate(paths[:10]):
        color = colors[i % len(colors)]
        pts = path.reshape((-1,1,2)).astype(np.int32)
        cv2.polylines(canvas, [pts], False, color, 1)
    cv2.imwrite(out_png, canvas)

    return canvas

def save_csv(stroke, out_csv):
    """
    save stroke to a csv
    """
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y"])

        for x, y in stroke:
            w.writerow([int(round(x)), int(round(y))])

def save_svg(stroke, W, H, out_svg):
    """
    save stroke as svg
    """
    if len(stroke) == 0:
        return
    cmds = [f"M {stroke[0,0]:.2f} {stroke[0,1]:.2f}"]
    cmds.extend([f"L {x:.2f} {y:.2f}" for x, y in stroke[1:]])
    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" version="1.1">
  <path d="{' '.join(cmds)}" fill="none" stroke="black" stroke-width="1"/>
</svg>"""
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(svg)


def dedupe_consecutive(stroke: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    if stroke.size == 0:
        return stroke
    diffs = np.diff(stroke, axis=0)
    keep = np.hypot(diffs[:,0], diffs[:,1]) > eps
    # always keep the first point
    out = [stroke[0]]
    out.extend(stroke[1:][keep])
    return np.asarray(out, dtype=stroke.dtype)

def merge_same_gradient(points: np.ndarray, angle_eps_deg: float = 0.5, len_eps: float = 1e-9) -> np.ndarray:
    if points.shape[0] <= 2:
        return points.copy()

    # convert angle tolerance to a sin threshold (robust with small angles)
    sin_thresh = math.sin(math.radians(angle_eps_deg))

    keep = [0]  # always keep the first point
    for i in range(1, points.shape[0] - 1):
        p0, p1, p2 = points[i-1], points[i], points[i+1]
        v1 = p1 - p0
        v2 = p2 - p1

        n1 = np.hypot(v1[0], v1[1])
        n2 = np.hypot(v2[0], v2[1])

        # if any segment is tiny, keep the middle point to avoid collapsing noise aggressively
        if n1 < len_eps or n2 < len_eps:
            keep.append(i)
            continue

        # cross product magnitude ~ n1*n2*sin(theta); dot ~ n1*n2*cos(theta)
        cross = abs(v1[0]*v2[1] - v1[1]*v2[0])
        dot = v1[0]*v2[0] + v1[1]*v2[1]

        # same direction if angle ~ 0 AND dot >= 0 (prevents 180° folds)
        same_angle = (cross <= sin_thresh * (n1 * n2))
        same_direction = dot >= 0.0

        if same_angle and same_direction:
            # drop point i (merges the two segments)
            continue
        else:
            keep.append(i)

    keep.append(points.shape[0] - 1)  # always keep the last point
    return points[np.array(keep, dtype=np.int32)]
