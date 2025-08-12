import numpy as np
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

