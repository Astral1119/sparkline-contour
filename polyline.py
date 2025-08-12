#!/usr/bin/env python3
"""
Simplified single-line contour art.

Usage:
  Basic:
    python script.py image.jpg
    
  For anime/manga art:
    python script.py image.jpg --anime
    
  For photographs:
    python script.py image.jpg --photo
    
  For artistic photo style:
    python script.py image.jpg --art
    
  With debug output:
    python script.py image.jpg --debug
    
  Fine-tuning:
    python script.py image.jpg --canny-lo 20 --canny-hi 60 --smooth 5
"""

from __future__ import annotations
import argparse
import math
import os
import cv2
import numpy as np

from utils import render_stroke, render_contours, save_csv, save_svg, dedupe_consecutive, merge_same_gradient

def chaikin(P: np.ndarray, iters: int = 1) -> np.ndarray:
    """
    a curve smoothing algorithm that subdivides the input points.
    https://observablehq.com/@pamacha/chaikins-algorithm
    """
    if iters == 0:
        return P

    def step(arr):
        arr_len = arr.shape[0]
        smooth = []
        for i in range(arr_len - 1):
            c = arr[i]
            n = arr[i + 1]
            smooth.append(0.75 * c + 0.25 * n)
            smooth.append(0.25 * c + 0.75 * n)
        return np.vstack([arr[0], np.array(smooth), arr[-1]])

    out = P
    for _ in range(iters):
        out = step(out)

    return out

def detect_edges(gray, canny_lo=30, canny_hi=100, preprocess='none'):
    """
    detect edges with optional preprocessing.
    preprocess: 'none', 'light', 'heavy'
    """
    img = gray.copy()
    
    # preprocessing (mainly for photos, not anime)
    # thanks chatgpt for generating the parameters lmao
    if preprocess == 'light':
        img = cv2.GaussianBlur(img, (3,3), 0)
    elif preprocess == 'heavy':
        img = cv2.bilateralFilter(img, 9, 50, 50)
        clahe = cv2.createCLAHE(2.0, (8,8))
        img = clahe.apply(img)
    
    edges = cv2.Canny(img, canny_lo, canny_hi)
    
    return edges

def extract_contours(edges, min_perimeter=10.0, simplify_ratio=0.0005):
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    paths = []

    for c in cnts:
        per = cv2.arcLength(c, True)

        # get rid of small contours
        if per < min_perimeter:
            continue

        # curvature-weighted epsilon
        # base epsilon shrinks as perimeter grows; also reacts to curvature
        # (more corners -> smaller epsilon)
        base = simplify_ratio * per / max(1.0, math.log1p(per))
        corners = max(1, len(c) // 25)  # crude proxy for curvature density
        eps = base / math.sqrt(corners)

        approx = cv2.approxPolyDP(c, eps, True)
        paths.append(approx[:, 0, :])

    # sort by perimeter (largest first)
    paths.sort(key=lambda p: -cv2.arcLength(p.reshape(-1,1,2), True))
    return paths

def stitch_paths_simple(paths):
    """
    stitch paths into a single stroke by nearest-neighbor
    """
    if not paths: 
        return np.zeros((0,2), np.float32)
    
    def dist(a, b):
        return math.hypot(a[0]-b[0], a[1]-b[1])
    
    # start with first path
    used = [False] * len(paths)
    used[0] = True
    stroke = list(paths[0])
    current = stroke[-1]
    
    # connect remaining paths
    for _ in range(1, len(paths)):
        best_idx = None
        best_reverse = False
        best_dist = float('inf')
        best_start = None
        
        # find nearest path endpoint
        for i, path in enumerate(paths):
            if used[i]:
                continue
            
            # check both orientations
            d_to_start = dist(current, path[0])
            d_to_end = dist(current, path[-1])
            
            if d_to_start < best_dist:
                best_idx = i
                best_reverse = False
                best_dist = d_to_start
            
            if d_to_end < best_dist:
                best_idx = i
                best_reverse = True
                best_dist = d_to_end
        
        if best_idx is None:
            break
            
        # add the path
        next_path = paths[best_idx]
        if best_reverse:
            next_path = next_path[::-1]
        stroke.extend(next_path)
        
        used[best_idx] = True
        current = stroke[-1]
    
    return np.array(stroke, np.float32)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Simplified single-line contour art.")
    ap.add_argument("image", type=str)
    ap.add_argument("--out", type=str, default="out.png")
    ap.add_argument("--csv", type=str, default="out.csv")
    ap.add_argument("--svg", type=str, default=None)
    ap.add_argument("--width", type=int, default=1000)
    ap.add_argument("--debug", action="store_true", help="Save debug images")
    ap.add_argument("--debug-dir", type=str, default="debug")
    
    # presets
    ap.add_argument("--anime", action="store_true", help="Optimized for anime/manga")
    ap.add_argument("--photo", action="store_true", help="Optimized for photographs")
    ap.add_argument("--art", action="store_true", help="Artistic style for photos")
    
    # edge detection
    ap.add_argument("--canny-lo", type=int, default=30)
    ap.add_argument("--canny-hi", type=int, default=100)
    ap.add_argument("--preprocess", type=str, default="none", 
                   choices=["none", "light", "heavy"])
    
    # contours
    ap.add_argument("--min-perimeter", type=float, default=10.0)
    ap.add_argument("--simplify", type=float, default=0.002, 
                   help="Contour simplification ratio")
    
    # smoothing
    ap.add_argument("--smooth", type=int, default=3, help="Chaikin smoothing iterations")
    
    args = ap.parse_args()
    
    # apply presets
    if args.anime:
        args.canny_lo = 20
        args.canny_hi = 80
        args.preprocess = "none"
        args.min_perimeter = 8
        args.simplify = 0.001
        args.smooth = 4
        
    elif args.photo:
        args.canny_lo = 35
        args.canny_hi = 110
        args.preprocess = "light"  
        args.min_perimeter = 6
        args.simplify = 0.005
        args.smooth = 2
        
    elif args.art:
        args.preprocess = "light"
        args.min_perimeter = 12
        args.simplify = 0.002
        args.smooth = 3
    
    # create debug directory if needed
    if args.debug:
        os.makedirs(args.debug_dir, exist_ok=True)
        print(f"Debug images will be saved to: {args.debug_dir}/")
    
    # load and resize image
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")
    
    # convert to grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    H0, W0 = gray.shape
    if args.width and args.width != W0:
        scale = args.width / float(W0)
        gray = cv2.resize(gray, (args.width, int(round(H0*scale))), 
                         interpolation=cv2.INTER_AREA)
    H, W = gray.shape
    
    if args.debug:
        cv2.imwrite(f"{args.debug_dir}/01_input.png", gray)
    
    # step 1: Edge detection
    print("Step 1: Detecting edges...")
    edges = detect_edges(gray,
                        canny_lo=args.canny_lo, canny_hi=args.canny_hi,
                        preprocess=args.preprocess)
    if args.debug:
        cv2.imwrite(f"{args.debug_dir}/02_edges.png", edges)
    
    # step 2: extract contours
    print("Step 2: Extracting contours...")
    paths = extract_contours(edges, min_perimeter=args.min_perimeter, 
                            simplify_ratio=args.simplify)
    if not paths:
        raise SystemExit("No contours found. Try adjusting edge detection parameters.")
    print(f"  Found {len(paths)} contours")
    
    if args.debug:
        render_contours(paths, W, H, f"{args.debug_dir}/03_contours.png")
    
    # step 3: stitch into single path
    print("Step 3: Stitching paths...")
    stroke = stitch_paths_simple(paths)
    print(f"  Initial stroke: {len(stroke)} points")
    
    if args.debug:
        render_stroke(stroke, W, H, f"{args.debug_dir}/04_stitched.png")
    
    # step 4: smooth
    if args.smooth > 0:
        print(f"Step 4: Smoothing ({args.smooth} iterations)...")
        stroke = chaikin(stroke, iters=args.smooth)
        print(f"  After smoothing: {len(stroke)} points")
        
        if args.debug:
            render_stroke(stroke, W, H, f"{args.debug_dir}/05_final.png")

    stroke = [ ( round(p[0]), round(p[1]) ) for p in stroke ]
    stroke = dedupe_consecutive(np.array(stroke, np.float32), eps=1e-6)
    stroke = merge_same_gradient(stroke)
    
    # save outputs
    print("\nSaving outputs...")
    render_stroke(stroke, W, H, args.out)
    save_csv(stroke, args.csv)
    if args.svg:
        save_svg(stroke, W, H, args.svg)
    
    print(f"Points: {len(stroke)}")
    print(f"Output: {args.out}")
    print(f"CSV: {args.csv}")

    if args.svg:
        print(f"SVG: {args.svg}")

if __name__ == "__main__":
    main()
