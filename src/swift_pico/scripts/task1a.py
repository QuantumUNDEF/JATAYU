#!/usr/bin/env python3


# Image processing pipeline to detect grid markers and classify survivors.
import argparse
import os
import cv2
import numpy as np

OUT_SIZE = 900
TARGET_IDS = {80, 85, 90, 95}

def get_aruco_corners(img):
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    
    # Handle older OpenCV versions
    try:
        params = cv2.aruco.DetectorParameters()
    except AttributeError:
        params = cv2.aruco.DetectorParameters_create()

    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, _ = detector.detectMarkers(img)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(img, aruco_dict, parameters=params)

    if ids is None:
        raise ValueError("No markers found in the image.")

    ids = ids.flatten()
    markers = {}
    
    for m_id, corner in zip(ids, corners):
        if m_id in TARGET_IDS:
            markers[m_id] = corner.reshape(4, 2).astype(np.float32)

    missing = TARGET_IDS - set(markers.keys())
    if missing:
        raise ValueError(f"Missing markers: {missing}")

    return markers

def warp_arena(img, markers):
    centers = [np.mean(pts, axis=0) for pts in markers.values()]
    arena_center = np.mean(centers, axis=0)

    inner_corners = []
    for m_id, pts in markers.items():
        # Grab the corner pointing toward the middle
        dist = np.linalg.norm(pts - arena_center, axis=1)
        inner_corners.append(pts[np.argmin(dist)])

    pts = np.array(inner_corners, dtype=np.float32)

    # Sort corners: TL, TR, BR, BL
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts[:, 0] + pts[:, 1]
    diff = pts[:, 1] - pts[:, 0]

    rect[0] = pts[np.argmin(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[2] = pts[np.argmax(s)]
    rect[3] = pts[np.argmax(diff)]

    dst = np.array([
        [0, 0],
        [OUT_SIZE - 1, 0],
        [OUT_SIZE - 1, OUT_SIZE - 1],
        [0, OUT_SIZE - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(rect, dst) 
    return cv2.warpPerspective(img, matrix, (OUT_SIZE, OUT_SIZE))
def detect_critical_survivors(img):
    markers = get_aruco_corners(img)
    arena = warp_arena(img,markers)
    hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)

    red_lower = [np.array([0, 120, 100]), np.array([170, 120, 100])]
    red_upper = [np.array([10, 255, 255]), np.array([179, 255, 255])]
    red_pts = get_survivor_nodes(hsv, red_lower, red_upper)
    return sorted({map_to_grid(x, y) for x, y in red_pts})

def get_survivor_nodes(hsv_img, lower_bounds, upper_bounds):
    # create the same size mask (black and while 0, 1) 
    mask = np.zeros(hsv_img.shape[:2], dtype=np.uint8)
    
    # Handle multiple color ranges (like wrap-around red)
    if not isinstance(lower_bounds, list):
        lower_bounds = [lower_bounds]
        upper_bounds = [upper_bounds]
    #combining the multiple masks for the same color 
    for low, high in zip(lower_bounds, upper_bounds):
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv_img, low, high))

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    nodes = []

    for cnt in contours:
        if cv2.contourArea(cnt) > 150:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                nodes.append((cx, cy))

    return nodes

def map_to_grid(cx, cy):
    cell = OUT_SIZE / 12.0
    #75
    
    # Simple rounding instead of array distance mapping
    col_idx = int(round(cx / cell)) - 1
    row_idx = int(round(cy / cell)) - 1
    
    # Clamp bounds just in case contours bleed over the edge
    col_idx = max(0, min(10, col_idx))
    row_idx = max(0, min(10, row_idx))
    
    return f"{chr(65 + col_idx)}{row_idx + 1}"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    # reading image from cli  and pass to the cv2 imread funtion 
    img = cv2.imread(args.image)
    if img is None:
        print("Error reading image")
        return

    #getting the markers as dictonary of marker id and its corners (4, 2)
    markers = get_aruco_corners(img)

    found_ids = sorted(list(markers.keys()))
    #perspective transformation to warp the arena to a square image of 900x900
    arena = warp_arena(img, markers)
    hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)
    #convert the BGR image to the HSV color space for color segmentation

    # Red masks (critical)
    r_low = [np.array([0, 120, 100]), np.array([170, 120, 100])]
    r_high = [np.array([10, 255, 255]), np.array([179, 255, 255])]
    red_pts = get_survivor_nodes(hsv, r_low, r_high)

    # Yellow masks (stable)
    y_low = np.array([20, 100, 100])
    y_high = np.array([40, 255, 255])
    yellow_pts = get_survivor_nodes(hsv, y_low, y_high)

    critical = sorted(list(set([map_to_grid(x, y) for x, y in red_pts])))
    stable = sorted(list(set([map_to_grid(x, y) for x, y in yellow_pts])))

    out_file = os.path.join(
        os.path.dirname(os.path.abspath(args.image)), 
        os.path.splitext(os.path.basename(args.image))[0] + "_results.txt"
    )

    with open(out_file, "w") as f:
        f.write(f"Detected marker IDs: {found_ids}\n\n")
        f.write(f"Critical Survivors: {', '.join(critical)}\n")
        f.write(f"Stable Survivors: {', '.join(stable)}")

    print(f"Done. Saved to {out_file}")

if __name__ == "__main__":
    main()
