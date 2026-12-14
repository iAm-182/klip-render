#!/usr/bin/env python3
"""Composite v2: feathered mouth-chin ellipse + color-match.

Takes MuseTalk output frames (full-frame, input still resolution) and blends
only the mouth-chin region onto the clean still, so the rest of the face is
never degraded by MuseTalk paste-back. Color-match uses mean/std of a ring
around the mask (MuseTalk frame vs still) per channel.

Usage: musetalk_composite.py --still still.png --mt_dir frames_dir --out_dir out_dir
Frames in mt_dir: frame_*.png sorted. Still is the clean source image.
"""
import argparse, glob, os, sys
import cv2
import numpy as np


def face_landmarks(img):
    import mediapipe as mp
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                         refine_landmarks=False)
    res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    h, w = img.shape[:2]
    lm = res.multi_face_landmarks[0].landmark
    return np.array([[p.x * w, p.y * h] for p in lm])


def build_mask(shape, pts):
    h, w = shape[:2]
    mouth_l, mouth_r = pts[61], pts[291]      # mouth corners
    lip_top, lip_bot = pts[0], pts[17]        # lips
    chin, nose = pts[152], pts[1]
    cx = (mouth_l[0] + mouth_r[0]) / 2
    cy = (lip_top[1] + chin[1]) / 2
    rx = max(abs(mouth_r[0] - mouth_l[0]) * 0.95, 30)
    ry = max(abs(chin[1] - nose[1]) * 0.66, 30)
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, 1.0, -1)
    # ring for color stats: dilate minus mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(rx * 0.5) | 1, int(ry * 0.5) | 1))
    ring = cv2.dilate(mask, k) - mask
    sigma = max(rx * 0.16, 4)
    feather = cv2.GaussianBlur(mask, (0, 0), sigma)
    feather = np.clip(feather, 0, 1)
    return feather, (ring > 0.5)


def color_match(mt, still, ring):
    out = mt.astype(np.float32)
    for c in range(3):
        a = mt[:, :, c][ring].astype(np.float32)
        b = still[:, :, c][ring].astype(np.float32)
        if a.size < 100:
            continue
        ma, sa = a.mean(), a.std() + 1e-5
        mb, sb = b.mean(), b.std() + 1e-5
        out[:, :, c] = (out[:, :, c] - ma) * (sb / sa) + mb
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--still', required=True)
    ap.add_argument('--mt_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()

    still = cv2.imread(args.still)
    if still is None:
        sys.exit(f'still tidak terbaca: {args.still}')
    pts = face_landmarks(still)
    if pts is None:
        sys.exit('wajah tidak terdeteksi di still')
    feather, ring = build_mask(still.shape, pts)
    f3 = feather[:, :, None]
    os.makedirs(args.out_dir, exist_ok=True)

    frames = sorted(glob.glob(os.path.join(args.mt_dir, '*.png')))
    if not frames:
        sys.exit('tidak ada frame MuseTalk')
    for i, fp in enumerate(frames):
        mt = cv2.imread(fp)
        if mt is None:
            continue
        if mt.shape[:2] != still.shape[:2]:
            mt = cv2.resize(mt, (still.shape[1], still.shape[0]))
        mt = color_match(mt, still, ring)
        comp = (mt * f3 + still * (1 - f3)).astype(np.uint8)
        cv2.imwrite(os.path.join(args.out_dir, f'frame_{i:05d}.png'), comp)
    print(f'composite selesai: {len(frames)} frame')


if __name__ == '__main__':
    main()
