"""
preprocess.py
- Face detection + alignment per-video
- Face-tracking to group faces across frames (simple IOU-based)
- Uniform sampling up to max_frames (default 32) per face-track
- Resize to 224x224
- Save per-video compressed .npz with:
    frames: uint8 array (T,H,W,3)
    fps: float
    bboxes: list of (T,4) floats in xyxy
    label: 0/1
"""
from pathlib import Path
import argparse
import cv2
import numpy as np
from facenet_pytorch import MTCNN
from typing import List, Tuple, Dict
import multiprocessing as mp
from tqdm import tqdm
import json
import os
import math
import random

# Deterministic
SEED = 42
np.random.seed(SEED)
random.seed(SEED)


def iou(boxA, boxB):
    # boxes in xyxy
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA); interH = max(0, yB - yA)
    inter = interW * interH
    boxAArea = max(0, boxA[2]-boxA[0]) * max(0, boxA[3]-boxA[1])
    boxBArea = max(0, boxB[2]-boxB[0]) * max(0, boxB[3]-boxB[1])
    union = boxAArea + boxBArea - inter
    return inter / union if union > 0 else 0.0


def track_faces(bboxes_per_frame: List[List[Tuple[float, float, float, float]]], iou_thresh=0.4):
    """
    Simple online face tracker: assign detections to tracks if IOU > threshold.
    Returns list of tracks; each track is dict with keys 'frames' (list of frame_idx) and 'bboxes' (list of xyxy).
    """
    tracks = []
    for fidx, bboxes in enumerate(bboxes_per_frame):
        assigned = [False]*len(bboxes)
        # try greedy match
        for t in tracks:
            last_bbox = t['bboxes'][-1]
            best_iou = 0.0
            best_det_idx = -1
            for di, bbox in enumerate(bboxes):
                if assigned[di]:
                    continue
                val = iou(last_bbox, bbox)
                if val > best_iou:
                    best_iou = val
                    best_det_idx = di
            if best_iou >= iou_thresh and best_det_idx >= 0:
                # add to track
                t['frames'].append(fidx)
                t['bboxes'].append(bboxes[best_det_idx])
                assigned[best_det_idx] = True

        # any unassigned detection -> new track
        for di, bbox in enumerate(bboxes):
            if not assigned[di]:
                tracks.append({'frames':[fidx], 'bboxes':[bbox]})
    return tracks


def uniform_sample_track(frames_idx: List[int], bboxes: List[Tuple[float,float,float,float]], max_frames=32):
    n = len(frames_idx)
    if n == 0:
        return [], []
    if n <= max_frames:
        return frames_idx, bboxes
    # sample uniformly indices
    indices = np.linspace(0, n-1, max_frames).round().astype(int).tolist()
    sampled_frames = [frames_idx[i] for i in indices]
    sampled_bboxes = [bboxes[i] for i in indices]
    return sampled_frames, sampled_bboxes


def crop_and_align(frame: np.ndarray, bbox: Tuple[float,float,float,float], size=224, pad=0.25):
    """
    Crop bbox with margin, resize to size, return uint8 BGR -> RGB
    """
    h, w = frame.shape[:2]
    x1,y1,x2,y2 = bbox
    # add pad proportional to box size
    bw = x2 - x1
    bh = y2 - y1
    x1p = int(max(0, x1 - bw*pad))
    y1p = int(max(0, y1 - bh*pad))
    x2p = int(min(w, x2 + bw*pad))
    y2p = int(min(h, y2 + bh*pad))
    crop = frame[y1p:y2p, x1p:x2p]
    if crop.size == 0:
        # fallback: center crop around bbox
        cx = int((x1+x2)/2)
        cy = int((y1+y2)/2)
        r = int(max(bw,bh))
        x1f = max(0, cx - r)
        y1f = max(0, cy - r)
        x2f = min(w, cx + r)
        y2f = min(h, cy + r)
        crop = frame[y1f:y2f, x1f:x2f]
        if crop.size == 0:
            crop = frame
    resized = cv2.resize(crop, (size, size))
    # convert BGR -> RGB
    resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return resized


def process_video(video_path: Path, out_dir: Path, label: int,
                  detector: MTCNN, max_frames:int = 32, size:int = 224, min_face_area: int = 50):
    """
    Process single video:
    - detect faces per frame
    - track faces
    - for each track: uniformly sample up to max_frames, crop & resize -> save .npz
    """
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"ERROR opening {video_path}")
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = []
        bboxes_per_frame = []
        frame_indices = []
        frame_idx = 0
        success = True
        # Read frames
        while success:
            success, frame = cap.read()
            if not success:
                break
            frames.append(frame)
            try:
                # convert to RGB
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                boxes, _ = detector.detect(rgb)
                boxes = boxes if boxes is not None else []
            except Exception as exc:
                boxes = []
            # filter tiny boxes
            boxes_filtered = []
            for b in boxes:
                x1,y1,x2,y2 = map(int, b.tolist())
                if (x2-x1)*(y2-y1) >= min_face_area:
                    boxes_filtered.append((x1,y1,x2,y2))
            bboxes_per_frame.append(boxes_filtered)
            frame_indices.append(frame_idx)
            frame_idx += 1
        cap.release()

        # tracking
        tracks = track_faces(bboxes_per_frame, iou_thresh=0.3)

        # for each track produce .npz
        video_id = video_path.stem
        saved = 0
        for ti, t in enumerate(tracks):
            # sample track frames
            s_frames_idx, s_bboxes = uniform_sample_track(t['frames'], t['bboxes'], max_frames=max_frames)
            if len(s_frames_idx) == 0:
                continue
            crops = []
            bboxes_out = []
            for fi, bb in zip(s_frames_idx, s_bboxes):
                frame = frames[fi]
                crop = crop_and_align(frame, bb, size=size)
                crops.append(crop)
                bboxes_out.append(bb)
            # convert to numpy uint8 (T,H,W,3)
            arr = np.stack(crops).astype(np.uint8)
            npz_name = out_dir / f"{video_id}_track{ti}.npz"
            # save compressed
            np.savez_compressed(str(npz_name), frames=arr, fps=fps, bboxes=np.array(bboxes_out, dtype=np.int32), label=np.int32(label))
            saved += 1
        # If no tracks found, fallback: sample whole-video uniformly and save as one sample
        if saved == 0 and len(frames) > 0:
            # uniform sample frames from full video and crop center
            n_frames = len(frames)
            indices = np.linspace(0, n_frames-1, min(max_frames, n_frames)).round().astype(int)
            crops = []
            for idx in indices:
                f = frames[idx]
                h,w = f.shape[:2]
                # center crop square then resize
                s = min(h,w)
                cy = h//2; cx = w//2
                crop = f[cy-s//2:cy+s//2, cx-s//2:cx+s//2]
                if crop.size == 0:
                    crop = f
                crop = cv2.resize(crop, (size, size))
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crops.append(crop)
            arr = np.stack(crops).astype(np.uint8)
            npz_name = out_dir / f"{video_id}_fallback.npz"
            np.savez_compressed(str(npz_name), frames=arr, fps=fps, bboxes=np.zeros((arr.shape[0],4), dtype=np.int32), label=np.int32(label))
    except Exception as e:
        print(f"Error processing {video_path}: {e}")


def collect_video_paths(root: Path):
    """
    Collect paths and labels from dataset root structure.
    """
    splits = ['train','val']
    samples = []
    for sp in splits:
        for cls in ['real','fake']:
            folder = root / sp / cls
            if not folder.exists():
                continue
            label = 0 if cls == 'real' else 1
            for fn in folder.iterdir():
                if fn.suffix.lower() in ['.mp4','.avi','.mov','.mkv']:
                    samples.append((fn, label))
    return samples


def worker(args):
    video_path, label, out_dir = args
    detector = MTCNN(keep_all=True, device='cpu')  
    process_video(video_path, out_dir, label, detector)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', type=str, default='dataset', help='root dataset folder')
    parser.add_argument('--out', type=str, default='preprocessed', help='output folder for .npz files')
    parser.add_argument('--max_frames', type=int, default=32)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    root = Path(args.dataset_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = collect_video_paths(root)
    print(f"Found {len(samples)} videos to process.")
    # prepare worker args list
    tasks = [(p, label, out_dir) for (p,label) in samples]

    with mp.Pool(processes=args.workers) as pool:
        list(tqdm(pool.imap_unordered(worker, tasks), total=len(tasks)))

    print("Preprocessing completed.")


if __name__ == '__main__':
    main()
