"""p1_2: 영상에서 MediaPipe Pose 3D 키포인트 추출 + 후처리(과제 3 방식)

사용법:
    python p1_2_extract_keypoints.py --videos data/videos --out data/keypoints

출력 (영상마다 <이름>.npz):
    world_raw : (T, 33, 3)  MediaPipe world landmarks (엉덩이 중심, 미터 단위), 원본
    world     : (T, 33, 3)  후처리 후 (결측 보간 + 이상치 제거 + 스무딩)
    img       : (T, 33, 3)  정규화 이미지 좌표 (x, y, z)  — 데모 시각화용
    vis       : (T, 33)     visibility
    t         : (T,)        원본 영상 기준 시간(초)
    detected  : (T,)        사람 검출 여부
"""
import argparse
import glob
import os

import cv2
import numpy as np
from scipy.signal import medfilt, savgol_filter

TARGET_FPS = 30.0
PROC_WIDTH = 960
VIS_THR = 0.5


def extract(path):
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                  smooth_landmarks=True, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / TARGET_FPS)))
    world, img, vis, ts, det = [], [], [], [], []
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (PROC_WIDTH, int(h * PROC_WIDTH / w)))
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks is not None:
                wl = res.pose_world_landmarks.landmark
                il = res.pose_landmarks.landmark
                world.append([[p.x, p.y, p.z] for p in wl])
                img.append([[p.x, p.y, p.z] for p in il])
                vis.append([p.visibility for p in il])
                det.append(True)
            else:
                world.append(np.full((33, 3), np.nan))
                img.append(np.full((33, 3), np.nan))
                vis.append(np.zeros(33))
                det.append(False)
            ts.append(i / src_fps)
        i += 1
    cap.release()
    pose.close()
    return (np.asarray(world, np.float32), np.asarray(img, np.float32),
            np.asarray(vis, np.float32), np.asarray(ts, np.float32), np.asarray(det))


def interpolate_nan(x):
    """(T, D) 배열의 NaN을 시간축으로 선형 보간. 양 끝은 가장 가까운 값으로 채움."""
    x = x.copy()
    T = len(x)
    idx = np.arange(T)
    for d in range(x.shape[1]):
        col = x[:, d]
        good = ~np.isnan(col)
        if good.sum() == 0:
            col[:] = 0.0
        elif good.sum() < T:
            col[~good] = np.interp(idx[~good], idx[good], col[good])
        x[:, d] = col
    return x


def postprocess(world, vis):
    """과제 3 후처리: (1) 낮은 visibility 프레임 결측 처리 (2) 선형 보간
    (3) 중앙값 필터로 튀는 값 제거 (4) Savitzky-Golay 스무딩."""
    T = len(world)
    w = world.copy()
    w[vis < VIS_THR] = np.nan
    flat = interpolate_nan(w.reshape(T, -1))
    if T >= 5:
        flat = np.stack([medfilt(flat[:, d], 5) for d in range(flat.shape[1])], 1)
    if T >= 9:
        flat = savgol_filter(flat, 9, 2, axis=0)
    return flat.reshape(T, 33, 3).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/videos")
    ap.add_argument("--out", default="data/keypoints")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.videos, "*.mov")) + glob.glob(os.path.join(a.videos, "*.mp4")))
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        out = os.path.join(a.out, name + ".npz")
        if os.path.exists(out) and not a.overwrite:
            print("skip", name)
            continue
        world, img, vis, t, det = extract(f)
        wp = postprocess(world, vis)
        np.savez_compressed(out, world_raw=world, world=wp, img=img, vis=vis, t=t, detected=det)
        print(f"{name}: {len(t)} frames, detected {det.mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
