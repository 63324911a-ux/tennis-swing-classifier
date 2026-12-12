"""p2: 키포인트 시퀀스에서 스윙 구간을 자동 검출하고, 라벨 확인용 이미지를 만든 뒤
labels.csv 를 읽어 학습용 데이터셋(data/dataset.npz)을 만든다.

1단계 (검출):  python p2_segment_swings.py detect
    -> data/swings_detected.csv  (video, swing_id, start, peak, end, t_peak)
    -> results/swing_sheets/<video>.jpg  (스윙마다 임팩트 순간 캡처, 라벨링용)
2단계 (라벨링): data/labels.csv 의 label 열을 forehand / backhand / serve / skip 으로 채움
3단계 (데이터셋): python p2_segment_swings.py build
    -> data/dataset.npz  (X: (N, SEQ_LEN, 33, 3), y, video, split ...)

스윙 검출 규칙
- 왼손잡이 영상(_L)은 좌우 반전 후 처리 (모든 사람이 오른손잡이인 것처럼 맞춤)
- 오른쪽 손목의 속도(엉덩이 기준 상대 좌표)를 구하고, 속도 피크를 스윙 임팩트로 본다
- 피크 앞뒤로 속도가 피크의 25% 아래로 떨어지는 지점까지를 스윙 구간으로 잡는다
- 구간 길이와 상관없이 SEQ_LEN 프레임으로 리샘플 → 슬로모션/정상속도 차이를 없앰
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

KP_DIR = "data/keypoints"
VID_DIR = "data/videos"
SEQ_LEN = 32
CLASSES = ["forehand", "backhand", "serve"]

# MediaPipe 좌우 짝 (좌우 반전 시 교환)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
            (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
R_WRIST, L_WRIST, R_SHOULDER, L_SHOULDER, L_HIP, R_HIP = 16, 15, 12, 11, 23, 24


def is_lefty(name):
    return name.endswith("_L")


def mirror(seq):
    """(T, 33, 3) 좌우 반전: x 부호 반전 + 좌/우 관절 교환."""
    s = seq.copy()
    s[..., 0] *= -1
    for a, b in LR_PAIRS:
        s[:, [a, b]] = s[:, [b, a]]
    return s


def mirror_img(img):
    s = img.copy()
    s[..., 0] = 1 - s[..., 0]
    for a, b in LR_PAIRS:
        s[:, [a, b]] = s[:, [b, a]]
    return s


def load(name):
    d = np.load(os.path.join(KP_DIR, name + ".npz"))
    w = d["world"]
    if is_lefty(name):
        w = mirror(w)
    return d, w


def detect_swings(world, detected, min_gap=36):
    hip = (world[:, L_HIP] + world[:, R_HIP]) / 2
    wr = world[:, R_WRIST] - hip
    sp = np.linalg.norm(np.diff(wr, axis=0), axis=1)
    sp = np.convolve(sp, np.ones(3) / 3, mode="same")
    sp = np.concatenate([[0], sp])
    sp[~detected] = 0
    # 영상마다 스윙 속도가 다르므로(슬로모션, 사람 크기) 영상 안의 상위 속도 기준으로 임계값을 정함
    ref = max(np.percentile(sp, 99), 1e-6)
    peaks, _ = find_peaks(sp, height=0.35 * ref, distance=min_gap, prominence=0.2 * ref)
    swings = []
    for p in peaks:
        lo = p
        while lo > 0 and sp[lo] > 0.25 * sp[p] and p - lo < 60:
            lo -= 1
        hi = p
        while hi < len(sp) - 1 and sp[hi] > 0.25 * sp[p] and hi - p < 60:
            hi += 1
        lo = max(0, lo - 6)
        hi = min(len(sp) - 1, hi + 6)
        if hi - lo >= 8 and detected[lo:hi + 1].mean() > 0.8:
            swings.append((lo, p, hi))
    return swings


def resample(seq, n=SEQ_LEN):
    T = len(seq)
    src = np.linspace(0, T - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    f = (src - i0)[:, None, None]
    return (1 - f) * seq[i0] + f * seq[i1]


def frame_at(video, t, kp=None, size=260):
    """t초 프레임을 읽어, 키포인트(img 좌표)가 있으면 사람 주변만 잘라서 확대."""
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        return np.zeros((size, size, 3), np.uint8)
    h, w = fr.shape[:2]
    if kp is not None and not np.isnan(kp).any():
        xs, ys = kp[:, 0] * w, kp[:, 1] * h
        cx, cy = xs.mean(), ys.mean()
        half = max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.9 + 20
        x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
        y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
        fr = fr[y0:y1, x0:x1]
    return cv2.resize(fr, (size, size))


def cmd_detect():
    rows = []
    os.makedirs("results/swing_sheets", exist_ok=True)
    for f in sorted(os.listdir(KP_DIR)):
        name = f[:-4]
        d, w = load(name)
        sw = detect_swings(w, d["detected"])
        vid = [p for p in os.listdir(VID_DIR) if p.startswith(name + ".")][0]
        tiles = []
        for k, (lo, p, hi) in enumerate(sw):
            rows.append(dict(video=name, swing_id=k, start=lo, peak=p, end=hi,
                             t_start=float(d["t"][lo]), t_peak=float(d["t"][p]), t_end=float(d["t"][hi])))
            # 백스윙(시작~피크 중간)과 임팩트 두 장을 나란히
            mid = (lo + p) // 2
            vp = os.path.join(VID_DIR, vid)
            a = frame_at(vp, float(d["t"][mid]), d["img"][mid])
            b = frame_at(vp, float(d["t"][p]), d["img"][p])
            c = frame_at(vp, float(d["t"][min(hi, p + (hi - p) // 2 + 2)]), d["img"][min(hi, p + (hi - p) // 2 + 2)])
            tile = np.hstack([a, b, c])
            cv2.putText(tile, f"#{k} t={d['t'][p]:.1f}s", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(tile)
        if tiles:
            hmax = max(t.shape[0] for t in tiles)
            tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
            cols = 2
            while len(tiles) % cols:
                tiles.append(np.zeros_like(tiles[0]))
            grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
            cv2.imwrite(f"results/swing_sheets/{name}.jpg", grid)
        print(name, len(sw), "swings")
    df = pd.DataFrame(rows)
    df.to_csv("data/swings_detected.csv", index=False)
    # 이미 붙인 라벨은 유지하고, 새로 들어온 영상의 스윙만 빈 라벨로 추가
    if os.path.exists("data/labels.csv"):
        old = pd.read_csv("data/labels.csv")[["video", "swing_id", "label"]]
        df = df.merge(old, on=["video", "swing_id"], how="left")
    else:
        df["label"] = ""
    df.to_csv("data/labels.csv", index=False)


def cmd_build():
    lab = pd.read_csv("data/labels.csv")
    lab = lab[lab.label.isin(CLASSES)].reset_index(drop=True)
    X, Xw, y, vids, tp = [], [], [], [], []
    for name, g in lab.groupby("video"):
        d, w = load(name)
        for _, r in g.iterrows():
            X.append(resample(w[int(r.start):int(r.end) + 1]))
            # 실험 E8용 '넓은 창': 피크 앞부분을 두 배로 늘려 백스윙 시작까지 포함
            lo = max(0, int(r.peak) - 2 * (int(r.peak) - int(r.start)))
            Xw.append(resample(w[lo:int(r.end) + 1]))
            y.append(CLASSES.index(r.label))
            vids.append(name)
            tp.append(r.t_peak)
    X = np.asarray(X, np.float32)
    np.savez_compressed("data/dataset.npz", X=X, X_wide=np.asarray(Xw, np.float32), y=np.array(y), video=np.array(vids),
                        t_peak=np.array(tp), classes=np.array(CLASSES))
    print("dataset", X.shape)
    try:
        print(pd.crosstab(pd.Series(vids, name="video"), pd.Series([CLASSES[i] for i in y], name="label")))
    except BrokenPipeError:
        pass


if __name__ == "__main__":
    {"detect": cmd_detect, "build": cmd_build}[sys.argv[1]]()
