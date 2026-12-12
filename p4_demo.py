"""p4: 데모 영상 만들기 (학습에 쓰지 않은 test_ 영상만 사용)

    python p4_demo.py --model models/E3.pt --out results/demo.mp4

화면 구성
- 스켈레톤(MediaPipe 키포인트)을 영상 위에 그림
- 스윙이 검출된 구간마다 예측 라벨과 클래스별 확신도 막대를 표시
- 정답 라벨이 있는 스윙은 예측이 맞으면 초록, 틀리면 빨강 테두리 + "WRONG (정답: ...)"
- 스윙이 아닌 구간은 회색 "no swing"
예측 단위를 '스윙'으로 고른 이유: 라벨을 스윙 단위로 붙였고, 테니스 기록 용도에서는
"이번 스윙이 무엇이었나"가 필요한 정보이기 때문 (프레임 단위는 준비 동작에서 흔들림)
"""
import argparse
import glob
import os

import cv2
import numpy as np
import pandas as pd
import torch

import p2_segment_swings as P
from p3_train import CLASSES, make_model, prepare

EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (0, 11), (0, 12)]
COLORS = {"forehand": (60, 180, 255), "backhand": (255, 160, 60), "serve": (120, 255, 120)}
OUT_W, FPS = 1280, 30


def load_model(path):
    ck = torch.load(path, weights_only=False)
    cfg = ck["cfg"]
    m = make_model(cfg, ck["in_shape"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, cfg


def predict_swings(model, cfg, name, labels):
    d, w = P.load(name)
    g = labels[labels.video == name] if labels is not None else None
    sw = (g[["start", "peak", "end", "label"]].values.tolist() if g is not None and len(g)
          else [(lo, p, hi, None) for lo, p, hi in P.detect_swings(w, d["detected"])])
    X = np.stack([P.resample(w[int(lo):int(hi) + 1]) for lo, p, hi, _ in sw]).astype(np.float32)
    X = prepare(X, cfg)
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(X)), -1).numpy()
    out = []
    for (lo, p, hi, lab), pr in zip(sw, prob):
        out.append(dict(t0=float(d["t"][int(lo)]), t1=float(d["t"][int(hi)]), prob=pr,
                        pred=CLASSES[int(pr.argmax())], gt=lab if lab in CLASSES else None))
    return d, out


def draw(frame, kp, sw, name):
    h, w = frame.shape[:2]
    if kp is not None and not np.isnan(kp).any():
        pts = (kp[:, :2] * [w, h]).astype(int)
        for a, b in EDGES:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 2, cv2.LINE_AA)
        for p in pts[11:29]:
            cv2.circle(frame, tuple(p), 3, (0, 220, 255), -1, cv2.LINE_AA)
    pad = frame.copy()
    cv2.rectangle(pad, (0, 0), (420, 190), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(pad, 0.55, frame, 0.45, 0)
    cv2.putText(frame, name, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    if sw is None:
        cv2.putText(frame, "no swing", (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (150, 150, 150), 2, cv2.LINE_AA)
        return frame
    col = COLORS[sw["pred"]]
    cv2.putText(frame, sw["pred"].upper(), (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 3, cv2.LINE_AA)
    for i, c in enumerate(CLASSES):
        y = 100 + i * 26
        cv2.putText(frame, c, (12, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (100, y), (100 + int(220 * sw["prob"][i]), y + 18), COLORS[c], -1)
        cv2.putText(frame, f"{sw['prob'][i]:.0%}", (330, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    if sw["gt"] is not None:
        ok = sw["gt"] == sw["pred"]
        bc = (0, 200, 0) if ok else (0, 0, 255)
        cv2.rectangle(frame, (3, 3), (w - 4, h - 4), bc, 8)
        if not ok:
            cv2.putText(frame, f"WRONG (true: {sw['gt']})", (w - 470, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3, cv2.LINE_AA)
    return frame


def render(name, vid_path, d, swings, writer, intro=None):
    cap = cv2.VideoCapture(vid_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    t_kp = d["t"]
    img = d["img"].copy()
    if P.is_lefty(name):
        pass  # img 좌표는 원본 영상 기준이므로 반전하지 않음
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(src_fps / FPS)))
    for i in range(n):
        ok = cap.grab()
        if not ok:
            break
        if i % step:
            continue
        ok, fr = cap.retrieve()
        t = i / src_fps
        h, w = fr.shape[:2]
        fr = cv2.resize(fr, (OUT_W, int(h * OUT_W / w) // 2 * 2))
        k = int(np.clip(np.searchsorted(t_kp, t), 0, len(t_kp) - 1))
        # 스윙 구간 앞뒤로 조금 더 보여 줘서(슬로모션에서 구간이 짧게 잡힘) 라벨을 읽을 시간을 줌
        sw = next((s for s in swings if s["t0"] - 0.3 <= t <= s["t1"] + 0.8), None)
        fr = draw(fr, img[k], sw, name)
        writer(fr)
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/E8.pt")
    ap.add_argument("--out", default="results/demo.mp4")
    ap.add_argument("--max_seconds", type=float, default=170)
    a = ap.parse_args()
    model, cfg = load_model(a.model)
    labels = pd.read_csv("data/labels.csv") if os.path.exists("data/labels.csv") else None
    tests = sorted(os.path.basename(f)[:-4] for f in glob.glob("data/keypoints/test_*.npz"))
    frames_h = None
    tmp = a.out + ".avi"
    vw = None
    total = [0]
    budget = int(a.max_seconds * FPS)

    def write(fr):
        nonlocal vw, frames_h
        if total[0] >= budget:
            return
        if vw is None:
            frames_h = fr.shape[0]
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (OUT_W, frames_h))
        if fr.shape[0] != frames_h:
            fr = cv2.resize(fr, (OUT_W, frames_h))
        vw.write(fr)
        total[0] += 1

    # 시작 자막: 클래스 이름만
    title = np.zeros((720, OUT_W, 3), np.uint8)
    cv2.putText(title, "Tennis swing classification", (300, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(title, "classes: forehand / backhand / serve", (300, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2, cv2.LINE_AA)
    rows = []
    for name in tests:
        vid = [p for p in os.listdir(P.VID_DIR) if p.startswith(name + ".")][0]
        d, swings = predict_swings(model, cfg, name, labels)
        rows += [dict(video=name, t0=s["t0"], t1=s["t1"], pred=s["pred"], gt=s["gt"],
                      conf=float(s["prob"].max())) for s in swings]
        if vw is None:
            # 제목 화면 크기를 첫 영상에 맞춤
            cap = cv2.VideoCapture(os.path.join(P.VID_DIR, vid))
            hh, ww = int(cap.get(4)), int(cap.get(3))
            cap.release()
            t2 = cv2.resize(title, (OUT_W, int(hh * OUT_W / ww) // 2 * 2))
            for _ in range(int(FPS * 2.5)):
                write(t2)
        render(name, os.path.join(P.VID_DIR, vid), d, swings, write)
    vw.release()
    os.system(f'ffmpeg -v error -y -i "{tmp}" -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p "{a.out}" && rm "{tmp}"')
    pd.DataFrame(rows).to_csv("results/demo_predictions.csv", index=False)
    print("saved", a.out, f"{total[0] / FPS:.1f}s")


if __name__ == "__main__":
    main()
