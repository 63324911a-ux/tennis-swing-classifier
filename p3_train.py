"""p3: 스윙 분류기 학습과 실험

    python p3_train.py                 # 모든 실험(E0~E3) 실행 → results/experiments.csv
    python p3_train.py --only E3       # 하나만

데이터 분할 (영상 단위)
- test_ 로 시작하는 영상: 테스트 전용. 학습/검증에 절대 쓰지 않음
- train_ 영상: GroupKFold(영상 단위)로 검증 → 한 영상의 스윙이 학습/검증 양쪽에 섞이지 않음
- 최종 모델은 train_ 영상 전체로 다시 학습한 뒤 test_ 영상에서 한 번만 평가

실험 (각 실험은 앞 실험의 문제를 진단해서 한 가지만 바꿈)
    E0  베이스라인 MLP, 원본 world 좌표 (num_classes=3)
    E1  E0 + 위치/크기 정규화 (엉덩이 중심 원점, 몸통 길이로 크기 맞춤)
    E2  E1 + 방향 정규화 (카메라 각도 제거: 골반 방향을 +x 로 회전)
    E3  E2 + 1D-CNN (시간 순서를 보는 모델)
    E4  E3 + 상체 9개 관절만 사용 (얼굴·발 노이즈, 하체가 안 보이는 영상)
    E5  E4 + 클래스 가중치 (serve 재현율 0 문제)
    E6  E5 + 증강(수직축 회전 ±30°, 크기 ±10%, 시간 이동 ±3프레임)
    E7  E5 + 속도 특징 (E6의 증강은 효과가 없어 빼고 E5에서 출발)
    E8  E7 + 증강 (속도 특징이 있을 때는 증강이 도움이 되는지 다시 확인) → 최종 모델
    E9  E8 + 넓은 스윙 창 (E8 혼동 행렬에서 FH↔BH 혼동이 가장 큼. 가설: 속도 기준 창이
        백스윙 시작을 잘라 '라켓이 어느 쪽에서 출발하는지' 단서가 빠짐 → 피크 앞 구간을 2배로)
모든 실험은 시드 3개(0,1,2)로 반복해서 평균±표준편차를 보고 (데이터가 작아 시드 영향이 큼)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score)
from sklearn.model_selection import GroupKFold

CLASSES = ["forehand", "backhand", "serve"]
NUM_CLASSES = len(CLASSES)  # 베이스라인의 num_classes=2 → 3 으로 수정
SEED = 0


# ---------------- 전처리 ----------------
def normalize(X, rotate=False):
    """(N, T, 33, 3): 프레임마다 엉덩이 중심을 원점으로, 시퀀스 평균 몸통 길이로 나눔.
    rotate=True 이면 카메라 각도를 없애기 위해 수직축(y) 기준으로 회전해서
    스윙 시작 8프레임의 평균 골반 방향(왼쪽 엉덩이→오른쪽 엉덩이)이 +x 를 향하게 맞춤."""
    hip = (X[:, :, 23] + X[:, :, 24]) / 2
    sh = (X[:, :, 11] + X[:, :, 12]) / 2
    torso = np.linalg.norm(sh - hip, axis=-1).mean(1)  # (N,)
    Xn = (X - hip[:, :, None]) / (torso[:, None, None, None] + 1e-6)
    if rotate:
        v = (X[:, :8, 24] - X[:, :8, 23]).mean(1)  # (N, 3) 골반 방향
        th = np.arctan2(v[:, 2], v[:, 0])  # x-z 평면 각도
        c, s_ = np.cos(th), np.sin(th)
        R = np.zeros((len(X), 3, 3), np.float32)
        R[:, 0, 0], R[:, 0, 2] = c, s_
        R[:, 1, 1] = 1
        R[:, 2, 0], R[:, 2, 2] = -s_, c
        Xn = np.einsum("nij,ntkj->ntki", R, Xn)
    return Xn.astype(np.float32)


UPPER = [0, 11, 12, 13, 14, 15, 16, 23, 24]  # 코, 어깨, 팔꿈치, 손목, 엉덩이


def prepare(X, cfg):
    """실험 설정에 맞게 입력 텐서를 만든다. 결과 모양: (N, T=32, J, C)
    J = 33(전체) 또는 9(상체), C = 3(위치) 또는 6(위치+속도)."""
    if cfg["norm"]:
        X = normalize(X, cfg.get("rotate", False))
    if cfg.get("joints") == "upper":
        X = X[:, :, UPPER]
    if cfg.get("vel"):
        dv = np.diff(X, axis=1, prepend=X[:, :1]) * 5.0
        X = np.concatenate([X, dv], -1)
    return X.astype(np.float32)


def augment(x, rng):
    """x: (T, 33, 3). 수직축(y) 회전 ±30°, 크기 ±10%, 시간 이동 ±3프레임.
    좌우 반전은 포핸드↔백핸드를 바꿔 버리므로 쓰지 않음."""
    th = np.deg2rad(rng.uniform(-30, 30))
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]], np.float32)
    if x.shape[-1] == 6:  # 위치와 속도 모두 회전
        x = np.concatenate([x[..., :3] @ R.T, x[..., 3:] @ R.T], -1) * rng.uniform(0.9, 1.1)
    else:
        x = x @ R.T * rng.uniform(0.9, 1.1)
    s = rng.integers(-3, 4)
    x = np.roll(x, s, axis=0)
    if s > 0:
        x[:s] = x[s]
    elif s < 0:
        x[s:] = x[s - 1]
    return x


# ---------------- 모델 ----------------
class BaselineMLP(nn.Module):
    """제공된 베이스라인과 같은 구조: 시퀀스를 펼쳐서 MLP."""
    def __init__(self, in_dim, num_classes=NUM_CLASSES, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    """입력 (B, T, J, C) → (B, J*C, T) → 시간축 1D 합성곱 3층 → 전역 평균 풀링 → 분류."""
    def __init__(self, in_ch=99, num_classes=NUM_CLASSES, ch=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(ch, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(ch, num_classes))

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # (B, 99, T)
        return self.head(self.conv(x).mean(-1))


BASE = dict(model="mlp", norm=False, rotate=False, joints="all", vel=False, weight=False, aug=False, window="speed")
EXPERIMENTS = {
    "E0": dict(BASE),
    "E1": dict(BASE, norm=True),
    "E2": dict(BASE, norm=True, rotate=True),
    "E3": dict(BASE, norm=True, rotate=True, model="cnn"),
    "E4": dict(BASE, norm=True, rotate=True, model="cnn", joints="upper"),
    "E5": dict(BASE, norm=True, rotate=True, model="cnn", joints="upper", weight=True),
    "E6": dict(BASE, norm=True, rotate=True, model="cnn", joints="upper", weight=True, aug=True),
    "E7": dict(BASE, norm=True, rotate=True, model="cnn", joints="upper", weight=True, vel=True),
    "E8": dict(BASE, norm=True, rotate=True, model="cnn", joints="upper", weight=True, vel=True, aug=True),
    "E9": dict(BASE, norm=True, rotate=True, model="cnn", joints="upper", weight=True, vel=True, aug=True, window="wide"),
}
SEEDS = [0, 1, 2]
HP = dict(epochs=150, lr=1e-3, weight_decay=1e-4, batch=32)


def make_model(cfg, X):
    """X: (N, T, J, C) 또는 in_shape 리스트 [T, J, C]"""
    shape = X.shape[1:] if hasattr(X, "shape") else X
    if cfg["model"] == "mlp":
        return BaselineMLP(int(np.prod(shape)))
    return CNN1D(int(shape[1] * shape[2]))


def train_one(cfg, Xtr, ytr, seed=SEED):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(cfg, Xtr)
    if cfg["weight"]:
        cnt = np.bincount(ytr, minlength=NUM_CLASSES).astype(np.float32)
        w = np.where(cnt > 0, cnt.sum() / (NUM_CLASSES * np.maximum(cnt, 1)), 0.0)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    else:
        crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    n = len(Xtr)
    for ep in range(HP["epochs"]):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, HP["batch"]):
            idx = perm[i:i + HP["batch"]]
            xb = Xtr[idx]
            if cfg["aug"]:
                xb = np.stack([augment(x, rng) for x in xb])
            xb = torch.tensor(xb)
            yb = torch.tensor(ytr[idx])
            if len(idx) < 2 and cfg["model"] == "cnn":
                continue
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    p = torch.softmax(model(torch.tensor(X)), -1).numpy()
    return p


def evaluate(y, yp):
    return dict(acc=accuracy_score(y, yp),
                macro_f1=f1_score(y, yp, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0))


def save_cm(y, yp, path, title):
    cm = confusion_matrix(y, yp, labels=list(range(NUM_CLASSES)))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues", colorbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--final", default="E8", help="test 평가와 데모에 쓸 실험")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    d = np.load("data/dataset.npz", allow_pickle=True)
    X_all, y_all, vid = d["X"], d["y"], d["video"]
    X_wide = d["X_wide"]
    is_test = np.array([v.startswith("test_") for v in vid])
    ytr, gtr, yte = y_all[~is_test], vid[~is_test], y_all[is_test]
    print("train swings", len(ytr), np.bincount(ytr, minlength=3), "videos", len(set(gtr)))
    print("test swings", len(yte), np.bincount(yte, minlength=3))

    n_splits = min(5, len(set(gtr)))
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    exps = [a.only] if a.only else list(EXPERIMENTS)
    for name in exps:
        cfg = EXPERIMENTS[name]
        Xsrc = X_wide if cfg.get("window") == "wide" else X_all
        Xtr = prepare(Xsrc[~is_test], cfg)
        Xte = prepare(Xsrc[is_test], cfg)
        res = {k: [] for k in ["val_acc", "val_macro_f1", "test_acc", "test_macro_f1"]}
        for seed in SEEDS:
            # 1) 영상 단위 교차검증
            yp_cv = np.zeros_like(ytr)
            for tr, va in gkf.split(Xtr, ytr, gtr):
                m = train_one(cfg, Xtr[tr], ytr[tr], seed)
                yp_cv[va] = predict(m, Xtr[va]).argmax(1)
            cv = evaluate(ytr, yp_cv)
            # 2) train 전체로 학습 → test 영상에서 평가
            m = train_one(cfg, Xtr, ytr, seed)
            p_te = predict(m, Xte)
            te = evaluate(yte, p_te.argmax(1))
            for k, val in [("val_acc", cv["acc"]), ("val_macro_f1", cv["macro_f1"]),
                           ("test_acc", te["acc"]), ("test_macro_f1", te["macro_f1"])]:
                res[k].append(val)
            if seed == SEEDS[0]:
                save_cm(ytr, yp_cv, f"results/cm_val_{name}.png", f"{name} validation (video-wise CV)")
                save_cm(yte, p_te.argmax(1), f"results/cm_test_{name}.png", f"{name} test (unseen videos)")
                torch.save(dict(state=m.state_dict(), cfg=cfg, classes=CLASSES,
                                in_shape=list(Xtr.shape[1:])), f"models/{name}.pt")
                rec_v, rec_t = per_class_recall(ytr, yp_cv), per_class_recall(yte, p_te.argmax(1))
        row = dict(exp=name, **cfg)
        for k, vals in res.items():
            row[k] = float(np.mean(vals))
            row[k + "_std"] = float(np.std(vals))
        row["val_recall_seed0"] = json.dumps(rec_v)
        row["test_recall_seed0"] = json.dumps(rec_t)
        rows.append(row)
        print(name, f"val F1 {row['val_macro_f1']:.3f}±{row['val_macro_f1_std']:.3f}",
              f"test F1 {row['test_macro_f1']:.3f}±{row['test_macro_f1_std']:.3f}", rec_v, flush=True)
    df = pd.DataFrame(rows)
    out = "results/experiments.csv"
    if a.only and os.path.exists(out):
        old = pd.read_csv(out)
        df = pd.concat([old[old.exp != a.only], df]).sort_values("exp")
    df.to_csv(out, index=False)
    print(df[["exp", "val_acc", "val_macro_f1", "val_macro_f1_std", "test_acc", "test_macro_f1"]].round(3).to_string(index=False))


def per_class_recall(y, yp):
    out = {}
    for i, c in enumerate(CLASSES):
        m = y == i
        out[c] = round(float((yp[m] == i).mean()), 3) if m.any() else None
    return out


if __name__ == "__main__":
    main()
