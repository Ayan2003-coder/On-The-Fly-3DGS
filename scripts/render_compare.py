"""Smooth side-by-side walkthrough of two reconstructions (A = baseline, B = method) of the same scene.

The path visits the keyframes both runs share (training and held-out views, in capture order) with interpolated frames
in between. Each run is rendered at ITS OWN pose of every keyframe (and interpolates between its own poses), so neither
side is penalised by aligning one reconstruction to the other. At every keyframe both renders are compared with the
photo: each panel shows PSNR / LPIPS of the latest keyframe, B also the change w.r.t. A and the running mean.
A box marks the region where the two renders differ most. Writes <out>.mp4 and <out>.gif.

    python scripts/render_compare.py -a <run_A> -b <run_B> --data data/MipNeRF360/bonsai \
        --label_a i3dgs --label_b "E1 (soft spawning)" --out assets/videos/e1_bonsai
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.append(".")
from scene.scene_model import SceneModel
from utils import focal2fov

ap = argparse.ArgumentParser()
ap.add_argument("-a", "--model_a", required=True)
ap.add_argument("-b", "--model_b", required=True)
ap.add_argument("--data", required=True, help="scene folder with images/ (the photos used for the metrics)")
ap.add_argument("--label_a", default="i3dgs")
ap.add_argument("--label_b", default="method")
ap.add_argument("--out", required=True, help="output path without extension")
ap.add_argument("--interp", type=int, default=4, help="interpolated frames between consecutive keyframes")
ap.add_argument("--stride", type=int, default=1, help="use every k-th keyframe of the path")
ap.add_argument("--start", type=float, default=0.0, help="start of the path as a fraction (0-1)")
ap.add_argument("--end", type=float, default=1.0, help="end of the path as a fraction (0-1)")
ap.add_argument("--fps", type=int, default=20, help="mp4 frame rate (lower = slower)")
ap.add_argument("--box", type=float, default=0.28, help="size of the highlight box as a fraction of the image")
ap.add_argument("--no_metrics", action="store_true", help="do not compute / show PSNR and LPIPS")
ap.add_argument("--width", type=int, default=0, help="render width (0 = model width)")
ap.add_argument("--gif_width", type=int, default=720)
ap.add_argument("--gif_step", type=int, default=2, help="keep every k-th frame in the GIF")
ap.add_argument("--gif_ms", type=int, default=90, help="display time of one GIF frame (ms)")
args = ap.parse_args()


def load(path):
    print(f"loading {path}")
    return SceneModel.from_scene(path, args)


def poses(sm):
    out, test = {}, set()
    for kf in sm.keyframes:
        n = os.path.basename(kf.info["name"])
        out[n] = kf.get_Rt().detach().float().cuda()
        if kf.info.get("is_test", False):
            test.add(n)
    return out, test


def centre(Rt):
    return (-Rt[:3, :3].T @ Rt[:3, 3]).cpu().numpy()


def _quat(m):
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        q = [0.25 * S, (m[2, 1] - m[1, 2]) / S, (m[0, 2] - m[2, 0]) / S, (m[1, 0] - m[0, 1]) / S]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        S = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / S, 0.25 * S, (m[0, 1] + m[1, 0]) / S, (m[0, 2] + m[2, 0]) / S]
    elif m[1, 1] > m[2, 2]:
        S = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / S, (m[0, 1] + m[1, 0]) / S, 0.25 * S, (m[1, 2] + m[2, 1]) / S]
    else:
        S = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / S, (m[0, 2] + m[2, 0]) / S, (m[1, 2] + m[2, 1]) / S, 0.25 * S]
    q = np.array(q)
    return q / np.linalg.norm(q)


def _rotm(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp_pose(P, Q, w):
    """interpolate two world-to-camera poses: rotation by slerp, camera centre linearly."""
    qa, qb = _quat(P[:3, :3].cpu().numpy()), _quat(Q[:3, :3].cpu().numpy())
    d = float(np.dot(qa, qb))
    if d < 0:
        qb, d = -qb, -d
    if d > 0.9995:
        q = qa + w * (qb - qa)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - w) * th) * qa + np.sin(w * th) * qb) / np.sin(th)
    r = _rotm(q / np.linalg.norm(q))
    c = (1 - w) * centre(P) + w * centre(Q)
    out = torch.eye(4, device="cuda")
    out[:3, :3] = torch.tensor(r, device="cuda", dtype=torch.float32)
    out[:3, 3] = -out[:3, :3] @ torch.tensor(c, device="cuda", dtype=torch.float32)
    return out


A, B = load(args.model_a), load(args.model_b)
(PA, TA), (PB, _) = poses(A), poses(B)
names = sorted(set(PA) & set(PB))
if len(names) < 2:
    sys.exit(f"only {len(names)} keyframes in common")
names = names[::max(1, args.stride)]
i0 = int(args.start * len(names))
names = names[i0:max(i0 + 2, int(args.end * len(names)))]
print(f"{len(names)} shared keyframes on the path ({sum(n in TA for n in names)} held-out), "
      f"{(len(names) - 1) * (args.interp + 1) + 1} frames")

W = args.width or A.width
H = int(round(A.height * W / A.width))
fa, fb = float(A.f) * W / A.width, float(B.f) * W / B.width     # each run's own focal length
fov = {id(A): (focal2fov(fa, W), focal2fov(fa, H)), id(B): (focal2fov(fb, W), focal2fov(fb, H))}

lp = None
if not args.no_metrics:
    import lpips
    lp = lpips.LPIPS(net="vgg", verbose=False).cuda()


@torch.no_grad()
def render(sm, Rt):
    fx, fy = fov[id(sm)]
    return sm.render(width=W, height=H, fov_x=fx, fov_y=fy, view_matrix=Rt.T.contiguous(),
                     scaling_modifier=1.0)["render"].clamp(0, 1)


def photo(name):
    im = cv2.imread(os.path.join(args.data, "images", name))
    if im is None:
        return None
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    return torch.from_numpy(im).cuda().permute(2, 0, 1).float() / 255


@torch.no_grad()
def metrics(img, gt):
    p = float(10 * torch.log10(1 / torch.mean((img - gt) ** 2).clamp_min(1e-10)))
    return p, float(lp(img[None], gt[None], normalize=True))


def to_bgr(img):
    return img.mul(255).permute(1, 2, 0).byte().cpu().numpy()[:, :, ::-1].copy()


SC = max(0.55, W / 1000)
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, WHITE, BLACK, YELLOW = (60, 200, 60), (60, 60, 230), (255, 255, 255), (0, 0, 0), (0, 220, 255)


def text_box(img, lines, org):
    th = int(30 * SC)
    w = max(cv2.getTextSize(t, FONT, SC, max(1, int(2 * SC)))[0][0] for t, _ in lines) + int(20 * SC)
    h = th * len(lines) + int(12 * SC)
    x, y = org
    over = img.copy()
    cv2.rectangle(over, (x, y), (x + w, y + h), BLACK, -1)
    cv2.addWeighted(over, 0.6, img, 0.4, 0, img)
    for i, (t, c) in enumerate(lines):
        cv2.putText(img, t, (x + int(10 * SC), y + th * (i + 1) - int(4 * SC)), FONT, SC, c, max(1, int(2 * SC)),
                    cv2.LINE_AA)


@torch.no_grad()
def diff_box(a, b):
    """window where the two renders differ most."""
    d = (a - b).abs().mean(0)[None, None]
    k = (max(3, int(H * args.box)) | 1, max(3, int(W * args.box)) | 1)
    m = torch.nn.functional.avg_pool2d(d, k, stride=1)[0, 0]
    y, x = divmod(int(m.argmax()), m.shape[1])
    return x, y, k[1], k[0]


os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
sep = np.full((H, 6, 3), 255, np.uint8)
vw = cv2.VideoWriter(args.out + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (2 * W + 6, H))
gif, hist = [], {"pa": [], "pb": [], "la": [], "lb": [], "test": []}
last = None          # metrics of the latest keyframe, shown until the next one
frame_id = 0
for i, n in enumerate(names):
    steps = [0.0] if i + 1 == len(names) else [k / (args.interp + 1) for k in range(args.interp + 1)]
    for w in steps:
        if w == 0.0:
            Ra, Rb = PA[n], PB[n]
        else:
            m = names[i + 1]
            Ra, Rb = slerp_pose(PA[n], PA[m], w), slerp_pose(PB[n], PB[m], w)
        ra, rb = render(A, Ra), render(B, Rb)
        if w == 0.0 and lp is not None:
            gt = photo(n)
            if gt is not None:
                pa, la = metrics(ra, gt)
                pb, lb = metrics(rb, gt)
                for k_, v in zip(("pa", "pb", "la", "lb"), (pa, pb, la, lb)):
                    hist[k_].append(v)
                hist["test"].append(n in TA)
                last = (pa, la, pb, lb, n in TA)
        a, b = to_bgr(ra), to_bgr(rb)
        x, y, bw, bh = diff_box(ra, rb)
        for im in (a, b):
            cv2.rectangle(im, (x, y), (x + bw, y + bh), YELLOW, max(2, int(3 * SC)))
        if last is not None:
            pa, la, pb, lb, is_test = last
            tag = " (held-out)" if is_test else " (training)"
            dp, dl = pb - pa, la - lb
            text_box(a, [(args.label_a, WHITE), (f"PSNR {pa:.2f} dB  LPIPS {la:.3f}", WHITE)], (8, 8))
            text_box(b, [(args.label_b, WHITE), (f"PSNR {pb:.2f} dB  LPIPS {lb:.3f}", WHITE),
                         (f"{dp:+.2f} dB   LPIPS {-dl:+.3f}", GREEN if dp > 0 else RED)], (8, 8))
            mp = np.mean(hist["pb"]) - np.mean(hist["pa"])
            ml = np.mean(hist["la"]) - np.mean(hist["lb"])
            text_box(b, [(f"running mean: {mp:+.2f} dB, LPIPS {-ml:+.3f}", GREEN if mp > 0 else RED)],
                     (8, H - int(52 * SC)))
            text_box(a, [("last keyframe" + tag + " | box: largest difference", YELLOW)], (8, H - int(52 * SC)))
        else:
            text_box(a, [(args.label_a, WHITE)], (8, 8))
            text_box(b, [(args.label_b, WHITE)], (8, 8))
        frame = np.concatenate([a, sep, b], 1)
        vw.write(frame)
        if frame_id % max(1, args.gif_step) == 0:
            gh = int(frame.shape[0] * args.gif_width / frame.shape[1])
            gif.append(cv2.cvtColor(cv2.resize(frame, (args.gif_width, gh), interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2RGB))
        frame_id += 1
    if i % 25 == 0:
        print(f"  keyframe {i}/{len(names)}", flush=True)
vw.release()

from PIL import Image
ims = [Image.fromarray(g) for g in gif]
ims[0].save(args.out + ".gif", save_all=True, append_images=ims[1:], duration=args.gif_ms, loop=0, optimize=True)
if hist["pa"]:
    t_ = np.array(hist["test"])
    for lab, sel in (("held-out", t_), ("training", ~t_)):
        if sel.any():
            g = lambda k: np.array(hist[k])[sel].mean()
            print(f"{lab} keyframes ({sel.sum()}): {args.label_a} {g('pa'):.2f} dB / {g('la'):.3f}, "
                  f"{args.label_b} {g('pb'):.2f} dB / {g('lb'):.3f}")
    print(f"mean over {len(hist['pa'])} keyframes: {args.label_a} {np.mean(hist['pa']):.2f} dB / {np.mean(hist['la']):.3f}, "
          f"{args.label_b} {np.mean(hist['pb']):.2f} dB / {np.mean(hist['lb']):.3f}")
print(f"wrote {args.out}.mp4 ({frame_id} frames, {frame_id / args.fps:.0f} s) and {args.out}.gif "
      f"({len(ims)} frames, {os.path.getsize(args.out + '.gif') / 1e6:.1f} MB)")
