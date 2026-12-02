# Faster and Geometrically Grounded On-the-fly Reconstruction with 3DGS

Course project of E9-247 IISc, built on top of
[i3dgs](https://repo-sam.inria.fr/nerphys/i3dgs/), *Immediate 3D Gaussian Splat Reconstruction of Unordered Input with Global Consistency*
(Meuleman et al.), at commit `cf4d5b9` of the public code. i3dgs extends
[On-the-fly NVS](https://repo-sam.inria.fr/nerphys/on-the-fly-nvs/) with out-of-order matching, loop closure and a progressive Gaussian hierarchy.

This README documents installation and every training mode of this repository. **Every addition is behind a flag and off by default**, so running
`train.py` without the new flags reproduces original i3dgs.

| Proposal | What it changes | Main flag(s) |
|---|---|---|
| **E1** Soft spawning | how the per-pixel spawn probability is computed from the LoG detail of photo and render | `--spawn_mode` |
| **E2** Complete loop-closure correction | also corrects Gaussians already offloaded to CPU when a loop closes (background thread) | `--lc_cpu_fix`, `--lc_rotate_sh` |
| **E3** Depth-agnostic geometry prior | scale-invariant shape loss against the monocular depth i3dgs already predicts (RGB only) | `--depth_prior_weight` |
| **E4** Sharpness-focused optimisation | reweights / adds optimisation steps towards sharp keyframes | `--sharp_gamma`, `--sharp_extra_iters` |

### Videos

**E1, soft spawning** (bonsai, walkthrough of the training and held-out views, left: i3dgs, right: E1 `stretch_eq`): finer floor grain and sharper edges at the same number of Gaussians per keyframe.

![E1 soft spawning on bonsai](assets/videos/e1_bonsai.gif)

**E2, complete loop-closure correction** (TUM long_office, stress offloading profile, walkthrough of the training and held-out views, left: i3dgs, right: E2): after the loop closes, i3dgs reloads offloaded Gaussians at their drifted pose and surfaces appear twice; E2 corrects them in the background.

![E2 loop-closure correction on long_office](assets/videos/e2_long_office.gif)

Full-resolution videos: [`e1_bonsai.mp4`](assets/videos/e1_bonsai.mp4), [`e2_long_office.mp4`](assets/videos/e2_long_office.mp4).
Each run is rendered at its own camera poses and moves smoothly between them. At every keyframe, both renders are compared with the photo: each panel shows PSNR / LPIPS of the latest keyframe (tagged training or held-out), and the right panel also shows the change w.r.t. i3dgs (green = better, red = worse) and the running mean, which stays positive in both videos. The yellow box marks the region where the two renders differ most. Rendered with `scripts/render_compare.py` (see [Section 10](#10-batch-scripts)).

---

## 1. Setup

Tested with Python 3.12, PyTorch 2.7.1 and CUDA 12.8 (as i3dgs).

```bash
git clone --recursive <this-repository-url> i3dgs-project
cd i3dgs-project
conda create -n i3dgs python=3.12 -y
conda activate i3dgs
pip install hatchling
# pick the build matching your CUDA version at https://pytorch.org/
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt --no-build-isolation
pip install cupy-cuda12x
```

If `nvcc --version` fails, install CUDA inside the environment before PyTorch:
`conda install nvidia/label/cuda-12.8.0::cuda-nvcc` (use a version supported by your driver, see `nvidia-smi`).
`--recursive` is needed: the CUDA rasteriser and other libraries are git submodules. No packages beyond i3dgs's are needed.

Tests:

```bash
python scripts/test_lc_correction.py     # E2 unit tests
python scripts/test_depth_prior.py       # E3: differentiable inverse-depth render + loss (needs a GPU)
```

Data layout used by all scripts: `data/<dataset>/<scene>/images/...`, e.g. `data/MipNeRF360/garden`,
`data/TUM/rgbd_dataset_freiburg3_long_office_household`. TUM sequences are rectified with `scripts/rectify_tum.py`;
only the RGB images are used for training (`depth/` is read only by the optional evaluation `--depth_eval`).

## 2. Baseline (original i3dgs)

```bash
python train.py -s data/MipNeRF360/garden -m results/garden_i3dgs --test_hold 8
python train.py -s data/TUM/rgbd_dataset_freiburg2_desk -m results/fr2_desk_i3dgs --test_hold 30
```

`--test_hold N` holds out every N-th image for evaluation (8 for MipNeRF360, 30 for TUM in all experiments).
Each run writes `run_summary.json` (PSNR, SSIM, LPIPS, edge PSNR, time, per-frame metrics) and `test_images/`.

---

## 3. E1: Soft spawning

i3dgs spawns a Gaussian at pixel *u* with probability `s·(min(g,1) − min(g̃,1))`, where *g* and *g̃* are the LoG detail
responses of the photo and the current render. On real captures *g* never reaches 1, so the cap is inactive and the
probabilities are compressed. E1 adapts the range of the rule to the capture.

| `--spawn_mode` | Rule |
|---|---|
| `clip` *(default)* | original i3dgs rule |
| `stretch` | rescale *g* and *g̃* by a running reference of the *q*-th percentile of *g* (`--spawn_q`, `--spawn_ema`, floor `--spawn_q_min`), then a smooth limit with temperature `--spawn_T` |
| `stretch_eq` | `stretch`, rescaled so each keyframe spawns as many Gaussians (in expectation) as `clip` — **recommended E1 variant** |
| `sub_clip`, `softmin`, `softmax` | screening variants (subtract before clipping / smooth minimum / budgeted softmax with `--spawn_budget`) |

The spawn scaler *s* is `--init_proba_scaler` (default 2; `clip_s3` / `clip_s4` in the scripts = 3 / 4, i.e. more budget).

```bash
python train.py -s data/MipNeRF360/bonsai -m results/bonsai_e1 --test_hold 8 --spawn_mode stretch_eq
```

## 4. E2: Complete loop-closure correction

When i3dgs closes a loop it moves only the Gaussians currently on the GPU; nodes already offloaded to CPU keep their
drifted pose and come back uncorrected on a revisit (duplicated surfaces). E2 records for every stored node the loop
epoch it is corrected to and applies all pending corrections.

| Flag | Values | Meaning |
|---|---|---|
| `--lc_cpu_fix` | `off` *(default)*, `sync`, `async` | `async` (**recommended**): background thread + on-demand correction on reload; `sync`: correct everything inside the loop-closure call (blocks the capture) |
| `--lc_rotate_sh` | flag | also rotate SH bands 1–3 with the correction (measured effect < 0.001 dB; optional) |
| `--lc_fix_chunk` | int (65536) | nodes per background chunk |
| `--lc_paired_eval` | flag | evaluation only: render the **same** final model with stale and with corrected CPU nodes (`lc_paired.json`, `paired_frames.json`, `paired_images/`) |
| `--lc_interp`, `--lc_sim3` | `linear`/`geodesic`, `perkf`/`umeyama` | alternative interpolation / correction estimates (ablations) |
| `--lc_fuse`, `--lc_fuse_eval` | flags | fuse duplicated Gaussians at a loop (ablation) |

```bash
python train.py -s data/TUM/rgbd_dataset_freiburg3_long_office_household -m results/office_e2 --test_hold 30 \
    --lc_cpu_fix async --lc_rotate_sh
```

E2 only has work to do when Gaussians were offloaded **before** a loop closes. On short sequences the default
hierarchy offloads very little, so the experiments also use these offloading profiles (pure i3dgs hierarchy settings):

| Profile | Flags |
|---|---|
| default | none (merge when ≥ 200k sub-pixel Gaussians and ≥ 10 % of the active set) |
| `hier` (longer capture) | `--hierarchy_merge_min_count 20000 --hierarchy_merge_ratio 0.05 --hierarchy_screen_size_threshold 1.0 --hierarchy_cam_dist_threshold 0.3` |
| `stress` (small GPU budget) | `--hierarchy_merge_min_count 5000 --hierarchy_merge_ratio 0.02 --hierarchy_screen_size_threshold 2.0 --hierarchy_cam_dist_threshold 0.1 --hierarchy_recent_kf_skip 20 --hierarchy_update_freq 5` |

## 5. E3: Depth-agnostic geometry prior

On-the-fly input has no depth sensor. i3dgs already predicts a monocular inverse depth for each keyframe to place new
Gaussians; E3 keeps it (with an edge confidence) and adds a **shape** loss: the prediction is scaled and shifted to best
fit the rendered inverse depth at every step, and the confidence-weighted relative difference is added to the
photometric loss. The rendered inverse depth comes from a second rasterisation pass with `1/z` as colour (the native
inverse-depth output has no gradient).

| Flag | Default | Meaning |
|---|---|---|
| `--depth_prior_weight` | `0` (off) | weight λ_d of the depth loss (0.05–0.2 used) |
| `--depth_prior_mode` | `ssi` | `ssi`: refit scale/shift each step (robust to loop rescaling); `aligned`: use the spawn-time landmark-aligned map as is |
| `--depth_prior_every` | `1` | apply on every k-th step (reduces the extra render cost) |
| `--depth_prior_min_conf` | `0.25` | ignore pixels with lower confidence |
| `--depth_prior_decay` | `1.0` | weight multiplier reached at the end of capture |

```bash
python train.py -s data/TUM/rgbd_dataset_freiburg2_large_with_loop -m results/fr2_large_e3 --test_hold 30 \
    --depth_prior_weight 0.05
```

**Evaluation only** (TUM): `--depth_eval` compares test-view rendered depth with the sensor depth in `<scene>/depth`
after training (AbsRel, drift, shape error, floaters, quality of the monocular prediction) → `depth_eval.json`,
`depth_images/`. Summarise with `python scripts/depth_eval_table.py --root <results>`.

## 6. E4: Sharpness-focused optimisation

Blurred keyframes ask the model for smeared detail, and every keyframe gets a fixed budget of `--num_iterations` (30)
steps. Each keyframe gets a sharpness weight: Laplacian variance relative to the median of its ±W neighbouring
keyframes (so texture is not mistaken for sharpness), `w = clip(r^γ, w_min, 1)`.

| Flag | Default | Meaning |
|---|---|---|
| `--sharp_gamma` | `0` (off) | **reweighting**: the usual steps draw keyframes ∝ i3dgs probability × w (same budget) |
| `--sharp_extra_iters` | `0` (off) | **extra budget**: after the usual steps, this many extra steps per keyframe drawn mostly from sharp keyframes — **recommended: 20** |
| `--sharp_extra_gamma` | `2.0` | γ used by the extra steps |
| `--sharp_window` | `5` | neighbouring keyframes on each side for the local median |
| `--sharp_wmin` | `0.2` | minimum weight (a blurry keyframe is never dropped) |

```bash
python train.py -s data/TUM/rgbd_dataset_freiburg2_desk -m results/fr2_desk_e4 --test_hold 30 --sharp_extra_iters 20
```

## 7. Combining proposals

The flags are independent and can be combined, e.g. the recommended configuration for long captures with revisits:

```bash
python train.py -s <scene> -m <out> --test_hold 30 --lc_cpu_fix async --sharp_extra_iters 20 --spawn_mode stretch_eq
```

---

## 8. Capture orders

To test revisits and unordered input without new data, the input order can be changed (the test split is unchanged):

| Order | Flags |
|---|---|
| `seq` | none (original order) |
| `seg` | `--segment_order 0,2,1,3` (4 blocks, jump ahead and come back) |
| `seg6` | `--segment_order 0,3,1,4,2,5` |
| `shuf` | `--shuffle --shuffle_seed 1` |

`--segment_k K` sets the number of blocks; blocks missing from `--segment_order` are dropped.

## 9. Diagnostics

| Flag | Output |
|---|---|
| `--diag_testviews` (`--diag_steps 200`) | refines each test pose (and colour) against the frozen final model and renders ground-truth poses: separates pose error from map error → `diag_testviews.json`, `diag_images/` |
| `--depth_eval` | see E3 |
| `--lc_paired_eval` | see E2 |

## 10. Batch scripts

All scripts run several scenes × variants × repeats over the available GPUs (`GPUS="0 1 2 3"`), skip finished runs, and
write a summary table at the end. Run one batch at a time.

| Script | Experiment | Summary |
|---|---|---|
| `scripts/run_e1.sh` | E1 spawn modes | `scripts/compare_spawn.py --root <ROOT> --baseline clip` |
| `scripts/run_e2_paired.sh` | E2, orders × profiles, paired evaluation | `scripts/lc_table.py --root <ROOT>` |
| `scripts/run_e12.sh` | 2×2: i3dgs, E1, E2, E1+E2 | `compare_spawn.py`, `lc_table.py` |
| `scripts/run_e4.sh` | E3 / E4 variants: `mono-W`, `e2mono-W`, `sharp-G`, `extra-N` (baselines linked from `BASE_ROOT`) | `compare_spawn.py`, `depth_eval_table.py`, `sharp_tertiles.py` |

Example (E4, all scenes, 2 runs, i3dgs baselines linked from an earlier batch):

```bash
SCENES="MipNeRF360/garden MipNeRF360/bonsai MipNeRF360/counter TUM/rgbd_dataset_freiburg3_long_office_household TUM/rgbd_dataset_freiburg2_desk TUM/rgbd_dataset_freiburg2_large_with_loop" \
VARIANTS="sharp-2 extra-10 extra-20" REPEATS=2 LINK="i3dgs" LINK_MAX=3 BASE_ROOT=results/E12 ROOT=results/E5 \
EXTRA="--no-diag_testviews --no-depth_eval" GPUS="0 1 2 3 4 5 6 7" nohup bash scripts/run_e4.sh > e5.log 2>&1 &
```

`scripts/make_strips.py` (if present) renders the qualitative strips (ground truth | i3dgs | method, with zoomed crops).

Side-by-side walkthrough of two trained runs of the same scene: the path visits the keyframes both runs share
(training and held-out, in capture order) with interpolated frames in between; each run is rendered at its own poses,
with per-keyframe PSNR / LPIPS against the photo and a box on the largest difference:

```bash
python scripts/render_compare.py -a <run_A> -b <run_B> --data data/<dataset>/<scene> \
    --label_a "i3dgs" --label_b "E2" --out assets/videos/<name>
# --interp N: frames between keyframes; --fps: mp4 speed; --start/--end 0-1: part of the path;
# --gif_step / --gif_width / --gif_ms: GIF size and speed; --no_metrics: renders only
```

### Experimental: multi-map satellites

`--e3_satellites N` (with `--e3_sat_gpu`, `--e3_max_satellites`, …) starts separate reconstructions for frames that
cannot be registered yet and merges them into the main map afterwards (`scripts/run_e3_parallel.sh`,
`scripts/e3_merge.py`). It is not part of E1–E4.

---

## 11. Results (summary)

PSNR / LPIPS on held-out views; MipNeRF360 upper block, TUM lower block; E1, E2, E1+E2 mean of 3 runs, E4 of 2 runs.

| Scene | i3dgs | E1 (stretch_eq) | E2 | E1+E2 | E4 (extra-20) |
|---|---|---|---|---|---|
| garden | 25.29 / 0.213 | 25.35 / 0.200 | 25.29 / 0.214 | 25.33 / 0.199 | 25.28 / 0.204 |
| bonsai | 28.31 / 0.237 | 28.28 / 0.227 | 28.31 / 0.237 | 28.25 / 0.227 | 29.07 / 0.229 |
| counter | 26.69 / 0.235 | 26.72 / 0.224 | 26.67 / 0.235 | 26.74 / 0.224 | 27.06 / 0.223 |
| long_office | 21.04 / 0.285 | 20.57 / 0.302 | 22.85 / 0.246 | 21.98 / 0.273 | 21.58 / 0.270 |
| fr2_desk | 21.96 / 0.356 | 21.75 / 0.357 | 22.84 / 0.337 | 22.69 / 0.327 | 22.58 / 0.332 |

E3 reduces the surface-shape error of the reconstruction by 12–19 % where the map's own shape is poor (fr2_large),
without a measurable rendering gain. Capture-time cost: E1 ≈ +1 %, E2 ≈ 0 (≤ 26 ms main-thread time per run),
E3 +14–30 % (TUM), E4 extra-20 ≈ +20 % (TUM) / +41–47 % (MipNeRF360). Rendering speed of the final model is unchanged.
