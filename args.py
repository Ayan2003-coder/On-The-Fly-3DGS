#
# Copyright (C) 2025 - 2026, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import argparse
import os

def get_args():
    parser = argparse.ArgumentParser(description="Options for data loading and training")

    ## Data and Images
    parser.add_argument('-s', '--source_path', type=str, required=True,
                        help="Path to the data folder (should have sparse/0/ if using COLMAP or evaluating poses)")
    parser.add_argument('-i', '--images_dir', type=str, default="images",
                        help="source_path/images_dir is the path to the images (with extensions jpg, png, jpeg, or webp).")
    parser.add_argument('--masks_dir', type=str, default="", 
                        help="If set, source_path/masks_dir is the path to optional masks to apply to the images before computing loss (png).")
    parser.add_argument('--num_loader_threads', type=int, default=4,
                        help="Number of workers to load and prepare input images")
    parser.add_argument('--downsampling', type=float, default=-1.0, help="Downsampling ratio for input images")
    parser.add_argument('--start_at', type=int, default=0,
                        help="Number of frames to skip from the dataset.")
    parser.add_argument('--shuffle', action='store_true',
                        help="Shuffle the input images with a fixed random seed.")
    parser.add_argument('--shuffle_seed', type=int, default=0,
                        help="Random seed used by --shuffle (default 0 = original behaviour)")
    # ---- E3: parallel maps for disconnected captures ----
    parser.add_argument('--e3_satellites', type=int, default=0,
                        help="E3: number of pre-warmed satellite map processes (0 = original i3dgs)")
    parser.add_argument('--e3_sat_gpu', type=str, default="1", help="E3: CUDA device for satellite processes")
    parser.add_argument('--e3_queue', type=str, default="", help="E3 (internal): run as a satellite reading frame names from this file")
    parser.add_argument('--e3_min_group', type=int, default=0,
                        help="E3: connected shelved frames needed to start a satellite (0 = --num_keyframes_miniba_bootstrap)")
    parser.add_argument('--e3_link_k', type=int, default=5, help="E3: shelved frames checked per new shelved frame (VPR shortlist)")
    parser.add_argument('--e3_min_matches', type=int, default=100, help="E3: verified matches needed to link two frames")
    parser.add_argument('--e3_max_satellites', type=int, default=3,
                        help="E3: at most this many satellite processes on --e3_sat_gpu, the waiting standby included "
                             "(each takes ~9 GB); further disconnected groups stay on the shelf as in i3dgs")
    parser.add_argument('--e3_max_overlap_pct', type=float, default=2.0,
                        help="E3: reject a merge when keyframes posed by both maps end up further apart than this "
                             "(median, %% of the main map's extent)")
    parser.add_argument('--e3_keep_standby', action=argparse.BooleanOptionalAction, default=True,
                        help="E3: launch a new standby satellite whenever one is used")
    parser.add_argument('--e3_merge_k', type=int, default=5, help="E3 merge: main keyframes matched per satellite keyframe")
    parser.add_argument('--e3_ransac_iters', type=int, default=2000)
    parser.add_argument('--e3_ransac_tau', type=float, default=0.05, help="E3 merge: inlier threshold, fraction of map spread")
    parser.add_argument('--e3_min_inliers', type=int, default=50)
    parser.add_argument('--segment_k', type=int, default=0,
                        help="Number of equal segments for --segment_order (default: its length). With a larger value, "
                             "segments missing from --segment_order are dropped, e.g. --segment_k 3 --segment_order 0,2")
    parser.add_argument('--segment_order', type=str, default="",
                        help="Split the sorted sequence into K equal contiguous segments and feed them in this order, "
                             "e.g. '0,2,1' (A, C, B). Applied after --shuffle if both are given. Test split is unchanged.")

    parser.add_argument('--sh_degree', type=int, default=3)

    ## COLMAP options
    parser.add_argument('--eval_poses', action='store_true',
                        help="Compare poses to COLMAP")
    parser.add_argument('--use_colmap_poses', action='store_true',
                        help="Load COLMAP data for pose and intrinsics initialization")

    ## Learning Rates
    parser.add_argument('--lr_poses', type=float, default=1e-5, help="Pose learning rate")
    parser.add_argument('--position_lr', type=float, default=0.00005, 
                        help="Initial position learning rate")
    parser.add_argument('--feature_lr', type=float, default=0.01, help="Feature learning rate")
    parser.add_argument('--opacity_lr', type=float, default=0.1, help="Opacity learning rate")
    parser.add_argument('--scaling_lr', type=float, default=0.02, help="Scaling learning rate")
    parser.add_argument('--rotation_lr', type=float, default=0.005, help="Rotation learning rate")
    parser.add_argument('--adam_beta1', type=float, default=0.5, help="Adam beta1 (momentum)")
    parser.add_argument('--adam_beta2', type=float, default=0.99, help="Adam beta2 (second moment)")
    parser.add_argument('--lr_colour_corr', type=float, default=1e-3, 
                        help="Exposure compensation learning rate")
    parser.add_argument('--exposure_adam_beta1', type=float, default=0.2, help="Adam beta1 for exposure/colour optimizer")
    parser.add_argument('--exposure_adam_beta2', type=float, default=0.995, help="Adam beta2 for exposure/colour optimizer")
        
    ## Training schedule and losses
    parser.add_argument('--lambda_dssim', type=float, default=0.15, help="Weight for DSSIM loss")
    parser.add_argument('--num_iterations', type=int, default=30,
                        help="Number of training iterations per keyframe")
    parser.add_argument('--save_at_finetune_epoch', type=int, nargs='+', default=[],
                        help="Enable finetuning after the initial on-the-fly reconstruction and save the scene at the end of the specified epochs when fine-tuning.")
    parser.add_argument('--use_last_frame_proba', type=float, default=0.05,
                        help="Probability of using the last registered frame for each training iteration")
    ## Pose initialization options
    # Matching
    parser.add_argument('--min_displacement', type=float, default=2.0e-2,
                        help="Minimum median keypoint displacement for a new keyframe to be added. Relative to the image diagonal.")
    parser.add_argument('--min_init_matches_count', type=int, default=200,
                        help="Minimum number of matched keypoints for a frame to be considered.")
    parser.add_argument('--min_bootstrap_matches_count', type=int, default=400,
                        help="Minimum number of matched keypoints during bootstrap (initial pair selection and frame shelving).")
    parser.add_argument('--num_kpts', type=int, default=4096,
                        help="Number of keypoints to extract from each image")
    parser.add_argument('--match_min_cossim', type=float, default=0.82,
                        help="Minimum cosine similarity for mutual nearest neighbor feature matching")
    parser.add_argument('--match_max_error', type=float, default=1.5e-3,
                        help="Maximum reprojection error for matching keypoints, proportion of the image width. This is used to filter outliers and discard points at triangulation.")
    parser.add_argument('--fundmat_samples', type=int, default=1000,
                        help="Maximum number of set of matches used to estimate the fundamental matrix for outlier removal")
    parser.add_argument('--lg_n_layers', type=int, default=None,
                        help="Number of LightGlue transformer layers (default: 6). Fewer layers = faster matching with some quality tradeoff.")
    parser.add_argument('--min_num_inliers', type=int, default=50,
                        help="The keyframe will be added only if the number of inliers is greater than this value")
    parser.add_argument('--min_3d_points', type=int, default=500,
                        help="Minimum number of 3D points required to add a keyframe")
    parser.add_argument('--min_match_count', type=int, default=10,
                        help="Minimum number of matches required when matching keyframes")
    parser.add_argument('--min_matches_edge', type=int, default=500,
                        help="Minimum number of matches for an edge to be considered robust")
    parser.add_argument('--use_lightglue', action=argparse.BooleanOptionalAction, default=True,
                        help="Use LighterGlue matcher instead of mutual NN")
    parser.add_argument('--use_rotated_descriptors', action=argparse.BooleanOptionalAction, default=True,
                        help="Extract descriptors for all 4 rotations (0°, 90°, 180°, 270°) for rotation-invariant matching")
    # Depth Anything 3 options
    parser.add_argument('--da3_model_dir', type=str, default="depth-anything/DA3-BASE",
                        help="Depth Anything 3 model name or local path.")
    # Initial mini bundle adjustment
    parser.add_argument('--num_keyframes_miniba_bootstrap', type=int, default=8,
                        help="Number of first keyframes accumulated for pose and focal estimation before optimization")
    parser.add_argument('--num_pts_miniba_bootstrap', type=int, default=8*250,
                        help="Number of keypoints considered for initial mini bundle adjustment")
    parser.add_argument('--iters_miniba_bootstrap', type=int, default=75)
    # Bootstrap scale normalization
    parser.add_argument('--scale_depth_target', type=float, default=1.0,
                        help="Target depth value used to normalize the initial scene scale")
    parser.add_argument('--scale_depth_quantile', type=float, default=0.2,
                        help="Depth quantile used for initial scene scale normalization")
    # Focal estimation
    parser.add_argument('--fix_focal', action='store_true',
                        help="If set, will use init_focal or init_fov without reoptimizing focal")
    parser.add_argument('--init_focal', type=float, default=-1.0, 
                        help="Initial focal length in pixels. If not set, will use init_fov or be set as 0.7*width of the image if init_fov is also not set")
    parser.add_argument('--init_fov', type=float, default=-1.0, 
                        help="Initial horizontal FoV in degrees. Used only if init_focal is not set")
    # Incremental pose optimization
    parser.add_argument('--triangulator_max_error', type=float, default=3e-3,
                        help="Maximum reprojection error for triangulation, proportion of the image diagonal")
    parser.add_argument('--triangulator_min_dis', type=float, default=1e-3,
                        help="Minimum disparity threshold for triangulation, proportion of the image diagonal")
    parser.add_argument('--num_prev_keyframes_miniba_incr', type=int, default=5,
                        help="Number of previous keyframes for incremental pose initialization")
    parser.add_argument('--num_prev_keyframes_check', type=int, default=20,
                        help="Number of previous keyframes to check for matches with new keyframe")
    parser.add_argument('--pnp_max_error', type=float, default=5e-3,
                        help="Maximum reprojection error for PnP RANSAC, proportion of the image diagonal.")
    parser.add_argument('--ba_outlier_threshold', type=float, default=6e-3,
                        help="Hard outlier rejection threshold for bundle adjustment, proportion of the image diagonal.")
    parser.add_argument('--pnpransac_samples', type=int, default=2000,
                        help="Number of set of 2D-3D matches used to estimate the initial pose and outlier removal")
    parser.add_argument('--num_pts_miniba_incr', type=int, default=2000,
                        help="Number of keypoints considered for initial mini bundle adjustment")
    parser.add_argument('--iters_miniba_incr', type=int, default=40)
    parser.add_argument('--huber_delta_ratio', type=float, default=1.0,
                        help="Huber delta as a fraction of ba_outlier_threshold for incremental and local BA (0 to disable)")
    parser.add_argument('--baseline_thresh', type=float, default=1e2,
                        help="Minimum scale_depth_quantile to baseline ratio required for sufficient parallax")
    # Bundle adjustment
    parser.add_argument('--deterministic_poses', action=argparse.BooleanOptionalAction, default=False,
                        help="Deterministic pose estimation. Slower and incompatible with lr_poses")
    parser.add_argument('--ba_min_pts_per_keyframe', type=int, default=50,
                        help="Minimum number of BA points per keyframe required to run optimization")
    parser.add_argument('--global_ba_pts_per_keyframe', type=int, default=200,
                        help="Number of points per keyframe to select for global bundle adjustment")
    parser.add_argument('--num_global_ba_rounds', type=int, default=0,
                        help="Number of global BA rounds to run each time a keyframe is added")
    # Local BA
    parser.add_argument('--num_keyframes_localba', type=int, default=20)
    parser.add_argument('--num_pts_localba', type=int, default=20*1000)
    parser.add_argument('--iters_localba', type=int, default=10)
    parser.add_argument('--localba_outlier_mad_scale', type=float, default=-1.0,
                        help="If > 0, local BA also rejects observations with error above median + this*MAD. "
                             "-1 disables.")
    parser.add_argument('--opt_f_until', type=int, default=50)
    parser.add_argument('--localba_fixed_ratio', type=float, default=0.3,
                        help="Fraction of local BA keyframes randomly fixed during each optimization iteration")
    # Loop closure
    parser.add_argument('--min_loop_size', type=int, default=10,
                        help="If the shortest matching path between two keyframes is longer than this, we consider them far apart")
    parser.add_argument('--lc_move_gaussians', action=argparse.BooleanOptionalAction, default=True,
                        help="Move Gaussians after loop closure")
    # ---- E2: complete map correction after loop closure (course project) ----
    parser.add_argument('--lc_cpu_fix', type=str, default='off', choices=['off', 'sync', 'async'],
                        help="Loop-closure correction of hierarchy nodes held in CPU memory. "
                             "off: original i3dgs, CPU nodes stay stale (only counted); "
                             "sync: correct them in the main thread at loop closure; "
                             "async: background thread, plus on-demand correction before a node is reloaded")
    parser.add_argument('--lc_rotate_sh', action=argparse.BooleanOptionalAction, default=False,
                        help="Rotate the SH colour coefficients of loop-corrected Gaussians (GPU and CPU)")
    # Monocular geometry prior (no sensor / GT depth: the target is i3dgs's own Depth-Anything prediction from RGB,
    # aligned per tile to the triangulated landmarks when the keyframe spawns Gaussians).
    parser.add_argument('--depth_prior_weight', type=float, default=0.0,
                        help="Weight of the monocular inverse-depth loss on training keyframes (0 = off)")
    parser.add_argument('--depth_prior_mode', type=str, default="ssi", choices=["ssi", "aligned"],
                        help="ssi: per-step weighted least-squares scale/shift of the mono map to the render (robust to "
                             "later Sim(3) loop corrections); aligned: use the spawn-time landmark-aligned map as is")
    parser.add_argument('--depth_prior_every', type=int, default=1,
                        help="Apply the depth loss on every k-th optimisation step (bounds the extra render cost)")
    parser.add_argument('--depth_prior_min_conf', type=float, default=0.25,
                        help="Pixels with mono-depth edge confidence below this are ignored")
    parser.add_argument('--depth_prior_decay', type=float, default=1.0,
                        help="Weight multiplier reached at the end of capture (linear in capture progress, "
                             "1 = constant); finetuning uses the end value")
    # Sharpness-weighted training (blur prior). Off by default (gamma 0 = original i3dgs sampling).
    parser.add_argument('--sharp_gamma', type=float, default=0.0,
                        help="Down-weight blurry keyframes in training sampling: w_k = clip((S_k / local median S)^gamma, "
                             "sharp_wmin, 1), S = variance of the image Laplacian (0 = off)")
    parser.add_argument('--sharp_window', type=int, default=5,
                        help="Neighbouring training keyframes on each side used for the local sharpness median")
    parser.add_argument('--sharp_wmin', type=float, default=0.2,
                        help="Minimum training weight of a blurry keyframe (keeps every keyframe in training)")
    parser.add_argument('--sharp_extra_iters', type=int, default=0,
                        help="After the usual --num_iterations steps per new keyframe, this many EXTRA steps whose "
                             "keyframe is drawn with weight training_proba * w_k(sharp_extra_gamma), i.e. mostly sharp "
                             "keyframes (0 = off; the usual steps are unchanged)")
    parser.add_argument('--sharp_extra_gamma', type=float, default=2.0,
                        help="Sharpness exponent of the weights used by the extra steps")
    parser.add_argument('--depth_eval', action=argparse.BooleanOptionalAction, default=False,
                        help="At save, TUM only: compare test-view rendered depth with the sensor depth in <source>/depth "
                             "(evaluation only, never used for training); writes depth_eval.json and depth_images/")
    parser.add_argument('--diag_testviews', action=argparse.BooleanOptionalAction, default=False,
                        help="At save: per test view, tracked vs colour-refined vs pose-refined vs GT-pose PSNR (diag_testviews.json)")
    parser.add_argument('--diag_steps', type=int, default=200, help="Adam steps of the test-view pose refinement")
    parser.add_argument('--lc_paired_eval', action=argparse.BooleanOptionalAction, default=False,
                        help="With --lc_cpu_fix off: after the normal evaluation, render the test frames again with the "
                             "still-stale CPU nodes corrected (same model), and write lc_paired.json")
    parser.add_argument('--lc_interp', type=str, default='linear', choices=['linear', 'geodesic'],
                        help="E2 step 4b: spread the loop correction along the backbone by linear 6D interpolation "
                             "(i3dgs) or by the Sim(3) geodesic exp(w log T)")
    parser.add_argument('--lc_sim3', type=str, default='perkf', choices=['perkf', 'umeyama'],
                        help="E2 step 4a: per-keyframe correction (i3dgs) or one closed-form Sim(3) fitted to the "
                             "new side's landmarks before/after the welding bundle adjustment")
    parser.add_argument('--lc_fuse', action=argparse.BooleanOptionalAction, default=False,
                        help="E2 step 3: at loop closure, remove the weaker copy of duplicate Gaussians across the loop")
    parser.add_argument('--lc_fuse_eval', action=argparse.BooleanOptionalAction, default=False,
                        help="E2 step 3: at the end, evaluate the same model again with duplicates across each loop removed")
    parser.add_argument('--lc_paired_save_k', type=int, default=4,
                        help="Paired evaluation: save side-by-side images (GT | stale | corrected | ... | fused) for the "
                             "k frames that change most per comparison (0 = none)")
    parser.add_argument('--lc_fuse_kf_margin', type=int, default=5,
                        help="Keyframes on either side of the welding window that count as that side of the loop")
    parser.add_argument('--lc_fuse_tau_d', type=float, default=1.0,
                        help="Duplicate test: Mahalanobis distance under the summed covariances")
    parser.add_argument('--lc_fuse_tau_c', type=float, default=0.1,
                        help="Duplicate test: max per-channel difference of base colour (RGB, 0-1)")
    parser.add_argument('--lc_fix_chunk', type=int, default=65536,
                        help="Nodes corrected per background step (the hierarchy lock is released between steps)")

    ## Rendering
    parser.add_argument('--render_near_plane', type=float, default=0.01,
                        help="Near clipping plane distance for rasterizer")
    parser.add_argument('--render_far_plane', type=float, default=10000.0,
                        help="Far clipping plane distance for rasterizer")
    ## Gaussian pruning options
    parser.add_argument('--prune_opacity_threshold', type=float, default=0.05,
                        help="Gaussians with opacity below this threshold are pruned")
    parser.add_argument('--prune_max_screen_size', type=float, default=0.5,
                        help="Gaussians whose screen size exceeds this fraction of image diagonal are pruned")
    parser.add_argument('--coarse_removal_count', type=int, default=20,
                        help="Remove a Gaussian if it is the main contributor for at least this many accurately-sampled new points (i.e. it is coarser than the incoming geometry). Set to 0 to disable coarse-primitive removal.")
    parser.add_argument('--coarse_removal_kf_window', type=int, default=10,
                        help="Protect Gaussians created within this many keyframes of the current one from coarse-primitive removal")

    ## Gaussian initialization options
    parser.add_argument('--depth_conf_threshold', type=float, default=0.25,
                        help="Minimum monocular depth confidence required to use a sampled point for Gaussian initialization")
    parser.add_argument('--min_pts3d_for_depth_align', type=int, default=10,
                        help="Minimum number of 3D-tracked points required to run monocular depth alignment")
    parser.add_argument('--occlusion_depth_factor', type=float, default=1.5,
                        help="Sampled points with depth exceeding this factor times the rendered depth are discarded as occluded")
    parser.add_argument('--init_proba_scaler', type=float, default=2.0,
                        help="Scale the laplacian-based probability of using a pixel to make a new Gaussian primitive. Set to 0 to only use triangulated points.")
    # ---- E1: soft spawning (course project) ----
    parser.add_argument('--spawn_mode', type=str, default='clip',
                        choices=['clip', 'sub_clip', 'softmin', 'softmax', 'stretch', 'stretch_eq'],
                        help="How the LoG norms of input (g) and render (g~) become a spawn probability. "
                             "clip: original, s*(min(g,1)-min(g~,1)); "
                             "sub_clip: subtract before clipping, s*(g-g~); "
                             "softmin: smooth minimum with temperature --spawn_T instead of min(.,1); "
                             "softmax: budgeted softmax over the deficit g-g~, K*softmax((g-g~)/T). "
                             "Gaussian sizes always use the original s*min(g,1), except softmin which uses its own P_L.")
    parser.add_argument('--spawn_T', type=float, default=0.1,
                        help="Temperature for --spawn_mode softmin / softmax")
    parser.add_argument('--spawn_q', type=float, default=0.99,
                        help="stretch modes: percentile of the input LoG norm that is mapped to --spawn_target")
    parser.add_argument('--spawn_target', type=float, default=1.0,
                        help="stretch modes: value the reference percentile is mapped to (1.0 = strongest edges reach the soft limit)")
    parser.add_argument('--spawn_q_min', type=float, default=0.05,
                        help="stretch modes: lower bound on the reference, so blurry or flat frames are not amplified")
    parser.add_argument('--spawn_ema', type=float, default=0.1,
                        help="stretch modes: weight of the current frame in the running reference (1 = per-frame only)")
    parser.add_argument('--spawn_budget', type=float, default=0,
                        help="softmax only: expected new Gaussians per keyframe (K). "
                             "0 = match the expected count of the original rule on the same frame")
    parser.add_argument('--init_opacity_accurate', type=float, default=0.1,
                        help="Initial opacity for depth-sampled Gaussians at accurately tracked points")
    parser.add_argument('--init_opacity_inaccurate', type=float, default=0.02,
                        help="Initial opacity for depth-sampled Gaussians at inaccurately tracked points")
    parser.add_argument('--init_opacity_triangulated', type=float, default=0.3,
                        help="Initial opacity for triangulated Gaussians")
    parser.add_argument('--skip_gs', action=argparse.BooleanOptionalAction, default=False,
                        help="Skip Gaussian splatting reconstruction")    

    ## Hierarchy options
    parser.add_argument('--hierarchy', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--hierarchy_update_freq', type=int, default=10,
                        help="Run hierarchy creation every this many keyframes")
    parser.add_argument('--render_tau', type=float, default=1.0,
                        help="Initial render opacity threshold tau for hierarchy cut (can be adjusted at runtime in viewer)")

    parser.add_argument('--num_neighbors_for_hierarchy', default=4, type=int,
                        help="Number of neighbors to consider when building the Gaussian hierarchy.")
    parser.add_argument('--hierarchy_max_screen_size', type=float, default=2.0,
                        help="Maximum screen size (in pixels) clamped when merging Gaussians into hierarchy nodes")
    parser.add_argument('--hierarchy_screen_size_threshold', type=float, default=0.5,
                        help="Screen size threshold below which Gaussians are candidates for coarsening")
    parser.add_argument('--hierarchy_cam_dist_threshold', type=float, default=1.0,
                        help="Camera distance threshold below which Gaussians are not coarsened")
    parser.add_argument('--hierarchy_recent_kf_skip', type=int, default=50,
                        help="Gaussians placed within this many keyframes are not candidates for coarsening")
    parser.add_argument('--hierarchy_merge_ratio', type=float, default=0.1,
                        help="Minimum fraction of total Gaussians that must be coarsenable to trigger hierarchy creation")
    parser.add_argument('--hierarchy_merge_min_count', type=int, default=200_000,
                        help="Minimum absolute count of coarsenable Gaussians to trigger hierarchy creation")


    ## Depth alignment
    parser.add_argument('--depth_edge_conf_variance', type=float, default=0.2,
                        help="Variance parameter for monocular depth edge confidence (lower = sharper falloff near edges)")
    parser.add_argument('--depth_align_outlier_mult', type=float, default=5.0,
                        help="Error deviation multiplier for outlier rejection during robust depth alignment")
    parser.add_argument('--depth_grid_outlier_mult', type=float, default=7.0,
                        help="Error deviation multiplier for outlier rejection during grid-based depth alignment")
    parser.add_argument('--depth_grid_size', type=int, default=4,
                        help="Grid resolution (NxN) for spatially-varying depth alignment (0 to disable grid alignment)")
    parser.add_argument('--depth_grid_min_pts_per_block', type=int, default=10,
                        help="Minimum points per grid block to use local depth alignment scale")
    parser.add_argument('--depth_grid_min_kpts_per_block', type=int, default=30,
                        help="Minimum keypoints per grid block for valid block-level depth alignment")
    parser.add_argument('--depth_grid_scale_tolerance', type=float, default=0.5,
                        help="Maximum fractional deviation of per-block scale from global scale")

    ## Training proba update
    parser.add_argument('--training_proba_update_freq', type=int, default=50,
                        help="Update training probabilities and offload inactive keyframes every this many keyframes")

    ## Keyframe management
    parser.add_argument('--max_active_keyframes', type=int, default=250,
                        help="Maximum number of keyframes to keep in GPU memory. Will start offloading keyframes to CPU if this number is exceeded.")
    parser.add_argument('--num_closest_active_keyframes', type=int, default=50,
                        help="Number of spatially closest keyframes to the last frame that are always kept active for training")
    parser.add_argument('--min_training_proba', type=float, default=0.1,
                        help="Minimum training probability threshold below which keyframes are offloaded to CPU")
    parser.add_argument('--gpu_mem_clear_fraction', type=float, default=0.95,
                        help="Fraction of total GPU memory in use (from the driver's free/total, so other processes count too) above which gc.collect() and torch.cuda.empty_cache() are forced")

    ## Evaluation
    parser.add_argument('--test_hold', type=int, default=-1, 
                        help="Holdout for test set, will exclude every test_hold image from the Gaussian optimization and use them for testing. The test frames will still be used for training the pose. If set to -1, no keyframes will be excluded from training.")
    parser.add_argument('--test_frequency', type=int, default=-1, 
                        help="Test and get metrics every test_frequency keyframes")
    parser.add_argument('--display_runtimes', action='store_true',
                        help="Display runtimes for each step in the tqdm bar")

    ## Checkpoint options
    parser.add_argument('-m', '--model_path', default="", 
                        help="Directory to store the renders from test view and checkpoints after training. If not set, will be set to results/xxxxxx.")
    parser.add_argument('--save_every', default=-1, type=int, 
                        help="Frequency of saving an intermediate model w.r.t input frames.")
    parser.add_argument('--save_keyframes', action='store_true', 
                        help="Save keyframe images to model_path/images")

    ## Viewer
    parser.add_argument('--viewer_mode', choices=['local', 'server', 'none'], default='none')
    parser.add_argument('--ip', type=str, default="0.0.0.0",
                        help="Interface for the viewer server to listen on, if using server viewer_mode. 0.0.0.0 allows remote viewer clients, use 127.0.0.1 to restrict to local connections.")
    parser.add_argument('--port', type=int, default=6009,
                        help="Port for the viewer server to listen on, if using server viewer_mode")
    parser.add_argument('--keep_alive', action='store_true',
                        help="Keep the viewer alive after training completes")

    args = parser.parse_args()

    ## Set the output directory if not specified
    if args.model_path == "":
        i = 0
        while os.path.exists(f"results/{i:06d}"):
            i += 1
        args.model_path = f"results/{i:06d}"

    return args
