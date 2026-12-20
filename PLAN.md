# Execution Plan: `!17-dec` Raw Ground-Truth Release & `5-fold_end_to_end` Pipeline

## Critical Constraints & Environment Facts
- **GPU Python interpreter**: ALWAYS use `d:\MasterProject\.venv\Scripts\python.exe` (PyTorch `2.6.0+cu124`, CUDA `True` on `NVIDIA GeForce RTX 4060 Laptop GPU` 8 GB, Ultralytics `8.4.101`, XGBoost `3.2.0`, OpenCV `5.0.0`, SciPy `1.17.1`, Matplotlib `3.11.1`, scikit-learn `1.9.0`, PyYAML `6.0.3`, PySide6 `6.11.1`). Plain `python` on PATH is CPU-only — DO NOT use it.
- **PowerShell path quoting**: `!17-dec` starts with `!` and `[original_FLIR_images]` has brackets; always quote paths in PowerShell (`-LiteralPath` or double/single quotes) and use Python `pathlib.Path` for all file ops.
- **Image numbering**: The 587 images are numbered with gaps up to `image_0627.jpg`. Always iterate over sorted names from `Dataset(core.DEFAULT_DATASET)` / `master_5fold_assignments.csv` (exact count = 587), never hardcode `1..587`.
- **Authoritative sources**:
  - YOLO RGB `.jpg` (587, 18.2 MB) & YOLO `.txt` labels (587, 6,921 lines, 1.68 MB): `d:\MasterProject\seg-bushings-to-assoc\image_*.jpg` and `image_*.txt` (0 hash mismatches vs `linkage_ground_truth.csv`; newer than `D:\ImageProcessingProject` on `image_0001.txt`).
  - Original FLIR radiometric `.jpg` (587, 545.1 MB): `d:\MasterProject\seg-bushings-to-assoc\[original_FLIR_images]\image_*.jpg`.
  - Celsius `.npy` arrays (587, 1,442.7 MB): `D:\ImageProcessingProject\seg-bushings-to-assoc\image_*.npy` (0 hash mismatches vs `revision_experiments/audit/image_metadata_587.csv`).
  - Association GT (2,741 rows: 2,378 `pair`, 199 `body_only`, 164 `joint_only`): `d:\MasterProject\seg-bushings-to-assoc\association_dataset66\matching_editor\linkage_ground_truth.csv` & `session_state.json`.
  - Joint Normal/Abnormal GT (2,542 joints: 2,237 `Normal` [2,094 pair + 143 singleton], 305 `Abnormal` [284 pair + 21 singleton]): via `matching_editor_counter_xgb.snapshot(output_dir)` + `native_labels(name, s, truth, labels, {})`.
  - Splits & metadata: `d:\MasterProject\revision_experiments\splits\master_5fold_assignments.csv` (587 rows; 48/48/50/48/48 verified abnormal images per fold; 117/117/120/116/117 total images) and `d:\MasterProject\revision_experiments\audit\image_metadata_587.csv` (587 rows).
  - Pretrained YOLO weights: `d:\MasterProject\revision_experiments\weights\yolo26n-seg.pt`.

---

## Part 1: `!17-dec` Raw Ground-Truth Release (`build_dataset_release.py`)

Output directory: `d:\MasterProject\!17-dec\` (~2.01 GB uncompressed folder, no `.zip` archive).

### Directory Layout
```text
!17-dec/
├── AGENT.md                        # Cross-agent operating guide (single source of truth)
├── AGENTS.md                       # Thin pointer for Codex
├── CLAUDE.md                       # Thin pointer for Claude Code
├── MEMORY.md                       # Append-only conversation & decision history
├── PLAN.md                         # Active technical plan
├── STATUS.md                       # Live milestone & resume tracker
├── yolo-gt.csv                     # 6,921 rows (2,577 body, 2,542 joint, 1,802 sa)
├── assoc-gt.csv                    # 2,741 rows (2,378 pair, 199 body_only, 164 joint_only)
├── xgboost-gt.csv                  # 2,542 rows (2,237 Normal, 305 Abnormal; 10%-eroded raw Celsius)
├── README.md
├── manifest.json
├── checksums_sha256.csv            # Excludes 5-fold_end_to_end/, labels.cache, and handoff docs
├── images/                         # 587 YOLO RGB .jpg
├── labels/                         # 587 YOLO polygon .txt
├── flir_original_images/           # 587 FLIR radiometric .jpg
├── thermal_npy/                    # 587 Celsius .npy
├── metadata/
│   ├── image_metadata_587.csv
│   └── master_5fold_assignments.csv
└── 5-fold_end_to_end/
```

### CSV Schemas (UTF-8 without BOM, deterministic sort)
1. **`yolo-gt.csv` (6,921 rows)**: `image`, `instance_id` (1-based `.txt` line), `class_id`, `class_name`, `image_width`, `image_height`, `bbox_xmin`, `bbox_ymin`, `bbox_xmax`, `bbox_ymax`, `bbox_width`, `bbox_height`, `center_x_px`, `center_y_px`, `mask_pixel_area`, `polygon_pixels`, `yolo_normalized_polygon` (verbatim raw `.txt` floats), `image_path`, `label_path`, `flir_image_path`, `npy_path`, `label_sha256`.
2. **`assoc-gt.csv` (2,741 rows)**: `image`, `group_id`, `kind` (`pair`/`body_only`/`joint_only`), `body_instance_id`, `joint_instance_id`, `body_center_x`, `body_center_y`, `joint_center_x`, `joint_center_y`, `body_anchor_x`, `body_anchor_y` (top-25px mean x, `min y`), `joint_anchor_x`, `joint_anchor_y` (mean x, `max y`), `dx_px`, `abs_dx_px`, `dy_px`, `euclidean_dist_px`, `reviewed`, `link_origin`, `effective_approval_status`, `label_sha256`.
3. **`xgboost-gt.csv` (2,542 rows)**:
   - Keys/labels: `image`, `group_id`, `group_type`, `joint_instance_id`, `body_instance_id`, `label` (`Normal`/`Abnormal`), `label_binary` (`0`/`1`), `dataset_folder_origin`, `cv_fold`.
   - Provenance: `npy_path`, `npy_sha256`, `label_sha256`, `erosion_percent` (`10.0`), `erosion_algorithm` (`l2_precise_min_bbox_v1`), `joint_original_pixels`, `joint_retained_pixels`, `joint_erosion_fallback`, `body_original_pixels`, `body_retained_pixels`, `body_erosion_fallback`.
   - 50 raw Celsius features (`17 J_*`, `17 B_*`, `16 D_*`) extracted via `MaskEroder` (`ticks=100`) and `thermal_features(...)` (empty `B_*`/`D_*` for `joint_only`).

---

## Part 2: `5-fold_end_to_end` Pipeline (`run_5fold_end_to_end.py`)

Location: `d:\MasterProject\!17-dec\5-fold_end_to_end\run_5fold_end_to_end.py` (CLI `--stages all|splits|yolo|assoc|xgb` and `--resume`).

1. **Stage 0 (`splits`) -> `folds/`**:
   - Leakage-free session/duplicate-grouped splits from `master_5fold_assignments.csv` (`48/48/50/48/48` verified abnormal images; `117/117/120/116/117` total images).
   - Per-fold `train_images.txt`, `val_images.txt`, `data.yaml`, `yolo-gt_{train,val}.csv`, `assoc-gt_{train,val}.csv`, `xgboost-gt_{train,val}.csv`, plus `folds/fold_summary.csv`.
2. **Stage 1 (`yolo`) -> `stage1_yolo/`**:
   - Retrain `YOLO26n-seg` from `revision_experiments/weights/yolo26n-seg.pt` on `!17-dec/images` & `!17-dec/labels` across all 5 folds (`epochs=100`, `patience=30`, `imgsz=640`, `batch=16`, `workers=4`, `cache="ram"`, `device=0`, `seed=42`, `mosaic=0.0`, `mixup=0.0`, `cutmix=0.0`, `copy_paste=0.0`, `close_mosaic=0`, `erasing=0.0`, `degrees=15.0`, `scale=0.2`, `shear=10.0`, `translate=0.0`, `perspective=0.0`, `fliplr=0.5`, `flipud=0.0`, `hsv_h=0.04`, `hsv_s=0.25`, `hsv_v=0.15`, `bgr=0.0`).
   - OOF inference (`conf=0.50`, `iou=0.70`, `imgsz=640`, `max_det=300`, `retina_masks=True`) saved as `oof_predictions/{stem}.npz` + `.json`.
   - Per-fold `fold_{k}_results.json`, `yolo_5fold_metrics.csv`, `yolo_5fold_summary.json`.
3. **Stage 2 (`assoc`) -> `stage2_assoc/`**:
   - Hungarian association (`max_dx=50.0`, `min_dy=-20.0`, `max_dy=60.0`) on OOF predicted bodies & joints; 1-to-1 IoU >= 0.50 GT matching.
   - Extract 10%-eroded raw Celsius `J_*`/`B_*`/`D_*` from predicted masks + `!17-dec/thermal_npy/`, then engineer `Pond_XGB`'s exact 23 features (`BJ_ENGINEERED_COLS`: 17 curated Celsius + `J_Hotspot_Spread`, `D_Spread`, Kelvin `Ratio_J_B_Max`, `Phase_Diff_J_Max_all_joints`, `Phase_Diff_D_Max`, `Phase_Diff_D_Top5`; `NaN` on `joint_only` body/delta fields).
   - Outputs: `oof_associated_joints.csv`, `assoc_5fold_metrics.csv`, `assoc_5fold_summary.json`.
4. **Stage 3 (`xgb`) -> `stage3_xgboost/`**:
   - Single unified `XGBClassifier` (`n_estimators=300`, `learning_rate=0.02`, `max_depth=4`, `min_child_weight=2`, `gamma=0.1`, `subsample=0.85`, `colsample_bytree=0.85`, `scale_pos_weight=n_neg/n_pos` per training fold, `eval_metric="logloss"`, `random_state=42`) trained on GT masks (`xgboost-gt.csv`, `cv_fold != k`, 23 `BJ_ENGINEERED_COLS`).
   - Evaluate End-to-End OOF (GT-matched + spurious FP alarms + missed Stage-1 GT abnormal joints) AND Oracle GT OOF, with subpopulation breakdown (`body_joint`, `joint_only`, `all`) and threshold sweep (`0.40..0.60`).
   - Full Feature Importance suite across all 23 features: XGBoost `gain`, `total_gain`, `weight`, `cover`; OOF Permutation Importance (`n_repeats=20`, F1 & PR-AUC); exact native TreeSHAP (`pred_contribs=True`).
   - Plots (`plots/*.png`), `end_to_end_summary.json`, `README.md`.

---

## Verification & Resumption
- Verification: `d:\MasterProject\.venv\Scripts\python.exe d:\MasterProject\build_dataset_release.py --output d:\MasterProject\!17-dec --verify-only` + leakage & artifact assertions after Stage 3.
- Resume command if interrupted:
  `d:\MasterProject\.venv\Scripts\python.exe d:\MasterProject\!17-dec\5-fold_end_to_end\run_5fold_end_to_end.py --resume`

---

## Part 4: Complete 3-Stage 5-Fold Tables & Reference-Style Bar Charts (`2026-12-18`)
- Script: `d:\MasterProject\!17-dec\5-fold_end_to_end\build_complete_e2e_tables_and_charts.py`
- Tables: `complete_end_to_end_5fold_table.csv`, `complete_end_to_end_5fold_table.md`, `stage3_xgboost\xgb_5fold_metrics_operational.csv`
- Charts: `stage2_assoc\plots\assoc_5fold_barchart.png`, `stage3_xgboost\plots\xgb_5fold_operational_barchart.png`, `complete_3stage_5fold_barchart.png`, `cross_stage_f1_comparison_5fold.png`

---

## Part 5: 2-Branch Routed XGBoost (`stage3_xgboost_2branch/`, `2026-12-18`)
- Script: `d:\MasterProject\!17-dec\5-fold_end_to_end\run_stage3_2branch.py`
- **Branch 1 (`Model A`, Body-Joint)**: 23 `BJ_ENGINEERED_COLS` features, `XGB_PARAMS`, `scale_pos_weight = n_neg / n_pos`; scores `body_joint` rows.
- **Branch 2 (`Model B1`, Joint-Only + Unmatched)**: 7 `JO_ALL_COLS` features (`J_Max`, `J_Top5Mean`, `J_P99`, `J_Mean`, `J_SD`, `J_PixelCount`, `Phase_Diff_J_Max_all_joints`), trained on `body_joint` (weight `1.0`) + `joint_only` (weight `10.0`), `scale_pos_weight = 1.0`, `XGB_PARAMS`; scores all `joint_only` rows (genuine singletons + unmatched joints whose body was missed/unlinked in Stage 1/2).
- **Training Regimes Compared Side-by-Side**:
  1. `gt_trained`: trained per fold `k` on GT masks (`xgboost-gt.csv`, `cv_fold != k`).
  2. `oof_trained`: trained per fold `k` on Stage 2 OOF GT-matched rows (`oof_associated_joints.csv`, `fold != k`, `is_gt_matched == 1`).
- **Outputs**: `stage3_xgboost_2branch/` (models, OOF predictions, per-fold & subpopulation metrics, `unified_vs_2branch_comparison.csv`/`.md`, Branch A & Branch B1 feature importances, and reference-style plots).

---

## Part 6: Master All-Stages End-to-End Tables (`master_tables/`, `2026-12-19`)
- Script: `d:\MasterProject\!17-dec\5-fold_end_to_end\build_master_all_stages_table.py`
- Outputs:
  - `master_tables\stage1_yolo_all_folds_oof.csv`
  - `master_tables\stage2_assoc_all_folds_oof.csv`
  - `master_tables\stage3_all_variants_folds_oof.csv`
  - `master_tables\master_e2e_one_glance_folds_oof.csv`
  - `master_all_stages_5fold_tables.md`
