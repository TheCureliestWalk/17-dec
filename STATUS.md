# Pipeline Status Tracker (`!17-dec`)

Last Updated: 2026-12-19 16:15:00 +0700
Python Runtime: `d:\MasterProject\.venv\Scripts\python.exe` (CUDA RTX 4060 Laptop 8 GB)

## Resume Instructions (if interrupted or quota reached)
1. Read `AGENT.md` -> `MEMORY.md` -> `STATUS.md` -> `PLAN.md` in `d:\MasterProject\!17-dec\`.
2. Check checklist below to see the last completed step/fold.
3. Run:
   - If Part 1 is incomplete: `d:\MasterProject\.venv\Scripts\python.exe d:\MasterProject\build_dataset_release.py --output d:\MasterProject\!17-dec`
   - If Part 1 is done and Part 2 is incomplete: `d:\MasterProject\.venv\Scripts\python.exe d:\MasterProject\!17-dec\5-fold_end_to_end\run_5fold_end_to_end.py --resume`
   - To run only Stage 2 & 3 after Stage 1 finishes: `d:\MasterProject\.venv\Scripts\python.exe d:\MasterProject\!17-dec\5-fold_end_to_end\run_5fold_end_to_end.py --stages assoc,xgb`

---

## Milestone Checklist

### Part 1: Raw Ground-Truth Release (`!17-dec/`)
- [x] Initialize `PLAN.md` and `STATUS.md`
- [x] Create `build_dataset_release.py` and populate `!17-dec/` (587 images/labels/FLIR/NPY, 3 GT CSVs, metadata, manifest, checksums)
- [x] Verify `!17-dec/` with `build_dataset_release.py --verify-only`

### Part 2: 5-Fold End-to-End Pipeline (`!17-dec/5-fold_end_to_end/`)
- [x] Create `run_5fold_end_to_end.py`
- [x] Stage 0 (`splits`): Materialize 5-fold splits + leakage assertions + Ultralytics label path check
- [x] Stage 1 (`yolo`): Fold 1/5 training & OOF inference (Mask mAP@50=0.9127, F1=0.8800, 957s)
- [x] Stage 1 (`yolo`): Fold 2/5 training & OOF inference (Mask mAP@50=0.9172, F1=0.8873, 960s)
- [x] Stage 1 (`yolo`): Fold 3/5 training & OOF inference (Mask mAP@50=0.9464, F1=0.8937, 875s)
- [x] Stage 1 (`yolo`): Fold 4/5 training & OOF inference (Mask mAP@50=0.9136, F1=0.8797, 1020s)
- [x] Stage 1 (`yolo`): Fold 5/5 training & OOF inference (Mask mAP@50=0.9245, F1=0.8856, 1022s)
- [x] Stage 1 (`yolo`): Aggregate `yolo_5fold_metrics.csv` & `yolo_5fold_summary.json`
- [x] Stage 2 (`assoc`): OOF Hungarian association & 23-feature engineering
- [x] Stage 3 (`xgb`): Unified 5-fold XGBoost training, evaluation, feature importances & plots
- [x] Final end-to-end verification

### Part 3: Cross-Agent Handoff System (`!17-dec/`)
- [x] Create `AGENT.md`, `AGENTS.md`, `CLAUDE.md`, and `MEMORY.md`
- [x] Exclude living handoff docs & `labels.cache` from `checksums_sha256.csv` and refresh verification

### Part 4: Unified 3-Stage 5-Fold Tables & Bar Charts (`!17-dec/5-fold_end_to_end/`)
- [x] Create & run `build_complete_e2e_tables_and_charts.py` (Stage 1 + Stage 2 + Stage 3 unified table & charts)
- [x] Verify reconciled sums, inspect PNG charts, and update `MEMORY.md` / `STATUS.md`

### Part 5: 2-Branch Routed XGBoost (`!17-dec/5-fold_end_to_end/stage3_xgboost_2branch/`)
- [x] Create & run `run_stage3_2branch.py` (GT-trained & OOF-trained Routed `A+B1`, Branch A & B1 feature importances, charts)
- [x] Verify 2-branch metrics, Unified vs. 2-Branch comparison, and update `MEMORY.md` / `STATUS.md`

### Part 6: Master All-Stages End-to-End Tables (`!17-dec/5-fold_end_to_end/master_tables/`)
- [x] Create & run `build_master_all_stages_table.py` (Stage 1, Stage 2, Stage 3 all variants, one-glance master table)
- [x] Verify all reconciliation assertions and update `MEMORY.md` / `STATUS.md`

### Part 7: OOF-Trained Reference-Style End-to-End Diagrams (`!17-dec/5-fold_end_to_end/end_to_end_reference_diagrams/`)
- [x] Create & run `build_oof_reference_e2e.py` (Pooled OOF + Fold 1-5 PNG/SVG, zero footnote, Full Operational `F1` on End-to-End cards)
- [x] Visual inspection, release verification (`--verify-only`), and update `MEMORY.md` / `STATUS.md`

### Part 8: Controlled Paired-Only Ablation — BJC vs. JOC-Paired (`!17-dec/5-fold_end_to_end/stage3_bjc_vs_joc_paired/`)
- [x] Create & run `run_bjc_vs_joc_paired.py` (ALL Unmatched Joints excluded 100%; OOF-Trained & GT-Trained, McNemar + bootstrap 95% CI, paired-only flow diagram & charts)
- [x] Fix 2-series bar centering in `run_stage3_2branch.py`, visually inspect charts/diagram, verify release (`--verify-only`), and update `MEMORY.md` / `STATUS.md`

---

## Progress Log & Metrics
- `2026-12-17 23:35:00`: Initialized `PLAN.md` and `STATUS.md`. Starting Part 1 (`build_dataset_release.py`).
- `2026-12-17 23:39:35`: Starting Stage 0 (splits)...
- `2026-12-17 23:39:37`: Stage 0 (splits) complete: 5 leakage-free folds materialized + Ultralytics label path verified.
- `2026-12-17 23:39:49`: Starting Stage 1 YOLO26n-seg Fold 1/5...
- `2026-12-17 23:56:15`: Stage 1 Fold 1/5 complete: Mask mAP@50=0.9127, Mask F1=0.8800, latency=15.62 ms/img.
- `2026-12-17 23:56:15`: Starting Stage 1 YOLO26n-seg Fold 2/5...
- `2026-12-18 00:12:44`: Stage 1 Fold 2/5 complete: Mask mAP@50=0.9172, Mask F1=0.8873, latency=15.46 ms/img.
- `2026-12-18 00:12:44`: Starting Stage 1 YOLO26n-seg Fold 3/5...
- `2026-12-18 00:27:48`: Stage 1 Fold 3/5 complete: Mask mAP@50=0.9464, Mask F1=0.8937, latency=15.28 ms/img.
- `2026-12-18 00:27:48`: Starting Stage 1 YOLO26n-seg Fold 4/5...
- `2026-12-18 00:45:18`: Stage 1 Fold 4/5 complete: Mask mAP@50=0.9136, Mask F1=0.8797, latency=15.66 ms/img.
- `2026-12-18 00:45:18`: Starting Stage 1 YOLO26n-seg Fold 5/5...
- `2026-12-18 01:02:48`: Stage 1 Fold 5/5 complete: Mask mAP@50=0.9245, Mask F1=0.8856, latency=15.56 ms/img.
- `2026-12-18 01:02:48`: Stage 1 (yolo) complete: 5-fold mean Mask mAP@50=0.9229 (±0.0139).
- `2026-12-18 01:03:00`: Starting Stage 2 (assoc): OOF Hungarian association & 23-feature engineering...
- `2026-12-18 01:03:24`: Stage 2 (assoc) complete: OOF Assoc Precision=0.9520, Recall=0.7998, F1=0.8693 (1902/2378 pairs); 2166 GT-matched joints + 105 spurious FP joints.
- `2026-12-18 01:03:24`: Starting Stage 3 (xgb): Unified XGBoost 5-fold training & feature importances...
- `2026-12-18 01:03:49`: Stage 3 (xgb) COMPLETE: E2E Det-Cond F1=0.8824, E2E Full Operational F1=0.8458, Oracle GT F1=0.8718. All feature importances and 7 plots saved.
- `2026-12-18 08:33:00`: Created `AGENT.md`, `AGENTS.md`, `CLAUDE.md`, and `MEMORY.md` in `!17-dec/`; updated `PLAN.md`, `STATUS.md`, and `build_dataset_release.py` checksum scope.
- `2026-12-18 08:35:05`: Refreshed `checksums_sha256.csv` (`2,355` static files) and verified via `build_dataset_release.py --verify-only` (all checks passed, exit code 0).
- `2026-12-18 11:00:00`: Part 4 COMPLETE (`build_complete_e2e_tables_and_charts.py`): generated unified 3-stage 5-fold CSV/MD tables (`complete_end_to_end_5fold_table.csv`, `xgb_5fold_metrics_operational.csv`) and reference-style bar charts (`assoc_5fold_barchart.png`, `xgb_5fold_operational_barchart.png`, `complete_3stage_5fold_barchart.png`, `cross_stage_f1_comparison_5fold.png`); all reconciliation & release checks passed.
- `2026-12-18 11:09:00`: Part 5 COMPLETE (`run_stage3_2branch.py`): 2-Branch Routed XGBoost (`Model A` + `Model B1`) saved to `stage3_xgboost_2branch/`. GT-Trained `A+B1` improved `joint_only + unmatched` F1 from `0.7941` -> `0.8308` (PR-AUC `0.8384` -> `0.8710`) and Oracle GT `joint_only` F1 from `0.6809` -> `0.7660`. Release verification (`--verify-only`) passed.
- `2026-12-19 11:38:17`: Part 6 COMPLETE (`build_master_all_stages_table.py`): generated 4 CSVs in `master_tables/` (`stage1_yolo_all_folds_oof.csv`, `stage2_assoc_all_folds_oof.csv`, `stage3_all_variants_folds_oof.csv`, `master_e2e_one_glance_folds_oof.csv`) and `master_all_stages_5fold_tables.md`. All reconciliation assertions and release SHA-256 verification (`2,355` files, exit code 0) passed.
- `2026-12-19 12:00:33`: Part 7 COMPLETE (`build_oof_reference_e2e.py`): generated 6 ultra-clean 5-column diagrams (`e2e_reference_pooled_oof.{png,svg}` and `e2e_reference_fold_{1..5}.{png,svg}`, zero footnotes) plus `e2e_reference_summary_folds_oof.{csv,md}` comparing OOF-trained Baseline (`All-Joint B1`, Op F1 `0.8007`) vs. Proposed (`2-Branch A+B1`, Op F1 `0.8399`, `+0.0392`, wins 5/5 folds). Visual check & SHA-256 release verification (`2,355` files, exit code 0) passed.
- `2026-12-19 13:11:00`: Part 8 COMPLETE (`run_bjc_vs_joc_paired.py`): controlled paired-only `BJC` vs `JOC-Paired` ablation (all unmatched joints excluded) saved to `stage3_bjc_vs_joc_paired/`. OOF-Trained `N=1,949`: `BJC` F1 `0.8928` (Op `0.8342`) vs `JOC-Paired` F1 `0.8401` (Op `0.7814`), Delta `+0.0527`, McNemar `p=0.000307` (wins 5/5 folds). GT-Trained `N=1,949`: `BJC` `0.8845` vs `JOC-Paired` `0.8441`, McNemar `p=0.005918`. Charts visually verified (centered 2-series bars) & release SHA-256 OK.
- `2026-12-19 13:45:00`: Updated `build_complete_e2e_tables_and_charts.py` to remove `Co-det Conv.` bar and `Mean Co-det Conv.` line from Stage 2 charts (`assoc_5fold_barchart.png` and middle panel of `complete_3stage_5fold_barchart.png`); regenerated and visually verified.
- `2026-12-19 14:43:00`: Part 9 COMPLETE (`build_bjc_joc_comparison_diagrams.py`): generated `diagram1_full_e2e_bjc23_vs_joc7.{png,svg}` (Full E2E `2,166`: Base Op `F1 0.8007` vs Proposed Op `F1 0.8399`) and `diagram2_correct_pair_1902_bjc23_vs_joc7.{png,svg}` (strictly trained & evaluated on `1,902` `correct_pair`: `BJC 23f` Det `0.8889` / Op `0.8178` vs `JOC 7f` Det `0.8350` / Op `0.7623`, McNemar `p=0.000234`, wins 5/5 folds). Both visually verified.
- `2026-12-19 16:15:00`: Part 10 COMPLETE (`build_entity_composition.py`): `entity_composition/` tables A (Stage 1 vs GT), B (pair / joint-only / body-only, GT vs predicted), C (GT recovery) per fold + Pooled_OOF; all per-fold and pooled reconciliation assertions passed; release `--verify-only` OK.
