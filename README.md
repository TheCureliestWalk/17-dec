# Substation Bushing Thermal Dataset Release (`!17-dec`)

Self-contained raw ground-truth bundle covering all **587** radiometric infrared images (`640x480`), instance segmentation masks, body-joint physical linkages, and joint thermal anomaly classifications.

## Directory Contents
- `yolo-gt.csv`: **6,921** instance segmentation ground-truth rows (`2,577` body, `2,542` joint, `1,802` sa).
- `assoc-gt.csv`: **2,741** physical bushing linkage rows (`2,378` pair, `199` body_only, `164` joint_only).
- `xgboost-gt.csv`: **2,542** joint classification ground-truth rows (`2,237` Normal [`2,094` pair + `143` joint_only], `305` Abnormal [`284` pair + `21` joint_only]) with 10%-eroded (`l2_precise_min_bbox_v1`) raw Celsius thermal features (`17 J_*`, `17 B_*`, `16 D_*`).
- `images/`: 587 YOLO RGB thermal JPEGs (`image_0001.jpg` .. `image_0627.jpg`, 587 non-contiguous IDs).
- `labels/`: 587 YOLO polygon `.txt` files (`0: body`, `1: joint`, `2: sa`).
- `flir_original_images/`: 587 original FLIR radiometric JPEGs with embedded camera/EXIF metadata.
- `thermal_npy/`: 587 per-pixel Celsius `float` temperature arrays (`480x640`).
- `metadata/image_metadata_587.csv`: FLIR camera settings, emissivity, reflected temp, timestamps, and `npy_sha256`.
- `metadata/master_5fold_assignments.csv`: Leakage-free session/duplicate-grouped 5-fold CV splits (`48, 48, 50, 48, 48` verified abnormal images per fold).
- `checksums_sha256.csv`: SHA-256 and byte size of all static release files (excludes `5-fold_end_to_end/`, `labels.cache`, living handoff docs `AGENT.md`/`AGENTS.md`/`CLAUDE.md`/`MEMORY.md`/`PLAN.md`/`STATUS.md`, and `checksums_sha256.csv` itself).
- `manifest.json`: Machine-readable provenance and reconciled summary counts.
- `5-fold_end_to_end/`: End-to-end 5-fold training, association, XGBoost classification, and feature importance outputs.

## Relational Join Keys
- `yolo-gt.csv` PK: `(image, instance_id)` where `instance_id` is the 1-based line number in `labels/image_XXXX.txt`.
- `assoc-gt.csv` FK -> `yolo-gt.csv`: `(image, body_instance_id)` (`class_id=0`) and `(image, joint_instance_id)` (`class_id=1`).
- `xgboost-gt.csv` FK -> `yolo-gt.csv` & `assoc-gt.csv`: `(image, joint_instance_id)`, `(image, group_id)`, and `(image, body_instance_id)`.
