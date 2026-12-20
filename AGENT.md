# Agent Operating Guide (`d:\MasterProject\!17-dec`)

Self-contained substation bushing thermal dataset release and 5-fold end-to-end pipeline. Follow this guide on every session so any agent (Codex, DeepSeek, Claude, Antigravity) can resume work without repeating context.

## 1. Mandatory Startup Read Order
Before taking any action or asking the user questions, read in order:
1. `AGENT.md` (this file — operating rules & environment)
2. `MEMORY.md` (append-only conversation history, settled user decisions, verified numbers, Q&A context)
3. `STATUS.md` (live milestone checklist, completed/pending steps, exact resume command)
4. `PLAN.md` (active technical plan, schemas, hyperparameters, verification criteria)

## 2. Mandatory Handoff & Quota-Safety Protocol
- **Planning (`PLAN.md`)**: Whenever a new multi-step task or plan is proposed or modified, write or update `PLAN.md` before executing changes.
- **Progress (`STATUS.md`)**: On any multi-step task, update `STATUS.md` before starting a step, after each fold/milestone finishes, and on completion or interruption. Include timestamp, completed vs. pending items, key metrics, and the exact command to resume.
- **History (`MEMORY.md`)**: Append a dated entry to `MEMORY.md` whenever the user makes a new decision, changes requirements/schemas/models, or completes a new verified experiment/analysis. Never delete prior history; mark superseded items explicitly if changed.
- **Completion bar**: A task is complete only after running verification commands, observing exit code 0, and updating `STATUS.md` and `MEMORY.md`.

## 3. Environment & Path Rules
- **Python runtime**: Always use `d:\MasterProject\.venv\Scripts\python.exe` (PyTorch `2.6.0+cu124`, CUDA RTX 4060 Laptop 8 GB, Ultralytics `8.4.101`, XGBoost `3.2.0`). Plain `python` on `PATH` is CPU-only; use `.venv` for all runs.
- **PowerShell quoting**: `!17-dec` starts with `!` and `[original_FLIR_images]` contains brackets. Always quote paths (`"..."`) or use `-LiteralPath` in PowerShell, and use `pathlib.Path` in Python.
- **Image naming**: The `587` images have non-contiguous IDs (`image_0001.jpg` .. `image_0627.jpg`). Always iterate over `yolo-gt.csv` or `metadata/master_5fold_assignments.csv`, never `1..587`.

## 4. Immutable Ground-Truth Data & Key Scripts
- **Static release files** (verified by `checksums_sha256.csv`): `yolo-gt.csv` (`6,921` instances), `assoc-gt.csv` (`2,741` linkages), `xgboost-gt.csv` (`2,542` joints), `images/` (`587`), `labels/` (`587`), `flir_original_images/` (`587`), `thermal_npy/` (`587`), `metadata/` (`2` CSVs), `README.md`, `manifest.json`. Treat these as read-only unless explicitly asked to rebuild via `d:\MasterProject\build_dataset_release.py`.
- **Living handoff files** (excluded from `checksums_sha256.csv`): `AGENT.md`, `AGENTS.md`, `CLAUDE.md`, `MEMORY.md`, `PLAN.md`, `STATUS.md`.
- **Pipeline script**: `d:\MasterProject\!17-dec\5-fold_end_to_end\run_5fold_end_to_end.py` (`--stages all|splits|yolo|assoc|xgb`, `--resume`). Automatically updates `STATUS.md` after each stage and YOLO fold.

## 5. Verification Commands
- Release integrity (`exit code 0` required):
  `& "d:\MasterProject\.venv\Scripts\python.exe" "d:\MasterProject\build_dataset_release.py" --output "d:\MasterProject\!17-dec" --verify-only`
- Resume 5-fold pipeline if interrupted:
  `& "d:\MasterProject\.venv\Scripts\python.exe" "d:\MasterProject\!17-dec\5-fold_end_to_end\run_5fold_end_to_end.py" --resume`
