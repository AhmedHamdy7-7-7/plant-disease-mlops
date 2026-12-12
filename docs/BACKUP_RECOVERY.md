# Private backup and recovery

The private helper scripts and snapshots are excluded from Git. These procedures apply to the original workstation or a private copy with those helpers present. Run these steps from the repository root on the original machine. Do not stage this folder. The local folder `discussion_local_20261212/` contains its own ignore rule. This same-drive snapshot protects against accidental edits only. A separate device or trusted private storage is still needed for disk failure.

## What is captured

- All tracked files, including the application entry point, `.streamlit/config.toml`, `src/`, `configs/`, scripts, pinned requirements, notebooks, README, references and versioned manifests. Also current Markdown documents under `docs/`.
- All `outputs/` including ignored trained checkpoints, exploratory best weights, cached reports, original metrics, registry evidence and application screenshots. The original archive `data/raw/plantdisease.zip` and `tmp/weights/` are included privately. The extracted raw tree can be reconstructed from the original archive if needed.
- An online SQLite snapshot of `mlflow.db` and the complete associated `mlartifacts/` hierarchy. Keep these together. The database contains metadata and references. The artifact tree holds the actual files.
- `yasin_handover.zip`, `supplementary_yasin.zip`, `potatovision_models.zip`, the private demo and local audit/backup Python scripts.
- No virtual environment, personal credentials or Git history is required for restoring the documented files. This is a working-file snapshot, not a clone. Checkpoint files, local packages and database content remain private. Any new final paper or XAI assets should be tracked or explicitly included before running a later backup. Untracked files outside the covered paths are excluded.

## Create another snapshot

Close training and logging jobs. Keep new writes paused during the whole copy. An idle server is acceptable. Check available space first. The script requires at least 4 GiB free and uses a new timestamped directory with exclusive creation. It refuses a missing source store. It does not replace old backups.

```powershell
# Start in the repository root
git check-ignore discussion_local_20261212/demo/01-early-1.jpg
.\.venv\Scripts\python.exe .\discussion_local_20261212\backup.py
```

The script uses the SQLite backup API from a read-only connection, copies files preserving relative paths, compares the runs, experiments, model versions and aliases with the source, checks SQLite integrity and recomputes SHA-256 against the source-derived inventory. Use only a snapshot that printed **Verified**. Do not use a partial directory after an interruption. The SHA file protects against accidental change, not a malicious rewrite of both files and manifest.

## Verify and restore into an empty location

Choose the exact verified directory. The local verification command is read-only. Use a new destination on trusted storage with sufficient space. Substitute a real available private drive for D. The commands deliberately fail on an existing destination.

```powershell
# Start in the repository root
$copy = Get-ChildItem .\discussion_local_20261212 -Directory -Filter 'backup-*' |
    Where-Object { Test-Path (Join-Path $_.FullName 'SHA256.json') } |
    Sort-Object Name -Descending | Select-Object -First 1
if (!$copy) { throw 'No completed snapshot' }
.\.venv\Scripts\python.exe .\discussion_local_20261212\backup.py $copy.FullName
if ($LASTEXITCODE) { throw 'Verification failed' }
$destination = Join-Path 'D:\' ('PotatoVision-' + $copy.Name)
if (Test-Path -LiteralPath $destination) { throw 'Choose a fresh destination' }
Copy-Item -LiteralPath $copy.FullName -Destination $destination -Recurse -ErrorAction Stop
.\.venv\Scripts\python.exe .\discussion_local_20261212\backup.py $destination
if ($LASTEXITCODE) { throw 'Copy verification failed' }
```

For recovery, keep one pristine backup and use a second newly verified copy as the working directory. If the source checkout is gone, the script in the snapshot also accepts an absolute snapshot path with Python 3.11, e.g. `py -3.11 .\discussion_local_20261212\backup.py .` from that copy. Do not point MLflow at the pristine backup. Never copy over a running server or mix database and artifacts from different times.

1. **Fastest demo recovery.** From the working copy use a functioning project interpreter or follow [APPLICATION_GUIDE.md](APPLICATION_GUIDE.md). Select CPU and Local checkpoint. If necessary extract the two run-named weights from `potatovision_models.zip` into a new private directory and set the two role variables described in the guide. Upload the private demo JPGs. This requires neither MLflow nor a fresh pretrained-weight download.
2. **Tracking recovery.** In the restored working directory confirm both `mlflow.db` and `mlartifacts/` exist. With the same MLflow version and port 5000 free, use `.\scripts\tracking.ps1 start` then `.\scripts\tracking.ps1 status`. Do not launch a replacement while the original server is live. Check the run table, open a model artifact and verify both aliases via the application. Check artifact URIs if moving machines. A healthy endpoint alone does not prove that artifacts resolve.
3. **Research recovery.** Confirm `data/manifests/v1/lock.json` and selection files match the original inventory. Use the original dataset archive only for authorized reconstruction of the raw images. Keep the sealed manifests. Do not rerun splitting, training, promotion or final evaluation to recover a file. Reconnect to the private Git history through a separate clean clone if needed.

Verification here covers copied bytes, offline database integrity and portable model use. An independent physical device and a full failover of the live server require separate confirmation.
