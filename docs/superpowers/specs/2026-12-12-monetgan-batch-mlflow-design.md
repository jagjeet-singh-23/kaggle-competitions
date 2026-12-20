# MonetGAN: batch size, and experiment tracking in MLflow (short design)

## Intent

`kpool30` showed that training length is the lever: on the same T4, 54 epochs beat 30 by 13.14 MiFID. At batch 1 the T4 trains only ~1.5 image pairs per second, and most of the GPU sits idle. This is the project's last experiment, and it asks two questions:

- **A (same hours):** with the same ~11 h of quota as kpool, does a bigger batch train enough extra image pairs to beat kpool (mean 94.10)?
- **B (same image pairs):** with kpool's 54k image pairs, does batch alone help or hurt? It makes B× fewer updates.

The user picked A first, then B.

The user also asked that experiment tracking be in MLflow. Every MonetGAN run, past and future, goes into the same MLflow store that holds BirdCLEF's history.

## Goals

1. `MonetGAN/track.py` imports every scored run folder into the MLflow experiment `monetgan`. That means the 7 runs so far, plus A and B when they are scored.
2. `train.py --batch B`, with default 1, so every old command means what it meant.
3. A speed probe on the T4 picks the batch size.
4. Run A, then run B. Each is scored locally, recorded in PROBLEM.md, and imported into MLflow.

## Non-goals

- AMP, scaling lr with batch, U-Net, lambda changes, second seeds.
- Live MLflow logging during training. Kaggle kernels have no internet, and the server listens on localhost.
- A notebook that reads MLflow back. The UI is enough.
- Resuming one run across several Kaggle sessions.

## Anti-goals (failures even if everything "runs")

- A run that hits the 11.5 h timeout before its lr decay ends.
- Calling a result "better" or "worse" with a band narrower than run-to-run noise. The same recipe run twice differed by 5.5, so the band is ±6.
- A `track.py` rerun that duplicates runs or writes anything into `runs/`.
- Any Kaggle push without the user's go.

## Constraints

- **Kaggle:** confirm every dataset version and every kernel push, separately. Only one kernel version may be queued or running at a time. Quota is 30 h until 2026-12-19.
- **MLflow:** the venv has only mlflow-skinny 3.17.2, which can't write sqlite or a file store. Clients log over http to the uvx server on :5050, started as follows so all worktrees share one store:
  `CASMI_DATA=<main checkout>/MoleculeID-from-Mass-Spectra/data zsh ../MoleculeID-from-Mass-Spectra/mlflow_server.sh`
- **Runs:** they live on the exFAT SSD, which writes `._*` sidecars, so filter those out.
- **Tests:** there is no pytest; every script has `--selftest`.

## Approaches

**MLflow.**

| approach | verdict |
|---|---|
| Import afterwards from run folders (log.csv, config.json, mifid_epochs.txt) | **Picked.** Works the same for Mac and Kaggle runs, backfills the old runs, and reruns are idempotent like `BirdCLEF/track.py` |
| Log live from train.py | Works only on the Mac, and all new runs are on Kaggle without internet |
| Kernel writes a file store into its output, imported later | skinny 3.17 can't write a file store |

**Comparison.** The user picked A (same hours) first, then B (same image pairs). Doing both was option C.

## Decided

**track.py.**
- **Runs.** One MLflow run per folder, with run name and tag `key` set to the folder name.
  - A key already in MLflow is skipped. `--force NAME` deletes that run and imports it again.
  - Folders without `mifid_epochs.txt` (unscored, speed tests) are skipped.
  - It only reads `runs/`.
- **Params.**
  - The run's config, through `train.run_config`, so base and pool get their defaults.
  - `batch`, which is 1 when absent.
  - train.py's constants: lr, betas, `LAMBDA_CYC`, `LAMBDA_ID`.
- **Tags.**
  - `machine`: Kaggle T4 when `CODE_VERSION` exists, otherwise the Mac mini.
  - `git`, from the git line in `CODE_VERSION`.
  - A one-line description per run, as `mlflow.note.content`.
- **Metrics.** Step is images seen: (epoch × steps + step) × batch. This lines runs with different batch sizes up on the same budget axis.
  - Every log.csv row gives G, D, adv, cyc, id, lr and images_per_sec.
  - Every scored epoch gives `mifid` and `epoch`.
  - Summary over the last 8 scored epochs: `mifid_mean8`, `mifid_best`, `mifid_best_epoch`, `mifid_sd8`, `mifid_slope8`, `images_total`, `train_hours`.
- **Artifacts.** config.json, log.csv, mifid_epochs.txt, CODE_VERSION and kernel.log if present, fft_spectra*.png, and the best epoch's sample png. No checkpoints or zips.
- **Experiment note.** The metric, the unchanged-photos reference (117.47) and the ±6 noise band.

**train.py.**
- `--batch` sets the DataLoader's batch_size and nothing else.
  - The lr stays 2e-4.
  - Losses are means.
  - InstanceNorm uses per-image statistics.
  - `pool.py` already decides per image.
  - `train_step` is unchanged.
- On CUDA, each epoch's end prints the peak memory, so the probe shows headroom.

**Speed probe.**
- The first probe is `--name kprobe8 --pool 50 --batch 8 --epochs 1 --steps 200`.
- If it runs out of memory, probe batch 4. If its peak is below 7.5 GB, also probe batch 16.
- B\* is the batch that fits with the highest images/s (it/s × batch).
- Each probe is a kernel push.

**Run A.**
- Command: `--name kbatch --pool 50 --batch B* --epochs E --decay-from E/2`, with steps 1000. Each epoch is 1000·B\* image pairs.
- E = floor(10.5 h × 3600 × probe it/s / 1000). This leaves margin under the 11.5 h timeout and needs E ≥ 16.
- Score the last 8 epochs.

**Run B.**
- Command: `--name kbatch54k --pool 50 --batch B* --epochs 54 --decay-from 27 --steps round(1000/B*)`.
- That is ~54k image pairs on kpool's lr schedule per image.
- Score e46-53.

**Predictions.** Before each push, the user writes a prediction in PROBLEM.md. It compares against kpool's mean 94.10:
- behtar < 88.10;
- barabar 88.10-100.10;
- kharab > 100.10.

**Order.**
1. `--batch` and the memory print, tested by a `--smoke --batch 2` run.
2. `track.py`, then backfill. Check that pool's summary in MLflow matches PROBLEM.md (mean 101.74, best 96.83).
3. Upload a new code dataset version.
4. Probes.
5. Run A.
6. Run B.

Quota needed: about 0.5 + 11 + 3 h, so about 15 of 30 h.

**Who writes the code.**
- Claude writes the plumbing: the `--batch` flag and `track.py`.
- The user's areas (model, `train_step`, `pool.py`) need no change for batch > 1.

## Left to the builder

- Exact metric names and the artifact list, within the above.
- The probe's step count, if 200 steps don't give a stable it/s.
