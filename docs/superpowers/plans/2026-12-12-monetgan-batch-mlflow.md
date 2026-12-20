# MonetGAN Batch Size + MLflow Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** This plan does three things:
- adds `train.py --batch`;
- adds an MLflow importer (`track.py`) for every scored run;
- runs the batch experiment on a Kaggle T4. That means a speed probe, then run A (same hours as kpool), then run B (same image pairs as kpool).

**Architecture:**
- `--batch` changes only the DataLoader, which moves into `make_loader`.
- `track.py` reads run folders without changing them. It logs them to the shared MLflow server over http, and a `key` tag makes reruns idempotent.
- Kaggle runs use the existing `kaggle_train/` pipeline with new ARGS. Scoring is the existing `score_epochs.sh`.

**Tech Stack:** PyTorch (MPS on the Mac, CUDA on the T4), mlflow-skinny 3.17.2 client talking to the uvx `mlflow==3.17.2` server on :5050, Kaggle CLI 2.2.4.

**Spec:** `docs/superpowers/specs/2026-12-12-monetgan-batch-mlflow-design.md`

## Global Constraints

**Kaggle**
- Confirm with the user before every dataset version and every kernel push, each one separately.
- Only one kernel version may be queued or running at a time.
- If a kernel stays QUEUED for more than 60 min:
  - read `quota_view()` twice, 60 s apart;
  - ask the user to cancel it in the web UI;
  - re-push only on their go.
- While a run is going, open the Kaggle notebook only in view mode.

**Downloads and scoring**
- Kaggle downloads go into a new, empty scratch directory. Read them with `python3 -I`, never execute them, then `mv` them into `runs/<name>`.
- Zen must be closed before scoring. Ask the user to close it; never kill it.

**Predictions**
- The user's prediction goes into PROBLEM.md before each push.
- The band is set against kpool's mean 94.10:
  - behtar < 88.10;
  - barabar 88.10-100.10;
  - kharab > 100.10.

**MLflow**
- `MLFLOW_TRACKING_URI=http://127.0.0.1:5050`.
- Start the server with `CASMI_DATA=/Users/frustrated-dev/Developer/Personal/python_projects/kaggle-competitions/kaggle-competitions/MoleculeID-from-Mass-Spectra/data`.

**Code and repo**
- Code and comments are in English. PROBLEM.md is in Hinglish.
- Stage by path; never `git add -A`.
- There is no pytest; tests are `--selftest`.
- The venv python is `/Users/frustrated-dev/Developer/Personal/python_projects/kaggle-competitions/kaggle-competitions/.venv/bin/python`, called PY below. Shell commands run from `MonetGAN/`.
- `$SCRATCH` is the session scratchpad directory, which the system prompt gives. Throwaway files, such as the MLflow readback check and Kaggle downloads, go there. Anything worth keeping goes into `runs/` or the repo.

## Review Focus

1. **Resumed runs.** log.csv repeats (epoch, step) rows after a resume, and `sec` restarts at 0. Expected: keep the last row per (epoch, step), and sum `train_hours` over the segments. Tested in Task 2.
2. **exFAT `._*` sidecars** in `runs/`. Expected: never treated as runs or artifacts. Tested in Task 2.
3. **base and pool have no config.json.** Expected: `pool` param 0 for base and 50 for pool, not the argparse default 0 for both. Tested in Task 2.
4. **Rerunning `track.py`.** Expected: no duplicate MLflow runs, and `--force NAME` replaces exactly one. Checked in Task 3.
5. **A B\* that doesn't divide 1000** (16 gives 62 steps, so 992 pairs per epoch). Expected: run B's `images_total` reports the real count (53,568), not 54k. Checked in Task 6.

---

### Task 1: `--batch` in train.py

**Files:**
- Modify: `MonetGAN/train.py`, in these places:
  - argparse in `main()`;
  - the resume guards;
  - the DataLoader block;
  - the epoch end;
  - `selftest()` before its last print.

**Interfaces:**
- Produces:
  - `make_loader(size: int, batch: int) -> DataLoader` (`Unpaired(size)`, `shuffle=True, num_workers=2, persistent_workers=True, drop_last=True`);
  - CLI flag `--batch` (int, default 1), saved in config.json through `vars(args)`;
  - on CUDA, a line `e{epoch} peak CUDA memory {x:.2f} GiB` at each epoch's end.

- [ ] **Step 1: Add the failing checks to `selftest()`, just before `print("diffaug wiring OK\ntrain selftest OK")`**

```python
    # Batch 2: train_step must have no hidden batch-1 assumption.
    torch.manual_seed(0)
    photo2, monet2 = (torch.rand(2, 3, 64, 64) * 2 - 1 for _ in range(2))
    out2 = train_step(photo2, monet2, nets, opts, {"monet": ImagePool(50), "photo": ImagePool(50)})
    assert all(math.isfinite(out2[k]) for k in LOSSES), f"batch 2: losses {out2}"
    print("batch 2 train_step OK")

    try:
        p, m = next(iter(make_loader(64, 2)))
    except FileNotFoundError:
        print("no photos: make_loader check skipped")
    else:
        assert p.shape == m.shape == (2, 3, 64, 64), f"make_loader: {p.shape}, {m.shape}"
        print("make_loader OK")
```

- [ ] **Step 2: Run the selftest and watch it fail**

Run: `$PY train.py --selftest`
Expected:
- `batch 2 train_step OK` is printed. This is a characterization check: it confirms the spec's claim that `train_step` is already batch-safe.
- Then it fails with `NameError: name 'make_loader' is not defined`.

- [ ] **Step 3: Implement**
- Add `make_loader`, and have `main()` call `make_loader(args.size, args.batch)`.
- Add `--batch`.
- Add a resume guard like the `--diffaug` one: `cfg.get("batch", 1) != args.batch` exits with "resume with the same, or pick a new --name".
- On `device == "cuda"`, print the peak-memory line with `torch.cuda.max_memory_allocated() / 2**30` right after `samples(...)`.

- [ ] **Step 4: Run the selftest and watch it pass**

Run: `$PY train.py --selftest`
Expected: the output includes `batch 2 train_step OK` and `make_loader OK`, and ends with `train selftest OK`.

- [ ] **Step 5: Smoke run at batch 2**

Run: `$PY train.py --smoke --batch 2 && grep '"batch"' runs/smoke/config.json`
Expected:
- the run ends with `done: …/runs/smoke/ckpt.pt`;
- `"batch": 2` is printed;
- there are no NaN messages.

- [ ] **Step 6: Commit**

```bash
git add train.py
git commit -m "MonetGAN: train.py --batch (default 1) and peak CUDA memory per epoch"
```

### Task 2: track.py, reading a run folder (no server)

**Files:**
- Create: `MonetGAN/track.py`, with a module docstring covering the usage, the server command and the experiment layout.

**Interfaces:**
- Consumes:
  - `train.RUNS` and `train.run_config(name) -> dict`;
  - `train.LR`, `train.BETAS`, `train.LAMBDA_CYC`, `train.LAMBDA_ID`, `train.EPOCHS`, `train.DECAY_FROM`, `train.STEPS`.
- Produces:
  - `DEFAULTS = {"epochs": EPOCHS, "decay_from": DECAY_FROM, "steps": STEPS, "size": 256, "pool": 0, "upsample": "transpose", "diffaug": "", "batch": 1}`;
  - `LEGACY = {"pool": {"pool": 50}}`;
  - `NOTES: dict[str, str]`, one line per run: base, pool, resize, diffaug, nocolor, kpool, kpool30, kbatch, kbatch54k;
  - `scored_runs(runs: Path) -> list[Path]`: subfolders not starting with `.` that contain `mifid_epochs.txt`, sorted;
  - `read_scores(run_dir: Path) -> dict[int, float]`, which parses lines like `e022 MiFID 105.64`;
  - `params_of(name: str) -> dict`, which is `DEFAULTS | run_config(name) | LEGACY.get(name, {})`, without `name` or `smoke`, plus `lr`, `betas`, `lambda_cyc` and `lambda_id`;
  - `images_seen(epoch: int, step: int, steps: int, batch: int) -> int`, which is `(epoch * steps + step) * batch`;
  - `summary(scores: dict[int, float]) -> dict[str, float]`: `mifid_mean8`, `mifid_best`, `mifid_best_epoch`, `mifid_sd8` (ddof=1) and `mifid_slope8` (least squares over epoch), all over the last 8 scored epochs;
  - `train_hours(rows: list[dict]) -> float`, the sum of each segment's last `sec`, where a segment ends when `sec` drops;
  - `series(rows, scores, steps: int, batch: int) -> list[tuple[str, float, int]]`:
    - one point per log row for G, D, adv, cyc, id and lr, plus `images_per_sec` (= steps_per_sec × batch);
    - only the last row per (epoch, step) is kept;
    - each scored epoch gives `mifid` and `epoch` at step `images_seen(e + 1, 0, steps, batch)`;
  - `artifacts(run_dir: Path, best_epoch: int) -> list[Path]`:
    - the top-level files with suffix .png, .txt, .json, .csv or .log, plus `CODE_VERSION`;
    - none starting with `._`, no `ckpt*`, no `.zip`;
    - plus `samples/e{best:03d}.png` if it exists;
  - `tags_of(run_dir: Path, name: str) -> dict[str, str]`:
    - `key` = name;
    - `machine`: `Kaggle T4` if CODE_VERSION exists, else `Mac mini (MPS)`;
    - `git`, from CODE_VERSION's `git:` line;
    - `mlflow.note.content` = `NOTES.get(name, "")`;
  - `--dry-run`: prints each scored run's summary and its number of points. It needs no server.

- [ ] **Step 1: Write `selftest()`**

Build fake runs in a `tempfile.TemporaryDirectory()` and set `train.RUNS = Path(tmp)` before calling `params_of`.
- Fake runs:
  - `pool/` with no config;
  - `kb/` with `config.json` `{"name":"kb","batch":8,"steps":125,"smoke":false}` and CODE_VERSION `git: abc123\n`;
  - `._pool`, a file;
  - `unscored/`, with no mifid file.
- Assertions:

```python
assert images_seen(0, 100, 1000, 1) == 100 and images_seen(2, 500, 1000, 8) == 20000
pool8 = dict(zip(range(22, 30), [104.01, 107.41, 104.44, 99.44, 102.27, 96.83, 102.32, 97.23]))
s = summary(pool8)  # pool's numbers from PROBLEM.md
assert (round(s["mifid_mean8"], 2), s["mifid_best"], s["mifid_best_epoch"]) == (101.74, 96.83, 27)
assert (round(s["mifid_sd8"], 2), round(s["mifid_slope8"], 2)) == (3.68, -1.11)
assert summary({**{20: 1.0, 21: 1.0}, **pool8}) == s, "only the last 8 epochs count"
assert abs(train_hours([{"sec": "100"}, {"sec": "200"}, {"sec": "50"}, {"sec": "150"}]) - 350 / 3600) < 1e-9
assert [p.name for p in scored_runs(Path(tmp))] == ["kb", "pool"]
assert params_of("pool")["pool"] == 50 and params_of("pool")["batch"] == 1
assert params_of("kb")["batch"] == 8 and "smoke" not in params_of("kb") and "name" not in params_of("kb")
assert tags_of(Path(tmp, "kb"), "kb")["machine"] == "Kaggle T4" and tags_of(Path(tmp, "kb"), "kb")["git"] == "abc123"
assert tags_of(Path(tmp, "pool"), "pool")["machine"] == "Mac mini (MPS)"
# duplicate (epoch, step) rows after a resume: the later row wins
rows = [dict(epoch="0", step="100", lr="2e-4", G="9", D="1", adv="1", cyc="1", id="1", sec="10", steps_per_sec="1.5"),
        dict(epoch="0", step="100", lr="2e-4", G="7", D="1", adv="1", cyc="1", id="1", sec="12", steps_per_sec="1.5")]
g = [(v, st) for k, v, st in series(rows, {0: 120.0}, 125, 8) if k == "G"]
assert g == [(7.0, 800)], g
assert ("mifid", 120.0, 1000) in series(rows, {0: 120.0}, 125, 8)
assert ("images_per_sec", 12.0, 800) in series(rows, {0: 120.0}, 125, 8)
```

For `artifacts`, `pool/` holds `log.csv`, `fft_spectra.png`, `._log.csv`, `ckpt.pt`, `images_e027.zip`, `G_pm/e000.pt`, `samples/e027.png` and `samples/e000.png`. Expected:

```python
assert sorted(str(p.relative_to(Path(tmp, "pool"))) for p in artifacts(Path(tmp, "pool"), 27)) == \
    ["fft_spectra.png", "log.csv", "mifid_epochs.txt", "samples/e027.png"]
```

- [ ] **Step 2: Run and watch it fail**

Run: `$PY track.py --selftest`
Expected: FAIL with `NameError` for the first function that isn't defined yet.

- [ ] **Step 3: Implement the functions in Interfaces**

- [ ] **Step 4: Run and watch it pass**

Run: `$PY track.py --selftest`
Expected: `track selftest OK`

- [ ] **Step 5: Dry run on the real runs**

Run: `$PY track.py --dry-run`
Expected: 7 runs (base, diffaug, kpool, kpool30, nocolor, pool, resize). The summaries match PROBLEM.md to 2 decimals:

| run | mean8 | best | best epoch | sd8 | slope8 |
|---|---|---|---|---|---|
| pool | 101.74 | 96.83 | 27 | 3.68 | -1.11 |
| kpool | 94.10 | 89.83 | 53 | 3.97 | -1.22 |
| kpool30 | 107.24 | 103.36 | 26 | 2.95 | -0.05 |
| base | 115.89 | 107.52 | | | |

Also: kpool30 `images_total` is 30000, and kpool's is 54000.

- [ ] **Step 6: Commit**

```bash
git add track.py
git commit -m "MonetGAN: track.py reads scored runs for MLflow (selftest, --dry-run)"
```

### Task 3: track.py, logging to MLflow and backfill

**Files:**
- Modify: `MonetGAN/track.py`

**Interfaces:**
- Consumes: Task 2's functions.
- Produces:
  - `experiment(client, name: str, note: str) -> str`, the same as BirdCLEF's;
  - `find_run(client, eid: str, key: str)`;
  - `log_run(client, eid: str, run_dir: Path, force: bool) -> str`:
    - returns `"logged"`, `"exists"` or `"replaced"`;
    - metrics go through `log_batch` in chunks of at most 1000, with params and summary metrics at step 0;
    - each artifact goes through `log_artifact`, and `samples/e…png` goes under `artifact_path="samples"`;
    - finally `set_terminated`;
  - `main()`:
    - needs `MLFLOW_TRACKING_URI`;
    - takes `--force NAME...`;
    - prints `<name>: logged|exists|replaced` per run, and `<name>: unscored, skipped` for folders without MiFID.
  - The experiment is named `monetgan`. Its note covers:
    - local MiFID (lower is better);
    - unchanged photos 117.47;
    - noise: the same recipe run twice differs by 5.5, so the band is ±6;
    - the step axis is images seen.

- [ ] **Step 1: Start the server**

Run (in the background): `CASMI_DATA=/Users/frustrated-dev/Developer/Personal/python_projects/kaggle-competitions/kaggle-competitions/MoleculeID-from-Mass-Spectra/data zsh ../MoleculeID-from-Mass-Spectra/mlflow_server.sh`
Then: `curl -s http://127.0.0.1:5050/health`
Expected: `OK`. BirdCLEF's experiments are still listed: `birdclef-lb` and `birdclef-sed-train`.

- [ ] **Step 2: Write the readback check (`$SCRATCH/mlflow_check.py`, not committed) and watch it fail**

The check asserts the following.
- Experiment `monetgan` exists with exactly 7 active runs.
- pool:
  - metric `mifid_mean8` rounds to 101.74;
  - param `pool` is `"50"` and param `batch` is `"1"`;
  - tag `machine` is `Mac mini (MPS)`;
  - its artifacts include `log.csv`.
- kpool30:
  - tag `git` is `70162c32191475e4adcf33141cf5c7c3c35ab279`;
  - `images_total` is 30000;
  - the `mifid` history has 8 points, the last at step 30000.

Run: `MLFLOW_TRACKING_URI=http://127.0.0.1:5050 $PY $SCRATCH/mlflow_check.py`
Expected: FAIL, because experiment `monetgan` doesn't exist.

- [ ] **Step 3: Implement the functions in Interfaces**

- [ ] **Step 4: Backfill, then check**

Run: `MLFLOW_TRACKING_URI=http://127.0.0.1:5050 $PY track.py && MLFLOW_TRACKING_URI=http://127.0.0.1:5050 $PY $SCRATCH/mlflow_check.py`
Expected:
- the 7 runs print `logged`, and kspeed prints `unscored, skipped`;
- the check passes.

- [ ] **Step 5: Idempotence**

Run `$PY track.py` again, then `$PY track.py --force pool`, then the check.
Expected:
- the second run prints 7 × `exists`;
- the `--force` run prints `pool: replaced`;
- the check still passes, with exactly 7 runs.

- [ ] **Step 6: Commit**

```bash
git add track.py ../docs/superpowers/specs/2026-12-12-monetgan-batch-mlflow-design.md ../docs/superpowers/plans/2026-12-12-monetgan-batch-mlflow.md
git commit -m "MonetGAN: track.py logs every scored run to MLflow (experiment monetgan)"
```

### Task 4: Code upload and speed probe (Kaggle)

**Files:**
- Modify: `MonetGAN/kaggle_train/kernel.py` (`ARGS`) and `MonetGAN/PROBLEM.md` (a new "Aage" item).

**Interfaces:**
- Consumes: Task 1's `--batch` and the peak-memory line.
- Produces:
  - `B*`, the probe's steady it/s, and `E`, all recorded in PROBLEM.md;
  - the reference `$SCRATCH/code_batch/CODE_VERSION`.

- [ ] **Step 1: Stage and check**

Run: `sh kaggle_train/upload_code.sh stage $SCRATCH/code_batch && /bin/cat $SCRATCH/code_batch/CODE_VERSION`
Expected: `git:` equals the current HEAD, and the file contains `changed vs HEAD: none`.

- [ ] **Step 2: Upload after the user's go**

Ask the user for the go first. Then run: `sh kaggle_train/upload_code.sh push "batch flag"`
Expected: the new version is reported ready.

- [ ] **Step 3: First probe, after the user's go**

Set `ARGS = ["--name", "kprobe8", "--pool", "50", "--batch", "8", "--epochs", "1", "--steps", "300"]`.
Then run `$PY kaggle_train/kernel.py --selftest`, which should print `kernel selftest OK`. Then ask for the go and run `kaggle kernels push -p kaggle_train`.

- [ ] **Step 4: Read the probe's log once it's COMPLETE or ERROR**

Use `kaggle kernels logs` or `kernels output`, into a new scratch directory.
Expected:
- `Tesla T4`;
- the CODE_VERSION lines equal `$SCRATCH/code_batch/CODE_VERSION`;
- `e0 s200 … it/s` and `e0 s300 … it/s`. The steady it/s is the s300 value;
- either `e0 peak CUDA memory X GiB`, or a `CUDA out of memory` traceback.

- [ ] **Step 5: Branch, one push at a time, each after the user's go**
- If batch 8 ran out of memory, probe `kprobe4` with `--batch 4`.
- If the peak was below 7.5 GiB, probe `kprobe16` with `--batch 16`.
- B\* is the batch that fits with the highest it/s × batch.

- [ ] **Step 6: Compute E and record**

- E = floor(10.5 × 3600 × it/s(B\*) / 1000).
- If E < 16, rule `--steps 500` and recompute E with 500 in the denominator. Add a ledger line for it.
- Write a PROBLEM.md "Aage" item:
  - the probe table (batch, it/s, images/s, peak GiB);
  - A's command: `--name kbatch --pool 50 --batch B* --epochs E --decay-from E//2`;
  - B's command: `--name kbatch54k --pool 50 --batch B* --epochs 54 --decay-from 27 --steps round(1000/B*)`.

### Task 5: Run A (`kbatch`, same hours as kpool)

**Files:**
- Modify: `kaggle_train/kernel.py` (`ARGS`) and `PROBLEM.md`.

**Interfaces:**
- Consumes: B\* and E from Task 4, and `track.py`.
- Produces: `runs/kbatch/` scored, an MLflow run `kbatch`, and the PROBLEM.md results.

- [ ] **Step 1: Prediction**

Ask the user with AskUserQuestion, using the Global Constraints band against 94.10. Write it into PROBLEM.md before the push.

- [ ] **Step 2: Push after the user's go**

Set `ARGS` to A's command, run the kernel selftest, ask for the go, then `kaggle kernels push -p kaggle_train`.

- [ ] **Step 3: Live check (~10 min after RUNNING)**

Expected:
- Tesla T4;
- CODE_VERSION equals the reference;
- the ARGS line is as committed;
- it/s is within 10% of the probe.

- [ ] **Step 4: Poll every 10 min until COMPLETE**

- [ ] **Step 5: Download and verify**

Download into a new scratch directory and check with `python3 -I`.
Expected:
- the kernel printed `done`;
- log.csv covers e000 to e(E-1);
- every epoch's lr equals `2e-4 * min(1, (E - e) / (E - E//2))`;
- there are E `G_pm` files;
- config `batch` = B\*.

Then `mv` it to `runs/kbatch`, with the kernel log as `kernel.log`.

- [ ] **Step 6: Score**

The user closes Zen first. Then run: `PY=$PY caffeinate -ims sh score_epochs.sh kbatch <last 8 epochs>` (in the background).
Expected: `exit 0`, and 8 lines in `mifid_epochs.txt`.

- [ ] **Step 7: Track**

Run: `MLFLOW_TRACKING_URI=http://127.0.0.1:5050 $PY track.py`
Expected: `kbatch: logged`, with the other runs `exists`.

- [ ] **Step 8: Record and judge**

The PROBLEM.md Results block holds:
- a table against kpool and kpool30 with mean8, best, sd, slope, images_total, train_hours and losses;
- the verdict against the band;
- the MLflow run name.

Mark the "Aage" item done.

- [ ] **Step 9: Commit**

```bash
git add PROBLEM.md kaggle_train/kernel.py
git commit -m "MonetGAN: kbatch results (batch B*, same hours as kpool)"
```

### Task 6: Run B (`kbatch54k`, same image pairs as kpool)

Same steps as Task 5, with these differences:
- ARGS is B's command from Task 4.
- Score e46-53.
- Run name `kbatch54k`.
- In Step 8, report `images_total` = 54 × round(1000/B\*) × B\*, which is 54,000 at B\* = 4 or 8 and 53,568 at 16.
- The commit message is "MonetGAN: kbatch54k results (batch B*, kpool's 54k image pairs)".

Then update the memory files (monet-gan-learning, python-env-tooling: how to start the server for MonetGAN) and offer a PR.
