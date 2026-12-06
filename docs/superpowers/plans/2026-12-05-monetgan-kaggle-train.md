# MonetGAN Kaggle GPU Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the unchanged `pool` recipe longer on a Kaggle T4.
- First run a one-epoch speed test.
- Then a long run whose epoch count E comes from the measured speed.
- Score it locally.

**Architecture:**
- `upload_code.sh` puts the five training modules and a `CODE_VERSION` file into the private dataset `jagjeetsingh23/monetgan-code`.
- The kernel `jagjeetsingh23/monetgan-train` (`kernel.py`) finds the code and the competition photos with rglob, and runs `train.py ARGS` under a timeout of ~11.5 h.
- The only training-code change is device selection: `cuda → mps → cpu`.

**Tech Stack:**
- Python 3.12, PyTorch, POSIX sh.
- Kaggle CLI 2.2.4 (`.venv/bin/kaggle`).

**Spec:** `docs/superpowers/specs/2026-12-05-monetgan-kaggle-train-design.md` (approved 2026-12-05).

## Global Constraints

**Code**
- All code text is English: docstrings, comments, asserts, messages.
- Everything here is infrastructure, so there are no user TODOs. The exception is the long run's prediction, which the user gives (Task 5).
- The recipe is unchanged: `--pool 50`, batch 1, 1000 steps per epoch, LR and lambdas from train.py. A run changes only `--epochs` and `--decay-from = E/2`.

**Kaggle**
- The GPU is a T4: `"machine_shape": "NvidiaTeslaT4"` in kernel-metadata.json.
- The kernel has no internet.
- Timeout margin:
  - the kernel kills `train.py` after `TIMEOUT_H = 11.5` hours;
  - E is chosen so the run finishes within 11.0 h.
- **Every Kaggle push stops for the user's confirmation of that push:** `upload_code.sh push` (a dataset create or version) and `kaggle kernels push`. Reading commands do not need it: `kaggle quota`, `kernels status`, `kernels output`, `datasets status`.

**Paths and tools**
- Run commands from `MonetGAN/` in the worktree.
- Python: `/Users/frustrated-dev/Developer/Personal/python_projects/kaggle-competitions/kaggle-competitions/.venv/bin/python` (written `$PY` below).
- Kaggle CLI: the same venv's `bin/kaggle` (written `$KAGGLE` below).
- `cat` is aliased to bat: heredocs use `/bin/cat`.
- Scratch files go in the session scratchpad (`$SCRATCH` below), never in the repo.

**Lint**
- Python: `uvx black --check`, `uvx ruff check --ignore I001`, `~/.local/share/nvim/mason/bin/pyright`.
- Shell: `sh -n` (there is no shellcheck).

**Git**
- Never commit. The user commits by path when they choose to.

## Review Focus

1. **The dataset's new version is not attached yet when the kernel is pushed, so old code runs.**
   - Guard: the kernel prints `CODE_VERSION`.
   - Task 4 compares that output with the version staged locally. A mismatch makes the run invalid.
2. **No usable GPU.** Either the accelerator was not granted, or the GPU is one this torch does not support.
   - Expected: the kernel refuses to train on CPU on Kaggle, rather than burn hours.
   - Pinned by the `need_cuda` test in Task 3.
3. **train.py dies mid-run** (NaN, OOM).
   - Expected: the kernel exits with train.py's exit code, so `kernels status` says error, not complete.
   - Pinned by the `train()` exit-code test in Task 3.
4. **The timeout fires.**
   - Expected: the kernel says so, still copies `CODE_VERSION`, and exits 0 so the output is kept.
   - Pinned by the e2e timeout check in Task 3.
5. **The downloaded output lands somewhere other than `runs/<name>/`.**
   - Task 4 downloads into a scratch dir first and checks the layout before anything moves into `runs/`.

---

### Task 1: train.py prefers CUDA

**Files:**
- Modify: `MonetGAN/train.py`:
  - the module docstring, line 1;
  - a new `pick_device` near `lr_at`;
  - `main()` line 287;
  - the start of `selftest()`.

**Interfaces:**
- Produces: `pick_device(cuda: bool, mps: bool) -> str`, one of `"cuda"`, `"mps"`, `"cpu"`.

- [ ] **Step 1: Write the failing test.** Put it at the top of `selftest()`, before the train_step check:

```python
    assert pick_device(cuda=True, mps=True) == "cuda", "CUDA comes first (Kaggle)"
    assert pick_device(cuda=True, mps=False) == "cuda"
    assert pick_device(cuda=False, mps=True) == "mps"
    assert pick_device(cuda=False, mps=False) == "cpu"
    print("pick_device OK")
```

- [ ] **Step 2: Run it and watch it fail.**
  - Run: `$PY train.py --selftest`
  - Expected: `NameError: name 'pick_device' is not defined`

- [ ] **Step 3: Implement it.**
  - Add `pick_device(cuda: bool, mps: bool) -> str`.
  - In `main()`, replace line 287 with `device = pick_device(torch.cuda.is_available(), torch.backends.mps.is_available())`.
  - Right after that, when `device == "cuda"`, set `torch.backends.cudnn.benchmark = True`. Comment: the input is a fixed 256×256, so cuDNN can pick its fastest conv algorithm once; the math is the same.
  - Docstring line 1 becomes "CycleGAN training, photo <-> Monet, on the Mac mini's MPS or a CUDA GPU (Kaggle: kaggle_train/)."

- [ ] **Step 4: Run the tests and watch them pass.**
  - Run: `$PY train.py --selftest`
  - Expected: `pick_device OK` … `train selftest OK`
  - Run: `$PY train.py --smoke 2>&1 | tail -2`
  - Expected: `done: …/runs/smoke/ckpt.pt` (on MPS)

- [ ] **Step 5: Lint.**
  - Run `uvx black --check train.py && uvx ruff check --ignore I001 train.py && ~/.local/share/nvim/mason/bin/pyright train.py`.
  - Expected: no new findings, and `git diff train.py` shows only this task's lines.

### Task 2: upload_code.sh

**Files:**
- Create: `MonetGAN/kaggle_train/upload_code.sh`
- Test: `MonetGAN/kaggle_train/test_upload.sh`

**Interfaces:**
- Produces:
  - **`sh kaggle_train/upload_code.sh stage <dir>`**
    - `<dir>` must not exist, or must be empty; otherwise it exits 2 and touches nothing.
    - It writes exactly seven files: `train.py model.py data.py pool.py diffaug.py CODE_VERSION dataset-metadata.json`.
  - **`sh kaggle_train/upload_code.sh push <message>`**
    - Stages into `mktemp -d`.
    - If `$KAGGLE datasets status jagjeetsingh23/monetgan-code` exits 0, it runs `$KAGGLE datasets version -p <dir> -m <message>`. Otherwise it runs `$KAGGLE datasets create -p <dir>` (private by default).
    - It then polls `datasets status` every `${POLL_S:-15}` s until it prints `ready`.
    - It exits 1 with `dataset not ready after <WAIT_S> s` after `${WAIT_S:-900}` s.
    - `KAGGLE` defaults to `kaggle`.
  - **`CODE_VERSION`**:
    ```
    git: <full HEAD sha>
    changed vs HEAD: none            # or the changed module names, space-separated
    <sha256>  train.py               # `shasum -a 256` lines, one per module, in the order above
    ```
  - **`dataset-metadata.json`**: `{"title": "MonetGAN code", "id": "jagjeetsingh23/monetgan-code", "licenses": [{"name": "CC0-1.0"}]}`

- [ ] **Step 1: Write the failing test `test_upload.sh`.**
  - It runs `upload_code.sh` from its own dir and prints `PASS <case>` per case, or exits 1 at the first failure.
  - Its temp dirs come from `mktemp -d`. It is committed, so it cannot rely on the session scratchpad.
  - It uses a fake `KAGGLE`: a temp sh script that appends `$*` to a call log. Its `datasets status` reads a state file.

  | case | setup | asserts |
  |---|---|---|
  | `stage` | stage into a new dir | exactly the 7 names (sorted `ls`); `CODE_VERSION` line 1 is `git: $(git rev-parse HEAD)`; its 5 sha lines equal `shasum -a 256` of the repo's modules; `dataset-metadata.json` `id` is `jagjeetsingh23/monetgan-code` (read with `$PY -c json`) |
  | `nonempty` | stage into a dir that holds `keep.txt` | exit status 2; `keep.txt` unchanged; no `train.py` in it |
  | `create` | the fake's status exits 1 until `datasets create` is called, then prints `pending` once, then `ready` | exit 0; call log has `datasets create -p <tmp>`, and no `datasets version` |
  | `version` | the fake's status prints `ready` from the start | call log has `datasets version -p <tmp> -m kspeed test` |
  | `timeout` | the fake's status always prints `pending`; `WAIT_S=2 POLL_S=1` | exit 1; stderr contains `not ready` |

- [ ] **Step 2: Run it and watch it fail.**
  - Run: `sh kaggle_train/test_upload.sh`
  - Expected: the `stage` case fails (`upload_code.sh` does not exist).

- [ ] **Step 3: Implement `upload_code.sh`.**
  - `set -eu`. Header comment with the usage above.
  - `changed vs HEAD` comes from `git diff --name-only HEAD -- <modules>`, reduced to basenames.

- [ ] **Step 4: Run it and watch it pass.**
  - Run: `sh -n kaggle_train/upload_code.sh && sh kaggle_train/test_upload.sh`
  - Expected: `PASS stage`, `PASS nonempty`, `PASS create`, `PASS version`, `PASS timeout`.

### Task 3: kernel.py and kernel-metadata.json

**Files:**
- Create: `MonetGAN/kaggle_train/kernel.py`
- Create: `MonetGAN/kaggle_train/kernel-metadata.json`
- Modify: `MonetGAN/PROBLEM.md`, the "Files" table: add a `kaggle_train/` row.

**Interfaces:**
- Consumes:
  - `upload_code.sh stage <dir>` (Task 2), to build the local fake input;
  - `train.py`'s `--smoke`, `--name` (default `base`) and env `MONET_DATA` / `MONET_RUNS`.
- Produces, in `kernel.py`:
  - **constants:**
    - `ARGS = ["--name", "kspeed", "--pool", "50", "--epochs", "1"]`
    - `TIMEOUT_H = 11.5`
    - `INPUT`, `WORKING`: `Path(os.environ.get("KAGGLE_INPUT"/"KAGGLE_WORKING", "/kaggle/input"/"/kaggle/working"))`
  - **`find_inputs(root: Path) -> tuple[Path, Path]`**
    - Returns (dir of the first `train.py` under root, parent of the first *directory* named `photo_jpg`).
    - Raises `SystemExit` with a message naming what is missing ("is the monetgan-code dataset attached?" / "is the competition attached?").
  - **`run_args(env: Mapping[str, str]) -> list[str]`**: `shlex.split(env["MONETGAN_ARGS"])` if set, else `ARGS`.
  - **`run_name(args: list[str]) -> str`**: `"smoke"` if `--smoke` is in args, else the value after `--name`, else `"base"`.
  - **`need_cuda(cuda: bool, env: Mapping[str, str]) -> str | None`**
    - Returns an error message when there is no CUDA and `env.get("MONETGAN_ALLOW_CPU") != "1"`, else None.
  - **`train(cmd: list[str], timeout_s: float, env: Mapping[str, str]) -> int | None`**
    - Runs `subprocess.run(cmd, env=env, timeout=timeout_s)`. stdout is not captured, so it reaches the kernel log.
    - Returns the exit code, or None on `TimeoutExpired` (subprocess.run has already killed the child).
  - **`main()`**, in order:
    1. Print torch version and `torch.cuda.get_device_name(0)` (or `no CUDA`).
    2. Exit 1 with `need_cuda`'s message if any.
    3. Run `find_inputs(INPUT)`, then print `CODE_VERSION`.
    4. Set `MONET_DATA` and `MONET_RUNS=<WORKING>/runs`.
    5. Run `train([sys.executable, "-u", <code>/train.py, *args], timeout_s, env)`. `timeout_s = float(env.get("MONETGAN_TIMEOUT_S", TIMEOUT_H * 3600))`.
    6. Copy `CODE_VERSION` into `<WORKING>/runs/<run_name>/`, creating the dir if needed. This happens after training, because `--smoke` deletes its run dir at start.
    7. Exit:
       - code 0 → `done`;
       - None → `timeout after X h: train.py was killed; ckpt.pt is at most 10 min old` and exit 0;
       - any other code → `train.py failed with exit code N` and `sys.exit(N)`.
  - **`--selftest`** runs the tests below.
- Produces, in `kernel-metadata.json`:

```json
{"id": "jagjeetsingh23/monetgan-train", "title": "MonetGAN train", "code_file": "kernel.py", "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": false, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jagjeetsingh23/monetgan-code"], "competition_sources": ["gan-getting-started"], "kernel_sources": []}
```

- [ ] **Step 1: Write the failing selftest in `kernel.py`.**
  - The script has only the test, the constants and a `__main__` that runs `selftest()` on `--selftest`. Asserts:

  | function | asserts |
  |---|---|
  | `find_inputs` | Temp tree `datasets/jagjeetsingh23/monetgan-code/train.py`, `competitions/gan-getting-started/{photo_jpg/,monet_jpg/,photo_tfrec/}`. Returns `(…/monetgan-code, …/gan-getting-started)`. A tree without `train.py` raises `SystemExit` whose message contains `monetgan-code`. |
  | `run_args` | `run_args({}) == ARGS`; `run_args({"MONETGAN_ARGS": "--smoke"}) == ["--smoke"]` |
  | `run_name` | `run_name(ARGS) == "kspeed"`; `run_name(["--smoke"]) == "smoke"`; `run_name(["--pool", "50"]) == "base"` |
  | `need_cuda` | `need_cuda(False, {})` is a str containing `GPU`; `need_cuda(False, {"MONETGAN_ALLOW_CPU": "1"})` is None; `need_cuda(True, {})` is None |
  | `train` | `[sys.executable, "-c", "import sys; sys.exit(3)"]` → 3; `[sys.executable, "-c", "import time; time.sleep(30)"]` with `timeout_s=1` → None, and the call returns in under 10 s |

- [ ] **Step 2: Run it and watch it fail.**
  - Run: `$PY kaggle_train/kernel.py --selftest`
  - Expected: `NameError` on `find_inputs`.

- [ ] **Step 3: Implement the functions, `main()` and kernel-metadata.json.**
  - The module docstring says:
    - what the kernel runs;
    - where the code comes from (`upload_code.sh`);
    - how to run it locally (the e2e commands of Step 5);
    - that `ARGS` is edited for each run.
  - Import torch inside `main()`, so the selftest stays fast.

- [ ] **Step 4: Run the selftest and watch it pass.**
  - Run: `$PY kaggle_train/kernel.py --selftest`
  - Expected: one OK line per function, then `kernel selftest OK`.

- [ ] **Step 5: End-to-end check with a fake Kaggle input.**

```sh
F=$SCRATCH/kfake; rm -rf "$F"; mkdir -p "$F/input/datasets/jagjeetsingh23" "$F/input/competitions/gan-getting-started" "$F/working"
sh kaggle_train/upload_code.sh stage "$F/input/datasets/jagjeetsingh23/monetgan-code"
ln -s "$(pwd -P)/data/monet_jpg" "$(pwd -P)/data/photo_jpg" "$F/input/competitions/gan-getting-started/"
KAGGLE_INPUT=$F/input KAGGLE_WORKING=$F/working MONETGAN_ARGS=--smoke $PY kaggle_train/kernel.py; echo "exit=$?"
```

  - **Without `MONETGAN_ALLOW_CPU`:** the Mac has no CUDA, so the expected result is the `need_cuda` message, `exit=1`, and no training.
  - **Run it again with `MONETGAN_ALLOW_CPU=1`.** Expected:
    - `CODE_VERSION` printed;
    - the smoke lines, `done`, `exit=0`;
    - `$F/working/runs/smoke/{ckpt.pt,G_pm/e001.pt,CODE_VERSION}` all exist.
  - **Run it again with `MONETGAN_ALLOW_CPU=1 MONETGAN_TIMEOUT_S=3`.** Expected:
    - the timeout message and `exit=0`;
    - `$F/working/runs/smoke/CODE_VERSION` exists.

- [ ] **Step 6: Lint, and add the Files row.**
  - Run `uvx black --check kaggle_train/kernel.py && uvx ruff check --ignore I001 kaggle_train/kernel.py && ~/.local/share/nvim/mason/bin/pyright kaggle_train/kernel.py`, and `$PY -m json.tool kaggle_train/kernel-metadata.json`.
  - Expected: clean, valid JSON.
  - PROBLEM.md Files row (Hinglish, like the other rows): `kaggle_train/` | Kaggle GPU par training: `upload_code.sh` code ko private dataset `monetgan-code` mein daalta hai, `kernel.py` usse `train.py ARGS` chalata hai (11.5 h timeout) | ready.

### Task 4: Speed test on Kaggle

**Files:**
- Modify: `MonetGAN/PROBLEM.md`. A new item under "Aage ke experiments" replaces the last bullet ("Kaggle ke free GPU par training…"); see Step 7.

**Interfaces:**
- Consumes: `upload_code.sh push` (Task 2); kernel.py with `ARGS` = kspeed (Task 3).
- Produces: measured it/s on the T4, and E for Task 5.

- [ ] **Step 1: Check the quota.**
  - Run: `$KAGGLE quota`. Expected: GPU remaining ≥ 13 h (30.00 h on 2026-12-05).
  - Stage locally for the later comparison: `sh kaggle_train/upload_code.sh stage $SCRATCH/staged_kspeed`.

- [ ] **Step 2: STOP, and push the code dataset once the user confirms.**
  - Run: `KAGGLE=$KAGGLE sh kaggle_train/upload_code.sh push "kspeed: pool recipe, speed test"`.
  - Expected: `datasets create` (the first time), then `ready`.

- [ ] **Step 3: STOP, and push the kernel once the user confirms.**
  - Run: `$KAGGLE kernels push -p kaggle_train`.
  - Expected: `Kernel version 1 successfully pushed`.

- [ ] **Step 3b: Read the live log a few minutes in, before the run ends.**
  - Run: `$KAGGLE kernels logs jagjeetsingh23/monetgan-train` (read-only).
  - Check three things:
    - the GPU line says Tesla T4;
    - the printed `CODE_VERSION` equals `$SCRATCH/staged_kspeed/CODE_VERSION`;
    - the first `it/s` line has appeared.
  - On a mismatch: STOP and ask the user to cancel the run in Kaggle's web UI (the CLI has no cancel command).
  - Also note whether `kernels logs` works on a batch run at all. Task 5 relies on it.

- [ ] **Step 4: Wait for it.**
  - Use Monitor with an until-loop on `$KAGGLE kernels status jagjeetsingh23/monetgan-train`, every 60 s, until the status contains `COMPLETE` or `ERROR`.
  - Expected: COMPLETE in ~15–20 min.

- [ ] **Step 5: Download into scratch and check the layout.**
  - Run: `$KAGGLE kernels output jagjeetsingh23/monetgan-train -p $SCRATCH/kspeed_out`, then `find $SCRATCH/kspeed_out -maxdepth 4 | head -30`.
  - Expected: `runs/kspeed/{log.csv,config.json,ckpt.pt,G_pm/e000.pt,samples/e000.png,CODE_VERSION}` and the kernel log.
  - If the layout differs, rule on the download command for Task 5 and ledger it.

- [ ] **Step 6: Check the run, then move it into runs/.** Check, in the kernel log:
  - **GPU:** the line says Tesla T4.
  - **Code version:** the printed `CODE_VERSION` equals `$SCRATCH/staged_kspeed/CODE_VERSION`. A mismatch means old code ran: STOP, the run is invalid.
  - **Speed:** log.csv's `steps_per_sec` for the rows after the first gives the T4 it/s. Take the median and compare it with the Mac's ~1.0.
  - Then `mv $SCRATCH/kspeed_out/runs/kspeed runs/kspeed`.
  - Load check: `$PY -c "import torch; from train import make_generator; g = make_generator('kspeed'); g.load_state_dict(torch.load('runs/kspeed/G_pm/e000.pt', map_location='cpu', weights_only=True)); print('load OK')"`
  - Expected: `load OK`.

- [ ] **Step 7: Choose E and record it.**
  - Seconds per epoch: `t = 1000 / its + 10`. The +10 covers the sample, the `G_pm` save and `ckpt.pt`.
  - `E = floor(11.0 * 3600 / t)`, rounded down to an even number, so that `--decay-from E/2` is an integer.
  - **Output limits:** check `E × 44 MB + 0.35 GB < 18 GB` (/kaggle/working holds 20 GB), and `2E + 4` files < 500 (a cap on saved output files that may exist).
  - **If E < 60** (less than twice pool's 30): STOP and bring it to the user. A single session is not worth it, and multi-session resume was a non-goal.
  - Write the result into PROBLEM.md, in Hinglish, as a new item **"Lambi training, Kaggle T4"**: GPU, torch, it/s vs the Mac, E, and the run command.

### Task 5: Long run

**Files:**
- Modify: `MonetGAN/kaggle_train/kernel.py`, the `ARGS` line.
- Modify: `MonetGAN/PROBLEM.md`, the item from Task 4.

**Interfaces:**
- Consumes: E (Task 4), `score_epochs.sh <name> <epoch>...`.

- [ ] **Step 1: STOP for the user's prediction, before any numbers.** Record it with the criteria fixed now:
  - **MiFID:** the mean of the last 8 epochs (E-8 … E-1) against pool's 101.74:
    - behtar < 97.74;
    - barabar 97.74–105.74;
    - kharab > 105.74.
  - **Dots:** the 6 k = 64/128 ratios at the best epoch, against pool e027 (7.8, 10.2, 25.5, 60.0, 33.2, 426.3):
    - "kam" if at least 4 are below half;
    - "zyada" if at least 4 are above double;
    - "barabar" otherwise.

- [ ] **Step 2: Set ARGS and confirm the code.**
  - Set `ARGS = ["--name", "kpool", "--pool", "50", "--epochs", "<E>", "--decay-from", "<E/2>"]`.
  - Check that the five modules have not changed since the uploaded version: their `shasum -a 256` lines equal those in `runs/kspeed/CODE_VERSION`.
  - If they differ, `upload_code.sh push` needs its own STOP and confirmation first.

- [ ] **Step 3: STOP, and push the kernel once the user confirms.**
  - Run: `$KAGGLE kernels push -p kaggle_train`. Expected: `Kernel version 2 successfully pushed`.
  - A few minutes in, do the Task 4 Step 3b live-log check, comparing against `runs/kspeed/CODE_VERSION`'s sha256 lines. On a mismatch, STOP before the session is spent.
  - Monitor every 600 s until COMPLETE or ERROR. Expected: ≤ 11.5 h.

- [ ] **Step 4: Download, check, and score.**
  - Download into `$SCRATCH/kpool_out` (with the command from Task 4) and run the Task 4 Step 6 checks, comparing `CODE_VERSION` with `runs/kspeed/CODE_VERSION`.
  - Check that log.csv's last epoch is E-1, i.e. the run finished.
  - `mv` it to `runs/kpool`.
  - Run: `caffeinate -ims sh score_epochs.sh kpool <E-8> … <E-1>` (~1 h; close Zen first because of guard).
  - Expected: `runs/kpool/mifid_epochs.txt` has 8 lines, and `fft_spectra.png` exists.

- [ ] **Step 5: Record the results and judge the prediction.** In PROBLEM.md:
  - the MiFID table;
  - mean, best, sd and slope;
  - the FFT ratios;
  - the verdict on each criterion fixed in Step 1.
