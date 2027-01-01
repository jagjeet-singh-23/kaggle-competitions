# MonetGAN Two Runs per Session + G Without First-Layer InstanceNorm Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run two `train.py` processes per Kaggle session, one per T4. The first such session trains `kpool2` (kpool again, with a new seed) beside `knoin1` (kpool's recipe with no InstanceNorm after G's first conv).

**Architecture:**
- **model.py:** gets `FIRST_NORM` and `Generator(first_norm=...)`. The user writes the layer change (TODO(firstnorm)).
- **train.py:** `--first-norm` takes the same path as `--upsample`: config.json, then `make_generator()`, then the resume guard.
- **kernel.py:** starts each entry of `RUNS` as its own process with `CUDA_VISIBLE_DEVICES=<i>`, prefixes each output line with the run's name, and gives all runs one shared timeout.
- **Kaggle, scoring and MLflow:** the existing `upload_code.sh`, `score_epochs.sh` and `track.py`.

**Tech Stack:** PyTorch (MPS on the Mac, CUDA on the T4); Python `subprocess` and `threading`; Kaggle CLI; the mlflow-skinny client talking to the uvx `mlflow==3.17.2` server on :5050.

**Spec:** `docs/superpowers/specs/2026-12-20-monetgan-two-gpu-firstnorm-design.md`

## Global Constraints

**Kaggle**
- Confirm with the user before every code-dataset version (`upload_code.sh push`) and every kernel push, each one separately.
- Only one kernel version may be queued or running at a time.
- If a kernel stays QUEUED for more than 60 min:
  - read `quota_view()` twice, 60 s apart, using `total_seconds()`;
  - ask the user to cancel it in the web UI;
  - re-push only on their go.
- While a run is going, open the Kaggle notebook only in view mode.
- Read quota_view before each push. The weekly quota is 30 h; the probe costs ~0.2 h and the full session ~11.2 h.

**Downloads, scoring, MLflow**
- Kaggle downloads go into a new, empty directory under `$SCRATCH`. Read them with `python3 -I`, never execute them, then `mv` them into `runs/<name>`.
- Before scoring, ask the user to close Zen and Spotify; never kill them. `score_epochs.sh` runs each python call under guard.sh, whose floor is 2000 MB.
- MLflow:
  - start the server for `track.py`:
    `CASMI_DATA=/Users/frustrated-dev/Developer/Personal/python_projects/kaggle-competitions/kaggle-competitions/MoleculeID-from-Mass-Spectra/data zsh ../MoleculeID-from-Mass-Spectra/mlflow_server.sh`
  - the client uses `MLFLOW_TRACKING_URI=http://127.0.0.1:5050`;
  - stop the server afterwards.

**Experiment values (from the spec)**
- **Probe:**
  - `kpair_a` = `--name kpair_a --pool 50 --epochs 1 --steps 500`;
  - `kpair_b` = the same plus `--first-norm none`.
  - Go only if each run's median it/s is at least 1.33. Measure it between consecutive log.csv rows, skipping the first row.
- **Full session:**
  - `kpool2` = `--name kpool2 --pool 50 --epochs 54 --decay-from 27`;
  - `knoin1` = the same plus `--first-norm none`.
  - `TIMEOUT_H` stays 11.5.
- **Verdict:**
  - C = the mean of kpool's e46–53 mean (94.10) and kpool2's e46–53 mean.
  - knoin1: behtar < C − 6, barabar within C ± 6, kharab > C + 6.
  - If the seed gap |kpool2 − 94.10| is above 6, PROBLEM.md says the ±6 band was too narrow and the verdict counts as weaker.
- The user's knoin1 prediction goes into PROBLEM.md before the full push.

**Code and repo**
- Code and comments are in English. PROBLEM.md is in Hinglish.
- **model.py is the user's.** Implementers write only what Task 1 names there; the layer change is Task 3, the user's.
- Stage by path; never `git add -A`. End every commit message with:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01Ezmfs9ypx1uNxkjcARB6MG
  ```
- There is no pytest; tests are `--selftest`.
- PY is `/Users/frustrated-dev/Developer/Personal/python_projects/kaggle-competitions/kaggle-competitions/.venv/bin/python`. Shell commands run from `MonetGAN/`.
- `$SCRATCH` is the session scratchpad directory, which the system prompt gives.
- `cat` and `ls` are aliased, so use `/bin/cat` and `/bin/ls`.

## Review Focus

1. **A knoin1 checkpoint scored with a default G.** `InstanceNorm2d(affine=False)` has no parameters, so the state_dict loads without error into the wrong architecture. Expected: `make_generator()` builds G from config.json's `first_norm`. Tested in Task 4.
2. **One run dies or hangs while the other runs.** Expected: the healthy run's exit code and output survive, and the stuck run is killed at the shared timeout. Tested in Task 2.
3. **Two runs printing at once.** Expected: whole lines, each prefixed with its run's name, none lost. Tested in Task 2.
4. **Kaggle grants fewer GPUs than there are runs, or two runs share a name.** Expected: the kernel exits with a message and starts nothing. Tested in Task 2.
5. **Runs whose config.json has no `first_norm`** (every run so far). Expected: `instance` in `make_generator()` and in track.py's params. Tested in Task 4.

---

### Task 1: `FIRST_NORM`, the `Generator(first_norm=...)` stub and its selftest (model.py)

**Files:**
- Modify: `MonetGAN/model.py`:
  - a new enum after `class UPSAMPLE`;
  - `Generator`'s docstring and `__init__`;
  - the end of `selftest()`.

**Interfaces:**
- Produces:
  - `class FIRST_NORM(StrEnum)`: `INSTANCE = auto()`, `NONE = auto()`, with the same `__repr__` as `UPSAMPLE`;
  - `Generator(ch=64, n_blocks=9, upsample: str = "transpose", first_norm: str = "instance")`. After `super().__init__()` it sets `self.first_norm = FIRST_NORM(first_norm)`, so a bad value raises ValueError.

- [ ] **Step 1: Add the failing checks to `selftest()`**

Replace the last line, `print("resize upsampling OK\nmodel selftest OK")`, with `print("resize upsampling OK")` followed by:

```python
    # G's first layer without InstanceNorm (TODO(firstnorm)). InstanceNorm after a conv
    # removes each channel's per-image mean and scale, so a block that ends in it can't
    # tell a dark photo from a bright one. The default G is checked first, so we know
    # this test can tell the two apart.
    def n_in(m: nn.Module) -> int:
        return sum(isinstance(x, nn.InstanceNorm2d) for x in m.modules())

    x64 = torch.rand(1, 3, 64, 64) * 2 - 1
    g_in = Generator()
    assert g_in.first_norm == FIRST_NORM.INSTANCE, "internal check: default first_norm"
    assert n_in(g_in.net[0]) == 1, "internal check: the default c7s1-64 has an InstanceNorm2d"
    blind = (g_in.net[0](3 * x64) - g_in.net[0](x64)).abs().max().item()
    assert blind < 0.05, "internal check: with InstanceNorm the first block ignores input scale"
    try:
        Generator(first_norm="batch")
    except ValueError:
        pass
    else:
        raise AssertionError("internal check: first_norm='batch' should raise ValueError")
    try:
        g0 = Generator(first_norm="none")
    except NotImplementedError:
        sys.exit("TODO(firstnorm): Generator(first_norm='none') is not built yet; see the "
                 "hints in Generator.__init__")
    assert g0.first_norm == FIRST_NORM.NONE
    assert n_in(g0.net[0]) == 0, "first_norm='none': c7s1-64 still has an InstanceNorm2d"
    assert n_in(g0) == n_in(g_in) - 1, (
        f"first_norm='none' should drop exactly one InstanceNorm2d, the first block's: "
        f"{n_in(g0)} vs {n_in(g_in)}"
    )
    assert any(isinstance(m, nn.ReLU) for m in g0.net[0].modules()), (
        "keep the ReLU after the first conv"
    )
    seen = (g0.net[0](3 * x64) - g0.net[0](x64)).abs().max().item()
    assert seen > 0.1, (
        f"without the norm, tripling the input should change the first block's output, "
        f"but it changed by only {seen:.4f}"
    )
    assert g0(x64).shape == x64.shape, f"Generator(first_norm='none') output {g0(x64).shape}"
    assert n_params(g0) == 11_378_179, (
        f"Generator(first_norm='none') has {n_params(g0):,} parameters, not 11,378,179. "
        "InstanceNorm2d(affine=False) has none, and the conv keeps its bias."
    )
    print("first norm OK\nmodel selftest OK")
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `$PY model.py --selftest`
Expected: `resize upsampling OK`, then `NameError: name 'FIRST_NORM' is not defined`.

- [ ] **Step 3: Add `FIRST_NORM`, the `first_norm` parameter, `self.first_norm` and the stub in `model.py`**

- In `__init__`, after `self.first_norm` is set: if it is `FIRST_NORM.NONE`, `raise NotImplementedError("TODO(firstnorm)")`. Build no layers differently.
- Put a `# TODO(firstnorm)` comment beside the raise. It gives hints only, no code:
  - `get_C_k` already takes `use_norm` for D's C64, so `get_C7s1_k_blocks` can take the same idea, passed for `c7s1_k64` only;
  - keep the ReflectionPad2d, the Conv2d with its bias, and the ReLU;
  - then delete the raise.
- Add one line to the docstring: `first_norm: "instance" (paper) or "none" (no InstanceNorm after c7s1-64), one of FIRST_NORM.`

- [ ] **Step 4: Run the selftests**

Run: `$PY model.py --selftest; $PY train.py --selftest | tail -1`
Expected:
- model.py prints every earlier `... OK` line, then exits with `TODO(firstnorm): Generator(first_norm='none') is not built yet; ...` (exit code 1);
- train.py prints `train selftest OK`.

- [ ] **Step 5: Commit**

```bash
git add model.py
git commit -m "MonetGAN: model.py FIRST_NORM and a TODO(firstnorm) stub for G without InstanceNorm on its first layer"
```

---

### Task 2: kernel.py runs several `train.py` processes, one per GPU

**Files:**
- Modify: `MonetGAN/kaggle_train/kernel.py`:
  - the module docstring;
  - `ARGS`, which becomes `RUNS`;
  - `run_args`;
  - a new `check_runs`;
  - `train`, which becomes `train_all`;
  - `main`;
  - `selftest`.

**Interfaces:**
- Produces:
  - `RUNS: list[list[str]]`, set here to the probe's two runs from Global Constraints (kpair_a, kpair_b).
  - `run_args(env: Mapping[str, str]) -> list[list[str]]`. If `MONETGAN_ARGS` is set, it is split on `;`, and each part is `shlex.split` into one run; otherwise `RUNS`.
    - **Ruling:** the spec says MONETGAN_ARGS is a single run. `;` keeps that meaning and lets Task 5 run a two-run check locally.
  - `check_runs(runs: list[list[str]], n_gpus: int, cuda: bool) -> str | None`: why not to start, or None. It covers:
    - no runs;
    - two runs with the same `run_name`; the message names the duplicate;
    - on CUDA, fewer GPUs than runs; the message gives both counts.
  - `train_all(cmds: list[list[str]], names: list[str], timeout_s: float, env: Mapping[str, str], out: TextIO = sys.stdout) -> list[int | None]`: one exit code per command, with None for a run killed at the timeout.
  - `run_name` and `need_cuda` are unchanged.

- [ ] **Step 1: Write the failing tests**

In `selftest()`, replace the `run_args` asserts and everything from `env = dict(os.environ)` to the end with:

```python
    assert run_args({}) == RUNS
    assert run_args({"MONETGAN_ARGS": "--smoke"}) == [["--smoke"]]
    assert run_args({"MONETGAN_ARGS": "--name a --epochs 1 ; --name b"}) == [
        ["--name", "a", "--epochs", "1"], ["--name", "b"]]
    print("run_args OK")

    two = [["--name", "a"], ["--name", "b"]]
    assert check_runs(two, n_gpus=2, cuda=True) is None
    assert check_runs(two, n_gpus=0, cuda=False) is None, "no CUDA: no GPU count to check"
    msg = check_runs(two, n_gpus=1, cuda=True)
    assert msg and "1" in msg and "2" in msg, f"one GPU for two runs: got {msg!r}"
    msg = check_runs([["--name", "a"], ["--name", "a", "--first-norm", "none"]], 2, True)
    assert msg and "a" in msg, f"two runs named a: got {msg!r}"
    msg = check_runs([["--smoke"], ["--smoke"]], 2, True)
    assert msg and "smoke" in msg, f"two smoke runs: got {msg!r}"
    assert check_runs([], 2, True), "no runs should not start"
    print("check_runs OK")

    env, py = dict(os.environ), sys.executable
    rcs = train_all([[py, "-c", "import sys; sys.exit(0)"],
                     [py, "-c", "import sys; sys.exit(3)"]], ["a", "b"], 60, env, io.StringIO())
    assert rcs == [0, 3], f"train_all: exit codes {rcs}, want [0, 3]"
    out = io.StringIO()
    show = "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"
    train_all([[py, "-c", show], [py, "-c", show]], ["a", "b"], 60, env, out)
    assert sorted(out.getvalue().splitlines()) == ["[a] 0", "[b] 1"], out.getvalue()
    out = io.StringIO()
    chatty = "for i in range(300): print('x' * 60, i)"
    train_all([[py, "-u", "-c", chatty]] * 2, ["a", "b"], 60, env, out)
    lines = out.getvalue().splitlines()
    want = {f"[{n}] {'x' * 60} {i}" for n in "ab" for i in range(300)}
    assert len(lines) == 600 and set(lines) == want, "train_all: lines lost, split or unprefixed"
    out, t0 = io.StringIO(), time.time()
    rcs = train_all([[py, "-c", "print('finished')"],
                     [py, "-c", "import time; time.sleep(30)"]], ["a", "b"], 2, env, out)
    assert rcs == [0, None], f"train_all: got {rcs}, want [0, None]"
    assert "[a] finished" in out.getvalue().splitlines(), "the healthy run's output was lost"
    assert time.time() - t0 < 10, "train_all: the stuck child was not killed at the timeout"
    print("train_all OK\nkernel selftest OK")
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `$PY kaggle_train/kernel.py --selftest`
Expected: `find_inputs OK`, then `NameError: name 'RUNS' is not defined`.

- [ ] **Step 3: Implement `RUNS`, `run_args`, `check_runs`, `train_all` and the new `main` in `kernel.py`**

**`train_all`:**
- Start every child with `env | {"CUDA_VISIBLE_DEVICES": str(i)}`, `stdout=PIPE`, `stderr=STDOUT`, `text=True`.
- Give each child one reader thread. It writes `f"[{name}] {line}"` to `out` as a single `write` under one shared lock and flushes, adding a newline if the line lacks one.
- Use one deadline, `time.monotonic() + timeout_s`. Wait on each child for the time left; at the deadline, kill every child still running and record None for it.
- Join the readers before returning.

**`main`:**
1. Print the torch version, `torch.cuda.device_count()` and each GPU's name.
2. Exit with `check_runs`' message if there is one.
3. Print one line per run: `f"{name}: train.py {shlex.join(args)} (GPU {i})"`.
4. Run `train_all`.
5. For every run, write CODE_VERSION into `WORKING/runs/<name>/` and print its status line: `done`, the exit code, or the existing timeout wording.
6. Only then exit with 1 if any exit code is neither 0 nor None.

**Docstring:** edit `RUNS` (one or two entries; entry i runs on GPU i), and `MONETGAN_ARGS` takes runs separated by `;`.

- [ ] **Step 4: Run the selftest**

Run: `$PY kaggle_train/kernel.py --selftest`
Expected: `find_inputs OK`, `run_args OK`, `run_name OK`, `need_cuda OK`, `check_runs OK`, `train_all OK`, `kernel selftest OK`.

- [ ] **Step 5: Check `main()` with the docstring's local check (single smoke run)**

Use the docstring's commands, with `F=$SCRATCH/kcheck1`, `MONETGAN_ARGS=--smoke` and `MONETGAN_ALLOW_CPU=1`.
Expected:
- output lines prefixed `[smoke] `;
- the last lines are `smoke: done`, and the exit code is 0;
- `$F/working/runs/smoke/CODE_VERSION` exists.

- [ ] **Step 6: Commit**

```bash
git add kaggle_train/kernel.py
git commit -m "MonetGAN: kernel.py runs one train.py per GPU (RUNS), with prefixed logs and one shared timeout"
```

---

### Task 3 (the user, not a subagent): TODO(firstnorm) in model.py

This can happen while Task 2 runs. Task 4 waits for it.

- [ ] **Step 1: Ask the user to write TODO(firstnorm)**

Point them to the hints in `Generator.__init__`, and to `get_C_k`'s `use_norm` as the pattern. The check is `python3 model.py --selftest`. Wait for them to say it's done; give hints only if they ask.

- [ ] **Step 2: Verify**

Run: `$PY model.py --selftest | tail -2; $PY train.py --selftest | tail -1`
Expected: `first norm OK`, `model selftest OK`, `train selftest OK`.

- [ ] **Step 3: Commit the user's change**

```bash
git add model.py
git commit -m "MonetGAN: G without InstanceNorm on its first layer (first_norm='none', TODO(firstnorm) by the user)"
```

---

### Task 4: `train.py --first-norm`, and track.py knows it

**Files:**
- Modify: `MonetGAN/train.py`:
  - the import from model;
  - the config.json line in the module docstring;
  - `build`, `make_generator`, argparse, the resume guards and the `build(...)` call in `main`;
  - `selftest` before its last print.
- Modify: `MonetGAN/track.py`: `DEFAULTS`, `NOTES` and the selftest's fake runs.

**Interfaces:**
- Consumes: `FIRST_NORM`, and `Generator(first_norm=...)` with `.first_norm` (Tasks 1 and 3).
- Produces:
  - `build(ch=64, n_blocks=9, upsample=UPSAMPLE.TRANSPOSE, first_norm: FIRST_NORM = FIRST_NORM.INSTANCE)`, which passes `first_norm` to both generators;
  - `make_generator(name)`, which builds from config.json's `upsample` and `first_norm`; a missing `first_norm` means `"instance"`;
  - CLI `--first-norm`: `type=FIRST_NORM`, `choices=list(FIRST_NORM)`, `default=FIRST_NORM.INSTANCE`, help `G's first layer (c7s1-64): instance (paper) or none (no InstanceNorm)`;
  - a resume guard like `--upsample`'s, with the message `runs/{name} was trained with --first-norm {trained}; resume with the same, or pick a new --name`;
  - in track.py:
    - `DEFAULTS["first_norm"] = "instance"`;
    - `NOTES["kpool2"] = "kpool's recipe again (a second seed), in the same Kaggle session as knoin1"`;
    - `NOTES["knoin1"] = "kpool's recipe, G without InstanceNorm on its first layer (--first-norm none)"`.

- [ ] **Step 1: Write the failing tests**

In `train.py`'s `selftest()`, before `print("diffaug wiring OK\ntrain selftest OK")`:

```python
    nets = build(first_norm=FIRST_NORM.NONE)
    assert nets["G_pm"].first_norm == nets["G_mp"].first_norm == FIRST_NORM.NONE, (
        "build() should pass first_norm to both generators")
    assert build()["G_pm"].first_norm == FIRST_NORM.INSTANCE
    # A knoin1 checkpoint loads into a default G without any error (InstanceNorm2d has
    # no parameters), so make_generator must take the architecture from config.json.
    saved = globals()["RUNS"]
    with tempfile.TemporaryDirectory() as d:
        globals()["RUNS"] = Path(d)
        cfgs = {"old": None, "plain": {"upsample": "transpose"},
                "noin": {"upsample": "resize", "first_norm": "none"}}
        for name, cfg in cfgs.items():
            (Path(d) / name).mkdir()
            if cfg is not None:
                (Path(d) / name / "config.json").write_text(json.dumps(cfg))
        try:
            assert make_generator("old").first_norm == FIRST_NORM.INSTANCE, "no config.json"
            assert make_generator("plain").first_norm == FIRST_NORM.INSTANCE, (
                "config.json without first_norm, i.e. every run before this flag")
            g = make_generator("noin")
            assert g.first_norm == FIRST_NORM.NONE
            assert any(isinstance(m, torch.nn.Upsample) for m in g.modules()), (
                "make_generator should still read upsample")
            g.load_state_dict(Generator(upsample="resize", first_norm="none").state_dict())
        finally:
            globals()["RUNS"] = saved
    print("first_norm wiring OK")
```

In `track.py`'s selftest, next to the existing `kb` fake run:
- assert `params_of("kb")["first_norm"] == "instance"`;
- add a fake `kn` whose config.json is `{"name": "kn", "first_norm": "none"}`, and assert `params_of("kn")["first_norm"] == "none"`.

- [ ] **Step 2: Run them to make sure they fail**

Run: `$PY train.py --selftest | tail -2; $PY track.py --selftest | tail -2`
Expected:
- train.py: `TypeError: build() got an unexpected keyword argument 'first_norm'`;
- track.py: `KeyError: 'first_norm'`.

- [ ] **Step 3: Implement the flag, `build`, `make_generator`, the resume guard, `DEFAULTS` and `NOTES`, as in Interfaces**

- [ ] **Step 4: Run every selftest, a smoke run and the dry run**

Run: `for s in model.py train.py track.py kaggle_train/kernel.py; do $PY $s --selftest | tail -1; done`
Expected: `model selftest OK`, `train selftest OK`, `track selftest OK`, `kernel selftest OK`.

Run: `$PY train.py --smoke --first-norm none && grep first_norm runs/smoke/config.json`
Expected: the smoke run finishes, and the grep shows `"first_norm": "none"`.

Run: `$PY track.py --dry-run`
Expected:
- the same means as before: base 115.89, diffaug 121.22, kbatch54k 103.58, kpool 94.10, kpool30 107.24, nocolor 112.15, pool 101.74, resize 106.57;
- the params show `first_norm` set to `instance`.

- [ ] **Step 5: Commit**

```bash
git add train.py track.py
git commit -m "MonetGAN: train.py --first-norm (config.json, make_generator, resume guard); track.py knows it"
```

---

### Task 5: Local two-run check, code upload and the speed probe (controller)

**Files:**
- Read: `MonetGAN/kaggle_train/kernel.py` (`RUNS` holds the probe's values from Task 2).
- Create (git-ignored): `runs/kpair_a/`, `runs/kpair_b/`.

- [ ] **Step 1: Local two-run check**

Build the docstring's fake input tree with `F=$SCRATCH/kcheck2`. Then run:
`KAGGLE_INPUT=$F/input KAGGLE_WORKING=$F/working MONETGAN_ALLOW_CPU=1 MONETGAN_ARGS="--name kcheck_a --epochs 1 --steps 5 --size 64 ; --name kcheck_b --epochs 1 --steps 5 --size 64 --first-norm none" $PY kaggle_train/kernel.py`

Expected:
- lines prefixed `[kcheck_a] ` and `[kcheck_b] `;
- `kcheck_a: done` and `kcheck_b: done`, and exit code 0;
- CODE_VERSION in both run folders;
- `kcheck_b/config.json` has `"first_norm": "none"`, and `kcheck_a/config.json` has `"instance"`.

- [ ] **Step 2: Upload the code (needs the user's go)**

Check `git status`: everything is committed. Then run `sh kaggle_train/upload_code.sh push "two runs per session, --first-norm"`.
Expected: the dataset version is ready, and its CODE_VERSION says `changed vs HEAD: none`.

- [ ] **Step 3: Push the probe (needs the user's go)**

Read quota_view, then run `kaggle kernels push -p kaggle_train`. Follow it with `kaggle kernels status jagjeetsingh23/monetgan-train` and the stuck-queue rule.

- [ ] **Step 4: Read the probe's output**

Download into a new empty `$SCRATCH/dl_probe` and read it with `python3 -I`. Check:
- the kernel log shows 2 GPUs, both Tesla T4;
- the run lines say `kpair_a: ... (GPU 0)` and `kpair_b: ... (GPU 1)`, and both runs are `done`;
- each run's config.json has `first_norm` set to `instance` and `none` respectively;
- the median it/s, computed as Δstep / Δsec between consecutive log.csv rows after the first.

- [ ] **Step 5: Decide by the fixed criterion**

- Both runs at 1.33 it/s or more: move the folders to `runs/kpair_a` and `runs/kpair_b` (with the kernel log), and go to Task 6.
- Otherwise: stop, and give the user both speeds and the combined images/s; they decide.

---

### Task 6: Prediction, then the full session (controller)

**Files:**
- Modify: `MonetGAN/PROBLEM.md` ("Aage ke experiments", Hinglish).
- Modify: `MonetGAN/kaggle_train/kernel.py` (`RUNS`).
- Create (git-ignored): `runs/kpool2/`, `runs/knoin1/`.

- [ ] **Step 1: Check Kaggle's current output limits**

Compare them against ~5.4 GB and ~224 files (twice kpool's 2.7 GB and 112 files). If the run would exceed them, stop and tell the user.

- [ ] **Step 2: Write the experiment into PROBLEM.md, with the user's prediction**

Add a new item, **"Do GPU, ek session: `kpool2` + `knoin1`"**, holding:
- the question;
- a pointer to the spec;
- the probe table: both speeds and the GPU line;
- the run command;
- the verdict criteria from Global Constraints.

Ask the user for their knoin1 prediction (behtar, barabar or kharab), and write it in their words.

- [ ] **Step 3: Set `RUNS` to the full session and commit**

`RUNS` gets the kpool2 and knoin1 values from Global Constraints.

Run: `$PY kaggle_train/kernel.py --selftest | tail -1`
Expected: `kernel selftest OK`

```bash
git add kaggle_train/kernel.py PROBLEM.md
git commit -m "MonetGAN: kpool2 + knoin1 in one Kaggle session (prediction written before the push)"
```

- [ ] **Step 4: Push (needs the user's go)**

The modules haven't changed since the probe's upload, so the code dataset is the same; if they had, re-upload first, also on a go. Read quota_view; it needs more than 11.5 h left. Then run `kaggle kernels push -p kaggle_train`.

- [ ] **Step 5: Live check, ~10 min after RUNNING**

Run: `kaggle kernels logs -f jagjeetsingh23/monetgan-train`. Check:
- 2 GPUs, both T4;
- CODE_VERSION equals the probe's;
- both run lines as committed;
- both runs' printed speeds at 1.33 it/s or more.

If either is slower, tell the user at once; cancelling is their call.

- [ ] **Step 6: Wait, then download**

Wait with a background poller wrapped in `caffeinate -i`, checking `kaggle kernels status` every 15 min. When the run is COMPLETE, download into a new empty `$SCRATCH/dl_full` and read it with `python3 -I`. For each run, check:
- the kernel printed `done`;
- log.csv covers e000–e053;
- every epoch's lr equals `2e-4 · min(1, (54 − e) / 27)`;
- there are 54 `G_pm` files;
- config.json has the right `first_norm`;
- CODE_VERSION is the same.

Then move the folders to `runs/kpool2` and `runs/knoin1`, each with a copy of the kernel log.

---

### Task 7: Score, record, MLflow (controller; the results commit gets a task reviewer)

**Files:**
- Modify: `MonetGAN/PROBLEM.md` (Results, plus "ho gaya" on the Task 6 item).

- [ ] **Step 1: Score both runs**

Ask the user to close Zen and Spotify, then check available memory. Then run:
`caffeinate -ims sh score_epochs.sh kpool2 46 47 48 49 50 51 52 53`
followed by the same for `knoin1`.
Expected: both finish with exit 0, and `runs/<name>/mifid_epochs.txt` holds 8 lines each.

- [ ] **Step 2: Compute the verdict**

Run: `$PY track.py --dry-run`. From its summaries, take kpool2's mean, the seed gap |kpool2 − 94.10|, C, knoin1's mean and the verdict, all by the Global Constraints criteria.

- [ ] **Step 3: MLflow**

Start the server, run `MLFLOW_TRACKING_URI=http://127.0.0.1:5050 $PY track.py`, and check that kpool2 and knoin1 are in experiment `monetgan` with `first_norm` set to `instance` and `none` respectively. Then stop the server.

- [ ] **Step 4: Write the results into PROBLEM.md, in Hinglish**

Add Results blocks for kpool2 and knoin1:
- the epoch table for kpool, kpool2 and knoin1;
- the summary table: best, mean, worst, sd, slope, hours, and D/adv/cyc/id;
- the seed gap and whether the ±6 band held;
- knoin1's verdict against C, and the prediction marked sahi or galat;
- the FFT table from `score_epochs.sh`'s fft_check.

Mark the Task 6 item "ho gaya".

- [ ] **Step 5: Commit**

```bash
git add PROBLEM.md
git commit -m "MonetGAN: kpool2 and knoin1 results (two runs per session; G without first-layer InstanceNorm)"
```
