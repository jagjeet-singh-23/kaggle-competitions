# MonetGAN: training on a Kaggle GPU (short design)

## Intent

The `pool` recipe has had only 30k image pairs of training (batch 1 × 1000 steps × 30
epochs, ~8 h on the Mac mini at ~1.0 it/s). The public notebooks we read train 28× to
240× more pairs, and training length is the one lever we have not tested. The question:
**does the same `pool` recipe, unchanged, get a better MiFID when it trains longer?**
A Kaggle GPU gives the hours without tying up the Mac.

## Goals

1. **Speed test.** One epoch on Kaggle:
   - `--name kspeed --pool 50 --epochs 1` (1000 steps; it saves a sample, `G_pm/e000.pt` and `ckpt.pt` too).
   - Read it/s from its log.
   - Download its output and check that `G_pm/e000.pt` loads locally.
2. **Long run.**
   - `--name kpool --pool 50 --epochs E --decay-from E/2`.
   - The `pool` recipe with only the length changed: the lr is constant for the first half, then decays linearly to 0, as in pool's 15/30.
   - E is picked from the speed test so the run **finishes** within ~11 h.
   - Before the push, the user writes a prediction and its criteria in PROBLEM.md.
3. Download the output and score it locally with `score_epochs.sh`. Kaggle submit is blocked (400).

## Non-goals

- Batch > 1, mixed precision (AMP), DiffAugment, or any other change to the recipe.
- Resuming across several Kaggle sessions. Built only if the speed test shows a useful E will not fit in one session.
- Two runs at once on T4 ×2 (one per GPU). Possible later.

## Anti-goals (would be failures even if everything "runs")

- A run stopped before its lr decay finishes. Its lr schedule differs from pool's, so the comparison is confounded.
- No record of which code ran on Kaggle.
- Any Kaggle push (dataset version or kernel) without the user's confirmation of that push.

## Constraints

- **Time.** 12 h per GPU session; ~30 h of GPU a week.
- **Kernel environment.** The kernel has no internet. Inputs mount under `/kaggle/input/datasets/<owner>/<slug>` and `/kaggle/input/competitions/<comp>`, so the kernel finds them with rglob.
- **Output size.** `/kaggle/working` holds 20 GB:
  - `G_pm/eNNN.pt` is ~44 MB per epoch, so E=100 is ~4.5 GB;
  - `ckpt.pt` is 324 MB;
  - the SSD has 847 GB free.
- **GPU.** Use a T4 (`machine_shape: NvidiaTeslaT4`), not a P100. Current torch builds may not support the P100's sm_60. The kernel prints the GPU name and torch version, so the speed test confirms what we got.

## Approaches

1. **Code in a private dataset; the kernel runs it** (picked by the user).
   - `train.py`, `model.py`, `data.py`, `pool.py` and `diffaug.py` go into a new version of a private dataset `monetgan-code`, and a small kernel runs `train.py`.
   - This is the pattern `submit/` already uses.
   - Each dataset version records which code ran.
   - Cost: a code change needs two pushes.
2. **Code embedded in a generated kernel.py.**
   - One push, but the kernel is unreadable and it is hard to see what actually ran.
3. **Kernel with internet does a git clone.**
   - The branch is unpushed, and a private repo would need a token inside the kernel.

## Design (approach 1)

**`MonetGAN/kaggle_train/upload_code.sh`**
- Stages the five modules in a temp dir with `dataset-metadata.json` (`jagjeetsingh23/monetgan-code`, private).
- Also stages a `CODE_VERSION` file:
  - the git HEAD;
  - whether those five files differ from HEAD;
  - the sha256 of each file.
- Runs `kaggle datasets create` the first time and `kaggle datasets version` after that.
- Waits until the dataset status is ready, so the kernel push does not pick up the old version.

**`MonetGAN/kaggle_train/kernel.py`**
- Locates `train.py` and `photo_jpg` with rglob under `KAGGLE_INPUT` (default `/kaggle/input`).
- Sets `MONET_DATA` and `MONET_RUNS=<KAGGLE_WORKING>/runs`.
- Prints the GPU name, the torch version and `CODE_VERSION`, and copies `CODE_VERSION` into `runs/<name>/`.
- Runs `train.py ARGS` as a subprocess with a timeout of ~11.5 h. `ARGS` is a constant at the top of the file, edited for each run.
- On a timeout it says so and exits 0, so the output is kept. `ckpt.pt` is written atomically every 10 min, so at most 10 min of training is lost.

**`MonetGAN/kaggle_train/kernel-metadata.json`**
- `jagjeetsingh23/monetgan-train`: GPU on, T4, internet off.
- Sources: `monetgan-code` and the competition `gan-getting-started`.

**`train.py` (infrastructure, no recipe change)**
- Device order becomes `cuda → mps → cpu`.
- `torch.backends.cudnn.benchmark = True` on cuda. It picks the fastest conv algorithm for the fixed 256×256 input; the math is the same.

**Local check before any push**
- kernel.py runs on the Mac with `KAGGLE_INPUT` and `KAGGLE_WORKING` set:
  - the input is a fake tree that mirrors Kaggle's layout, with links to the code and data;
  - `ARGS` is overridden to `--smoke`.
- This exercises the rglob lookups, the env vars, the subprocess and the `CODE_VERSION` copy.
- A tiny timeout exercises the timeout path.

**Download**
- `kaggle kernels output jagjeetsingh23/monetgan-train -p MonetGAN/`. Files keep their `runs/<name>/…` path, so they land on the SSD through the `runs` symlink.
- The speed test confirms that layout before the long run relies on it.

## Left to the builder

- The exact timeout margin.
- The ready-wait loop in `upload_code.sh`.
- How the local fake input tree is built.
- How `ARGS` is overridden for the local check (an env var is fine).

## Cost

- **Speed test:** ~15–20 min of GPU quota, including startup.
- **Long run:** ≤ 11.5 h of quota.
- **Pushes:** each run is one dataset version (only when the code changed) plus one kernel version, each confirmed with the user first.
