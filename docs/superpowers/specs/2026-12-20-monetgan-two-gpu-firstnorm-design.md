# MonetGAN: two runs per Kaggle session, and G without InstanceNorm on its first layer (design)

## Intent

`kpool` (pool's recipe, 54 epochs on a Kaggle T4) is the best run, with a mean MiFID of 94.10. Every verdict so far rests on one seed per recipe. Same-recipe noise has been measured only once: pool on the Mac against kpool30 on a T4 gave 5.50, and the machine differed too. `train.py` sets no seed, so every run is already a fresh random draw.

Kaggle grants 2× T4 per session, but `train.py` uses one. Quota counts session hours: kpool's 11.07 h run used 11.67 h of quota with both GPUs attached. So the second GPU is free compute.

This project does two things:

1. **Two runs per session.** `kernel.py` starts two `train.py` processes, one per GPU.
2. **A control and a treatment that share a host.** Both run kpool's recipe:
   - **`kpool2`** on GPU0: kpool again, with a new seed. Together with kpool it gives the first same-recipe noise measurement on one machine type.
   - **`knoin1`** on GPU1: kpool's recipe, but with no InstanceNorm after G's first conv (c7s1-64).

The user chose the order: this first, then long training over two sessions. That second project gets its own design, after this result.

**Why this treatment.** The public notebook by dimitreoliveira rated "no InstanceNorm on the first layer of G and D" as `[++]`, one of its most effective changes. Our D already has no norm on C64, as in the paper. In G, the IN after the first 7×7 conv normalises each of the 64 feature maps per image to zero mean and unit variance. That throws away the image's global statistics, such as overall brightness and colour cast, before the encoder sees them. Our diffaug probe showed that D relies on colour: colour augmentation alone dropped D's AUC by 0.068. The user chose this treatment over a third kpool seed and over a `LAMBDA_ID` change.

## Goals

1. `train.py --first-norm {instance,none}`, default `instance`, so every old command means what it meant. The flag is saved in config.json, `make_generator()` builds G from it, and resuming with a different value is refused.
2. `model.py`: `Generator(..., first_norm=...)`. The user writes this part.
3. `kernel.py` runs one or two `train.py` processes in parallel, one per GPU.
4. A speed probe decides whether two parallel runs each still fit kpool's recipe inside the timeout.
5. The full session trains kpool2 and knoin1. Both are scored locally on e46–53, recorded in PROBLEM.md and imported into MLflow.

## Non-goals

- A `--seed` flag. A new process already draws new random numbers, and CUDA kernels are not deterministic anyway.
- Resuming a run across sessions. That belongs to the next design.
- AMP, lr scaling (the user ruled it out on 2026-12-20), batch > 1, U-Net, init changes, D changes, lambda changes.
- One run spread over both GPUs (DDP).
- A colour metric beyond MiFID and the existing FFT check.

## Anti-goals (failures even if everything "runs")

- Either run hits the 11.5 h timeout before its lr decay ends.
- One run failing or timing out loses the other run's output, or the kernel says "done" when a run failed.
- **A checkpoint scored with the wrong architecture.** InstanceNorm with `affine=False` has no parameters, so a knoin1 `G_pm` state_dict loads into a default G without any error. Every script that builds G for a trained run must go through `make_generator()`.
- Both runs land on the same GPU.
- A verdict drawn with a band narrower than the noise.
- Any Kaggle dataset upload or kernel push without the user's go.

## Constraints

- **Kaggle:**
  - Confirm every code-dataset version and every kernel push, separately.
  - Only one kernel version may be queued or running at a time; if one is QUEUED for more than 60 min, follow the stuck-queue rule.
  - While a run is going, open the notebook in view mode only.
  - Weekly GPU quota is 30 h. Read quota_view, using `total_seconds()`, before each push.
  - Cost: probe ~0.2 h, full session ~11.2 h.
- **Output size:** kpool's 2.7 GB and 112 files fit. Two runs make ~5.4 GB and ~224 files; the plan checks that against Kaggle's output limits before the full push.
- **Tests:** there is no pytest; every script has `--selftest`.
- **Who writes what:**
  - `model.py` is the user's: I write a TODO with hints and a calibrated selftest.
  - The `train.py` CLI, `kernel.py`, `track.py` and the docs are mine.
- **Downloads:** each goes into a new empty folder and is read with `python3 -I`, then moved into `runs/<name>`.
- **Scoring:**
  - It runs under guard.sh, whose floor is 2000 MB; ask the user to close Zen and Spotify first.
  - At ~7.5 min per epoch, both runs take ~2 h.
  - The MLflow server is started for `track.py` and stopped after.

## Approaches

**Two runs in one session.**

| approach | verdict |
|---|---|
| `kernel.py` starts two `train.py` processes with `CUDA_VISIBLE_DEVICES=0` and `=1` | **Picked.** `train.py` is unchanged apart from the new flag, and each run's folder looks exactly as it does today |
| Two kernels at once, one per GPU | Breaks the one-kernel-at-a-time rule, and each kernel would get two GPUs and use quota of its own |
| One run over both GPUs (DDP) | Changes batch and updates, the kbatch54k problem, and needs the lr scaling the user ruled out |
| Two runs one after the other in one session | 22 h doesn't fit in a 12 h session |

**What runs on GPU1.** The options were (A) no IN on G's first layer, (B) a third kpool seed, and (C) a `LAMBDA_ID` change. The user chose A.

## Decided

**train.py.**
- `--first-norm`, with choices `instance` (default) and `none`.
- Stored in config.json through `vars(args)`, like `--upsample`.
- `make_generator(name)` reads `first_norm`; a missing key means `instance`, which covers every old run.
- Resuming with a different value exits with a message, as `--upsample`, `--diffaug` and `--batch` already do.
- `build()` passes the value to both generators.

**model.py (the user writes it).**
- `Generator(ch, n_blocks, upsample, first_norm="instance")`. With `"none"`, c7s1-64 becomes ReflectionPad → 7×7 Conv → ReLU, with no IN. Everything else stays the same, and bias stays on, since it now matters in that conv.
- The parameter count is the same either way, so the selftest checks module types instead:
  - the default G's first block contains an InstanceNorm2d;
  - with `"none"`, the first block has no InstanceNorm2d, while d128, d256, the residual blocks, u128 and u64 still have theirs;
  - the output shape is unchanged.

**kernel.py.**
- `RUNS: list[list[str]]` replaces `ARGS` and holds one or two runs. `MONETGAN_ARGS` still means a single run, for the local smoke check.
- Run names must be distinct, checked before launch, because two runs with the same name would write into the same folder.
- On CUDA, `torch.cuda.device_count()` must be at least `len(RUNS)`. Otherwise the kernel exits with a message giving the count; it never makes two runs share a GPU.
- Each run is its own process with `CUDA_VISIBLE_DEVICES=<i>`. All start together and share one timeout (11.5 h from launch); at the timeout, every run still going is killed.
- Each line a run prints appears in the kernel log prefixed with that run's name, so `kaggle kernels logs -f` shows both.
- When every run has ended, the kernel:
  - writes CODE_VERSION into each run's folder;
  - prints one status line per run: done, exit code, or timeout;
  - exits non-zero if any run failed, but only after CODE_VERSION is written for all of them.

**track.py.** `DEFAULTS` gains `"first_norm": "instance"`, and NOTES gains entries for kpool2 and knoin1. The probe folders have no scores, so they are skipped.

**Probe (one push).**
- `RUNS`:
  - `kpair_a`: `--pool 50 --epochs 1 --steps 500`;
  - `kpair_b`: the same plus `--first-norm none`.
- It reads off the GPU count and names, both config.json files, and each run's it/s from log.csv. `LOG_EVERY` is 100, so there are 4 rows after the warm-up row.
- **Criterion (fixed now):** go only if each run's median it/s is at least 1.33.
  - Why 1.33: 54,000 steps must finish inside 11.5 h, with ~10 s of samples and saves per epoch. That gives 54,000 / (41,400 − 540 − ~60) ≈ 1.32.
  - kpool ran at 1.36 and finished 24 min before the timeout.
- If either run is below 1.33: stop and report, and the user decides, most likely to go straight to the long-training design.
- The probe also confirms that the two runs used different GPUs.

**Full session.**
- `RUNS`:
  - `kpool2`: `--pool 50 --epochs 54 --decay-from 27`;
  - `knoin1`: the same plus `--first-norm none`.
- Live check about 10 min in: both runs on a T4, CODE_VERSION, the arguments as committed, and both speeds at least 1.33 it/s.
- If either speed is below 1.33, tell the user at once; whether to cancel is their call. A run cut by the timeout keeps its ckpt.pt, which is at most 10 min old, and the long-training design can resume it.

**Scoring and verdict.**
- Run `score_epochs.sh kpool2 46 … 53`, then the same for knoin1, then `track.py`.
- **Criteria (fixed now, before any numbers):**
  - Control C = the mean of kpool's and kpool2's e46–53 means.
  - knoin1's mean against C: behtar < C − 6, barabar within C ± 6, kharab > C + 6.
  - Seed gap = |kpool2 − kpool|. If it is above 6, PROBLEM.md records that the ±6 band was too narrow, and the treatment verdict counts as weaker.
- The user writes the knoin1 prediction (behtar, barabar or kharab) in PROBLEM.md before the full push.

**Names (my call):** `kpair_a` and `kpair_b` for the probe; `kpool2` and `knoin1` for the full session.

## Review focus

1. **Wrong-architecture scoring.** A knoin1 checkpoint must never load into a default G. generate.py, fft_check.py and dprobe.py already go through `make_generator()`; nothing may build a trained run's G any other way.
2. **One run dies early,** for example OOM or a bug behind the flag. The other run keeps going, and the kernel reports both outcomes clearly.
3. **Interleaved logs stay readable:** whole lines, each with its run's prefix (`train.py` runs with `-u`).
4. **Kaggle grants only one GPU:** the kernel exits, and does not share a GPU.
5. **Output limits** with two runs' checkpoints.
6. **CPU contention:** each run has 2 DataLoader workers. The probe measures it.

## Left to the builder

- How the logs are streamed and prefixed (reader threads, files, or something else).
- The task split, selftest details and message wording.
- `kernel-metadata.json` stays as it is: `machine_shape` `NvidiaTeslaT4` has given 2 GPUs so far, and the probe confirms it.
