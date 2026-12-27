"""MonetGAN training kernel (Kaggle, 2x T4): runs train.py once per entry of RUNS, each on
its own GPU, on the competition photos.

The code comes from the private dataset jagjeetsingh23/monetgan-code, which
upload_code.sh writes: train.py, model.py, data.py, pool.py, diffaug.py and CODE_VERSION
(the git HEAD and sha256 of each module). The kernel prints CODE_VERSION and copies it
into the run's folder, so the output says which code ran.

Each run goes to /kaggle/working/runs/<name>/, the same layout as runs/ on the Mac, and
Kaggle keeps it as the kernel's output. All runs start together, run i on GPU i
(CUDA_VISIBLE_DEVICES=i), and every line a run prints shows up in the kernel's log as
"[<name>] <line>". A run still going TIMEOUT_H hours after the start is killed, before
Kaggle's 12 h limit. ckpt.pt is written atomically every 10 minutes, so a kill loses at
most that much. Pick --epochs so each run finishes before the timeout; a run cut short
never reaches the end of its LR decay.

Edit RUNS for each session (one or two runs: Kaggle's T4 x2 has two GPUs), then (only
after confirming the push):
    kaggle kernels push -p kaggle_train

Local check, from MonetGAN/, with a fake input tree laid out like Kaggle's:
    python3 kaggle_train/kernel.py --selftest
    F=<scratch dir>; mkdir -p $F/input/datasets/jagjeetsingh23 \
        $F/input/competitions/gan-getting-started $F/working
    sh kaggle_train/upload_code.sh stage $F/input/datasets/jagjeetsingh23/monetgan-code
    ln -s "$(pwd -P)/data/monet_jpg" "$(pwd -P)/data/photo_jpg" \
        $F/input/competitions/gan-getting-started/
    KAGGLE_INPUT=$F/input KAGGLE_WORKING=$F/working MONETGAN_ARGS=--smoke \
        MONETGAN_ALLOW_CPU=1 python3 kaggle_train/kernel.py

Env vars (all optional; none is set on Kaggle):
    KAGGLE_INPUT, KAGGLE_WORKING  instead of /kaggle/input and /kaggle/working
    MONETGAN_ARGS                 the runs' arguments instead of RUNS, e.g. --smoke; several
                                  runs are separated by ';' ("--name a ; --name b")
    MONETGAN_ALLOW_CPU=1          run without CUDA (on Kaggle no CUDA means no GPU: stop)
    MONETGAN_TIMEOUT_S            the timeout in seconds instead of TIMEOUT_H
"""

import io
import os
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TextIO

# train.py's arguments, one list per run; run i gets GPU i.
RUNS = [
    ["--name", "kpool2", "--pool", "50", "--epochs", "54", "--decay-from", "27"],
    ["--name", "knoin1", "--pool", "50", "--epochs", "54", "--decay-from", "27",
     "--first-norm", "none"],
]
TIMEOUT_H = 11.5
INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
WORKING = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))


def find_inputs(root: Path) -> tuple[Path, Path]:
    """(the code's folder, the folder holding photo_jpg/ and monet_jpg/) under root.
    Kaggle's mount paths keep changing, so search instead of hard-coding them."""
    code = next((p.parent for p in root.rglob("train.py")), None)
    if code is None:
        sys.exit(f"no train.py under {root}: is the monetgan-code dataset attached?")
    data = next((p.parent for p in root.rglob("photo_jpg") if p.is_dir()), None)
    if data is None:
        sys.exit(
            f"no photo_jpg folder under {root}: is the competition gan-getting-started "
            "attached?"
        )
    return code, data


def run_args(env: Mapping[str, str]) -> list[list[str]]:
    """Each run's train.py arguments: MONETGAN_ARGS if set (runs separated by ';'), else
    RUNS."""
    if "MONETGAN_ARGS" not in env:
        return RUNS
    return [shlex.split(part) for part in env["MONETGAN_ARGS"].split(";") if part.strip()]


def run_name(args: list[str]) -> str:
    """The run's folder name under runs/, as train.py picks it."""
    if "--smoke" in args:
        return "smoke"
    return args[args.index("--name") + 1] if "--name" in args else "base"


def need_cuda(cuda: bool, env: Mapping[str, str]) -> str | None:
    """Why not to train, or None. On Kaggle, no CUDA means the GPU was not granted, and
    hours of training on the CPU would get nowhere."""
    if cuda or env.get("MONETGAN_ALLOW_CPU") == "1":
        return None
    return "no CUDA GPU: check the kernel's accelerator (MONETGAN_ALLOW_CPU=1 to run anyway)"


def check_runs(runs: list[list[str]], n_gpus: int, cuda: bool) -> str | None:
    """Why not to start these runs, or None. Each run needs its own folder under runs/
    and, on CUDA, its own GPU: two runs sharing one would each go at about half speed and
    miss the timeout."""
    if not runs:
        return "no runs: RUNS (or MONETGAN_ARGS) is empty"
    names = [run_name(args) for args in runs]
    for name in names:
        if names.count(name) > 1:
            return (
                f"two runs are named {name}: give each its own --name, or both write "
                f"into runs/{name}"
            )
    if cuda and n_gpus < len(runs):
        return (
            f"{len(runs)} runs need {len(runs)} GPUs, but CUDA sees {n_gpus}: check the "
            "kernel's accelerator (GPU T4 x2)"
        )
    return None


def train_all(
    cmds: list[list[str]],
    names: list[str],
    timeout_s: float,
    env: Mapping[str, str],
    out: TextIO = sys.stdout,
) -> list[int | None]:
    """Start every command at once, command i with CUDA_VISIBLE_DEVICES=i. Each line a
    command prints goes to out as "[<name>] <line>", in one write, so lines from two runs
    never break into each other. Returns each command's exit code, or None for one still
    going timeout_s after the start (killed by then)."""
    lock = threading.Lock()

    def relay(name: str, stream: TextIO) -> None:
        for line in stream:
            if not line.endswith("\n"):
                line += "\n"
            with lock:
                out.write(f"[{name}] {line}")
                out.flush()

    procs = [
        subprocess.Popen(
            cmd,
            env={**env, "CUDA_VISIBLE_DEVICES": str(i)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            # A byte that isn't UTF-8 must not kill the relay: the child would then block
            # on a full pipe until the timeout.
            encoding="utf-8",
            errors="replace",
        )
        for i, cmd in enumerate(cmds)
    ]
    readers = [
        threading.Thread(target=relay, args=(name, p.stdout), daemon=True)
        for name, p in zip(names, procs)
    ]
    for t in readers:
        t.start()
    deadline = time.monotonic() + timeout_s
    rcs: list[int | None] = []
    for p in procs:
        try:
            rcs.append(p.wait(timeout=max(0.0, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rcs.append(None)
    for t in readers:
        # A killed train.py's DataLoader workers can hold the pipe open a little longer
        t.join(timeout=10)
    return rcs


def main():
    import torch

    env = dict(os.environ)
    cuda = torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if cuda else 0
    gpus = ", ".join(torch.cuda.get_device_name(i) for i in range(n_gpus)) or "no CUDA"
    print(f"torch {torch.__version__}, {n_gpus} GPU(s): {gpus}", flush=True)
    if msg := need_cuda(cuda, env):
        sys.exit(msg)
    runs = run_args(env)
    if msg := check_runs(runs, n_gpus, cuda):
        sys.exit(msg)
    code, data = find_inputs(INPUT)
    version = (code / "CODE_VERSION").read_text()
    print(f"code: {code}\n{version}data: {data}", flush=True)

    env["MONET_DATA"] = str(data)
    env["MONET_RUNS"] = str(WORKING / "runs")
    timeout_s = float(env.get("MONETGAN_TIMEOUT_S", TIMEOUT_H * 3600))
    names = [run_name(args) for args in runs]
    for i, (name, args) in enumerate(zip(names, runs)):
        print(f"{name}: train.py {shlex.join(args)} (GPU {i})", flush=True)
    print(f"timeout {timeout_s / 3600:.2f} h", flush=True)
    cmds = [[sys.executable, "-u", str(code / "train.py"), *args] for args in runs]
    rcs = train_all(cmds, names, timeout_s, env)

    # After the runs, because --smoke deletes its folder when it starts
    failed = False
    for name, rc in zip(names, rcs):
        out = WORKING / "runs" / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "CODE_VERSION").write_text(version)
        if rc is None:
            print(
                f"{name}: timeout after {timeout_s / 3600:.2f} h: train.py was killed; "
                "ckpt.pt is at most 10 min old",
                flush=True,
            )
        elif rc != 0:
            print(f"{name}: train.py failed with exit code {rc}", flush=True)
            failed = True
        else:
            print(f"{name}: done", flush=True)
    if failed:
        sys.exit(1)


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        code = root / "datasets" / "jagjeetsingh23" / "monetgan-code"
        comp = root / "competitions" / "gan-getting-started"
        code.mkdir(parents=True)
        (code / "train.py").write_text("")
        (code / "photo_jpg").write_text("")  # a file with that name is not the photos
        for sub in ("photo_jpg", "monet_jpg", "photo_tfrec"):
            (comp / sub).mkdir(parents=True)
        got = find_inputs(root)
        assert got == (code, comp), f"find_inputs: got {got}"

        def exits_naming(word):
            try:
                find_inputs(root)
            except SystemExit as e:
                assert word in str(e), f"find_inputs: message {e} lacks {word!r}"
            else:
                raise AssertionError(f"find_inputs: no exit, want one naming {word!r}")

        (code / "train.py").unlink()
        exits_naming("monetgan-code")
        (code / "train.py").write_text("")
        (comp / "photo_jpg").rmdir()
        exits_naming("competition")
    print("find_inputs OK")

    assert run_args({}) == RUNS
    assert run_args({"MONETGAN_ARGS": "--smoke"}) == [["--smoke"]]
    assert run_args({"MONETGAN_ARGS": "--name a --epochs 1 ; --name b"}) == [
        ["--name", "a", "--epochs", "1"],
        ["--name", "b"],
    ]
    print("run_args OK")

    assert run_name(["--name", "kspeed", "--epochs", "1"]) == "kspeed"
    assert run_name(["--smoke"]) == "smoke"
    assert run_name(["--pool", "50"]) == "base", "train.py's default --name"
    print("run_name OK")

    msg = need_cuda(False, {})
    assert isinstance(msg, str) and "GPU" in msg, f"need_cuda: got {msg!r}"
    assert need_cuda(False, {"MONETGAN_ALLOW_CPU": "1"}) is None
    assert need_cuda(True, {}) is None
    print("need_cuda OK")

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
    rcs = train_all(
        [[py, "-c", "import sys; sys.exit(0)"], [py, "-c", "import sys; sys.exit(3)"]],
        ["a", "b"],
        60,
        env,
        io.StringIO(),
    )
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
    rcs = train_all(
        [[py, "-c", "print('finished')"], [py, "-c", "import time; time.sleep(30)"]],
        ["a", "b"],
        2,
        env,
        out,
    )
    assert rcs == [0, None], f"train_all: got {rcs}, want [0, None]"
    assert "[a] finished" in out.getvalue().splitlines(), "the healthy run's output was lost"
    assert time.time() - t0 < 10, "train_all: the stuck child was not killed at the timeout"
    print("train_all OK\nkernel selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
