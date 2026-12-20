"""MonetGAN training kernel (Kaggle, T4 GPU): runs train.py ARGS on the competition photos.

The code comes from the private dataset jagjeetsingh23/monetgan-code, which
upload_code.sh writes: train.py, model.py, data.py, pool.py, diffaug.py and CODE_VERSION
(the git HEAD and sha256 of each module). The kernel prints CODE_VERSION and copies it
into the run's folder, so the output says which code ran.

The run goes to /kaggle/working/runs/<name>/, the same layout as runs/ on the Mac, and
Kaggle keeps it as the kernel's output. train.py is killed after TIMEOUT_H hours, before
Kaggle's 12 h limit. ckpt.pt is written atomically every 10 minutes, so a kill loses at
most that much. Pick --epochs so the run finishes before the timeout; a run cut short
never reaches the end of its LR decay.

Edit ARGS for each run, then (only after confirming the push):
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
    MONETGAN_ARGS                 train.py's arguments instead of ARGS, e.g. --smoke
    MONETGAN_ALLOW_CPU=1          run without CUDA (on Kaggle no CUDA means no GPU: stop)
    MONETGAN_TIMEOUT_S            the timeout in seconds instead of TIMEOUT_H
"""

import os
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

ARGS = ["--name", "kbatch54k", "--pool", "50", "--batch", "4", "--epochs", "54", "--decay-from", "27", "--steps", "250"]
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


def run_args(env: Mapping[str, str]) -> list[str]:
    """train.py's arguments: MONETGAN_ARGS if set, else ARGS."""
    return shlex.split(env["MONETGAN_ARGS"]) if "MONETGAN_ARGS" in env else ARGS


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


def train(cmd: list[str], timeout_s: float, env: Mapping[str, str]) -> int | None:
    """Run cmd; its output goes straight to the kernel's log. Its exit code, or None if it
    ran past timeout_s (subprocess.run has killed it by then)."""
    try:
        return subprocess.run(cmd, check=False, env=env, timeout=timeout_s).returncode
    except subprocess.TimeoutExpired:
        return None


def main():
    import torch

    env = dict(os.environ)
    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if cuda else "no CUDA"
    print(f"torch {torch.__version__}, {gpu}", flush=True)
    if msg := need_cuda(cuda, env):
        sys.exit(msg)
    code, data = find_inputs(INPUT)
    version = (code / "CODE_VERSION").read_text()
    print(f"code: {code}\n{version}data: {data}", flush=True)

    args = run_args(env)
    env["MONET_DATA"] = str(data)
    env["MONET_RUNS"] = str(WORKING / "runs")
    timeout_s = float(env.get("MONETGAN_TIMEOUT_S", TIMEOUT_H * 3600))
    print(f"train.py {shlex.join(args)} (timeout {timeout_s / 3600:.2f} h)", flush=True)
    rc = train([sys.executable, "-u", str(code / "train.py"), *args], timeout_s, env)

    # After the run, because --smoke deletes its folder when it starts
    out = WORKING / "runs" / run_name(args)
    out.mkdir(parents=True, exist_ok=True)
    (out / "CODE_VERSION").write_text(version)
    if rc is None:
        print(
            f"timeout after {timeout_s / 3600:.2f} h: train.py was killed; ckpt.pt is "
            "at most 10 min old"
        )
    elif rc != 0:
        print(f"train.py failed with exit code {rc}", flush=True)
        sys.exit(rc)
    else:
        print("done")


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

    assert run_args({}) == ARGS
    assert run_args({"MONETGAN_ARGS": "--smoke"}) == ["--smoke"]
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

    env = dict(os.environ)
    rc = train([sys.executable, "-c", "import sys; sys.exit(3)"], 60, env)
    assert rc == 3, f"train: exit code {rc}, want 3"
    t0 = time.time()
    rc = train([sys.executable, "-c", "import time; time.sleep(30)"], 1, env)
    assert rc is None, f"train: timeout gave {rc}, want None"
    assert time.time() - t0 < 10, "train: the child was not killed at the timeout"
    print("train OK\nkernel selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
