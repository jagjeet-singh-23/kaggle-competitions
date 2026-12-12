"""MonetGAN's scored runs in MLflow: one MLflow run per runs/<name>/ folder, with its
parameters, MiFID summary, loss and MiFID curves, and the files worth keeping.

Experiment layout (set up by the logging mode):
    monetgan    one run per scored folder (a folder with mifid_epochs.txt); the run's
                `key` tag is the folder name, so a rerun adds only what is missing

This file only reads runs/ and never writes there. The x axis of every series is the
number of images seen, so runs with different batch sizes line up.

    mlflow server --port 5050            # the server, in its own terminal
    python track.py --dry-run            # print each run's summary, no server needed
    python track.py --selftest
"""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

import train
from train import BETAS, DECAY_FROM, EPOCHS, LAMBDA_CYC, LAMBDA_ID, LR, STEPS

LAST_N = 8  # the summary looks at the last 8 scored epochs
ARTIFACT_SUFFIXES = {".png", ".txt", ".json", ".csv", ".log"}


DEFAULTS = {"epochs": EPOCHS, "decay_from": DECAY_FROM, "steps": STEPS, "size": 256,
            "pool": 0, "upsample": "transpose", "diffaug": "", "batch": 1}
LEGACY = {"pool": {"pool": 50}}  # pool predates config.json and used --pool 50

NOTES = {
    "base": "30 epochs x 1000 steps, batch 1, lr decay from epoch 15, no image pool (Mac mini)",
    "pool": "base + image pool of 50 old fakes (--pool 50)",
    "resize": "pool + G upsamples with Upsample + Conv2d instead of ConvTranspose2d (--upsample resize)",
    "diffaug": "pool + DiffAugment color,translation,cutout on every image D sees",
    "nocolor": "pool + DiffAugment translation,cutout (no color)",
    "kpool": "pool's recipe on a Kaggle T4 for 54 epochs (decay from 27)",
    "kpool30": "machine control: pool's 30-epoch recipe on a Kaggle T4",
    "kbatch": "pool's recipe at a bigger batch, same ~11 h of T4 quota as kpool",
    "kbatch54k": "pool's recipe at a bigger batch, kpool's 54k image pairs",
}


def scored_runs(runs: Path) -> list[Path]:
    """Subfolders of runs/ that have MiFID scores (not hidden, not smoke or speed tests)."""
    return sorted(p for p in runs.iterdir()
                  if p.is_dir() and not p.name.startswith(".") and (p / "mifid_epochs.txt").exists())


def read_scores(run_dir: Path) -> dict[int, float]:
    """mifid_epochs.txt lines like `e022 MiFID 105.64`, as {epoch: score}."""
    scores = {}
    for line in (run_dir / "mifid_epochs.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0].startswith("e") and parts[1] == "MiFID":
            scores[int(parts[0][1:])] = float(parts[2])
    return scores


def read_log(run_dir: Path) -> list[dict]:
    path = run_dir / "log.csv"
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def params_of(name: str) -> dict:
    """The run's options: defaults, then config.json, then LEGACY, plus the constants
    train.py hardcodes."""
    p = DEFAULTS | train.run_config(name) | LEGACY.get(name, {})
    p.pop("name", None)
    p.pop("smoke", None)
    return p | {"lr": LR, "betas": str(BETAS), "lambda_cyc": LAMBDA_CYC, "lambda_id": LAMBDA_ID}


def images_seen(epoch: int, step: int, steps: int, batch: int) -> int:
    return (epoch * steps + step) * batch


def summary(scores: dict[int, float]) -> dict[str, float]:
    """MiFID over the last 8 scored epochs: mean, best (and its epoch), sd (ddof=1) and
    the least-squares slope per epoch."""
    epochs = sorted(scores)[-LAST_N:]
    ys = [scores[e] for e in epochs]
    n = len(ys)
    mean = sum(ys) / n
    sd = (sum((y - mean) ** 2 for y in ys) / (n - 1)) ** 0.5 if n > 1 else 0.0
    mx = sum(epochs) / n
    sxx = sum((e - mx) ** 2 for e in epochs)
    slope = sum((e - mx) * (y - mean) for e, y in zip(epochs, ys)) / sxx if sxx else 0.0
    best = min(epochs, key=lambda e: scores[e])
    return {"mifid_mean8": mean, "mifid_best": scores[best], "mifid_best_epoch": best,
            "mifid_sd8": sd, "mifid_slope8": slope}


def train_hours(rows: list[dict]) -> float:
    """Sum of each process segment's last `sec`; sec restarts at 0 after a resume."""
    total, last = 0.0, None
    for r in rows:
        sec = float(r["sec"])
        if last is not None and sec < last:
            total += last
        last = sec
    return (total + (last or 0.0)) / 3600


def run_summary(run_dir: Path) -> dict[str, float]:
    """summary() plus images_total and train_hours: what Task 3 logs and --dry-run prints."""
    p = params_of(run_dir.name)
    return summary(read_scores(run_dir)) | {
        "images_total": p["epochs"] * p["steps"] * p["batch"],
        "train_hours": train_hours(read_log(run_dir)),
    }


def series(rows: list[dict], scores: dict[int, float], steps: int, batch: int) -> list[tuple[str, float, int]]:
    """(metric, value, images seen) points. After a resume a (epoch, step) can appear twice;
    the later row wins."""
    last = {(int(r["epoch"]), int(r["step"])): r for r in rows}
    points = []
    for (e, st), r in last.items():
        x = images_seen(e, st, steps, batch)
        for k in ("G", "D", "adv", "cyc", "id", "lr"):
            points.append((k, float(r[k]), x))
        points.append(("images_per_sec", float(r["steps_per_sec"]) * batch, x))
    for e, v in sorted(scores.items()):
        x = images_seen(e + 1, 0, steps, batch)
        points += [("mifid", v, x), ("epoch", float(e), x)]
    return points


def artifacts(run_dir: Path, best_epoch: int) -> list[Path]:
    """Top-level text/image/log files plus CODE_VERSION, and the best epoch's samples."""
    out = [p for p in sorted(run_dir.iterdir())
           if p.is_file() and not p.name.startswith(("._", "ckpt"))
           and (p.suffix in ARTIFACT_SUFFIXES or p.name == "CODE_VERSION")]
    best = run_dir / "samples" / f"e{best_epoch:03d}.png"
    return out + [best] if best.exists() else out


def tags_of(run_dir: Path, name: str) -> dict[str, str]:
    tags = {"key": name, "machine": "Mac mini (MPS)", "mlflow.note.content": NOTES.get(name, "")}
    cv = run_dir / "CODE_VERSION"
    if cv.exists():
        tags["machine"] = "Kaggle T4"
        for line in cv.read_text().splitlines():
            if line.startswith("git:"):
                tags["git"] = line.split(":", 1)[1].strip()
                break
    return tags


def dry_run() -> None:
    for run_dir in scored_runs(train.RUNS):
        p = params_of(run_dir.name)
        s = run_summary(run_dir)
        n = len(series(read_log(run_dir), read_scores(run_dir), p["steps"], p["batch"]))
        print(f"{run_dir.name:10s} mean8 {s['mifid_mean8']:.2f}  best {s['mifid_best']:.2f} "
              f"(e{s['mifid_best_epoch']})  sd8 {s['mifid_sd8']:.2f}  slope8 {s['mifid_slope8']:.2f}  "
              f"images_total {s['images_total']}  train_hours {s['train_hours']:.2f}  points {n}")


def selftest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train.RUNS = root
        pool = root / "pool"
        for d in (pool, pool / "G_pm", pool / "samples", root / "kb", root / "unscored"):
            d.mkdir(parents=True)
        (root / "._pool").write_text("")
        (pool / "mifid_epochs.txt").write_text("e027 MiFID 96.83\n")
        for f in ("log.csv", "fft_spectra.png", "._log.csv", "ckpt.pt", "images_e027.zip",
                  "G_pm/e000.pt", "samples/e027.png", "samples/e000.png"):
            (pool / f).write_text("x")
        kb = root / "kb"
        (kb / "mifid_epochs.txt").write_text("e000 MiFID 120.00\n")
        (kb / "config.json").write_text('{"name":"kb","batch":8,"steps":125,"smoke":false}')
        (kb / "CODE_VERSION").write_text("git: abc123\n")

        assert images_seen(0, 100, 1000, 1) == 100 and images_seen(2, 500, 1000, 8) == 20000
        pool8 = dict(zip(range(22, 30), [104.01, 107.41, 104.44, 99.44, 102.27, 96.83, 102.32, 97.23]))
        s = summary(pool8)  # pool's numbers from PROBLEM.md
        assert (round(s["mifid_mean8"], 2), s["mifid_best"], s["mifid_best_epoch"]) == (101.74, 96.83, 27)
        assert (round(s["mifid_sd8"], 2), round(s["mifid_slope8"], 2)) == (3.68, -1.11)
        assert summary({**{20: 1.0, 21: 1.0}, **pool8}) == s, "only the last 8 epochs count"
        assert abs(train_hours([{"sec": "100"}, {"sec": "200"}, {"sec": "50"}, {"sec": "150"}]) - 350 / 3600) < 1e-9
        assert [p.name for p in scored_runs(root)] == ["kb", "pool"]
        assert params_of("pool")["pool"] == 50 and params_of("pool")["batch"] == 1
        assert params_of("kb")["batch"] == 8 and "smoke" not in params_of("kb") and "name" not in params_of("kb")
        assert tags_of(kb, "kb")["machine"] == "Kaggle T4" and tags_of(kb, "kb")["git"] == "abc123"
        assert tags_of(pool, "pool")["machine"] == "Mac mini (MPS)"
        # duplicate (epoch, step) rows after a resume: the later row wins
        rows = [dict(epoch="0", step="100", lr="2e-4", G="9", D="1", adv="1", cyc="1", id="1", sec="10", steps_per_sec="1.5"),
                dict(epoch="0", step="100", lr="2e-4", G="7", D="1", adv="1", cyc="1", id="1", sec="12", steps_per_sec="1.5")]
        g = [(v, st) for k, v, st in series(rows, {0: 120.0}, 125, 8) if k == "G"]
        assert g == [(7.0, 800)], g
        assert ("mifid", 120.0, 1000) in series(rows, {0: 120.0}, 125, 8)
        assert ("images_per_sec", 12.0, 800) in series(rows, {0: 120.0}, 125, 8)
        assert sorted(str(p.relative_to(pool)) for p in artifacts(pool, 27)) == \
            ["fft_spectra.png", "log.csv", "mifid_epochs.txt", "samples/e027.png"]
    print("track selftest OK")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print each run's summary, no server")
    args = ap.parse_args(argv)
    if args.selftest:
        selftest()
    elif args.dry_run:
        dry_run()
    else:
        sys.exit("logging to MLflow is not implemented yet; use --dry-run or --selftest")


if __name__ == "__main__":
    main()
