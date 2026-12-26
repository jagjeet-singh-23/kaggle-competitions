"""MonetGAN's scored runs in MLflow: one MLflow run per runs/<name>/ folder, with its
parameters, MiFID summary, loss and MiFID curves, and the files worth keeping.

Experiment layout (set up by the logging mode):
    monetgan    one run per scored folder (a folder with mifid_epochs.txt); the run's
                `key` tag is the folder name, so a rerun adds only what is missing

This file only reads runs/ and never writes there. The x axis of every series is the
number of images seen, so runs with different batch sizes line up.

Start the shared server first, in the background, from MonetGAN/ (it serves
http://127.0.0.1:5050 on the store BirdCLEF's history uses):

    CASMI_DATA=<main checkout>/MoleculeID-from-Mass-Spectra/data zsh ../MoleculeID-from-Mass-Spectra/mlflow_server.sh

Log (a folder with fewer than LAST_N scored epochs is skipped until it is complete):

    MLFLOW_TRACKING_URI=http://127.0.0.1:5050 python track.py [--force NAME ...]

Check without a server:

    python track.py --dry-run
    python track.py --selftest
"""
import argparse
import contextlib
import csv
import io
import os
import sys
import tempfile
import time
from pathlib import Path

import train
from train import BETAS, DECAY_FROM, EPOCHS, LAMBDA_CYC, LAMBDA_ID, LR, STEPS

LAST_N = 8  # the summary looks at the last 8 scored epochs
ARTIFACT_SUFFIXES = {".png", ".txt", ".json", ".csv", ".log"}
EXPERIMENT = "monetgan"
EXPERIMENT_NOTE = (
    "MonetGAN (CycleGAN, photo -> Monet), one run per scored runs/<name> folder. Metric is "
    "local MiFID, lower is better; unchanged photos score 117.47. Noise: the same recipe run "
    "twice differs by 5.5, so read differences inside +-6 as noise. The step axis is images seen, "
    "so runs with different batch sizes line up."
)
MAX_BATCH = 1000  # MLflow log_batch: at most 1000 params + metrics + tags per call, 100 params
MAX_PARAMS = 100


DEFAULTS = {"epochs": EPOCHS, "decay_from": DECAY_FROM, "steps": STEPS, "size": 256,
            "pool": 0, "upsample": "transpose", "diffaug": "", "batch": 1,
            "first_norm": "instance"}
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
    "kpool2": "kpool's recipe again (a second seed), in the same Kaggle session as knoin1",
    "knoin1": "kpool's recipe, G without InstanceNorm on its first layer (--first-norm none)",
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
    tags = {"key": name, "machine": "Mac mini (MPS)"}
    if name in NOTES:
        tags["mlflow.note.content"] = NOTES[name]
    cv = run_dir / "CODE_VERSION"
    if cv.exists():
        tags["machine"] = "Kaggle T4"
        for line in cv.read_text().splitlines():
            if line.startswith("git:"):
                tags["git"] = line.split(":", 1)[1].strip()
                break
    return tags


def experiment(client, name: str, note: str) -> str:
    exp = client.get_experiment_by_name(name)
    eid = exp.experiment_id if exp else client.create_experiment(name)
    client.set_experiment_tag(eid, "mlflow.note.content", note)
    return eid


def find_run(client, eid: str, key: str):
    runs = client.search_runs([eid], filter_string=f"tags.key = '{key}'")
    return runs[0] if runs else None


def log_run(client, eid: str, run_dir: Path, force: bool) -> str:
    """One MLflow run for runs/<name>: "logged", "exists" (left alone) or "replaced" (force
    deletes this experiment's run with the same key and logs it again)."""
    from mlflow.entities import Metric, Param

    name = run_dir.name
    old = find_run(client, eid, name)
    if old and not force:
        return "exists"
    p = params_of(name)
    scores = read_scores(run_dir)
    summ = run_summary(run_dir)
    points = series(read_log(run_dir), scores, p["steps"], p["batch"])
    now = round(time.time() * 1000)
    metrics = [Metric(k, v, now, x) for k, v, x in points]
    metrics += [Metric(k, float(v), now, 0) for k, v in summ.items()]
    params = [Param(k, str(v)) for k, v in p.items()]
    tags = tags_of(run_dir, name)
    key = tags.pop("key")  # set last: find_run must never see a half-logged run

    rid = client.create_run(eid, run_name=name, tags=tags).info.run_id
    try:
        for i in range(0, len(params), MAX_PARAMS):
            client.log_batch(rid, params=params[i:i + MAX_PARAMS])
        for i in range(0, len(metrics), MAX_BATCH):
            client.log_batch(rid, metrics=metrics[i:i + MAX_BATCH])
        for f in artifacts(run_dir, int(summ["mifid_best_epoch"])):
            rel = f.relative_to(run_dir)
            client.log_artifact(rid, str(f), artifact_path=str(rel.parent) if rel.parent != Path(".") else None)
        client.set_tag(rid, "key", key)
        client.set_terminated(rid)
    except BaseException:
        client.delete_run(rid)  # the old run, if any, stays
        raise
    if old:  # delete only after the new run is complete, so a failure keeps the old one
        client.delete_run(old.info.run_id)
        return "replaced"
    return "logged"


def skip_line(run_dir: Path) -> str | None:
    """The message for a folder whose scoring is not finished (score_epochs.sh appends one
    line per epoch, so the file exists after the first epoch), else None."""
    n = len(read_scores(run_dir))
    return f"{run_dir.name}: {n} of {LAST_N} epochs scored, skipped" if n < LAST_N else None


def dry_run() -> None:
    for run_dir in scored_runs(train.RUNS):
        if (msg := skip_line(run_dir)):
            print(msg)
            continue
        p = params_of(run_dir.name)
        s = run_summary(run_dir)
        n = len(series(read_log(run_dir), read_scores(run_dir), p["steps"], p["batch"]))
        print(f"{run_dir.name:10s} mean8 {s['mifid_mean8']:.2f}  best {s['mifid_best']:.2f} "
              f"(e{s['mifid_best_epoch']})  sd8 {s['mifid_sd8']:.2f}  slope8 {s['mifid_slope8']:.2f}  "
              f"images_total {s['images_total']}  train_hours {s['train_hours']:.2f}  points {n}")


def log_all(client, eid: str, runs: Path, force: list[str]) -> None:
    """Log every folder of runs/ that is fully scored; print one line per folder."""
    for d in sorted(p for p in runs.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if not (d / "mifid_epochs.txt").exists():
            print(f"{d.name}: unscored, skipped")
        elif (msg := skip_line(d)):
            print(msg)
        else:
            print(f"{d.name}: {log_run(client, eid, d, d.name in force)}")


def selftest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train.RUNS = root
        pool = root / "pool"
        for d in (pool, pool / "G_pm", pool / "samples", root / "kb", root / "kn", root / "unscored"):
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
        # kn: first_norm set, but no scores yet, so scored_runs leaves it out
        (root / "kn" / "config.json").write_text('{"name": "kn", "first_norm": "none"}')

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
        assert params_of("kb")["first_norm"] == "instance", "config.json from before --first-norm"
        assert params_of("kn")["first_norm"] == "none"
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

        # log_run: a failure partway never leaves a run that find_run reports
        class Fake:
            def __init__(self):
                self.runs, self.n, self.fail = {}, 0, False

            def create_run(self, eid, run_name=None, tags=None):
                from types import SimpleNamespace as NS
                self.n += 1
                rid = f"r{self.n}"
                self.runs[rid] = {"tags": dict(tags or {}), "status": "RUNNING", "deleted": False}
                return NS(info=NS(run_id=rid))

            def log_batch(self, rid, **kw):
                pass

            def log_artifact(self, rid, path, artifact_path=None):
                if self.fail:
                    raise RuntimeError("server went away")

            def set_tag(self, rid, k, v):
                self.runs[rid]["tags"][k] = v

            def set_terminated(self, rid, status="FINISHED"):
                self.runs[rid]["status"] = status

            def delete_run(self, rid):
                self.runs[rid]["deleted"] = True

            def search_runs(self, eids, filter_string=""):
                from types import SimpleNamespace as NS
                key = filter_string.split("'")[1]
                return [NS(info=NS(run_id=r)) for r, v in self.runs.items()
                        if not v["deleted"] and v["tags"].get("key") == key]

        fake = Fake()
        fake.fail = True
        try:
            log_run(fake, "e", pool, False)
            raise AssertionError("log_run should have raised")
        except RuntimeError:
            pass
        assert find_run(fake, "e", "pool") is None, "half-logged run must not be findable"
        fake.fail = False
        assert log_run(fake, "e", pool, False) == "logged"
        assert log_run(fake, "e", pool, False) == "exists"
        old = find_run(fake, "e", "pool").info.run_id
        fake.fail = True
        try:
            log_run(fake, "e", pool, True)
            raise AssertionError("forced log_run should have raised")
        except RuntimeError:
            pass
        assert find_run(fake, "e", "pool").info.run_id == old, "failed --force must keep the old run"
        assert len(fake.search_runs(["e"], "tags.key = 'pool'")) == 1
        fake.fail = False
        assert log_run(fake, "e", pool, True) == "replaced"
        assert find_run(fake, "e", "pool").info.run_id != old

        # half-scored folders (scoring still running, or killed by the guard) are skipped
        for name, text in (("half", "".join(f"e{i:03d} MiFID 100.00\n" for i in range(3))), ("empty", "")):
            (root / name).mkdir()
            (root / name / "mifid_epochs.txt").write_text(text)
        fake2 = Fake()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            log_all(fake2, "e", root, [])
            dry_run()
        out = buf.getvalue()
        assert "half: 3 of 8 epochs scored, skipped" in out, out
        assert "empty: 0 of 8 epochs scored, skipped" in out, out
        assert out.count("half: 3 of 8") == 2 and out.count("empty: 0 of 8") == 2, "main loop and dry_run both skip"
        assert find_run(fake2, "e", "half") is None and find_run(fake2, "e", "empty") is None
    print("track selftest OK")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print each run's summary, no server")
    ap.add_argument("--force", nargs="+", metavar="NAME", default=[],
                    help="delete and log again the monetgan run with this key")
    args = ap.parse_args(argv)
    if args.selftest:
        selftest()
    elif args.dry_run:
        dry_run()
    else:
        if not os.environ.get("MLFLOW_TRACKING_URI"):
            sys.exit("set MLFLOW_TRACKING_URI (the local server is http://127.0.0.1:5050)")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        eid = experiment(client, EXPERIMENT, EXPERIMENT_NOTE)
        log_all(client, eid, train.RUNS, args.force)


if __name__ == "__main__":
    main()
