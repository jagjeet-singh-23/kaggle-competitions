#!/bin/sh
# Put MonetGAN's training code into the private Kaggle dataset jagjeetsingh23/monetgan-code,
# which the training kernel (kernel.py) runs it from.
#
#   sh kaggle_train/upload_code.sh stage <dir>       # write the dataset's files into <dir>
#   sh kaggle_train/upload_code.sh push <message>    # stage, upload, wait until ready
#
# The dataset holds train.py, model.py, data.py, pool.py and diffaug.py, plus a
# CODE_VERSION file, so that a run on Kaggle records which code it ran:
#     git: <HEAD>
#     changed vs HEAD: none          (or the modules that differ from HEAD)
#     <sha256>  train.py             (one line per module)
# `push` creates the dataset the first time and adds a version after that. Then it waits
# until Kaggle has processed it, so a kernel pushed next does not get the old version.
# `stage` needs a new or empty <dir>.
#
# KAGGLE is the CLI (default: kaggle). POLL_S and WAIT_S (default 15 and 900 s) set how
# often and how long push waits. test_upload.sh tests this with a fake CLI.
set -eu
ID=jagjeetsingh23/monetgan-code
MODULES="train.py model.py data.py pool.py diffaug.py"
SRC=$(cd "$(dirname "$0")/.." && pwd -P)
KAGGLE=${KAGGLE:-kaggle}
POLL_S=${POLL_S:-15}
WAIT_S=${WAIT_S:-900}

usage() {
    echo "usage: sh upload_code.sh stage <dir> | push <message>" >&2
    exit 2
}

stage() {
    dir=$1
    if [ -e "$dir" ] && [ -n "$(ls -A "$dir")" ]; then
        echo "$dir is not empty; stage needs a new or empty dir" >&2
        exit 2
    fi
    mkdir -p "$dir"
    # shellcheck disable=SC2086 # MODULES splits into words on purpose
    (cd "$SRC" && cp $MODULES "$dir/")
    # shellcheck disable=SC2086
    changed=$(cd "$SRC" && git diff --name-only --relative HEAD -- $MODULES | tr '\n' ' ')
    changed=${changed% }
    {
        echo "git: $(git -C "$SRC" rev-parse HEAD)"
        echo "changed vs HEAD: ${changed:-none}"
        # shellcheck disable=SC2086
        (cd "$SRC" && shasum -a 256 $MODULES)
    } >"$dir/CODE_VERSION"
    echo "{\"title\": \"MonetGAN code\", \"id\": \"$ID\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" \
        >"$dir/dataset-metadata.json"
}

# The CLI's status as JSON, e.g. {"status": "ready", "current_version_number": 3}. Its
# stdout may also hold a warning line, so field() picks the JSON line.
status_json() {
    $KAGGLE datasets status "$ID" --format 'json(status,current_version_number)' 2>&1
}

field() { # field <name> <status_json output>: that field's value, or nothing
    printf '%s\n' "$2" | grep '^{' | sed -n "s/.*\"$1\": *\"*\([a-z0-9]*\).*/\1/p"
}

push() {
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    stage "$tmp/code"
    /bin/cat "$tmp/code/CODE_VERSION"
    # Note the version Kaggle serves now (0: no dataset yet), to tell the new one apart
    # from it later. A 403 means there is no such dataset; any other failure stops here
    # rather than guess, since `create` over an existing dataset would fail.
    if out=$(status_json); then
        before=$(field current_version_number "$out")
        before=${before:-0}
        up=$($KAGGLE datasets version -p "$tmp/code" -m "$1" 2>&1) || up="$up (exit $?)"
    elif printf '%s\n' "$out" | grep -q '403'; then
        before=0
        up=$($KAGGLE datasets create -p "$tmp/code" 2>&1) || up="$up (exit $?)"
    else
        printf 'cannot read the status of %s:\n%s\n' "$ID" "$out" >&2
        exit 1
    fi
    echo "$up"
    # On a rejected upload the CLI prints an error and still exits 0
    if ! printf '%s\n' "$up" | grep -q 'is being created'; then
        echo "upload failed: the CLI did not say the dataset is being created" >&2
        exit 1
    fi
    # Right after the upload the status can still say "ready" for the old version, so
    # wait for a version newer than $before.
    waited=0
    while :; do
        sleep "$POLL_S"
        waited=$((waited + POLL_S))
        out=$(status_json) || true
        s=$(field status "$out")
        v=$(field current_version_number "$out")
        echo "dataset status: ${s:-?}, version ${v:-?} (waiting for > $before, ready)"
        if [ "$s" = ready ] && [ "${v:-0}" -gt "$before" ]; then
            return 0
        fi
        if [ "$waited" -ge "$WAIT_S" ]; then
            echo "dataset not ready after $WAIT_S s" >&2
            exit 1
        fi
    done
}

[ $# -eq 2 ] || usage
case $1 in
stage) stage "$2" ;;
push) push "$2" ;;
*) usage ;;
esac
