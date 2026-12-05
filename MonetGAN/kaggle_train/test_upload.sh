#!/bin/sh
# Tests upload_code.sh. `push` runs against a fake kaggle CLI, so nothing reaches Kaggle.
#
#   sh kaggle_train/test_upload.sh
#
# Python (for reading JSON): python3 from the activated venv, or set PY=...
set -eu
HERE=$(cd "$(dirname "$0")" && pwd -P)
UP=$HERE/upload_code.sh
MONET=$(dirname "$HERE")
PY=${PY:-python3}
MODULES="train.py model.py data.py pool.py diffaug.py"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail() {
    echo "FAIL $*" >&2
    exit 1
}

# The fake CLI behaves like kaggle 2.2.4 where it matters:
# - stdout starts with the "outdated version" warning;
# - `datasets status --format json(...)` prints its JSON with no trailing newline;
# - a failed create/version prints an error line and still exits 0.
# It appends each call to $FAKE_DIR/calls, and on create/version the files in the -p dir.
# Each `datasets status` call takes the first state off $FAKE_DIR/queue (the last one
# stays): "<status> <version>", "absent" (no such dataset: 403, exit 1) or "neterr"
# (exit 1). A create/version prints $FAKE_DIR/upload_out, and then the queue becomes
# $FAKE_DIR/after_upload.
FAKE=$T/fake_kaggle.sh
/bin/cat >"$FAKE" <<'EOF'
#!/bin/sh
echo "$*" >>"$FAKE_DIR/calls"
echo "Warning: Looks like you're using an outdated \`kaggle\` version (installed: 2.2.4)"
case "$1 $2" in
"datasets status")
    q=$FAKE_DIR/queue
    state=$(head -1 "$q")
    if [ "$(wc -l <"$q")" -gt 1 ]; then
        tail -n +2 "$q" >"$q.tmp" && mv "$q.tmp" "$q"
    fi
    case $state in
    absent) echo "403 Client Error: Forbidden for url: https://api.kaggle.com/v1/x"; exit 1 ;;
    neterr) echo "ConnectionError: Max retries exceeded"; exit 1 ;;
    *) printf '{"status": "%s", "current_version_number": %s}' ${state} ;;
    esac ;;
"datasets create" | "datasets version")
    echo "files: $(ls "$4" | tr '\n' ' ')" >>"$FAKE_DIR/calls"
    cat "$FAKE_DIR/upload_out"
    cp "$FAKE_DIR/after_upload" "$FAKE_DIR/queue" ;;
esac
EOF
chmod +x "$FAKE"

# fake <name> <queue> <upload output> <queue after upload>: a fresh fake state dir.
# Queues are space-separated states with ":" for the space inside one, e.g. "ready:3".
fake() {
    FAKE_DIR=$T/$1
    export FAKE_DIR
    mkdir "$FAKE_DIR"
    printf '%s\n' $2 | tr : ' ' >"$FAKE_DIR/queue"
    echo "$3" >"$FAKE_DIR/upload_out"
    printf '%s\n' $4 | tr : ' ' >"$FAKE_DIR/after_upload"
    : >"$FAKE_DIR/calls"
}
CREATED="Your private Dataset is being created. Please check progress at https://x"
VERSIONED="Dataset version is being created. Please check progress at https://x"
push() { # push <WAIT_S>: push against the fake; stdout+stderr in $T/out, exit in $st
    st=0
    KAGGLE=$FAKE POLL_S=1 WAIT_S=$1 sh "$UP" push "kspeed test" >"$T/out" 2>&1 || st=$?
}

# stage: exactly the seven files, a CODE_VERSION that matches the repo, the dataset id
D=$T/stage
sh "$UP" stage "$D" || fail "stage: exit $?"
got=$(cd "$D" && ls | LC_ALL=C sort | tr '\n' ' ')
want="CODE_VERSION data.py dataset-metadata.json diffaug.py model.py pool.py train.py "
[ "$got" = "$want" ] || fail "stage: files are '$got', want '$want'"
want_git="git: $(git -C "$MONET" rev-parse HEAD)"
[ "$(sed -n 1p "$D/CODE_VERSION")" = "$want_git" ] || fail "stage: line 1 is not '$want_git'"
# shellcheck disable=SC2086 # MODULES splits into words on purpose
changed=$(cd "$MONET" && git diff --name-only --relative HEAD -- $MODULES | tr '\n' ' ')
changed=${changed% }
want_changed="changed vs HEAD: ${changed:-none}"
[ "$(sed -n 2p "$D/CODE_VERSION")" = "$want_changed" ] ||
    fail "stage: line 2 is '$(sed -n 2p "$D/CODE_VERSION")', want '$want_changed'"
# shellcheck disable=SC2086
want_sha=$(cd "$MONET" && shasum -a 256 $MODULES)
[ "$(tail -n +3 "$D/CODE_VERSION")" = "$want_sha" ] || fail "stage: sha256 lines differ"
id=$($PY -c 'import json, sys; print(json.load(open(sys.argv[1]))["id"])' "$D/dataset-metadata.json")
[ "$id" = jagjeetsingh23/monetgan-code ] || fail "stage: dataset id is '$id'"
echo "PASS stage"

# nonempty: refuses, and leaves the dir as it was
D=$T/nonempty
mkdir "$D"
echo keep >"$D/keep.txt"
st=0
sh "$UP" stage "$D" 2>/dev/null || st=$?
[ "$st" = 2 ] || fail "nonempty: exit $st, want 2"
[ "$(/bin/cat "$D/keep.txt")" = keep ] || fail "nonempty: keep.txt changed"
[ ! -e "$D/train.py" ] || fail "nonempty: train.py was written"
echo "PASS nonempty"

# create: the dataset does not exist yet, so create (not version), then wait for ready
fake create absent "$CREATED" "pending:1 ready:1"
push 5
[ "$st" = 0 ] || fail "create: exit $st: $(/bin/cat "$T/out")"
grep -q '^datasets create -p ' "$FAKE_DIR/calls" || fail "create: no datasets create call"
! grep -q '^datasets version' "$FAKE_DIR/calls" || fail "create: datasets version was called"
grep -q '^files: .*CODE_VERSION.*train.py' "$FAKE_DIR/calls" || fail "create: -p dir lacks the code"
grep -q 'pending' "$T/out" || fail "create: did not wait through pending"
echo "PASS create"

# version: the dataset exists, so a new version with the message. Right after the upload
# the status still says "ready" for the old version 3; that is not the new code.
fake version "ready:3" "$VERSIONED" "ready:3 pending:4 ready:4"
push 8
[ "$st" = 0 ] || fail "version: exit $st: $(/bin/cat "$T/out")"
grep -qx 'datasets version -p .* -m kspeed test' "$FAKE_DIR/calls" ||
    fail "version: no 'datasets version -p <dir> -m kspeed test' call"
! grep -q '^datasets create' "$FAKE_DIR/calls" || fail "version: datasets create was called"
grep -q '^files: .*CODE_VERSION.*train.py' "$FAKE_DIR/calls" || fail "version: -p dir lacks the code"
grep -q 'pending' "$T/out" || fail "version: stopped at the old version's ready"
echo "PASS version"

# rejected: the CLI prints an error and exits 0; the old version stays ready
fake rejected "ready:3" "Dataset version creation error: Invalid file" "ready:3"
push 3
[ "$st" = 1 ] || fail "rejected: exit $st, want 1: $(/bin/cat "$T/out")"
grep -q 'creation error' "$T/out" || fail "rejected: the CLI's error is not shown"
# at once, not after waiting WAIT_S for a version that will never come
grep -q 'upload failed' "$T/out" || fail "rejected: waited instead of failing at once"
echo "PASS rejected"

# neterr: a status failure other than 403 is not "no dataset": stop, upload nothing
fake neterr neterr "$CREATED" "ready:1"
push 3
[ "$st" = 1 ] || fail "neterr: exit $st, want 1"
! grep -q '^datasets \(create\|version\)' "$FAKE_DIR/calls" || fail "neterr: it uploaded"
grep -q 'ConnectionError' "$T/out" || fail "neterr: the CLI's error is not shown"
echo "PASS neterr"

# timeout: the new version never gets ready, so it gives up after WAIT_S
fake timeout "ready:3" "$VERSIONED" "pending:4"
push 2
[ "$st" = 1 ] || fail "timeout: exit $st, want 1"
grep -q 'not ready' "$T/out" || fail "timeout: output lacks 'not ready': $(/bin/cat "$T/out")"
echo "PASS timeout"
