#!/usr/bin/env bash
# Starts remote/keep.py on a rented machine with Ubuntu 24.04, from nothing. One line, with what keep.py should do at its end:
#
#   bash <(curl -fsSL https://raw.githubusercontent.com/CharlieK123/RocketPreTrain/claude/project-thread-5ftm7g/remote/rented.sh) make
#
# The job runs in a window of its own (tmux), which goes on when the connection to the machine is lost. The same line again
# shows that window, or starts the job once more if it has ended. It asks for the two Backblaze keys, and nothing keeps them.
set -euo pipefail
branch=${BRANCH:-claude/project-thread-5ftm7g} from=${FROM:-https://github.com/CharlieK123/RocketPreTrain}
[ $# -gt 0 ] || { echo "What should it do? For example: make"; exit 1; }

if ! tmux has-session -t =rocket 2>/dev/null; then  # the window is called rocket for as long as its job runs
    if ! { which git && which tmux && python3 -c 'import ensurepip'; } >/dev/null 2>&1; then
        root=$([ "$(id -u)" = 0 ] || echo sudo)
        $root apt-get update -q
        $root apt-get install -yq git tmux python3-venv
    fi
    python3 -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || { echo "This needs Python 3.12, which Ubuntu 24.04 has."; exit 1; }
    folder=$HOME/RocketPreTrain
    [ -d "$folder" ] || git clone -q --depth 1 -b "$branch" "$from" "$folder"
    cd "$folder"
    git pull -q --ff-only
    [ -x .venv/bin/python ] || python3 -m venv .venv
    .venv/bin/python -m pip install -q "numpy<2" torch zstandard rocketsim==2.2.1 rlgym-api==2.0.0 rlgym-rocket-league==2.0.1
    tmux kill-session -t =ended 2>/dev/null || true
    printf -v job '%q ' "$@"
    tmux new-session -d -s rocket -c "$folder" ".venv/bin/python remote/keep.py $job; tmux rename-session -t =rocket ended; echo; echo 'It has ended. What it did stands above.'; exec bash"
fi
tmux attach -t =rocket 2>/dev/null || tmux attach -t =ended
