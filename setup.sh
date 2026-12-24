#!/bin/sh
# Installs dependencies and fetches the lip-reading code and weights (non-commercial licence).
set -eu
cd "$(dirname "$0")"

[ -d .venv ] || python3.11 -m venv .venv
.venv/bin/pip install -q -r requirements.txt

(cd web && npm ci && npm run build)

VSR=vendor/vsr
[ -d "$VSR" ] || git clone -q https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages "$VSR"
git -C "$VSR" checkout -q 5e1405db0ae816509fb312f9a578724c2e0de0c7

fetch() {  # <drive id> <destination folder> <folder expected inside the zip>
    [ -f "$2/$3/model.pth" ] && return
    mkdir -p "$2"
    # A zip already saved here (e.g. downloaded in a browser) is used as is.
    if ! unzip -tq "$2/$3.zip" >/dev/null 2>&1; then
        curl -fL -o "$2/$3.zip" "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"
        unzip -tq "$2/$3.zip" >/dev/null 2>&1 || {
            rm "$2/$3.zip"
            echo "Google Drive refused the download (quota). Try later, or save https://drive.google.com/file/d/$1 as $2/$3.zip" >&2
            exit 1
        }
    fi
    unzip -q -o "$2/$3.zip" -d "$2"
    rm "$2/$3.zip"
}
fetch 1t8RHhzDTTvOQkLQhmK1LZGnXRRXOXGi6 "$VSR/benchmarks/LRS3/models" LRS3_V_WER19.1
fetch 1g31HGxJnnOwYl17b70ObFQZ1TSnPvRQv "$VSR/benchmarks/LRS3/language_models" lm_en_subword
