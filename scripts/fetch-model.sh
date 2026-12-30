#!/bin/sh
# Downloads the MiniT2I ONNX model (MIT licence) and checks it against the published hashes.
set -eu
out="${1:-$(dirname "$0")/../model}"
base="https://huggingface.co/cfahlgren1/MiniT2I-B-16-MF-compact-webgpu-int8/resolve/main"
mkdir -p "$out"

fetch() {
    if [ -f "$out/$1" ] && echo "$2  $out/$1" | sha256sum -c --status; then
        echo "$1 already present"
        return
    fi
    echo "Downloading $1"
    curl -fL --retry 3 -o "$out/$1.part" "$base/$1"
    if ! echo "$2  $out/$1.part" | sha256sum -c --status; then
        echo "$1 does not match its expected SHA-256" >&2
        exit 1
    fi
    mv "$out/$1.part" "$out/$1"
}

fetch minit2i.onnx 0e8dc9f96ce8fdb8aa484d5f99576b18a2e6677c4b5a80ce8c20ce9eadfe251f
fetch minit2i.onnx.data ad297f126bb08e3b6c5a2f9240f85c97216ac5d83cfc775bcf00cba5973ab38e
fetch vocab.json 8148978e0f4b4b45e67404b98f7ae4a8b10209d55c38e51a53510439418d500b
echo "Model ready in $out"
