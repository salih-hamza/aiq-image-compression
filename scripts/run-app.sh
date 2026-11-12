#!/usr/bin/env sh
# Build (first time only) and start the AIQ web app; the browser opens by itself.
set -e
cd "$(dirname "$0")/.."
[ -x target/release/aiq ] || cargo build --release
exec target/release/aiq
