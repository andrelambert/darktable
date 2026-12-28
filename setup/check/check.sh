#!/bin/sh
# check.sh DARKTABLE_CLI: renders sample.RAF with lightroom develop, film, optics and grain, on the CPU and with
# OpenCL, and compares both with reference.png, rendered by the original Linux build. Needs ImageMagick ("magick").
# The number is the RMS difference, 0 - 1. Uses its own throwaway config; writes to ./check-output.
set -e
cli=$1; [ -x "$cli" ] || { echo "usage: check.sh /path/to/darktable-cli"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
out=$PWD/check-output; mkdir -p "$out/config"; cp -R "$here/../dcp" "$out/config/"
bad=0
for mode in cpu opencl; do
  png=$out/$mode.png; rm -f "$png"
  [ $mode = cpu ] && opt=--disable-opencl || opt="--conf opencl=TRUE"
  "$cli" "$here/sample.RAF" "$here/sample.xmp" "$png" --width 1200 --height 1200 --hq true --core $opt -d opencl \
    --configdir "$out/config" --cachedir "$out/cache" --library :memory: > "$out/$mode.log" 2>&1 \
    || { echo "$mode: darktable-cli failed, see $out/$mode.log"; bad=1; continue; }
  rms=$(magick compare -metric RMSE "$here/reference.png" "$png" null: 2>&1 | sed 's/.*(\(.*\)).*/\1/') || true
  case $rms in [0-9]*) ;; *) echo "$mode: could not compare: $rms"; bad=1; continue;; esac
  if awk "BEGIN { exit !($rms < 0.004) }"; then word=ok; else word=DIFFERENT; bad=1; fi
  if [ $mode = opencl ] && ! grep -q 'OpenCL successfully initialized' "$out/$mode.log"; then
    word="$word (no usable OpenCL device: this ran on the CPU)"
  fi
  echo "$mode: $word, rms $rms"
done
exit $bad
