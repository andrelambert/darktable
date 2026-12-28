#!/bin/sh
# install-settings.sh [CONFIG_DIR]: the fork's settings, camera profiles and remove model for this user.
# CONFIG_DIR defaults to ~/.config/darktable-fork. Nothing that exists already is overwritten.
set -e
here=$(cd "$(dirname "$0")" && pwd)
cfg=${1:-"$HOME/.config/darktable-fork"}
models=${XDG_DATA_HOME:-"$HOME/.local/share"}/darktable/models

mkdir -p "$cfg/dcp" "$models"
for f in "$here"/dcp/*.dcp; do
  [ -e "$f" ] || continue  # not in the git repository
  [ -e "$cfg/dcp/$(basename "$f")" ] || cp "$f" "$cfg/dcp/"
done
if [ -e "$cfg/darktablerc" ]; then
  echo "kept the darktablerc in $cfg; to get the fork's settings, set these in it while darktable is closed:"
  cat "$here/darktablerc"
else
  cp "$here/darktablerc" "$cfg/darktablerc"
fi
if [ ! -e "$here/models/remove-lama/model.onnx" ]; then
  echo "no remove model: $here/models/remove-lama/model.onnx is missing"
elif [ ! -e "$models/remove-lama" ]; then
  cp -R "$here/models/remove-lama" "$models/"
fi
echo "config: $cfg"
[ ! -e "$models/remove-lama" ] || echo "remove model: $models/remove-lama"
