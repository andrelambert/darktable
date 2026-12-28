#!/bin/sh
# install-settings.sh [CONFIG_DIR]: the fork's settings, camera profiles and remove model for this user.
# CONFIG_DIR defaults to ~/.config/darktable-fork. Nothing that exists already is overwritten.
set -e
here=$(cd "$(dirname "$0")" && pwd)
cfg=${1:-"$HOME/.config/darktable-fork"}
models=${XDG_DATA_HOME:-"$HOME/.local/share"}/darktable/models

mkdir -p "$cfg/dcp" "$models"
for f in "$here"/dcp/*.dcp; do
  [ -e "$cfg/dcp/$(basename "$f")" ] || cp "$f" "$cfg/dcp/"
done
if [ -e "$cfg/darktablerc" ]; then
  echo "kept the darktablerc in $cfg; to get the fork's settings, set these in it while darktable is closed:"
  cat "$here/darktablerc"
else
  cp "$here/darktablerc" "$cfg/darktablerc"
fi
[ -e "$models/remove-lama" ] || cp -R "$here/models/remove-lama" "$models/"
echo "config: $cfg"
echo "remove model: $models/remove-lama"
