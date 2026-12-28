#!/bin/bash
# dev.sh [--watch] [PHOTO_OR_FOLDER]: rebuilds what changed and reopens a dev copy of darktable, unpackaged and
# with its own settings and library. With --watch it does so again whenever a source file is saved; ctrl-c stops it.
# Needs a first full build (see FORK.md). DT_DEV_CONFIG and DT_DEV_PHOTOS change where the settings and photos are.
set -u
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here" || exit 1
app=$here/build/macosx/bin/darktable
cfg=${DT_DEV_CONFIG:-$HOME/.config/darktable-dev}
log=$here/build/dev-build.log; pidfile=$here/build/dev.pid; stamp=$here/build/dev.stamp
watch=0; [ "${1:-}" = --watch ] && { watch=1; shift; }
photo=${1:-${DT_DEV_PHOTOS:-$(dirname "$here")/dev-photos}}

[ -f build/CMakeCache.txt ] || { echo "no build yet: do the first one as in FORK.md"; exit 1; }
if [ "$(uname)" = Darwin ]; then
  export PATH="/usr/bin:/bin:$PATH"  # Apple's tools first
  brew=$(brew --prefix 2>/dev/null)
  [ -d "$brew/opt/lua@5.4" ] && export PKG_CONFIG_PATH="$brew/opt/lua@5.4/lib/pkgconfig"
  [ -d "$brew/opt/libomp" ] && export OpenMP_ROOT="$brew/opt/libomp"
fi
if [ ! -e "$cfg/darktablerc" ]; then
  ./setup/install-settings.sh "$cfg" || exit 1
  echo "ui/show_welcome_screen=FALSE" >> "$cfg/darktablerc"  # it would hold up opening the photos
fi

running() {  # the dev copy this script started, and nothing else
  pid=$(cat "$pidfile" 2>/dev/null) && [ -n "$pid" ] && ps -p "$pid" -o command= 2>/dev/null | grep -qF "$app --configdir $cfg"
}

stop_app() {
  running || return 0
  kill "$pid"; for _ in 1 2 3 4 5 6 7 8 9 10; do running || return 0; sleep 0.3; done
  kill -9 "$pid"; sleep 0.3
}

build_and_open() {
  touch "$stamp"  # before the build: a save during it counts as new
  echo "building..."
  if ! cmake --build build --target install > "$log" 2>&1; then
    echo "BUILD FAILED, the app was left as it was:"
    grep -E -A4 'error:|CMake Error' "$log" | head -30; echo "full log: $log"
    return 1
  fi
  stop_app
  set -- --configdir "$cfg" --cachedir "$cfg/cache"
  [ -e "$photo" ] && set -- "$@" "$photo"
  nohup "$app" "$@" > "$here/build/dev-app.log" 2>&1 &
  echo $! > "$pidfile"
  disown
  echo "$(date +%H:%M:%S) dev app opened"
}

changed() {
  find src data CMakeLists.txt DefineOptions.cmake cmake -newer "${1:-$stamp}" -type f ! -name '.*' ! -name '*~' 2>/dev/null | head -1
}

build_and_open; rc=$?
[ $watch = 1 ] || exit $rc
echo "watching src/ and data/, ctrl-c to stop"
while sleep 1; do
  [ -n "$(changed)" ] || continue
  # wait for a quiet moment: several files may be saved together
  while :; do touch "$stamp.quiet"; sleep 2; [ -n "$(changed "$stamp.quiet")" ] || break; done
  build_and_open
done
