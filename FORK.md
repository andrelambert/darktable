# darktable 5.8.0 with a Lightroom-like develop module and a film look

A personal fork of [darktable](https://github.com/darktable-org/darktable) 5.8.0. It is not made or supported by the
darktable project: please don't report its problems there. It was made on Linux and also builds and runs on
Apple Silicon Macs.

**The easy way:** open this folder in Claude Code and say: *"Read FORK.md and set this up on my Mac."*

## What is different

- **lightroom develop**: Lightroom's basic panel, color grading (with wheels) and camera profiles in one module, plus
  16 film stocks and a print's white and black.
- **film optics**: lens glow, mist, softness, halation. **film grain**: grain by film and format.
- **retouch**: a remove tool (AI), and clone / heal that look for their own source.
- `\` in the darkroom shows before / after. Thumbnails ignore clicks on the stars: rate with the number keys.

- The interface is in English unless you pick another language in the preferences.

## What is in `setup/`

`dcp/`, `model.onnx` and the test photo are only in the source package, not in the git repository: the profiles are
copyright Adobe, the model is too large for GitHub.

| | |
|---|---|
| `dcp/` | Adobe's camera profiles for the Fujifilm X-T5 |
| `models/remove-lama/` | the remove tool's AI model |
| `darktablerc` | the settings that differ from darktable's defaults |
| `install-settings.sh` | puts the profiles, the model and the settings in place |
| `check/` | a test photo and how it must come out |

## Build on macOS

darktable supports Apple Silicon with macOS 15 or later. Put this folder somewhere without spaces in its path. It takes
several GB of disk with everything installed. All commands run from this folder.

1. **Tools:** Apple's Command Line Tools 26.3 or later (`xcode-select --install`), and [Homebrew](https://brew.sh).
2. **Libraries:** `brew bundle install --no-upgrade --file .ci/Brewfile`
   If you also have a newer `lua`, first run `export PKG_CONFIG_PATH=/opt/homebrew/opt/lua@5.4/lib/pkgconfig`; if OpenMP
   is not found, `export OpenMP_ROOT=/opt/homebrew/opt/libomp`.
3. **Build:** (`/usr/bin` first, so that Apple's tools are used)

       PATH="/usr/bin:/bin:$PATH" ./build.sh --install --build-generator Ninja --build-type Release \
         --prefix "$PWD/build/macosx" --enable-ai -- -DUSE_GRAPHICSMAGICK=OFF -DUSE_IMAGEMAGICK=ON

4. **Make the app:** `./packaging/macosx/3_make_hb_darktable_package.sh` creates `build/macosx/package/darktable.app`.
5. **Check it:**

       ./setup/check/check.sh "$PWD/build/macosx/package/darktable.app/Contents/MacOS/darktable-cli"

   Two lines: `cpu`, and `opencl` for the graphics card. On Linux the differences are below 0.00002; "ok" means below
   0.004. The `cpu` line must be ok. darktable leaves OpenCL off on Macs: if the `opencl` line is ok too, you can try it
   in preferences > processing, it makes everything faster. If not, leave it off.

More detail: `packaging/macosx/BUILD_hb.txt`. If macOS blocks the scripts because the zip was downloaded:
`xattr -dr com.apple.quarantine .`

## Set it up

1. **Choose the config folder.** Your photo library, edits and settings live there.
   - *You don't use darktable yet:* use the normal one, and the app starts with a double-click:
     `./setup/install-settings.sh ~/.config/darktable`
   - *You already use darktable:* keep the two apart, because 5.8.0 upgrades an older library for good:
     `./setup/install-settings.sh`, and always start this one with
     `build/macosx/package/darktable.app/Contents/MacOS/darktable --configdir ~/.config/darktable-fork`
2. **Start it.** The first start shows a welcome window; close it or go through it. Preferences > processing >
   "auto-apply pixel workflow defaults" must say **lightroom**: new photos then start with lightroom develop, film
   optics and film grain.
3. **Your camera's profile.** lightroom develop needs Adobe's profile of the camera. The X-T5's are in place. For
   another camera, install the free Adobe DNG Converter and copy `<your camera> Adobe Standard.dcp` from
   `/Library/Application Support/Adobe/CameraRaw/CameraProfiles` into the config folder's `dcp/`. If the module says
   "profile not found", rename the file to the name it shows. Without a profile the photo looks flat.
4. **Remove tool:** in retouch. If it fails, set preferences > AI to run on the CPU.

darktable writes `.xmp` files next to your photos, as it always does. Try it on copies first.

## Changing the code

After a first build, `./tools/dev.sh` rebuilds what changed and opens the result, without packaging the app. It has its
own settings (`~/.config/darktable-dev`) and opens the photos in `../dev-photos`. `./tools/dev.sh --watch` does it again
each time a file is saved.

## Good to know

- lightroom develop was matched to Lightroom with an X-T5 only. Other cameras may be further from Lightroom.
- Not tested on a Mac yet: the color wheels (ctrl-drag may act as a right-click; the knob on the rim does the same),
  the remove tool, and the speed.
- Linux works too: build with `./build.sh --prefix ~/.local/opt/darktable-fork --build-type Release --install --enable-ai`.
- Source comments mention "basictones-reference": the private research notes, not included.

## Licenses

darktable and this fork: GPL 3 or later (`LICENSE`). Film data: CC BY-SA 4.0, derived from Andrea Volpato's
[spektrafilm](https://github.com/andreavolpato/spektrafilm) (`data/film/README.md`). Remove model: Big-LaMa, Apache 2.0.
Test photo: public domain (CC0), from raw.pixls.us. The profiles in `setup/dcp/` are copyright Adobe and covered by none
of these: don't pass them on or publish them.
