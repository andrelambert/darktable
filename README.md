# darktable, closer to Lightroom

A fork of [darktable](https://github.com/darktable-org/darktable), the open source raw photo editor, changed to be
simpler and to feel closer to Adobe Lightroom, with film looks built in.

It is a personal project, not made or supported by the darktable project or by Adobe. Please don't report its problems
to darktable. It started as a friend's custom build of darktable 5.8.0 and includes later fixes from darktable's
development version.

## Added

- **lightroom develop**: one module with Lightroom's basic panel (white balance, exposure, contrast, highlights,
  shadows, whites, blacks, texture, clarity, dehaze, vibrance, saturation), color grading wheels and Adobe camera
  profiles.
- **Film looks**, in the same module: 16 looks from Kodak and Fujifilm stocks, such as Portra, Ektar, Gold, Velvia,
  Provia, Kodachrome, Vision3 and Tri-X. Hover over one in the list to see it on your photo.
- **film optics**: mist filter and lens glow, softness, and halation.
- **film grain**: grain by type of film and film format, and the blur of a scan.
- **Remove tool** in retouch: paint over an object and choose between four fills. Three are made by an AI model that
  runs on your computer.
- **Automatic source** for clone and heal: they find a matching area by themselves.
- **Before / after** in the darkroom: press `\`.
- **"lightroom" workflow**: applies the new modules to new raw photos.

## Changed

- The interface is in English unless you pick another language in the preferences.
- The mouse wheel scrolls the side panel instead of changing the slider under the pointer.
- Stars on thumbnails only show the rating. Rate with the number keys.
- Right-drag straightens the photo only while "rotate and perspective" is open.
- Exporting with all metadata options off writes a file with no metadata at all.

## Hidden

With the "lightroom" workflow, the modules that work against it are hidden, unless a photo already uses them:

- filmic rgb, sigmoid, AgX and base curve
- color calibration

It also hides the masks panel in retouch, and doesn't import the edits in Lightroom's own `.xmp` files. Nothing was
deleted: choose another workflow in preferences > processing and they come back.

## Good to know

- **Camera profiles are not included**, because they belong to Adobe. lightroom develop needs the one for your camera,
  which comes with the free Adobe DNG Converter: see [Set it up](FORK.md#set-it-up). Without it photos look flat.
- The match with Lightroom was made with a Fujifilm X-T5. Other cameras may be further from it.
- The remove tool's AI model (Big-LaMa) is not included either, because it is too large for GitHub.
- Keep this apart from a regular darktable, with its own config folder. Edits made with the new modules don't work in
  the official version.

## Install

There is no download yet: you build it yourself. [FORK.md](FORK.md) has the steps for macOS (Apple Silicon) and Linux,
and the settings that turn on the "lightroom" workflow. Get the source with:

```bash
git clone --recurse-submodules https://github.com/andrelambert/darktable.git
```

For everything that is not specific to this fork, see darktable's
[user manual](https://docs.darktable.org/usermanual/stable/en) and
[original README](https://github.com/darktable-org/darktable#readme).

## Credits and license

darktable is made by [its contributors](AUTHORS), and this fork is under the same license, [GPL 3 or later](LICENSE).
The film data is derived from Andrea Volpato's [spektrafilm](https://github.com/andreavolpato/spektrafilm), under
[CC BY-SA 4.0](data/film/README.md).

Lightroom and Adobe are trademarks of Adobe. Film names belong to their owners and only describe the look.
