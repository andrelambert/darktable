# Film stocks for lightroom develop's film section

One file per stock (`<stock>.film`), read by `src/iop/dcpprofile_film.h`: a stock's
spectral exposure table, characteristic curves with its DIR couplers, and its positive
(the print on its paper, the slide, or the cinema print film) as baked by
basictones-reference's `tools/filmcolour_bake.py` and written by `tools/emit_film.py`
(the format is in that script's docstring). Regenerate there; don't edit here.

**Data versions.** Each bake is a data version, and an edit records the one it was made
with (the module's `film_data`), so a new bake never changes an old edit. The newest is
here; older ones stay in `v<N>/`:

- `v1/`: the bake of 2026-10-21;
- `v2/`, version 2 (2026-10-26): spektrafilm's per-stock spectral window on the
  sensitivities and its 0.3.3 DIR couplers with their Langmuir saturation; it adds
  Fujifilm Superia X-TRA 400 and Kodak Vision3 500T;
- `v3/`, version 3 (2026-10-26): the print's and the slide's white fixed (versions 1
  and 2 counted the paper's or the film base's white twice, so every print and slide
  was exposed too dark) and spektrafilm's own DIR couplers, one set for the negatives
  and one for the slides, linear (the 0.3.3 per-stock sets turned the slides' blues
  violet). The same stocks;
- here, version 4 (2026-10-26): version 3's bake; the module mutes the colour of the
  tones the film renders darker than the photo (a tint the film shows nearly black is
  no longer lifted to the photo's lightness), and the saturation factors are that
  rule's. Added on 2026-12-24, in this version only: Kodak Portra 800 pushed two
  stops, and three looks made from a stock: Portra 400 printed on Kodak 2383 cinema
  print film, Vision3 500T with the bleach skipped (silver stays in the print, which
  mutes it) and Tri-X 400 through a red filter (Wratten 25).

**Taken out**, in every version, for being too close to another stock: the module
renders an edit made with one as its neighbor. Fujifilm C200 (Superia X-TRA 400),
Kodak Vision3 250D, 200T and Verita 200D (Vision3 500T), Portra 800 and UltraMax 400
(Portra 400), Double-X 5222 (Tri-X 400).

**Licence.** The colour stocks are derived from spektrafilm's profiles by Andrea Volpato,
https://github.com/andreavolpato/spektrafilm, licensed CC BY-SA 4.0
(`SPEKTRAFILM_LICENSE.txt`); these files are LUT-like encodings of them and carry the same
licence. Kodak Tri-X 400's spectral sensitivity is read from Kodak's datasheet F-4017.
