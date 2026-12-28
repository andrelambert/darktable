/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

/***
 * film optics: light spreading in the lens and inside the film, on the
 * scene's linear light before development
 * (basictones-reference/FILM_LOOK_RESEARCH_2026-10-20.md §1.2, §7, §8; Python
 * prototype tools/filmoptics_proto.py): the lens, a blur, then halation. This
 * is the physical order, so the lens's glow is what the film halates.
 *
 * Lens: the point-spread function of a mist filter or an old lens, a sharp
 * core plus three light-preserving spreads, per channel
 * (docs/LENS_DIFFUSION_RESEARCH_2026-10-21.md §4, VINTAGE_LENS §4.1):
 *
 *   E' = (1 - f_c - v - h) E + f_c K * S + v M(S) + h G(sigma_c) * S
 *
 * - glow f K: the light a filter's particles or a lens's glare scatter, each
 *   K a sum of Gaussians (LENS_DIFFUSION §4.2) sized by its median radius in %
 *   of the frame diagonal:
 *   - a mist filter's (r^2 + a^2)^-1.5: diffraction by particles of 10 - 55 µm
 *     (a NiSi Black Mist micrograph; research_notes/Film optics review), an
 *     r^-3 tail; an angle in front of the lens, so its radius is set for a 50
 *     mm equivalent lens and scales with the photo's focal length (50 mm
 *     without one), the same for every grade (the grade is the particles'
 *     density). Red spreads wider than blue (radius x 1.13 / 1 / 0.85), the
 *     same energy: cool inside its median, warm outside;
 *   - a lens's glare (r^2 + a^2)^-1.25, neutral, frame-relative.
 * - veil v M: stray light over the whole frame, the mean of the light over a
 *   Gaussian of a whole diagonal (mirrored edges), near uniform as published
 *   glare is: the shadows' lift of an uncoated lens.
 * - aperture halo h G: a period fast lens's spherical aberration wide open, a
 *   Gaussian in µm of the film; h from its size, 0.05 / 0.12 / 0.25 at
 *   3 / 6 / 12 µm (f/2.8, f/2, f/1.4 of a 4-wave double Gauss), sigma x 1.15
 *   red, x 1.3 blue for its longitudinal colour.
 *
 * The glow and the veil reach far beyond any zoomed view: they are computed
 * on a proxy of the whole frame (at most FO_PROXY px, each Gaussian on its
 * own pyramid level) and sampled back, and a zoomed darkroom view takes the
 * preview pipe's proxy (the hazeremoval / lightroom develop pattern), so the
 * glow is the same at every zoom.
 *
 * Blur: a Gaussian on the linear light, in µm of the film (Lucas's call: a
 * configurable softness). Film's own chain (lens, focus, emulsion, lab scan)
 * adds 5-13 µm over a modern digital capture
 * (docs/FILM_SOFTNESS_RESEARCH_2026-10-21.md): about half a pixel at a
 * 1440 px export (25 µm per pixel on 35 mm), 1-3 pixels at an X-T5's 1:1
 * (4.7 µm). On linear light, bright detail spreads over dark as on film.
 *
 * Halation: light that crosses the emulsion is reflected at the back of the
 * film base and exposes the emulsion again around its source, the red-
 * sensitive layer (the deepest) most. The film's anti-halation layer absorbs
 * most of it; CineStill is Vision3 without its remjet backing. As
 * spektrafilm models it (params_builder.py, diffusion.py; constants in
 * docs/FILM_LOOK_R2_IMPLEMENTATIONS_2026-10-20.md), per channel:
 *
 *   E' = [E + a_c H * S] / (1 + a_c)
 *
 * the leak a_c per layer by the anti-halation layer (strong 0.015 / 0.005 /
 * 0, weak 0.08 / 0.02 / 0, none 0.30 / 0.10 / 0.015), which also sets the
 * kernel H:
 * - strong (remjet, or an undercoat right under the emulsion): no light
 *   reaches the back of the base; spektrafilm's compact H, successive bounces
 *   as a random walk, sum_k w_k G(sigma_h sqrt k), k = 1..3, w = 1, 0.5, 0.25
 *   normalised, sigma_h 65 µm (spektrafilm's cine 50 µm left out, Lucas's
 *   call);
 * - weak (a dyed base) and none (a clear base, CineStill): H from the base's
 *   geometry (basictones-reference tools/halation_kernel.py, research report
 *   "Film modules improvement research" H1): light leaving the emulsion
 *   diffusely is reflected at the back of a 125 µm triacetate base, totally
 *   beyond the critical angle, and lands at 2 t tan theta: a ring at 230 µm
 *   with half the light inside 310 µm (none), three bounces; the dyed base's
 *   density, 0.19, is the one that leaves spektrafilm's weak / none leak
 *   ratio, and it dims the oblique light most (half inside 280 µm). Its
 *   radial profile is gathered as taps on two proxies of the image
 *   (_ring_halo).
 * Flat areas are unchanged; only light far brighter than its surroundings
 * shows a halo, so no threshold or mask is needed.
 *
 * S is the light the lens and the film would have seen: the sensor clipped
 * the light sources, so where a pixel's brightest raw camera channel reaches
 * the sensor's clip (_clipped, FO_CLIP_LO / HI) it is boosted up to "light
 * sources" EV; every spread reads it. The clipped pixels themselves get no
 * glow or halo: on film they are past the shoulder in every layer and print
 * white, while the halo's red would tint them through the hue-preserving tone
 * mapping that follows. What a pixel receives is divided by its own boost, so
 * a flat field stays as it is whatever its level. The boost is judged at the
 * pipe's scale: a lamp of a few pixels averages below the clip in a
 * downscaled view and halates less there than in a full-size export.
 *
 * Sizes are in µm of the film format, as in film grain, or in % of the frame:
 * the same at every zoom and export size.
 *
 * Each section (lens, softness, halation) has a switch; off, it does
 * nothing. They start off, with values ready for when one is switched on
 * (Lucas's, 2026-10-26: Black Pro-Mist 1/8 with a 1 % veil and a 2 µm
 * aperture halo; 11 µm; Portra), and a preset changes only its own section
 * (_merge_preset).
 ***/

#include "bauhaus/bauhaus.h"
#include "common/darktable.h"
#include "common/gaussian.h"
#include "common/iop_profile.h"
#include "common/opencl.h"
#include "control/control.h"
#include "control/signal.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/tiling.h"
#include "gui/accelerators.h"
#include "gui/gtk.h"
#include "gui/presets.h"
#include "iop/iop_api.h"
#include "iop/preview_sync.h"
#include "iop/stage_timer.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

DT_MODULE_INTROSPECTION(6, dt_iop_filmoptics_params_t)

#define FO_BOUNCES 3
#define FO_MIN_SIGMA 0.5f  // pixels: below this the halo is a sub-pixel blur
#define FO_HALO_SIGMA_UM 65.0f  // the first bounce's spread over a still film's base
#define FO_HALO_PROXY_SIGMA 4.0f // px: the bounces run on a proxy where the first is still this wide
#define FO_PROXY 1536      // the whole-frame proxy of the glow and the veil, px on the long side
#define FO_LEVELS 12       // its pyramid
#define FO_LEVEL_SIGMA 2.0f // each wide Gaussian runs on the coarsest level where it still spans this, px
#define FO_MIN_LEVEL 16     // and that is at least this many px on its short side
#define FO_VEIL_SIGMA 1.0f  // the veil's Gaussian, fraction of the diagonal: near uniform
#define FO_HALO_MAX 0.35f   // the aperture halo's largest share of the light
#define FO_DIRECT_SIGMA 16.0f // the aperture halo's direct Gaussian up to this many px (beyond: recursive)
// the light sources: where clipping starts and where it is full, in raw camera
// RGB (1 = darktable's raw white). An X-T5 raw, read by LibRaw, clips below its
// white, higher with the ISO: 0.943 at ISO 125, 0.951 at 200, 0.979 at 400,
// 0.989 at 4000 (the clipped plateaus of Lucas's photos, 2026-10-26), so a
// highlight up to 0.92 is never taken for a light source and every clip is
#define FO_CLIP_LO 0.92f
#define FO_CLIP_HI 0.94f

typedef enum dt_iop_filmoptics_antihalation_t
{
  DT_FILMOPTICS_AH_STRONG = 0, // $DESCRIPTION: "strong (Portra, Ektar, Vision3)"
  DT_FILMOPTICS_AH_WEAK = 1,   // $DESCRIPTION: "weak (Gold, UltraMax, C200)"
  DT_FILMOPTICS_AH_NONE = 2,   // $DESCRIPTION: "none (CineStill)"
} dt_iop_filmoptics_antihalation_t;

// film grain's formats (filmgrain.c): keep the two in step
typedef enum dt_iop_filmoptics_format_t
{
  DT_FILMOPTICS_HALF_FRAME = 0, // $DESCRIPTION: "half frame (24 mm)"
  DT_FILMOPTICS_135 = 1,        // $DESCRIPTION: "35 mm (36 mm)"
  DT_FILMOPTICS_645 = 2,        // $DESCRIPTION: "645 (56 mm)"
  DT_FILMOPTICS_67 = 3,         // $DESCRIPTION: "6x7 (70 mm)"
  DT_FILMOPTICS_69 = 4,         // $DESCRIPTION: "6x9 (84 mm)"
  DT_FILMOPTICS_45 = 5,         // $DESCRIPTION: "4x5 in (121 mm)"
} dt_iop_filmoptics_format_t;

typedef enum dt_iop_filmoptics_glow_t
{
  DT_FILMOPTICS_GLOW_MIST = 0, // $DESCRIPTION: "mist filter"
  DT_FILMOPTICS_GLOW_LENS = 1, // $DESCRIPTION: "lens glare"
} dt_iop_filmoptics_glow_t;

// the long side of each format's image area, mm
static const float _format_mm[] = { 24.0f, 36.0f, 56.0f, 70.0f, 84.0f, 121.0f };

// the anti-halation layer's leak per layer (red, green, blue sensitive)
static const float _leak[3][3] = { { 0.015f, 0.005f, 0.0f },
                                   { 0.08f, 0.02f, 0.0f },
                                   { 0.30f, 0.10f, 0.015f } };

// halation through the base (weak and no anti-halation): the kernel's radial
// profile, from basictones-reference tools/halation_kernel.py, which prints
// these lines
// m 4, t 125 um, n 1.48: ring 2 t tan(theta_c) = 229 um; reflected (clear base) 0.274; weak: D 0.187
// weak (D 0.187): EE10 / 50 / 90 / 99.9 138 / 282 / 538 / 1090 um, peak at 238 um
// none (D 0.000): EE10 / 50 / 90 / 99.9 166 / 310 / 622 / 1530 um, peak at 242 um
#define FO_RING_STEP_UM 8.0f
#define FO_RING_N 191
static const float _ring_profile[2][FO_RING_N] = {
  { // weak
    0.6602f, 0.6788f, 0.6974f, 0.7025f, 0.6890f, 0.6677f, 0.6426f, 0.6193f,
    0.5920f, 0.5669f, 0.5379f, 0.5137f, 0.4906f, 0.4681f, 0.4473f, 0.4297f,
    0.4146f, 0.4019f, 0.3922f, 0.3843f, 0.3810f, 0.3808f, 0.3861f, 0.3976f,
    0.4204f, 0.4633f, 0.5498f, 0.7012f, 0.8846f, 1.0000f, 0.9999f, 0.9235f,
    0.8333f, 0.7465f, 0.6691f, 0.6009f, 0.5407f, 0.4880f, 0.4412f, 0.3999f,
    0.3633f, 0.3313f, 0.3026f, 0.2770f, 0.2543f, 0.2343f, 0.2163f, 0.2007f,
    0.1868f, 0.1744f, 0.1632f, 0.1532f, 0.1443f, 0.1366f, 0.1296f, 0.1233f,
    0.1175f, 0.1121f, 0.1070f, 0.1018f, 0.0967f, 0.0917f, 0.0867f, 0.0817f,
    0.0769f, 0.0723f, 0.0678f, 0.0636f, 0.0595f, 0.0557f, 0.0521f, 0.0487f,
    0.0455f, 0.0425f, 0.0397f, 0.0371f, 0.0346f, 0.0323f, 0.0302f, 0.0282f,
    0.0263f, 0.0246f, 0.0230f, 0.0215f, 0.0201f, 0.0188f, 0.0176f, 0.0164f,
    0.0154f, 0.0144f, 0.0134f, 0.0126f, 0.0117f, 0.0109f, 0.0102f, 0.0095f,
    0.0089f, 0.0083f, 0.0077f, 0.0072f, 0.0067f, 0.0062f, 0.0058f, 0.0054f,
    0.0050f, 0.0046f, 0.0043f, 0.0040f, 0.0037f, 0.0034f, 0.0032f, 0.0029f,
    0.0027f, 0.0025f, 0.0023f, 0.0021f, 0.0020f, 0.0018f, 0.0017f, 0.0016f,
    0.0014f, 0.0013f, 0.0012f, 0.0011f, 0.0011f, 0.0010f, 0.0009f, 0.0008f,
    0.0008f, 0.0007f, 0.0007f, 0.0006f, 0.0006f, 0.0005f, 0.0005f, 0.0004f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f },
  { // none
    0.5323f, 0.5457f, 0.5590f, 0.5627f, 0.5531f, 0.5380f, 0.5203f, 0.5040f,
    0.4848f, 0.4671f, 0.4467f, 0.4296f, 0.4135f, 0.3977f, 0.3830f, 0.3708f,
    0.3605f, 0.3521f, 0.3460f, 0.3416f, 0.3410f, 0.3432f, 0.3507f, 0.3640f,
    0.3883f, 0.4327f, 0.5206f, 0.6741f, 0.8623f, 0.9872f, 1.0000f, 0.9374f,
    0.8586f, 0.7809f, 0.7104f, 0.6473f, 0.5908f, 0.5406f, 0.4952f, 0.4545f,
    0.4180f, 0.3856f, 0.3560f, 0.3293f, 0.3052f, 0.2836f, 0.2640f, 0.2468f,
    0.2312f, 0.2172f, 0.2042f, 0.1926f, 0.1821f, 0.1728f, 0.1643f, 0.1566f,
    0.1496f, 0.1430f, 0.1368f, 0.1307f, 0.1247f, 0.1190f, 0.1133f, 0.1077f,
    0.1023f, 0.0971f, 0.0920f, 0.0872f, 0.0826f, 0.0782f, 0.0740f, 0.0700f,
    0.0662f, 0.0627f, 0.0592f, 0.0560f, 0.0529f, 0.0501f, 0.0473f, 0.0448f,
    0.0424f, 0.0401f, 0.0379f, 0.0359f, 0.0340f, 0.0321f, 0.0304f, 0.0288f,
    0.0273f, 0.0258f, 0.0245f, 0.0232f, 0.0219f, 0.0208f, 0.0197f, 0.0186f,
    0.0176f, 0.0167f, 0.0158f, 0.0149f, 0.0141f, 0.0133f, 0.0126f, 0.0119f,
    0.0113f, 0.0107f, 0.0101f, 0.0095f, 0.0090f, 0.0085f, 0.0081f, 0.0076f,
    0.0072f, 0.0068f, 0.0064f, 0.0061f, 0.0058f, 0.0054f, 0.0051f, 0.0049f,
    0.0046f, 0.0043f, 0.0041f, 0.0039f, 0.0037f, 0.0035f, 0.0033f, 0.0031f,
    0.0029f, 0.0028f, 0.0026f, 0.0025f, 0.0024f, 0.0022f, 0.0021f, 0.0020f,
    0.0019f, 0.0018f, 0.0017f, 0.0016f, 0.0015f, 0.0015f, 0.0014f, 0.0013f,
    0.0012f, 0.0012f, 0.0011f, 0.0011f, 0.0010f, 0.0010f, 0.0009f, 0.0009f,
    0.0008f, 0.0008f, 0.0007f, 0.0007f, 0.0007f, 0.0006f, 0.0006f, 0.0006f,
    0.0006f, 0.0005f, 0.0005f, 0.0005f, 0.0005f, 0.0004f, 0.0004f, 0.0004f,
    0.0004f, 0.0004f, 0.0003f, 0.0003f, 0.0003f, 0.0003f, 0.0003f, 0.0003f,
    0.0003f, 0.0003f, 0.0002f, 0.0002f, 0.0002f, 0.0002f, 0.0002f, 0.0002f,
    0.0002f, 0.0002f, 0.0002f, 0.0002f, 0.0002f, 0.0001f, 0.0001f },
};
#define FO_RING_NEAR_UM 24.0f  // the proxy the kernel's inner part is gathered on, µm of film per pixel
#define FO_RING_FAR_UM 64.0f   // and its tail's
#define FO_RING_SPLIT_LO 500.0f // µm: the inner part up to here, the tail from FO_RING_SPLIT_HI,
#define FO_RING_SPLIT_HI 700.0f // shared between

// the glow kernels as sums of Gaussians (LENS_DIFFUSION §4.2, NNLS fits by
// energy): sigma over a and energy weights. Mist: (r^2 + a^2)^-1.5; lens:
// (r^2 + a^2)^-1.25. Then each kernel's median radius (half its energy
// within) over a, which the radius control sets
#define FO_GLOW_TERMS 5
static const float _glow_sigma[2][FO_GLOW_TERMS] = { { 0.7f, 2.0f, 5.5f, 15.0f, 42.0f },
                                                     { 0.7f, 2.0f, 5.5f, 15.0f, 42.0f } };
static const float _glow_weight[2][FO_GLOW_TERMS] = { { 0.40f, 0.38f, 0.15f, 0.05f, 0.02f },
                                                      { 0.21f, 0.34f, 0.22f, 0.13f, 0.10f } };
static const float _glow_median[2] = { 1.692f, 3.274f };
// a mist filter's glow radius per channel: diffraction by its particles
// spreads red wider (research_notes/Film optics review, mist_scatter.py)
static const float _mist_colour[3] = { 1.13f, 1.0f, 0.85f };
// the focal length a mist filter's radius is set for, mm of 35 mm equivalent
#define FO_MIST_FOCAL 50.0f
// the aperture halo's longitudinal colour, sigma per channel
static const float _loca[3] = { 1.15f, 1.0f, 1.3f };

typedef struct dt_iop_filmoptics_params_t
{
  dt_iop_filmoptics_antihalation_t antihalation; // $DEFAULT: DT_FILMOPTICS_AH_STRONG $DESCRIPTION: "anti-halation layer"
  float halation;                    // $MIN: 0.0 $MAX: 3.0 $DEFAULT: 1.0 $DESCRIPTION: "halation"
  float boost;                       // $MIN: 0.0 $MAX: 9.0 $DEFAULT: 3.0 $DESCRIPTION: "light sources"
  dt_iop_filmoptics_format_t format; // $DEFAULT: DT_FILMOPTICS_135 $DESCRIPTION: "format"
  float blur;                        // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 11.0 $DESCRIPTION: "blur"
  float glow;                        // $MIN: 0.0 $MAX: 0.5 $DEFAULT: 0.03 $DESCRIPTION: "glow"
  dt_iop_filmoptics_glow_t shape;    // $DEFAULT: DT_FILMOPTICS_GLOW_MIST $DESCRIPTION: "glow shape"
  float radius;                      // $MIN: 0.2 $MAX: 15.0 $DEFAULT: 1.6 $DESCRIPTION: "glow radius"
  float veil;                        // $MIN: 0.0 $MAX: 0.1 $DEFAULT: 0.01 $DESCRIPTION: "veil"
  float aperture;                    // $MIN: 0.0 $MAX: 30.0 $DEFAULT: 2.0 $DESCRIPTION: "aperture halo"
  // the GUI's section switches: off, the section does nothing
  gboolean lens_on;                  // $DEFAULT: FALSE $DESCRIPTION: "lens on"
  gboolean blur_on;                  // $DEFAULT: FALSE $DESCRIPTION: "softness on"
  gboolean halation_on;              // $DEFAULT: FALSE $DESCRIPTION: "halation on"
  // a preset's section (dt_iop_filmoptics_section_t + 1), merged into the
  // module's settings by gui_update; 0 everywhere else
  int preset_section;                // $DEFAULT: 0
} dt_iop_filmoptics_params_t;

typedef struct dt_iop_filmoptics_data_t
{
  dt_iop_filmoptics_params_t p;  // switched-off sections zeroed
} dt_iop_filmoptics_data_t;

// the GUI's sections with an on/off switch
typedef enum dt_iop_filmoptics_section_t
{
  SECTION_LENS,
  SECTION_SOFTNESS,
  SECTION_HALATION,
  SECTION_COUNT
} dt_iop_filmoptics_section_t;

// the glow and the veil, f_c K * S + v M(S), on a proxy of the frame: w x h
// pixels, 4 channels, its first pixel at (x0, y0) and its pitch (dx, dy), as
// fractions of the frame's width and height
typedef struct _wide_t
{
  float *buf;
  int w, h;
  float x0, y0, dx, dy;
} _wide_t;

typedef struct dt_iop_filmoptics_global_data_t
{
  int kernel_source, kernel_box_h, kernel_box_v, kernel_halo_h, kernel_plane, kernel_merge;
  int kernel_lensed, kernel_source_plane, kernel_accum, kernel_final;
  int kernel_ring_shrink, kernel_ring_gather, kernel_ring_add;
} dt_iop_filmoptics_global_data_t;

typedef struct dt_iop_filmoptics_gui_data_t
{
  GtkWidget *antihalation, *halation, *boost, *format, *blur;
  GtkWidget *glow, *shape, *radius, *veil, *aperture;
  GtkWidget *section_on[SECTION_COUNT];
  _wide_t wide;  // the preview pipe's, for a zoomed-in view
  dt_hash_t hash;
  // a zoomed-in view rendered with a proxy that was not current: redraw it when the preview is done
  gboolean resync;
  // the settings before a preset, which changes only its section; a preset
  // was just applied (DT_SIGNAL_PRESET_APPLIED, raised before gui_update)
  dt_iop_filmoptics_params_t last;
  dt_imgid_t last_imgid;
  gboolean preset_applied;
} dt_iop_filmoptics_gui_data_t;

const char *name()
{
  return _("film optics");
}

const char *aliases()
{
  return _("halation|glow|bloom|mist|veil|lens|cinestill|film");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description
    (self, _("simulate how light spreads in a lens and in photographic film:\n"
             "a mist filter's or an old lens's glow and veil, a soft blur,\n"
             "and halation, the glow around bright light sources"),
     _("creative"),
     _("linear, RGB, scene-referred"),
     _("linear, RGB"),
     _("linear, RGB, scene-referred"));
}

int default_group()
{
  return IOP_GROUP_EFFECT | IOP_GROUP_EFFECTS;
}

int flags()
{
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

// the film's µm per pixel at this scale: the format over the sensor's long
// side, times the sensor pixels per roi pixel (film grain's)
static float _pitch_um(const dt_dev_pixelpipe_iop_t *piece, const float scale,
                       const dt_iop_filmoptics_params_t *p)
{
  const int sensor = MAX(MAX(piece->pipe->image.width, piece->pipe->image.height), 1);
  return 1000.0f * _format_mm[CLAMPS((int)p->format, 0, 5)] / sensor * piece->iscale / fmaxf(scale, 1e-6f);
}

// the frame's diagonal at this scale, px: the raw after its masked border
// (p_width, rawprepare's), not piece->buf_in, which the crop module has
// already cut. The glow is an angle in front of the lens and the veil the
// whole field's light, so neither shrinks with a crop
static float _frame_diag_px(const dt_dev_pixelpipe_iop_t *piece, const float scale)
{
  const dt_image_t *const img = &piece->pipe->image;
  const float w = img->p_width > 0 ? img->p_width : img->width;
  const float h = img->p_height > 0 ? img->p_height : img->height;
  return hypotf(w, h) * scale / fmaxf(piece->iscale, 1e-6f);
}

// the sensor's clipping is judged in raw camera RGB, where it is the raw white
// on any channel whatever the colour (in working RGB a clipped pixel lands
// anywhere from 0.9 to 1.0 by its hue, beside unclipped highlights): the rows
// of working RGB -> raw camera RGB (1 = the raw white, before the white
// balance), as lightroom develop's _matrices
typedef struct _clip_t
{
  dt_aligned_pixel_t row[3];
} _clip_t;

static void _clip_init(const dt_dev_pixelpipe_iop_t *piece, _clip_t *const cl)
{
  const dt_iop_order_iccprofile_info_t *const work = dt_ioppr_get_pipe_work_profile_info(piece->pipe);
  const dt_iop_order_iccprofile_info_t *const input = dt_ioppr_get_pipe_input_profile_info(piece->pipe);
  const float *const applied = piece->pipe->dsc.temperature.coeffs;
  const gboolean wb = piece->pipe->dsc.temperature.enabled
                      && applied[0] > 0.0f && applied[1] > 0.0f && applied[2] > 0.0f;
  for(int i = 0; i < 3; i++)
  {
    for(int j = 0; j < 4; j++) cl->row[i][j] = (i == j) ? 1.0f : 0.0f;
    if(!work || !input) continue;
    for(int j = 0; j < 3; j++)
    {
      float m = 0.0f;
      for(int k = 0; k < 3; k++) m += input->matrix_out[i][k] * work->matrix_in[k][j];
      cl->row[i][j] = m / (wb ? applied[i] : 1.0f);
    }
  }
}

// how far a pixel is into the sensor's clipping (0..1): its brightest raw
// channel from FO_CLIP_LO to FO_CLIP_HI
static inline float _clipped(const float *const px, const _clip_t *const cl)
{
  float m = 0.0f;
  for(int c = 0; c < 3; c++)
    m = fmaxf(m, cl->row[c][0] * px[0] + cl->row[c][1] * px[1] + cl->row[c][2] * px[2]);
  const float t = CLAMPS((m - FO_CLIP_LO) / (FO_CLIP_HI - FO_CLIP_LO), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// the aperture halo's share of the light at a halo of sigma µm: the
// calculated rows (VINTAGE_LENS §4.1) in between, h ~ sigma^(4/3) above them
// (h ~ N^-4, sigma ~ N^-3)
static float _halo_share(const float sigma)
{
  static const float s[] = { 0.0f, 3.0f, 6.0f, 12.0f };
  static const float h[] = { 0.0f, 0.05f, 0.12f, 0.25f };
  if(!(sigma > 0.0f)) return 0.0f;
  if(sigma >= s[3]) return fminf(h[3] * powf(sigma / s[3], 4.0f / 3.0f), FO_HALO_MAX);
  int i = 1;
  while(sigma > s[i]) i++;
  return h[i - 1] + (sigma - s[i - 1]) / (s[i] - s[i - 1]) * (h[i] - h[i - 1]);
}

static gboolean _wide_active(const dt_iop_filmoptics_params_t *p)
{
  return p->glow > 0.0f || p->veil > 0.0f;
}

static gboolean _lens_active(const dt_iop_filmoptics_params_t *p)
{
  return _wide_active(p) || p->aperture > 0.0f;
}

// the halation kernel's reach through the base, µm: the last entry of its profile
static float _ring_reach(const int ah)
{
  const float *const prof = _ring_profile[ah - 1];
  int last = FO_RING_N - 1;
  while(last > 0 && !(prof[last] > 0.0f)) last--;
  return (last + 1) * FO_RING_STEP_UM;
}

// the widest kernel computed at the roi's own scale, pixels, as a Gaussian's
// sigma (a third of its reach): the last bounce or the ring's tail with its
// proxy's block, the blur or the aperture halo's blue (the glow and the veil
// use the proxy)
static float _max_sigma_px(const dt_dev_pixelpipe_iop_t *piece, const float scale,
                           const dt_iop_filmoptics_params_t *p)
{
  const int ah = CLAMPS((int)p->antihalation, 0, 2);
  const float halo = !(p->halation > 0.0f) ? 0.0f
                     : ah == DT_FILMOPTICS_AH_STRONG ? FO_HALO_SIGMA_UM * sqrtf((float)FO_BOUNCES)
                     : (_ring_reach(ah) + 2.0f * FO_RING_FAR_UM) / 3.0f;
  const float aperture = p->aperture > 0.0f ? p->aperture * _loca[2] : 0.0f;
  return fmaxf(fmaxf(halo, p->blur), aperture) / _pitch_um(piece, scale, p);
}

int legacy_params(dt_iop_module_t *self,
                  const void *const old_params,
                  const int old_version,
                  void **new_params,
                  int32_t *new_params_size,
                  int *new_version)
{
  typedef struct dt_iop_filmoptics_params_v1_t
  {
    dt_iop_filmoptics_antihalation_t antihalation;
    int base;
    float halation;
    float boost;
    dt_iop_filmoptics_format_t format;
  } dt_iop_filmoptics_params_v1_t;

  typedef struct dt_iop_filmoptics_params_v2_t
  {
    dt_iop_filmoptics_antihalation_t antihalation;
    float halation;
    float boost;
    dt_iop_filmoptics_format_t format;
    float blur;
  } dt_iop_filmoptics_params_v2_t;

  // version 1 had a film base (still / cine) and no blur
  if(old_version == 1)
  {
    const dt_iop_filmoptics_params_v1_t *o = old_params;
    dt_iop_filmoptics_params_v2_t *n = calloc(1, sizeof(dt_iop_filmoptics_params_v2_t));
    n->antihalation = o->antihalation;
    n->halation = o->halation;
    n->boost = o->boost;
    n->format = o->format;
    n->blur = 0.0f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_filmoptics_params_v2_t);
    *new_version = 2;
    return 0;
  }
  typedef struct dt_iop_filmoptics_params_v3_t
  {
    dt_iop_filmoptics_antihalation_t antihalation;
    float halation;
    float boost;
    dt_iop_filmoptics_format_t format;
    float blur;
    float glow;
    dt_iop_filmoptics_glow_t shape;
    float radius;
    gboolean warm;
    float veil;
    float aperture;
  } dt_iop_filmoptics_params_v3_t;

  typedef struct dt_iop_filmoptics_params_v5_t
  {
    dt_iop_filmoptics_antihalation_t antihalation;
    float halation;
    float boost;
    dt_iop_filmoptics_format_t format;
    float blur;
    float glow;
    dt_iop_filmoptics_glow_t shape;
    float radius;
    gboolean warm;
    float veil;
    float aperture;
    gboolean lens_on, blur_on, halation_on;
    int preset_section;
  } dt_iop_filmoptics_params_v5_t;

  // version 5 had a warm switch (the mist's warmth is now its red's wider
  // radius) and a mist radius in % of the frame: now at 50 mm equivalent, the
  // XF 50's (75 mm) 1.5x taken out, so its edits keep their glow
  if(old_version == 5)
  {
    const dt_iop_filmoptics_params_v5_t *o = old_params;
    dt_iop_filmoptics_params_t *n = calloc(1, sizeof(dt_iop_filmoptics_params_t));
    n->antihalation = o->antihalation;
    n->halation = o->halation;
    n->boost = o->boost;
    n->format = o->format;
    n->blur = o->blur;
    n->glow = o->glow;
    n->shape = o->shape;
    n->radius = o->shape == DT_FILMOPTICS_GLOW_MIST ? o->radius / 1.5f : o->radius;
    n->veil = o->veil;
    n->aperture = o->aperture;
    n->lens_on = o->lens_on;
    n->blur_on = o->blur_on;
    n->halation_on = o->halation_on;
    n->preset_section = o->preset_section;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_filmoptics_params_t);
    *new_version = 6;
    return 0;
  }

  // versions 2 to 4 had no switches (4, the softness and halation of the
  // lens diffusion split, had them but no lens): the sections they rendered
  // come in on, a missing or unused lens off at the defaults' values
  if(old_version >= 2 && old_version <= 4)
  {
    const dt_iop_filmoptics_params_v2_t *o = old_params;
    dt_iop_filmoptics_params_v5_t *n = calloc(1, sizeof(dt_iop_filmoptics_params_v5_t));
    n->antihalation = o->antihalation;
    n->halation = o->halation;
    n->boost = o->boost;
    n->format = o->format;
    n->blur = o->blur;
    n->glow = 0.03f;
    n->shape = DT_FILMOPTICS_GLOW_MIST;
    n->radius = 2.0f;
    n->warm = TRUE;
    n->veil = 0.005f;
    n->aperture = 0.0f;
    n->blur_on = TRUE;
    n->halation_on = TRUE;
    if(old_version == 3)
    {
      const dt_iop_filmoptics_params_v3_t *o3 = old_params;
      if(o3->glow > 0.0f || o3->veil > 0.0f || o3->aperture > 0.0f)
      {
        n->glow = o3->glow;
        n->shape = o3->shape;
        n->radius = o3->radius;
        n->warm = o3->warm;
        n->veil = o3->veil;
        n->aperture = o3->aperture;
        n->lens_on = TRUE;
      }
    }
    else if(old_version == 4)
    {
      const gboolean *sw = (const gboolean *)((const char *)old_params + sizeof(dt_iop_filmoptics_params_v2_t));
      n->blur_on = sw[0];
      n->halation_on = sw[1];
    }
    *new_params = n;
    *new_params_size = sizeof(dt_iop_filmoptics_params_v5_t);
    *new_version = 5;
    return 0;
  }
  return 1;
}

static gboolean _active(const dt_iop_filmoptics_params_t *p)
{
  return p->halation > 0.0f || p->blur > 0.0f || _lens_active(p);
}

void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *roi_out,
                   dt_iop_roi_t *roi_in)
{
  *roi_in = *roi_out;
  const dt_iop_filmoptics_data_t *const d = piece->data;
  if(!_active(&d->p)) return;
  // the halo of light just outside the view reaches into it
  const int pad = (int)ceilf(3.0f * _max_sigma_px(piece, roi_in->scale, &d->p));
  const float scwidth = piece->buf_in.width * roi_in->scale;
  const float scheight = piece->buf_in.height * roi_in->scale;
  const int x = MAX(roi_out->x - pad, 0);
  const int y = MAX(roi_out->y - pad, 0);
  roi_in->x = x;
  roi_in->y = y;
  roi_in->width = MIN(roi_out->x + roi_out->width + pad, (int)(scwidth + .5f)) - x;
  roi_in->height = MIN(roi_out->y + roi_out->height + pad, (int)(scheight + .5f)) - y;
}

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  const dt_iop_filmoptics_data_t *const d = piece->data;
  // in + out + the lens, its blur, the source, a blur and the sum, plus the
  // Gaussian's buffers
  tiling->factor = 7.0f + (float)dt_gaussian_memory_use(roi_in->width, roi_in->height, 4)
                          / ((float)roi_in->width * roi_in->height * 4 * sizeof(float));
  tiling->maxbuf = 1.0f;
  // on the device: in + out + the lens and its source and halo; the blur in
  // place plus the Gaussian's two; halation's sum and single-channel planes
  tiling->factor_cl = 5.0f;
  tiling->overhead = _wide_active(&d->p) ? 6 * FO_PROXY * FO_PROXY * 4 * sizeof(float) : 0;
  tiling->overlap = _active(&d->p) ? (int)ceilf(3.0f * _max_sigma_px(piece, roi_in->scale, &d->p)) : 0;
  tiling->align = 1;
}

// mirrored index into 0..n-1 (any distance: the coarsest levels are a few
// pixels wide)
static inline int _mirror(int i, const int n)
{
  const int period = 2 * n;
  i %= period;
  if(i < 0) i += period;
  return i < n ? i : period - 1 - i;
}

// a Gaussian with mirrored edges, 4 channels, in place, of sigma4[c] pixels
// for channel c: a few pixels at most, one pyramid level's
static gboolean _blur_mirror(float *const restrict buf, const int w, const int h, const float *const sigma4)
{
  const float smax = fmaxf(fmaxf(sigma4[0], sigma4[1]), fmaxf(sigma4[2], sigma4[3]));
  const int r = MAX((int)ceilf(3.0f * smax), 1);
  float *const restrict k = dt_calloc_align_float((size_t)4 * (r + 1));
  float *const restrict tmp = dt_alloc_align_float((size_t)4 * w * h);
  if(!k || !tmp)
  {
    dt_free_align(k);
    dt_free_align(tmp);
    return FALSE;
  }
  for_four_channels(c)
  {
    const int rc = MAX((int)ceilf(3.0f * sigma4[c]), 1);
    float sum = 0.0f;
    for(int t = 0; t <= rc; t++)
    {
      k[4 * t + c] = expf(-0.5f * t * t / (sigma4[c] * sigma4[c]));
      sum += t ? 2.0f * k[4 * t + c] : k[4 * t + c];
    }
    for(int t = 0; t <= rc; t++) k[4 * t + c] /= sum;
  }

  DT_OMP_FOR()
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      dt_aligned_pixel_t acc = { 0.0f };
      for(int t = -r; t <= r; t++)
      {
        const float *const px = buf + 4 * ((size_t)j * w + _mirror(i + t, w));
        for_four_channels(c) acc[c] += k[4 * abs(t) + c] * px[c];
      }
      copy_pixel(tmp + 4 * ((size_t)j * w + i), acc);
    }
  DT_OMP_FOR()
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      dt_aligned_pixel_t acc = { 0.0f };
      for(int t = -r; t <= r; t++)
      {
        const float *const px = tmp + 4 * ((size_t)_mirror(j + t, h) * w + i);
        for_four_channels(c) acc[c] += k[4 * abs(t) + c] * px[c];
      }
      copy_pixel(buf + 4 * ((size_t)j * w + i), acc);
    }
  dt_free_align(k);
  dt_free_align(tmp);
  return TRUE;
}

// halation through the base, as convolution taps on two proxies of the
// image: the ring and what is inside it at about FO_RING_NEAR_UM a pixel, the
// tail at FO_RING_FAR_UM, the profile shared between them by a smoothstep
typedef struct _ring_level_t
{
  int f, pw, ph, n;  // the proxy's block (px of the roi), its size, the taps
  float *taps;       // n x { dx, dy, weight, 0 }
} _ring_level_t;

static float _ring_at(const float *const prof, const float r)
{
  const float x = r / FO_RING_STEP_UM - 0.5f;
  if(x <= 0.0f) return prof[0];
  const int i = (int)x;
  if(i >= FO_RING_N - 1) return 0.0f;
  return prof[i] + (x - i) * (prof[i + 1] - prof[i]);
}

static void _ring_free(_ring_level_t *lv)
{
  for(int l = 0; l < 2; l++)
  {
    dt_free_align(lv[l].taps);
    lv[l].taps = NULL;
  }
}

// both levels' taps for a roi of iw x ih at pitch µm a pixel, weights summing
// to 1 over both (the halo keeps the light's energy)
static gboolean _ring_levels(const int ah, const float pitch, const int iw, const int ih, _ring_level_t *lv)
{
  const float *const prof = _ring_profile[ah - 1];
  const float reach = _ring_reach(ah);
  lv[0].f = MAX(1, (int)(FO_RING_NEAR_UM / pitch + 0.5f));
  lv[1].f = MAX(lv[0].f, (int)(FO_RING_FAR_UM / pitch + 0.5f));
  double total = 0.0;
  for(int l = 0; l < 2; l++)
  {
    _ring_level_t *const L = lv + l;
    const float pp = L->f * pitch;
    const float outer = l == 0 ? FO_RING_SPLIT_HI : reach;
    const int R = MAX(1, (int)ceilf(outer / pp));
    L->pw = (iw + L->f - 1) / L->f;
    L->ph = (ih + L->f - 1) / L->f;
    L->n = 0;
    L->taps = dt_alloc_align_float((size_t)4 * (2 * R + 1) * (2 * R + 1));
    if(!L->taps)
    {
      _ring_free(lv);
      return FALSE;
    }
    for(int dy = -R; dy <= R; dy++)
      for(int dx = -R; dx <= R; dx++)
      {
        // the centre tap at a quarter of its pixel: the profile's mean over
        // its disc, near enough
        const float r = (dx || dy) ? hypotf(dx, dy) * pp : 0.25f * pp;
        if(r > outer) continue;
        const float t = CLAMPS((r - FO_RING_SPLIT_LO) / (FO_RING_SPLIT_HI - FO_RING_SPLIT_LO), 0.0f, 1.0f);
        const float inner = 1.0f - t * t * (3.0f - 2.0f * t);
        const float w = _ring_at(prof, r) * (l == 0 ? inner : 1.0f - inner) * pp * pp;
        if(!(w > 0.0f)) continue;
        float *const tap = L->taps + 4 * L->n++;
        tap[0] = dx;
        tap[1] = dy;
        tap[2] = w;
        tap[3] = 0.0f;
        total += w;
      }
  }
  // a frame of a few pixels has no tap within reach but the centre's
  if(!(total > 0.0))
  {
    lv[0].n = 1;
    lv[0].taps[0] = lv[0].taps[1] = lv[0].taps[3] = 0.0f;
    lv[0].taps[2] = 1.0f;
    lv[1].n = 0;
    total = 1.0;
  }
  for(int l = 0; l < 2; l++)
    for(int k = 0; k < lv[l].n; k++) lv[l].taps[4 * k + 2] /= (float)total;
  return TRUE;
}

// the f x f blocks' means of src (iw x ih, 4 channels) in proxy (pw x ph)
static void _shrink(const float *const restrict src, const int iw, const int ih, const int f,
                    float *const restrict proxy, const int pw, const int ph)
{
  DT_OMP_FOR(collapse(2))
  for(int j = 0; j < ph; j++)
    for(int i = 0; i < pw; i++)
    {
      dt_aligned_pixel_t acc = { 0.0f };
      const int y1 = MIN((j + 1) * f, ih), x1 = MIN((i + 1) * f, iw);
      for(int y = j * f; y < y1; y++)
        for(int x = i * f; x < x1; x++)
          for_four_channels(c) acc[c] += src[4 * ((size_t)y * iw + x) + c];
      const float norm = 1.0f / ((y1 - j * f) * (x1 - i * f));
      for_four_channels(c) proxy[4 * ((size_t)j * pw + i) + c] = acc[c] * norm;
    }
}

// halo += the proxy (pw x ph, f px a pixel) back at iw x ih, bilinear
static void _expand_add(const float *const restrict proxy, const int pw, const int ph, const int f,
                        float *const restrict halo, const int iw, const int ih)
{
  DT_OMP_FOR(collapse(2))
  for(int j = 0; j < ih; j++)
    for(int i = 0; i < iw; i++)
    {
      const float x = CLAMPS((i + 0.5f) / f - 0.5f, 0.0f, pw - 1.0f);
      const float y = CLAMPS((j + 0.5f) / f - 0.5f, 0.0f, ph - 1.0f);
      const int x0 = MIN((int)x, pw - 1), y0 = MIN((int)y, ph - 1);
      const int x1 = MIN(x0 + 1, pw - 1), y1 = MIN(y0 + 1, ph - 1);
      const float tx = x - x0, ty = y - y0;
      const float *const a = proxy + 4 * ((size_t)y0 * pw + x0), *const b = proxy + 4 * ((size_t)y0 * pw + x1);
      const float *const c0 = proxy + 4 * ((size_t)y1 * pw + x0), *const d = proxy + 4 * ((size_t)y1 * pw + x1);
      float *const o = halo + 4 * ((size_t)j * iw + i);
      for_four_channels(c)
        o[c] += (1.0f - ty) * ((1.0f - tx) * a[c] + tx * b[c]) + ty * ((1.0f - tx) * c0[c] + tx * d[c]);
    }
}

// halo = the kernel through the base * src, 4 channels, roi iw x ih
static gboolean _ring_halo(const float *const restrict src, const int iw, const int ih,
                           const _ring_level_t *const lv, float *const restrict halo)
{
  gboolean ok = TRUE;
  for(int l = 0; l < 2 && ok; l++)
  {
    const _ring_level_t L = lv[l];
    float *const restrict proxy = dt_alloc_align_float((size_t)4 * L.pw * L.ph);
    float *const restrict spread = dt_alloc_align_float((size_t)4 * L.pw * L.ph);
    ok = proxy && spread;
    if(ok)
    {
      _shrink(src, iw, ih, L.f, proxy, L.pw, L.ph);
      // the taps, edges clamped
      DT_OMP_FOR(collapse(2))
      for(int j = 0; j < L.ph; j++)
        for(int i = 0; i < L.pw; i++)
        {
          dt_aligned_pixel_t acc = { 0.0f };
          for(int k = 0; k < L.n; k++)
          {
            const float *const tap = L.taps + 4 * k;
            const int x = CLAMPS(i + (int)tap[0], 0, L.pw - 1), y = CLAMPS(j + (int)tap[1], 0, L.ph - 1);
            const float *const px = proxy + 4 * ((size_t)y * L.pw + x);
            for_four_channels(c) acc[c] += tap[2] * px[c];
          }
          copy_pixel(spread + 4 * ((size_t)j * L.pw + i), acc);
        }
      _expand_add(spread, L.pw, L.ph, L.f, halo, iw, ih);
    }
    dt_free_align(proxy);
    dt_free_align(spread);
  }
  return ok;
}

// the strong layer's bounces on a proxy of f x f blocks once the first is
// FO_HALO_PROXY_SIGMA px there (1: at full size). Each Gaussian is narrowed
// by what the blocks (variance (f^2 - 1) / 12) and the bilinear way back
// (f^2 / 6) add, so the spread is the full size one's
static inline int _bounce_proxy(const float sigma_px)
{
  return MAX(1, (int)(sigma_px / FO_HALO_PROXY_SIGMA));
}

static inline float _bounce_sigma(const float sigma_px, const int f)
{
  if(f == 1) return sigma_px;
  const float v = sigma_px * sigma_px - (f * f - 1) / 12.0f - f * f / 6.0f;
  return fmaxf(sqrtf(fmaxf(v, 0.0f)) / f, FO_MIN_SIGMA);
}

// the aperture halo, lensed += keep h [G(sigma_c) * S - E], direct and
// separable with a kernel per channel (the longitudinal colour), edges
// clamped: dt_gaussian's recursive filter has an exponential tail (5x the
// light at 3 sigma), too much for a halo of a few pixels
static inline int _halo_radius(const float *const sigma)
{
  return MAX((int)ceilf(3.0f * fmaxf(sigma[0], fmaxf(sigma[1], sigma[2]))), 1);
}

// the aperture halo's taps, 4 channels x (r + 1), zeroed beforehand
static void _halo_taps(const float *const sigma, const int r, float *const k)
{
  for(int c = 0; c < 3; c++)
  {
    float sum = 0.0f;
    for(int t = 0; t <= r; t++)
    {
      k[4 * t + c] = t <= (int)ceilf(3.0f * sigma[c]) ? expf(-0.5f * t * t / (sigma[c] * sigma[c])) : 0.0f;
      sum += t ? 2.0f * k[4 * t + c] : k[4 * t + c];
    }
    for(int t = 0; t <= r; t++) k[4 * t + c] /= sum;
  }
}

static gboolean _halo_direct(const float *const restrict S, const float *const restrict in,
                             float *const restrict lensed, const int w, const int h,
                             const float *const sigma, const float share, const _clip_t *const cl,
                             const float gain)
{
  const int r = _halo_radius(sigma);
  float *const restrict k = dt_calloc_align_float((size_t)4 * (r + 1));
  float *const restrict tmp = dt_alloc_align_float((size_t)4 * w * h);
  if(!k || !tmp)
  {
    dt_free_align(k);
    dt_free_align(tmp);
    return FALSE;
  }
  _halo_taps(sigma, r, k);
  DT_OMP_FOR()
  for(int j = 0; j < h; j++)
  {
    const float *const row = S + (size_t)4 * j * w;
    for(int i = 0; i < w; i++)
    {
      dt_aligned_pixel_t acc;
      for_four_channels(c) acc[c] = k[c] * row[4 * i + c];
      for(int t = 1; t <= r; t++)
      {
        const float *const a = row + 4 * MAX(i - t, 0), *const b = row + 4 * MIN(i + t, w - 1);
        for_four_channels(c) acc[c] += k[4 * t + c] * (a[c] + b[c]);
      }
      copy_pixel(tmp + 4 * ((size_t)j * w + i), acc);
    }
  }
  DT_OMP_FOR()
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      dt_aligned_pixel_t acc;
      for_four_channels(c) acc[c] = k[c] * tmp[4 * ((size_t)j * w + i) + c];
      for(int t = 1; t <= r; t++)
      {
        const float *const a = tmp + 4 * ((size_t)MAX(j - t, 0) * w + i);
        const float *const b = tmp + 4 * ((size_t)MIN(j + t, h - 1) * w + i);
        for_four_channels(c) acc[c] += k[4 * t + c] * (a[c] + b[c]);
      }
      // the light a pixel receives over its own boost: a flat field, boosted
      // or not, stays as it is
      const size_t q = 4 * ((size_t)j * w + i);
      const float cv = _clipped(in + q, cl);
      const float keep = share * (1.0f - cv), inv = 1.0f / (1.0f + gain * cv);
      for(int c = 0; c < 3; c++) lensed[q + c] += keep * (acc[c] * inv - in[q + c]);
    }
  dt_free_align(k);
  dt_free_align(tmp);
  return TRUE;
}

// area means of in (w x h, 4 channels) over out's coarser grid (ow x oh),
// any ratio: each output pixel averages the part of the input it covers, so
// every level's edges are the frame's
static gboolean _resample_box(const float *const restrict in, const int w, const int h,
                              float *const restrict out, const int ow, const int oh)
{
  float *const restrict tmp = dt_alloc_align_float((size_t)4 * ow * h);
  if(!tmp) return FALSE;
  const float rx = (float)w / ow, ry = (float)h / oh;
  DT_OMP_FOR()
  for(int j = 0; j < h; j++)
    for(int i = 0; i < ow; i++)
    {
      const float a = i * rx, b = (i + 1) * rx;
      dt_aligned_pixel_t acc = { 0.0f };
      for(int x = (int)a; x < MIN((int)ceilf(b), w); x++)
      {
        const float wt = fminf(b, x + 1.0f) - fmaxf(a, (float)x);
        for_four_channels(c) acc[c] += wt * in[4 * ((size_t)j * w + x) + c];
      }
      for_four_channels(c) tmp[4 * ((size_t)j * ow + i) + c] = acc[c] / rx;
    }
  DT_OMP_FOR()
  for(int j = 0; j < oh; j++)
    for(int i = 0; i < ow; i++)
    {
      const float a = j * ry, b = (j + 1) * ry;
      dt_aligned_pixel_t acc = { 0.0f };
      for(int y = (int)a; y < MIN((int)ceilf(b), h); y++)
      {
        const float wt = fminf(b, y + 1.0f) - fmaxf(a, (float)y);
        for_four_channels(c) acc[c] += wt * tmp[4 * ((size_t)y * ow + i) + c];
      }
      for_four_channels(c) out[4 * ((size_t)j * ow + i) + c] = acc[c] / ry;
    }
  dt_free_align(tmp);
  return TRUE;
}

// adds weight x the level (lw x lh, the same frame as acc) to acc (w x h),
// bilinearly
static void _upsample_add(const float *const restrict lv, const int lw, const int lh,
                          float *const restrict acc, const int w, const int h, const float weight)
{
  const float sx = (float)lw / w, sy = (float)lh / h;
  DT_OMP_FOR()
  for(int j = 0; j < h; j++)
  {
    const float fy = CLAMPS((j + 0.5f) * sy - 0.5f, 0.0f, (float)(lh - 1));
    const int y0 = (int)fy, y1 = MIN(y0 + 1, lh - 1);
    const float ty = fy - y0;
    for(int i = 0; i < w; i++)
    {
      const float fx = CLAMPS((i + 0.5f) * sx - 0.5f, 0.0f, (float)(lw - 1));
      const int x0 = (int)fx, x1 = MIN(x0 + 1, lw - 1);
      const float tx = fx - x0;
      const float *const a = lv + 4 * ((size_t)y0 * lw + x0), *const b = lv + 4 * ((size_t)y0 * lw + x1);
      const float *const c = lv + 4 * ((size_t)y1 * lw + x0), *const e = lv + 4 * ((size_t)y1 * lw + x1);
      float *const o = acc + 4 * ((size_t)j * w + i);
      for_four_channels(ch)
        o[ch] += weight * ((1.0f - ty) * ((1.0f - tx) * a[ch] + tx * b[ch])
                           + ty * ((1.0f - tx) * c[ch] + tx * e[ch]));
    }
  }
}

// the proxy's size (level 0): at most FO_PROXY px
static void _wide_proxy_size(const int iw, const int ih, int *const w0, int *const h0)
{
  const float ds = fmaxf(1.0f, (float)MAX(iw, ih) / FO_PROXY);
  *w0 = MAX((int)roundf(iw / ds), 1);
  *h0 = MAX((int)roundf(ih / ds), 1);
}

// _wide_build from its proxy lv0 (the roi's light by area means, w0 x h0 as
// _wide_proxy_size gives), which it takes over: freed, or wd's buffer
static gboolean _wide_from_proxy(float *const restrict lv0, const int iw, const int ih,
                                 const float diag, const float fx, const float fy,
                                 const float fw, const float fh,
                                 const dt_iop_filmoptics_params_t *const p, _wide_t *const wd)
{
  // levels of about half the proxy's size each, down to FO_MIN_LEVEL px on
  // the short side (the veil's tail is off by tens of % on a 6 x 4 level)
  float *lv[FO_LEVELS] = { NULL };
  int lw[FO_LEVELS], lh[FO_LEVELS];
  _wide_proxy_size(iw, ih, &lw[0], &lh[0]);
  int levels = 1;
  for(; levels < FO_LEVELS; levels++)
  {
    lw[levels] = MAX((int)roundf(lw[0] / (float)(1 << levels)), 1);
    lh[levels] = MAX((int)roundf(lh[0] / (float)(1 << levels)), 1);
    if(MIN(lw[levels], lh[levels]) < FO_MIN_LEVEL) break;
  }
  // a level's pixel in proxy pixels, and the proxy's in roi pixels
  float step[FO_LEVELS];
  for(int l = 0; l < levels; l++) step[l] = sqrtf((float)lw[0] / lw[l] * (float)lh[0] / lh[l]);
  const float pstep = sqrtf((float)iw / lw[0] * (float)ih / lh[0]);
  const size_t n0 = (size_t)lw[0] * lh[0];
  lv[0] = lv0;
  float *const glow = p->glow > 0.0f ? dt_calloc_align_float(4 * n0) : NULL;
  float *const veil = p->veil > 0.0f ? dt_calloc_align_float(4 * n0) : NULL;
  float *tmp = NULL;
  gboolean ok = lv[0] && (p->glow <= 0.0f || glow) && (p->veil <= 0.0f || veil);

  // the terms: the glow's Gaussians, then the veil's, in proxy pixels; the
  // mist's per channel (its colour)
  float sig[FO_GLOW_TERMS + 1], wt[FO_GLOW_TERMS + 1];
  float *dst[FO_GLOW_TERMS + 1];
  int terms = 0;
  const int shape = CLAMPS((int)p->shape, 0, 1);
  const gboolean mist = shape == DT_FILMOPTICS_GLOW_MIST;
  if(glow)
  {
    float wsum = 0.0f;
    for(int t = 0; t < FO_GLOW_TERMS; t++) wsum += _glow_weight[shape][t];
    const float scale = 0.01f * p->radius / _glow_median[shape] * diag / pstep;
    for(int t = 0; t < FO_GLOW_TERMS; t++)
      if(_glow_weight[shape][t] > 0.0f)
      {
        sig[terms] = _glow_sigma[shape][t] * scale;
        wt[terms] = _glow_weight[shape][t] / wsum;
        dst[terms++] = glow;
      }
  }
  const int glow_terms = terms;
  if(veil)
  {
    sig[terms] = FO_VEIL_SIGMA * diag / pstep;
    wt[terms] = 1.0f;
    dst[terms++] = veil;
  }

  // each on the coarsest level that still resolves it. A level's area means
  // and its bilinear sampling add about a quarter pixel^2 (1/12 + 1/6),
  // taken off the Gaussian
  for(int t = 0; t < terms && ok; t++)
  {
    const float var = sig[t] * sig[t] - (pstep > 1.0f ? 0.25f : 0.0f);
    int k = 0;
    while(k + 1 < levels && var / (step[k + 1] * step[k + 1]) - 0.25f >= FO_LEVEL_SIGMA * FO_LEVEL_SIGMA) k++;
    if(k && !lv[k])
    {
      lv[k] = dt_alloc_align_float((size_t)4 * lw[k] * lh[k]);
      ok = lv[k] && _resample_box(lv[0], lw[0], lh[0], lv[k], lw[k], lh[k]);
      if(!ok) break;
    }
    float sk[4];
    for_four_channels(c)
    {
      const float m = (mist && t < glow_terms && c < 3) ? _mist_colour[c] : 1.0f;
      const float vc = sig[t] * m * sig[t] * m - (pstep > 1.0f ? 0.25f : 0.0f);
      sk[c] = sqrtf(fmaxf(vc / (step[k] * step[k]) - (k ? 0.25f : 0.0f), 0.0625f));
    }
    const size_t nk = (size_t)lw[k] * lh[k];
    dt_free_align(tmp);
    tmp = dt_alloc_align_float(4 * nk);
    ok = tmp && _blur_mirror(memcpy(tmp, lv[k], sizeof(float) * 4 * nk), lw[k], lh[k], sk);
    if(ok) _upsample_add(tmp, lw[k], lh[k], dst[t], lw[0], lh[0], wt[t]);
  }

  if(ok)
  {
    // f K * S + v M(S)
    const dt_aligned_pixel_t f = { p->glow, p->glow, p->glow, 0.0f };
    const float v = p->veil;
    DT_OMP_FOR()
    for(size_t k = 0; k < n0; k++)
      for_four_channels(c)
        lv[0][4 * k + c] = (glow ? f[c] * glow[4 * k + c] : 0.0f) + (veil ? v * veil[4 * k + c] : 0.0f);
    wd->buf = lv[0];
    wd->w = lw[0];
    wd->h = lh[0];
    wd->x0 = fx / fw;
    wd->y0 = fy / fh;
    wd->dx = (float)iw / lw[0] / fw;
    wd->dy = (float)ih / lh[0] / fh;
    lv[0] = NULL;
  }
  for(int l = 0; l < FO_LEVELS; l++) dt_free_align(lv[l]);
  dt_free_align(glow);
  dt_free_align(veil);
  dt_free_align(tmp);
  return ok;
}

// the glow and the veil of the light S (iw x ih, the roi) on a proxy of it.
// diag is the sensor's diagonal at the roi's scale, px (_frame_diag_px);
// (fx, fy) the roi's origin and (fw, fh) the frame's size at that scale
static gboolean _wide_build(const float *const restrict S, const int iw, const int ih,
                            const float diag, const float fx, const float fy,
                            const float fw, const float fh,
                            const dt_iop_filmoptics_params_t *const p, _wide_t *const wd)
{
  int w0, h0;
  _wide_proxy_size(iw, ih, &w0, &h0);
  float *const lv0 = dt_alloc_align_float((size_t)4 * w0 * h0);
  if(!lv0 || !_resample_box(S, iw, ih, lv0, w0, h0))
  {
    dt_free_align(lv0);
    return FALSE;
  }
  return _wide_from_proxy(lv0, iw, ih, diag, fx, fy, fw, fh, p, wd);
}

// a zoomed-in view sees a part of the frame: the preview's proxy in wd, if
// it has one. When the whole image is in view there is nothing to borrow.
static void _wide_borrow(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece,
                         const dt_iop_roi_t *const roi_in, const float fw, const float fh,
                         _wide_t *const wd)
{
  dt_iop_filmoptics_gui_data_t *const g = self->gui_data;
  const gboolean gui = self->dev->gui_attached && g;
  const gboolean hq = darktable.develop->late_scaling.enabled;
  const gboolean whole = roi_in->x <= 0 && roi_in->y <= 0
                         && roi_in->width >= (int)fw - 1 && roi_in->height >= (int)fh - 1;
  if(!gui || !dt_pipe_is_canvas(piece->pipe) || hq || whole) return;
  // the preview may still be busy, or not have run yet: this render takes its
  // last proxy (or, without one, builds its own from the view), and the view is
  // redrawn with the preview's once it finishes
  const dt_hash_t now = _preview_sync_hash(self->dev, piece->pipe, self->iop_order);
  dt_iop_gui_enter_critical_section(self);
  const gboolean current = g->hash == now;
  if(!current) g->resync = TRUE;
  dt_print_pipe(DT_DEBUG_PIPE, current ? "glow proxy: the preview's" : "glow proxy: not current, redraw after the preview",
                piece->pipe, self, DT_DEVICE_NONE, roi_in, NULL);
  if(g->wide.buf)
  {
    *wd = g->wide;
    wd->buf = dt_alloc_align_float((size_t)4 * g->wide.w * g->wide.h);
    if(wd->buf) memcpy(wd->buf, g->wide.buf, sizeof(float) * 4 * g->wide.w * g->wide.h);
  }
  dt_iop_gui_leave_critical_section(self);
}

// the preview pipe keeps a copy of its proxy for the zoomed-in views, with
// the history it was made from (_preview_sync_hash when it started)
static void _wide_share(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece, const _wide_t *const wd,
                        const dt_hash_t hash)
{
  dt_iop_filmoptics_gui_data_t *const g = self->gui_data;
  if(!self->dev->gui_attached || !g || !dt_pipe_is_preview(piece->pipe)) return;
  dt_iop_gui_enter_critical_section(self);
  dt_free_align(g->wide.buf);
  g->wide = *wd;
  g->wide.buf = dt_alloc_align_float((size_t)4 * wd->w * wd->h);
  if(g->wide.buf) memcpy(g->wide.buf, wd->buf, sizeof(float) * 4 * wd->w * wd->h);
  g->hash = hash;
  dt_iop_gui_leave_critical_section(self);
}

// the proxy at the frame position (u, v) (fractions of the frame), bilinear
static inline void _wide_at(const _wide_t *const wd, const float u, const float v, float *const out)
{
  const float fx = CLAMPS((u - wd->x0) / wd->dx - 0.5f, 0.0f, (float)(wd->w - 1));
  const float fy = CLAMPS((v - wd->y0) / wd->dy - 0.5f, 0.0f, (float)(wd->h - 1));
  const int x0 = (int)fx, x1 = MIN(x0 + 1, wd->w - 1), y0 = (int)fy, y1 = MIN(y0 + 1, wd->h - 1);
  const float tx = fx - x0, ty = fy - y0;
  const float *const a = wd->buf + 4 * ((size_t)y0 * wd->w + x0), *const b = wd->buf + 4 * ((size_t)y0 * wd->w + x1);
  const float *const c = wd->buf + 4 * ((size_t)y1 * wd->w + x0), *const e = wd->buf + 4 * ((size_t)y1 * wd->w + x1);
  for(int ch = 0; ch < 3; ch++)
    out[ch] = (1.0f - ty) * ((1.0f - tx) * a[ch] + tx * b[ch]) + ty * ((1.0f - tx) * c[ch] + tx * e[ch]);
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  if(!dt_iop_have_required_input_format(4, self, piece->colors,
                                        ivoid, ovoid, roi_in, roi_out))
    return;
  // the history this render is made from, for the preview's proxy
  const dt_hash_t sync = dt_pipe_is_preview(piece->pipe)
                         ? _preview_sync_hash(self->dev, piece->pipe, self->iop_order) : DT_INVALID_HASH;

  const dt_iop_filmoptics_data_t *const d = piece->data;
  const dt_iop_filmoptics_params_t *const p = &d->p;
  const float *const restrict in = DT_IS_ALIGNED((const float *const)ivoid);
  float *const restrict out = DT_IS_ALIGNED((float *const)ovoid);
  const int iw = roi_in->width, ih = roi_in->height;
  const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;
  const size_t ow = roi_out->width, oh = roi_out->height;

  const int ah = CLAMPS((int)p->antihalation, 0, 2);
  const dt_aligned_pixel_t a = { p->halation * _leak[ah][0], p->halation * _leak[ah][1],
                                 p->halation * _leak[ah][2], 0.0f };
  if(!_active(p) || iw < 1 || ih < 1)
  {
    dt_iop_copy_image_roi(out, in, 4, roi_in, roi_out);
    return;
  }
  _stage_timer_t st;
  _stage_start(&st, -1);

  const size_t n = (size_t)iw * ih;
  const float pitch = _pitch_um(piece, roi_in->scale, p);
  const float sigma_b = p->blur / pitch;
  const gboolean lens = _lens_active(p);
  const gboolean wide_on = _wide_active(p);
  _clip_t clip;
  _clip_init(piece, &clip);
  const gboolean blur = sigma_b >= 0.25f;
  const gboolean halation = p->halation > 0.0f;
  const float gain = exp2f(p->boost) - 1.0f;
  float *const lensed = lens ? dt_alloc_align_float(4 * n) : NULL;
  float *const soft = blur ? dt_alloc_align_float(4 * n) : NULL;
  float *const src = halation || lens ? dt_alloc_align_float(4 * n) : NULL;
  float *const tmp = halation ? dt_alloc_align_float(4 * n) : NULL;
  float *const halo = halation ? dt_calloc_align_float(4 * n) : NULL;
  const float range = 1.0e9f;
  const dt_aligned_pixel_t maxv = { range, range, range, range };
  const dt_aligned_pixel_t minv = { -range, -range, -range, -range };
  gboolean ok = (!lens || (lensed && src)) && (!blur || soft) && (!halation || (src && tmp && halo));

  // the lens: the glow and the veil from the proxy, the aperture halo here
  if(ok && lens)
  {
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++)
    {
      const float s = 1.0f + gain * _clipped(in + 4 * k, &clip);
      for(int c = 0; c < 4; c++) src[4 * k + c] = in[4 * k + c] * s;
    }

    _wide_t wide = { NULL, 0, 0, 0.0f, 0.0f, 0.0f, 0.0f };
    const float fw = piece->buf_in.width * roi_in->scale, fh = piece->buf_in.height * roi_in->scale;
    if(wide_on)
    {
      _wide_borrow(self, piece, roi_in, fw, fh, &wide);
      if(!wide.buf)
        ok = _wide_build(src, iw, ih, _frame_diag_px(piece, roi_in->scale), roi_in->x, roi_in->y, fw, fh, p,
                         &wide);
      if(ok) _wide_share(self, piece, &wide, sync);
      _stage_mark(&st, "wide");
    }

    // E + keep [f_c K * S + v M(S) - (f_c + v) E]: the core keeps the rest
    if(ok)
    {
      const dt_aligned_pixel_t f = { p->glow, p->glow, p->glow, 0.0f };
      const float v = p->veil;
      const _wide_t wd = wide;
      DT_OMP_FOR(collapse(2))
      for(int j = 0; j < ih; j++)
        for(int i = 0; i < iw; i++)
        {
          const size_t k = 4 * ((size_t)j * iw + i);
          const float cv = _clipped(in + k, &clip);
          const float keep = 1.0f - cv, inv = 1.0f / (1.0f + gain * cv);
          dt_aligned_pixel_t w = { 0.0f };
          if(wd.buf) _wide_at(&wd, (roi_in->x + i + 0.5f) / fw, (roi_in->y + j + 0.5f) / fh, w);
          for(int c = 0; c < 3; c++)
            lensed[k + c] = in[k + c] + keep * (w[c] * inv - (f[c] + v) * in[k + c]);
          lensed[k + 3] = in[k + 3];
        }
    }
    dt_free_align(wide.buf);

    // the aperture halo, h [G(sigma_c) * S - E], a width per channel for
    // the longitudinal colour; recursive (one channel at a time) only when
    // zoomed in far
    const float h = _halo_share(p->aperture);
    if(ok && h > 0.0f)
    {
      float sig[3];
      for(int c = 0; c < 3; c++) sig[c] = fmaxf(p->aperture * _loca[c] / pitch, FO_MIN_SIGMA);
      if(sig[2] <= FO_DIRECT_SIGMA)
        ok = _halo_direct(src, in, lensed, iw, ih, sig, h, &clip, gain);
      else
      {
        float *const plane = dt_alloc_align_float(n);
        float *const blurred = dt_alloc_align_float(n);
        ok = plane && blurred;
        for(int c = 0; c < 3 && ok; c++)
        {
          DT_OMP_FOR()
          for(size_t k = 0; k < n; k++) plane[k] = src[4 * k + c];
          dt_gaussian_t *gs = dt_gaussian_init(iw, ih, 1, maxv, minv, sig[c], 0);
          ok = gs != NULL;
          if(!ok) break;
          dt_gaussian_blur(gs, plane, blurred);
          dt_gaussian_free(gs);
          DT_OMP_FOR()
          for(size_t k = 0; k < n; k++)
          {
            const float cv = _clipped(in + 4 * k, &clip);
            lensed[4 * k + c] += (1.0f - cv) * h * (blurred[k] / (1.0f + gain * cv) - in[4 * k + c]);
          }
        }
        dt_free_align(plane);
        dt_free_align(blurred);
      }
    }
    _stage_mark(&st, "lens");
  }
  const float *const restrict e0 = lens ? lensed : in;

  // the blur, on the linear light
  if(ok && blur)
  {
    dt_gaussian_t *g = dt_gaussian_init(iw, ih, 4, maxv, minv, sigma_b, 0);
    ok = g != NULL;
    if(ok)
    {
      dt_gaussian_blur_4c(g, e0, soft);
      dt_gaussian_free(g);
    }
    _stage_mark(&st, "blur");
  }
  const float *const restrict e = blur ? soft : e0;

  if(ok && halation)
  {
    // the light the film would have seen: the clipped light sources boosted
    // (clipping judged on the input, before the lens and the blur spread it)
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++)
    {
      const float s = 1.0f + gain * _clipped(in + 4 * k, &clip);
      for(int c = 0; c < 4; c++) src[4 * k + c] = e[4 * k + c] * s;
    }

    // through the base (weak or no anti-halation layer): the ring
    if(ah != DT_FILMOPTICS_AH_STRONG)
    {
      _ring_level_t lv[2] = { { 0 } };
      ok = _ring_levels(ah, pitch, iw, ih, lv) && _ring_halo(src, iw, ih, lv, halo);
      _ring_free(lv);
    }

    // the bounces: Gaussians of sigma_h sqrt(k), weights halving, on a
    // proxy once they are wide enough (_bounce_proxy)
    const float sigma_h = FO_HALO_SIGMA_UM / pitch;
    float wsum = 0.0f;
    for(int b = 0; b < FO_BOUNCES; b++) wsum += exp2f(-b);
    const int f = _bounce_proxy(sigma_h);
    const int pw = (iw + f - 1) / f, ph = (ih + f - 1) / f;
    float *const proxy = f > 1 && ah == DT_FILMOPTICS_AH_STRONG ? dt_alloc_align_float((size_t)4 * pw * ph) : NULL;
    if(f > 1 && ah == DT_FILMOPTICS_AH_STRONG)
    {
      ok = proxy != NULL;
      if(ok) _shrink(src, iw, ih, f, proxy, pw, ph);
    }
    for(int b = 0; b < FO_BOUNCES && ok && ah == DT_FILMOPTICS_AH_STRONG; b++)
    {
      const float w = exp2f(-b) / wsum;
      const float sigma = _bounce_sigma(fmaxf(sigma_h * sqrtf((float)(b + 1)), FO_MIN_SIGMA), f);
      dt_gaussian_t *g = dt_gaussian_init(f > 1 ? pw : iw, f > 1 ? ph : ih, 4, maxv, minv, sigma, 0);
      ok = g != NULL;
      if(!ok) break;
      dt_gaussian_blur_4c(g, f > 1 ? proxy : src, tmp);
      dt_gaussian_free(g);
      if(f > 1)
      {
        DT_OMP_FOR()
        for(size_t k = 0; k < (size_t)4 * pw * ph; k++) tmp[k] *= w;
        _expand_add(tmp, pw, ph, f, halo, iw, ih);
      }
      else
      {
        DT_OMP_FOR()
        for(size_t k = 0; k < 4 * n; k++) halo[k] += w * tmp[k];
      }
    }
    dt_free_align(proxy);
    _stage_mark(&st, "halation");
  }

  if(ok)
  {
    DT_OMP_FOR(collapse(2))
    for(size_t j = 0; j < oh; j++)
      for(size_t i = 0; i < ow; i++)
      {
        const size_t ki = 4 * ((j + oy) * iw + (i + ox));
        float *const po = out + 4 * (j * ow + i);
        const float cv = halation ? _clipped(in + ki, &clip) : 0.0f;
        const float keep = 1.0f - cv, inv = 1.0f / (1.0f + gain * cv);
        for(int c = 0; c < 3; c++)
          po[c] = halation ? (e[ki + c] + keep * a[c] * halo[ki + c] * inv) / (1.0f + keep * a[c]) : e[ki + c];
        po[3] = in[ki + 3];
      }
    _stage_mark(&st, "final");
    _stage_end(&st, piece);
  }
  else
  {
    dt_control_log(_("film optics failed to allocate memory, check your RAM settings"));
    dt_iop_copy_image_roi(out, in, 4, roi_in, roi_out);
  }
  dt_free_align(lensed);
  dt_free_align(soft);
  dt_free_align(src);
  dt_free_align(tmp);
  dt_free_align(halo);
}

#ifdef HAVE_OPENCL
// a 4-channel Gaussian of sigma px from src to dst, recursive as on the CPU
static cl_int _gauss_cl(const int devid, cl_mem src, cl_mem dst, const int w, const int h,
                        const int ch, const float sigma)
{
  const float range = 1.0e9f;
  const dt_aligned_pixel_t maxv = { range, range, range, range };
  const dt_aligned_pixel_t minv = { -range, -range, -range, -range };
  dt_gaussian_cl_t *g = dt_gaussian_init_cl(devid, w, h, ch, maxv, minv, sigma, 0);
  if(!g) return DT_OPENCL_PROCESS_CL;
  const cl_int err = dt_gaussian_blur_cl(g, src, dst);
  dt_gaussian_free_cl(g);
  return err;
}

// _wide_build on the light src (iw x ih) of the device: its proxy here, the
// rest on the host
static cl_int _wide_build_cl(const dt_iop_filmoptics_global_data_t *const gd, const int devid,
                             cl_mem src, const int iw, const int ih,
                             const float diag, const float fx, const float fy,
                             const float fw, const float fh,
                             const dt_iop_filmoptics_params_t *const p, _wide_t *const wd)
{
  int w0, h0;
  _wide_proxy_size(iw, ih, &w0, &h0);
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  float *lv0 = dt_alloc_align_float((size_t)4 * w0 * h0);
  cl_mem tmp = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * w0 * ih);
  cl_mem proxy = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * w0 * h0);
  if(lv0 && tmp && proxy)
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_box_h, w0, ih,
                                           CLARG(src), CLARG(tmp), CLARG(iw), CLARG(ih), CLARG(w0));
  if(err == CL_SUCCESS)
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_box_v, w0, h0,
                                           CLARG(tmp), CLARG(proxy), CLARG(w0), CLARG(ih), CLARG(h0));
  if(err == CL_SUCCESS)
    err = dt_opencl_read_buffer_from_device(devid, lv0, proxy, 0, sizeof(float) * 4 * w0 * h0, TRUE);
  dt_opencl_release_mem_object(tmp);
  dt_opencl_release_mem_object(proxy);
  if(err != CL_SUCCESS)
  {
    dt_free_align(lv0);
    return err;
  }
  return _wide_from_proxy(lv0, iw, ih, diag, fx, fy, fw, fh, p, wd) ? CL_SUCCESS : DT_OPENCL_SYSMEM_ALLOCATION;
}

int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  const dt_iop_filmoptics_data_t *const d = piece->data;
  const dt_iop_filmoptics_global_data_t *const gd = self->global_data;
  const dt_iop_filmoptics_params_t *const p = &d->p;
  const int devid = piece->pipe->devid;
  const dt_hash_t sync = dt_pipe_is_preview(piece->pipe)
                         ? _preview_sync_hash(self->dev, piece->pipe, self->iop_order) : DT_INVALID_HASH;
  _clip_t clip;
  _clip_init(piece, &clip);
  const int iw = roi_in->width, ih = roi_in->height;
  const int ow = roi_out->width, oh = roi_out->height;
  const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;
  size_t origin_in[] = { ox, oy, 0 }, origin_out[] = { 0, 0, 0 }, region[] = { ow, oh, 1 };
  if(!_active(p) || iw < 1 || ih < 1)
    return dt_opencl_enqueue_copy_image(devid, dev_in, dev_out, origin_in, origin_out, region);
  _stage_timer_t st;
  _stage_start(&st, devid);

  // as process(): the lens, the blur, halation, but with as few full-size
  // buffers as possible (blurs in place, halation a channel at a time)
  const int ah = CLAMPS((int)p->antihalation, 0, 2);
  const dt_aligned_pixel_t a = { p->halation * _leak[ah][0], p->halation * _leak[ah][1],
                                 p->halation * _leak[ah][2], 0.0f };
  const float pitch = _pitch_um(piece, roi_in->scale, p);
  const float sigma_b = p->blur / pitch;
  const gboolean lens = _lens_active(p);
  const gboolean blur = sigma_b >= 0.25f;
  const gboolean halation = p->halation > 0.0f;
  const float gain = exp2f(p->boost) - 1.0f;
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  cl_mem e = NULL, src = NULL, hx = NULL, dev_k = NULL, dev_wide = NULL, plane = NULL, tmp = NULL, sum = NULL;
  cl_mem planes[3] = { NULL, NULL, NULL };
  cl_mem ring_proxy = NULL, ring_spread = NULL, ring_taps = NULL;
  _ring_level_t ring[2] = { { 0 } };
  _wide_t wide = { NULL, 0, 0, 0.0f, 0.0f, 0.0f, 0.0f };
  float *k = NULL;

  if(lens)
  {
    e = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
    src = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
    if(!e || !src) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_source, iw, ih,
                                           CLARG(dev_in), CLARG(dev_in), CLARG(src), CLARG(iw), CLARG(ih),
                                           CLARG(gain), CLARG(clip.row[0]), CLARG(clip.row[1]),
                                           CLARG(clip.row[2]));
    if(err != CL_SUCCESS) goto error;

    const float fw = piece->buf_in.width * roi_in->scale, fh = piece->buf_in.height * roi_in->scale;
    if(_wide_active(p))
    {
      _wide_borrow(self, piece, roi_in, fw, fh, &wide);
      if(!wide.buf)
        err = _wide_build_cl(gd, devid, src, iw, ih, _frame_diag_px(piece, roi_in->scale), roi_in->x, roi_in->y,
                             fw, fh, p, &wide);
      if(err != CL_SUCCESS) goto error;
      _wide_share(self, piece, &wide, sync);
      _stage_mark(&st, "wide");
    }
    err = DT_OPENCL_DEFAULT_ERROR;
    // an unused buffer argument: a pixel's worth
    dev_wide = wide.buf ? dt_opencl_copy_host_to_device_constant(devid, sizeof(float) * 4 * wide.w * wide.h, wide.buf)
                        : dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4);
    if(!dev_wide) goto error;

    // the aperture halo: its horizontal pass in hx, the vertical one in the
    // lens's kernel; recursive (the whole blur in hx, one tap) when zoomed in far
    const float share = _halo_share(p->aperture);
    int r = 0;
    if(share > 0.0f)
    {
      float sig[3];
      for(int c = 0; c < 3; c++) sig[c] = fmaxf(p->aperture * _loca[c] / pitch, FO_MIN_SIGMA);
      const gboolean direct = sig[2] <= FO_DIRECT_SIGMA;
      r = direct ? _halo_radius(sig) : 0;
      k = dt_calloc_align_float((size_t)4 * (r + 1));
      hx = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
      if(!k || !hx) goto error;
      if(direct)
        _halo_taps(sig, r, k);
      else
        for(int c = 0; c < 4; c++) k[c] = 1.0f;
      dev_k = dt_opencl_copy_host_to_device_constant(devid, sizeof(float) * 4 * (r + 1), k);
      if(!dev_k) goto error;
      if(direct)
        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_halo_h, iw, ih,
                                               CLARG(src), CLARG(hx), CLARG(dev_k), CLARG(r), CLARG(iw), CLARG(ih));
      else
      {
        plane = dt_opencl_alloc_device(devid, iw, ih, sizeof(float));
        err = plane ? CL_SUCCESS : DT_OPENCL_DEFAULT_ERROR;
        for(int c = 0; c < 3 && err == CL_SUCCESS; c++)
        {
          planes[c] = dt_opencl_alloc_device(devid, iw, ih, sizeof(float));
          err = planes[c] ? dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_plane, iw, ih,
                                                             CLARG(src), CLARG(plane), CLARG(iw), CLARG(ih), CLARG(c))
                          : DT_OPENCL_DEFAULT_ERROR;
          if(err == CL_SUCCESS) err = _gauss_cl(devid, plane, planes[c], iw, ih, 1, sig[c]);
        }
        if(err == CL_SUCCESS)
          err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_merge, iw, ih,
                                                 CLARG(planes[0]), CLARG(planes[1]), CLARG(planes[2]), CLARG(hx),
                                                 CLARG(iw), CLARG(ih));
      }
      if(err != CL_SUCCESS) goto error;
    }
    else
    {
      // unused: any image, a tap
      dev_k = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4);
      if(!dev_k) goto error;
    }

    const dt_aligned_pixel_t f = { p->glow, p->glow, p->glow, 0.0f };
    const float v = p->veil;
    const int use_wide = wide.buf != NULL;
    cl_mem hx_arg = hx ? hx : dev_in;
    const int rx = roi_in->x, ry = roi_in->y;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_lensed, iw, ih,
                                           CLARG(dev_in), CLARG(dev_wide), CLARG(hx_arg), CLARG(dev_k), CLARG(e),
                                           CLARG(iw), CLARG(ih), CLARG(use_wide), CLARG(wide.w), CLARG(wide.h),
                                           CLARG(wide.x0), CLARG(wide.y0), CLARG(wide.dx), CLARG(wide.dy),
                                           CLARG(rx), CLARG(ry), CLARG(fw), CLARG(fh), CLARG(f), CLARG(v),
                                           CLARG(share), CLARG(r), CLARG(gain), CLARG(clip.row[0]),
                                           CLARG(clip.row[1]), CLARG(clip.row[2]));
    if(err != CL_SUCCESS) goto error;
    dt_opencl_release_mem_object(src);
    dt_opencl_release_mem_object(hx);
    dt_opencl_release_mem_object(plane);
    for(int c = 0; c < 3; c++) dt_opencl_release_mem_object(planes[c]);
    src = hx = plane = planes[0] = planes[1] = planes[2] = NULL;
    _stage_mark(&st, "lens");
  }

  // the blur, in place on the lens's output
  if(blur)
  {
    err = DT_OPENCL_DEFAULT_ERROR;
    if(!e) e = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
    if(!e) goto error;
    err = _gauss_cl(devid, lens ? e : dev_in, e, iw, ih, 4, sigma_b);
    if(err != CL_SUCCESS) goto error;
    _stage_mark(&st, "blur");
  }
  cl_mem img = e ? e : dev_in;

  if(!halation)
  {
    // the final step with no leak, for the input's alpha (the blur's would
    // differ from the CPU's); an unused halo, a pixel's worth
    err = DT_OPENCL_DEFAULT_ERROR;
    sum = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4);
    if(!sum) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_final, ow, oh,
                                           CLARG(dev_in), CLARG(img), CLARG(sum), CLARG(dev_out), CLARG(ow), CLARG(oh),
                                           CLARG(ox), CLARG(oy), CLARG(iw), CLARG(a), CLARG(gain),
                                           CLARG(clip.row[0]), CLARG(clip.row[1]), CLARG(clip.row[2]));
    goto error;
  }

  err = DT_OPENCL_DEFAULT_ERROR;
  sum = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * iw * ih);
  if(!sum) goto error;

  // through the base (weak or no anti-halation layer): the ring, as in
  // _ring_halo, on proxies of the whole 4-channel source
  if(ah != DT_FILMOPTICS_AH_STRONG)
  {
    if(!src) src = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
    if(!src || !_ring_levels(ah, pitch, iw, ih, ring)) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_source, iw, ih,
                                           CLARG(dev_in), CLARG(img), CLARG(src), CLARG(iw), CLARG(ih),
                                           CLARG(gain), CLARG(clip.row[0]), CLARG(clip.row[1]),
                                           CLARG(clip.row[2]));
    for(int l = 0; l < 2 && err == CL_SUCCESS; l++)
    {
      const _ring_level_t L = ring[l];
      const int first = l == 0;
      err = DT_OPENCL_DEFAULT_ERROR;
      ring_proxy = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * L.pw * L.ph);
      ring_spread = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * L.pw * L.ph);
      ring_taps = dt_opencl_copy_host_to_device_constant(devid, sizeof(float) * 4 * MAX(L.n, 1), L.taps);
      if(!ring_proxy || !ring_spread || !ring_taps) goto error;
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_ring_shrink, L.pw, L.ph,
                                             CLARG(src), CLARG(ring_proxy), CLARG(iw), CLARG(ih), CLARG(L.pw),
                                             CLARG(L.ph), CLARG(L.f));
      if(err == CL_SUCCESS)
        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_ring_gather, L.pw, L.ph,
                                               CLARG(ring_proxy), CLARG(ring_spread), CLARG(L.pw), CLARG(L.ph),
                                               CLARG(ring_taps), CLARG(L.n));
      if(err == CL_SUCCESS)
      {
        const float one = 1.0f;
        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_ring_add, iw, ih,
                                               CLARG(sum), CLARG(ring_spread), CLARG(iw), CLARG(ih), CLARG(L.pw),
                                               CLARG(L.ph), CLARG(L.f), CLARG(first), CLARG(one));
      }
      dt_opencl_release_mem_object(ring_proxy);
      dt_opencl_release_mem_object(ring_spread);
      dt_opencl_release_mem_object(ring_taps);
      ring_proxy = ring_spread = ring_taps = NULL;
    }
    if(err == CL_SUCCESS)
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_final, ow, oh,
                                             CLARG(dev_in), CLARG(img), CLARG(sum), CLARG(dev_out), CLARG(ow),
                                             CLARG(oh), CLARG(ox), CLARG(oy), CLARG(iw), CLARG(a), CLARG(gain),
                                             CLARG(clip.row[0]), CLARG(clip.row[1]), CLARG(clip.row[2]));
    goto error;
  }

  // the bounces, Gaussians of sigma_h sqrt(k), weights halving; on a proxy of
  // the 4-channel source once they are wide enough (_bounce_proxy), else
  // summed per channel at full size, a channel without a leak having no halo
  const float sigma_h = FO_HALO_SIGMA_UM / pitch;
  float wsum = 0.0f;
  for(int b = 0; b < FO_BOUNCES; b++) wsum += exp2f(-b);
  const int f = _bounce_proxy(sigma_h);
  if(f > 1)
  {
    const int pw = (iw + f - 1) / f, ph = (ih + f - 1) / f;
    err = DT_OPENCL_DEFAULT_ERROR;
    if(!src) src = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
    ring_proxy = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * pw * ph);
    ring_spread = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * pw * ph);
    if(!src || !ring_proxy || !ring_spread) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_source, iw, ih,
                                           CLARG(dev_in), CLARG(img), CLARG(src), CLARG(iw), CLARG(ih),
                                           CLARG(gain), CLARG(clip.row[0]), CLARG(clip.row[1]),
                                           CLARG(clip.row[2]));
    if(err == CL_SUCCESS)
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_ring_shrink, pw, ph,
                                             CLARG(src), CLARG(ring_proxy), CLARG(iw), CLARG(ih), CLARG(pw),
                                             CLARG(ph), CLARG(f));
    const float range = 1.0e9f;
    const dt_aligned_pixel_t maxv = { range, range, range, range };
    const dt_aligned_pixel_t minv = { -range, -range, -range, -range };
    for(int b = 0; b < FO_BOUNCES && err == CL_SUCCESS; b++)
    {
      const float w = exp2f(-b) / wsum;
      const int first = b == 0;
      const float sigma = _bounce_sigma(fmaxf(sigma_h * sqrtf((float)(b + 1)), FO_MIN_SIGMA), f);
      dt_gaussian_cl_t *g = dt_gaussian_init_cl(devid, pw, ph, 4, maxv, minv, sigma, 0);
      err = g ? dt_gaussian_blur_cl_buffer(g, ring_proxy, ring_spread) : DT_OPENCL_PROCESS_CL;
      if(g) dt_gaussian_free_cl(g);
      if(err == CL_SUCCESS)
        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_ring_add, iw, ih,
                                               CLARG(sum), CLARG(ring_spread), CLARG(iw), CLARG(ih), CLARG(pw),
                                               CLARG(ph), CLARG(f), CLARG(first), CLARG(w));
    }
    if(err == CL_SUCCESS)
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_final, ow, oh,
                                             CLARG(dev_in), CLARG(img), CLARG(sum), CLARG(dev_out), CLARG(ow),
                                             CLARG(oh), CLARG(ox), CLARG(oy), CLARG(iw), CLARG(a), CLARG(gain),
                                             CLARG(clip.row[0]), CLARG(clip.row[1]), CLARG(clip.row[2]));
    goto error;
  }
  plane = dt_opencl_alloc_device(devid, iw, ih, sizeof(float));
  tmp = dt_opencl_alloc_device(devid, iw, ih, sizeof(float));
  if(!plane || !tmp) goto error;
  err = CL_SUCCESS;
  for(int c = 0; c < 3 && err == CL_SUCCESS; c++)
  {
    if(!(a[c] > 0.0f)) continue;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_source_plane, iw, ih,
                                           CLARG(dev_in), CLARG(img), CLARG(plane), CLARG(iw), CLARG(ih),
                                           CLARG(gain), CLARG(c), CLARG(clip.row[0]), CLARG(clip.row[1]),
                                           CLARG(clip.row[2]));
    for(int b = 0; b < FO_BOUNCES && err == CL_SUCCESS; b++)
    {
      const float w = exp2f(-b) / wsum;
      const int first = b == 0;
      err = _gauss_cl(devid, plane, tmp, iw, ih, 1, fmaxf(sigma_h * sqrtf((float)(b + 1)), FO_MIN_SIGMA));
      if(err == CL_SUCCESS)
        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_accum, iw, ih,
                                               CLARG(sum), CLARG(tmp), CLARG(iw), CLARG(ih), CLARG(w), CLARG(first),
                                               CLARG(c));
    }
  }
  if(err == CL_SUCCESS)
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_final, ow, oh,
                                           CLARG(dev_in), CLARG(img), CLARG(sum), CLARG(dev_out), CLARG(ow), CLARG(oh),
                                           CLARG(ox), CLARG(oy), CLARG(iw), CLARG(a), CLARG(gain),
                                           CLARG(clip.row[0]), CLARG(clip.row[1]), CLARG(clip.row[2]));

error:
  if(err == CL_SUCCESS)
  {
    // the halation path ends in the final kernel too
    _stage_mark(&st, halation ? "halation" : "final");
    _stage_end(&st, piece);
  }
  _ring_free(ring);
  dt_opencl_release_mem_object(ring_proxy);
  dt_opencl_release_mem_object(ring_spread);
  dt_opencl_release_mem_object(ring_taps);
  dt_free_align(wide.buf);
  dt_free_align(k);
  dt_opencl_release_mem_object(e);
  dt_opencl_release_mem_object(src);
  dt_opencl_release_mem_object(hx);
  dt_opencl_release_mem_object(dev_k);
  dt_opencl_release_mem_object(dev_wide);
  dt_opencl_release_mem_object(plane);
  for(int c = 0; c < 3; c++) dt_opencl_release_mem_object(planes[c]);
  dt_opencl_release_mem_object(tmp);
  dt_opencl_release_mem_object(sum);
  return err;
}
#endif

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *p1,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_filmoptics_data_t *d = piece->data;
  d->p = *(dt_iop_filmoptics_params_t *)p1;
  // a switched-off section does nothing
  if(!d->p.lens_on) d->p.glow = d->p.veil = d->p.aperture = 0.0f;
  if(!d->p.blur_on) d->p.blur = 0.0f;
  if(!d->p.halation_on) d->p.halation = 0.0f;
  // a mist filter's glow is an angle: its radius, set for 50 mm equivalent,
  // at the photo's focal length
  const dt_image_t *const img = &pipe->image;
  if(d->p.shape == DT_FILMOPTICS_GLOW_MIST && img->exif_focal_length > 0.0f && img->exif_crop > 0.0f)
    d->p.radius *= img->exif_focal_length * img->exif_crop / FO_MIST_FOCAL;
  if(!_active(&d->p)) piece->enabled = FALSE;
}

void init_global(dt_iop_module_so_t *self)
{
  const int program = 55; // filmoptics.cl, from programs.conf
  dt_iop_filmoptics_global_data_t *gd = malloc(sizeof(dt_iop_filmoptics_global_data_t));
  self->data = gd;
  gd->kernel_source = dt_opencl_create_kernel(program, "filmoptics_source");
  gd->kernel_box_h = dt_opencl_create_kernel(program, "filmoptics_box_h");
  gd->kernel_box_v = dt_opencl_create_kernel(program, "filmoptics_box_v");
  gd->kernel_halo_h = dt_opencl_create_kernel(program, "filmoptics_halo_h");
  gd->kernel_plane = dt_opencl_create_kernel(program, "filmoptics_plane");
  gd->kernel_merge = dt_opencl_create_kernel(program, "filmoptics_merge");
  gd->kernel_lensed = dt_opencl_create_kernel(program, "filmoptics_lensed");
  gd->kernel_source_plane = dt_opencl_create_kernel(program, "filmoptics_source_plane");
  gd->kernel_accum = dt_opencl_create_kernel(program, "filmoptics_accum");
  gd->kernel_final = dt_opencl_create_kernel(program, "filmoptics_final");
  gd->kernel_ring_shrink = dt_opencl_create_kernel(program, "filmoptics_ring_shrink");
  gd->kernel_ring_gather = dt_opencl_create_kernel(program, "filmoptics_ring_gather");
  gd->kernel_ring_add = dt_opencl_create_kernel(program, "filmoptics_ring_add");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_filmoptics_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_source);
  dt_opencl_free_kernel(gd->kernel_box_h);
  dt_opencl_free_kernel(gd->kernel_box_v);
  dt_opencl_free_kernel(gd->kernel_halo_h);
  dt_opencl_free_kernel(gd->kernel_plane);
  dt_opencl_free_kernel(gd->kernel_merge);
  dt_opencl_free_kernel(gd->kernel_lensed);
  dt_opencl_free_kernel(gd->kernel_source_plane);
  dt_opencl_free_kernel(gd->kernel_accum);
  dt_opencl_free_kernel(gd->kernel_final);
  dt_opencl_free_kernel(gd->kernel_ring_shrink);
  dt_opencl_free_kernel(gd->kernel_ring_gather);
  dt_opencl_free_kernel(gd->kernel_ring_add);
  free(self->data);
  self->data = NULL;
}

void init_pipe(dt_iop_module_t *self,
               dt_dev_pixelpipe_t *pipe,
               dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = dt_calloc1_align_type(dt_iop_filmoptics_data_t);
}

void cleanup_pipe(dt_iop_module_t *self,
                  dt_dev_pixelpipe_t *pipe,
                  dt_dev_pixelpipe_iop_t *piece)
{
  dt_free_align(piece->data);
  piece->data = NULL;
}

void init_presets(dt_iop_module_so_t *self)
{
  // auto-applied in the lightroom workflow, every section off
  self->pref_based_presets = TRUE;

  // each preset changes only its section (preset_section, _merge_preset).
  // The lenses and filters (FILM_LOOK §8.4, estimates until measured):
  // glow, shape, radius, veil, aperture halo
  static const struct
  {
    const char *name;
    float glow;
    dt_iop_filmoptics_glow_t shape;
    float radius;
    float veil, aperture;
  } lenses[] = {
    // a Takumar / Planar / Helios class f/1.4 wide open
    { "lens | single-coated 1960s, wide open", 0.03f, DT_FILMOPTICS_GLOW_LENS, 1.3f, 0.007f, 12.0f },
    // a Summar / Elmar / pre-war Sonnar at f/2; veil: Jones & Condit's typical
    // 1941 camera
    { "lens | uncoated 1930s, wide open", 0.07f, DT_FILMOPTICS_GLOW_LENS, 1.3f, 0.05f, 10.0f },
    // one radius for every grade (the grade is the particles' density): 1.6 %
    // at 50 mm, the NiSi micrograph's; the veil 0.05 of the glow, the light the
    // r^-3 tail does not already carry far
    { "lens | Black Pro-Mist 1/8", 0.03f, DT_FILMOPTICS_GLOW_MIST, 1.6f, 0.0015f, 0.0f },
    { "lens | Black Pro-Mist 1/4", 0.06f, DT_FILMOPTICS_GLOW_MIST, 1.6f, 0.003f, 0.0f },
    { "lens | Black Pro-Mist 1/2", 0.12f, DT_FILMOPTICS_GLOW_MIST, 1.6f, 0.006f, 0.0f },
    { "lens | Black Pro-Mist 1", 0.25f, DT_FILMOPTICS_GLOW_MIST, 1.6f, 0.0125f, 0.0f },
  };
  // the films' halation: spektrafilm's stock classes
  static const struct
  {
    const char *name;
    dt_iop_filmoptics_antihalation_t ah;
  } films[] = {
    { "halation | Kodak Portra / Ektar", DT_FILMOPTICS_AH_STRONG },
    { "halation | Kodak Gold / UltraMax", DT_FILMOPTICS_AH_WEAK },
    { "halation | CineStill 800T", DT_FILMOPTICS_AH_NONE },
  };
  dt_database_start_transaction(darktable.db);
  const dt_iop_filmoptics_params_t def = { DT_FILMOPTICS_AH_STRONG, 1.0f, 3.0f, DT_FILMOPTICS_135, 11.0f,
                                           0.03f, DT_FILMOPTICS_GLOW_MIST, 1.6f, 0.01f, 2.0f,
                                           FALSE, FALSE, FALSE, 0 };
  // the function, not the macro: product names are not translated
  for(int i = 0; i < (int)(sizeof(lenses) / sizeof(lenses[0])); i++)
  {
    dt_iop_filmoptics_params_t p = def;
    p.glow = lenses[i].glow;
    p.shape = lenses[i].shape;
    p.radius = lenses[i].radius;
    p.veil = lenses[i].veil;
    p.aperture = lenses[i].aperture;
    p.lens_on = TRUE;
    p.preset_section = SECTION_LENS + 1;
    (dt_gui_presets_add_generic)(lenses[i].name, self->op, self->version(), &p, sizeof(p), TRUE,
                                 DEVELOP_BLEND_CS_RGB_SCENE);
  }
  for(int i = 0; i < (int)(sizeof(films) / sizeof(films[0])); i++)
  {
    dt_iop_filmoptics_params_t p = def;
    p.antihalation = films[i].ah;
    p.halation_on = TRUE;
    p.preset_section = SECTION_HALATION + 1;
    (dt_gui_presets_add_generic)(films[i].name, self->op, self->version(), &p, sizeof(p), TRUE,
                                 DEVELOP_BLEND_CS_RGB_SCENE);
  }

  if(dt_is_camera_profile_workflow())
  {
    dt_gui_presets_add_generic(_("camera profile default"), self->op, self->version(),
                               NULL, 0, TRUE, DEVELOP_BLEND_CS_RGB_SCENE);
    dt_gui_presets_update_autoapply(BUILTIN_PRESET("camera profile default"),
                                    self->op, self->version(), TRUE);
  }
  dt_database_release_transaction(darktable.db);
}

// a preset's params carry their section: the rest stays as it was
static void _merge_preset(dt_iop_filmoptics_params_t *p, const dt_iop_filmoptics_params_t *last)
{
  const int section = p->preset_section - 1;
  dt_iop_filmoptics_params_t n = *last;
  if(section == SECTION_LENS)
  {
    n.glow = p->glow;
    n.shape = p->shape;
    n.radius = p->radius;
    n.veil = p->veil;
    n.aperture = p->aperture;
    n.lens_on = p->lens_on;
  }
  else if(section == SECTION_SOFTNESS)
  {
    n.blur = p->blur;
    n.blur_on = p->blur_on;
  }
  else if(section == SECTION_HALATION)
  {
    n.antihalation = p->antihalation;
    n.halation = p->halation;
    n.halation_on = p->halation_on;
  }
  else
    n = *p;
  n.preset_section = 0;
  *p = n;
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_filmoptics_gui_data_t *g = self->gui_data;
  dt_iop_filmoptics_params_t *p = self->params;
  // a preset was just applied (dt_gui_presets_apply_preset: params, then
  // gui_update, then the history item): keep the other sections. A history
  // item that still has its section (an auto-applied preset) is shown as it
  // is when the history is browsed
  if(p->preset_section)
  {
    if(g->preset_applied && g->last_imgid == self->dev->image_storage.id)
    {
      _merge_preset(p, &g->last);
      ++darktable.gui->reset;
      dt_bauhaus_update_from_field(self, NULL, NULL, NULL);
      --darktable.gui->reset;
    }
    else
      p->preset_section = 0;
  }
  g->preset_applied = FALSE;
  g->last = *p;
  g->last_imgid = self->dev->image_storage.id;
}

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  dt_iop_filmoptics_gui_data_t *g = self->gui_data;
  dt_iop_filmoptics_params_t *p = self->params;
  // editing a control of a switched-off section switches it back on
  const int section = w ? GPOINTER_TO_INT(g_object_get_data(G_OBJECT(w), "filmoptics-section")) - 1 : -1;
  if(section >= 0)
  {
    gboolean *const on[SECTION_COUNT] = { &p->lens_on, &p->blur_on, &p->halation_on };
    if(!*on[section])
    {
      *on[section] = TRUE;
      ++darktable.gui->reset;
      dt_bauhaus_toggle_set(g->section_on[section], TRUE);
      --darktable.gui->reset;
    }
  }
  g->last = *p;
  g->last_imgid = self->dev->image_storage.id;
}

// a section's header: its name and its on/off switch, a bauhaus toggle from
// the params drawn without its label (lightroom develop's); the framework
// sets it from the params before gui_update
static GtkWidget *_section_header(dt_iop_module_t *self, const char *label, const char *param)
{
  GtkWidget *button = g_object_ref(dt_bauhaus_toggle_from_params(self, param));
  gtk_container_remove(GTK_CONTAINER(self->widget), button);
  dt_bauhaus_widget_set_label_text(button, NULL);
  gtk_widget_set_tooltip_text(button, _("switch the section off to compare: it does nothing"));
  GtkWidget *head = dt_gui_hbox(dt_gui_expand(dt_ui_section_label_new(label)), button);
  g_object_unref(button);
  dt_gui_box_add(self->widget, head);
  return button;
}

// tags a control with its section, for gui_changed
static GtkWidget *_in_section(GtkWidget *w, const dt_iop_filmoptics_section_t section)
{
  g_object_set_data(G_OBJECT(w), "filmoptics-section", GINT_TO_POINTER(section + 1));
  return w;
}

// the signal names no module: any preset sets the flag, the next gui_update
// clears it
static void _preset_applied_callback(gpointer instance, dt_iop_module_t *self)
{
  dt_iop_filmoptics_gui_data_t *g = self->gui_data;
  if(g) g->preset_applied = TRUE;
}

static void _preview_pipe_finished_callback(gpointer instance, dt_iop_module_t *self)
{
  dt_iop_filmoptics_gui_data_t *g = self->gui_data;
  if(!g) return;
  dt_iop_gui_enter_critical_section(self);
  const gboolean resync = g->resync;
  g->resync = FALSE;
  dt_iop_gui_leave_critical_section(self);
  if(resync) dt_dev_reprocess_center(self->dev, self->iop_order);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_filmoptics_gui_data_t *g = IOP_GUI_ALLOC(filmoptics);
  g->wide.buf = NULL;
  g->hash = DT_INVALID_HASH;
  g->last_imgid = NO_IMGID;

  g->boost = dt_bauhaus_slider_from_params(self, "boost");
  dt_bauhaus_slider_set_format(g->boost, _(" EV"));
  dt_bauhaus_slider_set_digits(g->boost, 1);
  gtk_widget_set_tooltip_text(g->boost,
                              _("the sensor clips light sources that the lens and the film would have\n"
                                "seen brighter: how many stops brighter the clipped areas glow and halate.\n"
                                "3 is a compromise: a barely clipped sky needs about 0, a street lamp 7-9"));
  dt_bauhaus_slider_set_soft_range(g->boost, 0.0, 6.0);

  g->section_on[SECTION_LENS] = _section_header(self, C_("section", "lens"), "lens_on");
  g->glow = _in_section(dt_bauhaus_slider_from_params(self, "glow"), SECTION_LENS);
  dt_bauhaus_slider_set_soft_range(g->glow, 0.0, 0.3);
  dt_bauhaus_slider_set_format(g->glow, "%");
  dt_bauhaus_slider_set_factor(g->glow, 100.0f);
  dt_bauhaus_slider_set_digits(g->glow, 1);
  gtk_widget_set_tooltip_text(g->glow,
                              _("the share of the light a mist filter or the lens's glare scatters\n"
                                "into a wide glow: Black Pro-Mist 1/8, 1/4, 1/2, 1 about 3, 6, 12, 25%,\n"
                                "a single-coated 1960s lens 3%, an uncoated one 7%. it only adds light,\n"
                                "in proportion to the source: lamps bloom, faces barely"));
  g->shape = _in_section(dt_bauhaus_combobox_from_params(self, "shape"), SECTION_LENS);
  gtk_widget_set_tooltip_text(g->shape,
                              _("the glow's profile: a mist filter's particles diffract a bright core with\n"
                                "a long tail, red spreading wider than blue; a lens's glare is neutral,\n"
                                "with a longer tail"));
  g->radius = _in_section(dt_bauhaus_slider_from_params(self, "radius"), SECTION_LENS);
  dt_bauhaus_slider_set_soft_range(g->radius, 0.5, 6.0);
  dt_bauhaus_slider_set_format(g->radius, "%");
  dt_bauhaus_slider_set_digits(g->radius, 1);
  gtk_widget_set_tooltip_text(g->radius,
                              _("the radius holding half the glow, in % of the image's diagonal.\n"
                                "a mist filter's at a 50 mm equivalent lens, scaled to the photo's\n"
                                "focal length (1.6 for its particles, 2.4 on the XF 50 mm); a lens's\n"
                                "glare as it is, about 1.3"));
  g->veil = _in_section(dt_bauhaus_slider_from_params(self, "veil"), SECTION_LENS);
  dt_bauhaus_slider_set_soft_range(g->veil, 0.0, 0.05);
  dt_bauhaus_slider_set_format(g->veil, "%");
  dt_bauhaus_slider_set_factor(g->veil, 100.0f);
  dt_bauhaus_slider_set_digits(g->veil, 1);
  gtk_widget_set_tooltip_text(g->veil,
                              _("stray light over the whole frame, the share of the surrounding light\n"
                                "that lands everywhere: it lifts the shadows. a modern lens adds 0,\n"
                                "a single-coated 1960s one 0.7%, an uncoated 1930s one 5%"));
  g->aperture = _in_section(dt_bauhaus_slider_from_params(self, "aperture"), SECTION_LENS);
  dt_bauhaus_slider_set_soft_range(g->aperture, 0.0, 20.0);
  dt_bauhaus_slider_set_digits(g->aperture, 1);
  dt_bauhaus_slider_set_format(g->aperture, _(" µm"));
  gtk_widget_set_tooltip_text(g->aperture,
                              _("the halo of a period fast lens wide open (spherical aberration), its\n"
                                "size on the 35 mm film: 12 µm at f/1.4 (a quarter of the light),\n"
                                "6 µm at f/2, 3 µm at f/2.8, 0 from f/4. a glow next to bright\n"
                                "light at viewing size, a soft halo at 100%; red and blue spread more"));

  g->section_on[SECTION_SOFTNESS] = _section_header(self, C_("section", "softness"), "blur_on");
  g->blur = _in_section(dt_bauhaus_slider_from_params(self, "blur"), SECTION_SOFTNESS);
  dt_bauhaus_slider_set_soft_range(g->blur, 0.0, 40.0);
  dt_bauhaus_slider_set_digits(g->blur, 1);
  dt_bauhaus_slider_set_format(g->blur, _(" µm"));
  gtk_widget_set_tooltip_text(g->blur,
                              _("a soft blur of the light, its size on the 35 mm film:\n"
                                "25 µm is about one pixel of a 1440 px export, 4.7 µm one pixel of\n"
                                "a 40 MP image at 100%. a lab scan of 35 mm film is 5-13 µm softer\n"
                                "than a modern digital capture"));

  g->section_on[SECTION_HALATION] = _section_header(self, C_("section", "halation"), "halation_on");
  g->antihalation = _in_section(dt_bauhaus_combobox_from_params(self, "antihalation"), SECTION_HALATION);
  gtk_widget_set_tooltip_text(g->antihalation,
                              _("how much of the light reflected by the film's base the anti-halation\n"
                                "layer absorbs: Portra and Ektar keep a faint, tight glow; a dyed base\n"
                                "(Gold, UltraMax) and CineStill (Vision3 without its remjet backing)\n"
                                "reflect it back as a wider red ring around bright lights"));
  g->halation = _in_section(dt_bauhaus_slider_from_params(self, "halation"), SECTION_HALATION);
  dt_bauhaus_slider_set_format(g->halation, "%");
  dt_bauhaus_slider_set_factor(g->halation, 100.0f);
  dt_bauhaus_slider_set_digits(g->halation, 0);
  gtk_widget_set_tooltip_text(g->halation,
                              _("the strength of the halo relative to the film's:\n"
                                "100% is the anti-halation layer's own leak"));

  // the format has no widget (Lucas's call): 35 mm
  g->format = dt_bauhaus_combobox_from_params(self, "format");
  gtk_widget_set_no_show_all(g->format, TRUE);
  gtk_widget_set_visible(g->format, FALSE);

  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_PREVIEW_PIPE_FINISHED, _preview_pipe_finished_callback);
  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_PRESET_APPLIED, _preset_applied_callback);
}

void gui_cleanup(dt_iop_module_t *self)
{
  dt_iop_filmoptics_gui_data_t *g = self->gui_data;
  dt_free_align(g->wide.buf);
  g->wide.buf = NULL;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
