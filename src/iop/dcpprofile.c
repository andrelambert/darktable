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
 * lightroom develop (camera profile, DCP): render a raw the way Lightroom does with an Adobe
 * camera profile, as the display transform (in place of sigmoid / filmic), with Lightroom's
 * basic panel and Color Grading as Camera Raw's own stages, in Camera Raw's order.
 *
 * The profile chain follows the DNG SDK, and was validated in Python against
 * Lightroom Classic exports (basictones-reference/tools/dcp_pipeline.py):
 *
 *   working RGB -> white-balanced camera RGB (undoing colorin's matrix and
 *   darktable's white balance, re-balanced to the as-shot neutral)
 *   -> ForwardMatrix at the as-shot colour temperature -> linear ProPhoto
 *   -> Dehaze -> ProfileHueSatMap -> ToneMap -> exposure stage -> Saturation
 *   -> Texture -> LocalContrast -> ProfileLookTable -> Vibrance
 *   -> tone curve, hue-preserving ("RGB tone") -> Contrast -> Color Grading
 *   -> back to working RGB, display-referred.
 *
 * - An Adobe profile without ProfileToneCurve (Adobe Standard) gets the DNG
 *   SDK's ACR3 default curve.
 * - BaselineExposure for a Fujifilm raw is its DR mode (+1 EV for DR200),
 *   which darktable reads as exif_highlight_preservation, plus 0.02 EV.
 * - The exposure stage is Camera Raw's (dcpprofile_exposure.h): the global
 *   gain / rolloff split from the image's statistics, the rolloff shoulder,
 *   Whites both ways (positive Whites' clip from the post-tone-map
 *   percentiles), the default black (per channel a hard offset and a soft
 *   toe that add up to 0.005, the hard part following the 0.1th luminance
 *   percentile of the image at that point; its sum fades out by Blacks +25)
 *   and Blacks as Camera Raw computes them, Exposure adding to the stage's
 *   stops.
 * - Before it, highlights / shadows and positive Clarity are Camera Raw's
 *   ToneMap (dcpprofile_tonemap.h: its mask and uniforms built from the
 *   image, as traced in Lightroom).
 * - First of all runs Dehaze, Camera Raw's own (dcpprofile_dehaze.h: the
 *   dark-channel transmission map, both signs), on the ForwardMatrix's output
 *   before the HueSatMap and before the lens module's vignetting correction,
 *   where Camera Raw's captured Dehaze input sits.
 * - After the exposure stage: Saturation in the same dispatch; Texture's
 *   guided-filter detail before negative Clarity's LocalContrast
 *   (dcpprofile_vibrance.h, dcpprofile_texture.h, dcpprofile_localcontrast.h);
 *   Vibrance between the LookTable and the tone curve; Contrast after the
 *   tone curve, its pivot from the image (dcpprofile_contrast.h).
 * - Last, Color Grading: Camera Raw's SplitTone stage and its uniforms from
 *   the sliders (dcpprofile_colorgrade.h), on the display-referred ProPhoto
 *   values.
 * Every stage is a transcription (basictones-reference FINDINGS 2.24 - 2.37).
 * The whole-image statistics and masks of a zoomed darkroom view come from
 * the preview pipe. The fitted engine that came first (tables fitted to
 * Lightroom's exports, with the basic tones module) was retired on
 * 2026-10-21; the single-fit remainder is the default black's hard /
 * percentile rule (the exposure split's clip term went on 2026-10-22, with
 * Camera Raw's own statistics image).
 *
 * Not Lightroom's: the print section gives the profile's tone curve a print's
 * latitude, the toe and shoulder of a paper, and leaves the midtones and the
 * colours as the profile renders them: blacks lift to the paper's black and
 * the whites roll off short of white. The shoulder is fitted to a Kodak Endura
 * print (film_paper.h) from a negative whose gamma (0.45) gives the print the
 * ACR3 curve's midtone contrast (basictones-reference/tools/paper_print.py
 * latitude, fits/print_latitude_v1.json): rational from PRINT_KNEE to white,
 * within 0.5 % of the print. The toe touches the extremes only (Lucas: lifting
 * the black must not lighten the image): v + black (1 - v / 3 black)^3 below
 * 3 black, flat at the paper's black like its D-max, the shortest such cubic
 * that stays monotonic; above sRGB ~30 nothing moves. Both go into the tone
 * curve, so they apply hue preserving as it does.
 *
 * White balance is this module's, as in Lightroom: as shot, or Lightroom's
 * temperature / tint (the DNG SDK's: temperature and tint -> xy -> camera
 * neutral through the profile's ColorMatrix at that temperature, which also
 * weights the profile's illuminants). For the X-T5 Camera Raw calibrates the
 * ColorMatrices per unit from the raw's own D65 white levels
 * (_unit_calibration); without that entry, its camera RGB is darktable's
 * scaled R x1.0656, B x0.9477 (fitted before the rule was known).
 *
 * Expected upstream: as-shot white balance (or any, it is undone), colorin
 * with a matrix profile, color calibration off, exposure at 0, and Fuji's
 * built-in vignetting correction (lens module, embedded metadata).
 *
 * The .dcp is read at runtime from <configdir>/dcp/<maker> <model> Adobe
 * Standard.dcp, or the file named by plugins/darkroom/dcpprofile/path.
 ***/

#include "bauhaus/bauhaus.h"
#include "common/darktable.h"
#include "common/database.h"
#include "common/debug.h"
#include "common/file_location.h"
#include "common/image_cache.h"
#include "common/imagebuf.h"
#include "common/iop_profile.h"
#include "common/math.h"
#include "common/mipmap_cache.h"
#include "common/opencl.h"
#include "common/utility.h"
#include "control/conf.h"
#include "control/control.h"
#include "develop/blend.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/imageop_math.h"
#include "develop/tiling.h"
#include "dtgtk/drawingarea.h"
#include "gui/accelerators.h"
#include "gui/gtk.h"
#include "gui/presets.h"
#include "iop/iop_api.h"
#include "iop/preview_sync.h"
#include "iop/stage_timer.h"

#include <glib/gstdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "iop/dcpprofile_acr3.h"
#include "iop/dcpprofile_exposure.h"
#include "iop/dcpprofile_tonemap.h"
#include "iop/dcpprofile_localcontrast.h"
#include "iop/dcpprofile_dehaze.h"
#include "iop/dcpprofile_colorgrade.h"
#include "iop/dcpprofile_vibrance.h"
#include "iop/dcpprofile_texture.h"
#include "iop/dcpprofile_contrast.h"
#include "iop/dcpprofile_film.h"

DT_MODULE_INTROSPECTION(13, dt_iop_dcpprofile_params_t)

// the profile: Adobe Standard, or one of Adobe's camera-matching profiles,
// read from <configdir>/dcp/<maker> <model> <name>.dcp (_profile_names)
typedef enum dt_iop_dcpprofile_profile_t
{
  DCP_PROFILE_ADOBE_STANDARD = 0, // $DESCRIPTION: "Adobe Standard"
  DCP_PROFILE_PROVIA = 1,         // $DESCRIPTION: "Camera PROVIA/Standard"
  DCP_PROFILE_VELVIA = 2,         // $DESCRIPTION: "Camera Velvia/Vivid"
  DCP_PROFILE_ASTIA = 3,          // $DESCRIPTION: "Camera ASTIA/Soft"
  DCP_PROFILE_CLASSIC_CHROME = 4, // $DESCRIPTION: "Camera CLASSIC CHROME"
  DCP_PROFILE_REALA_ACE = 5,      // $DESCRIPTION: "Camera REALA ACE"
  DCP_PROFILE_PRO_NEG_HI = 6,     // $DESCRIPTION: "Camera Pro Neg Hi"
  DCP_PROFILE_PRO_NEG_STD = 7,    // $DESCRIPTION: "Camera Pro Neg Std"
  DCP_PROFILE_ETERNA = 8,         // $DESCRIPTION: "Camera ETERNA/Cinema"
  DCP_PROFILE_ACROS = 9,          // $DESCRIPTION: "Camera ACROS"
} dt_iop_dcpprofile_profile_t;

static const char *const _profile_names[] = { "Adobe Standard", "Camera PROVIA", "Camera Velvia",
                                              "Camera ASTIA", "Camera Classic Chrome",
                                              "Camera Reala Ace", "Camera Pro Neg Hi",
                                              "Camera Pro Neg Std", "Camera Eterna", "Camera Acros" };

// the film section's stock (dcpprofile_film.h), read from <datadir>/film/<file>.film
// (an older data version from film/v<N>/) or plugins/darkroom/dcpprofile/film_dir;
// Lucas's stocks, listed by family; a new one takes the next value (emit_film.py's
// STOCKS), so an edit's stock never changes meaning. Taken out, an edit with one
// renders with its replacement (_film_stock): 5 (Fujifilm C200) and 10 (Kodak
// Vision3 250D) on 2026-10-26; on 2026-12-24 the ones no eye tells from another:
// 14 (Double-X), 15 (Portra 800), 17 (UltraMax 400), 18 (Vision3 200T) and
// 19 (Verita 200D)
typedef enum dt_iop_dcpprofile_film_t
{
  DCP_FILM_PORTRA_160 = 0,    // $DESCRIPTION: "Kodak Portra 160"
  DCP_FILM_PORTRA_400 = 1,    // $DESCRIPTION: "Kodak Portra 400"
  DCP_FILM_PORTRA_400_2383 = 20, // $DESCRIPTION: "Kodak Portra 400 on cinema print film"
  DCP_FILM_PORTRA_800_P2 = 16, // $DESCRIPTION: "Kodak Portra 800 pushed 2 stops"
  DCP_FILM_EKTAR_100 = 2,     // $DESCRIPTION: "Kodak Ektar 100"
  DCP_FILM_GOLD_200 = 3,      // $DESCRIPTION: "Kodak Gold 200"
  DCP_FILM_PRO_400H = 4,      // $DESCRIPTION: "Fujifilm Pro 400H"
  DCP_FILM_XTRA_400 = 12,     // $DESCRIPTION: "Fujifilm Superia X-TRA 400"
  DCP_FILM_PROVIA_100F = 6,   // $DESCRIPTION: "Fujifilm Provia 100F (slide)"
  DCP_FILM_VELVIA_100 = 7,    // $DESCRIPTION: "Fujifilm Velvia 100 (slide)"
  DCP_FILM_EKTACHROME_100 = 8, // $DESCRIPTION: "Kodak Ektachrome 100 (slide)"
  DCP_FILM_KODACHROME_64 = 9, // $DESCRIPTION: "Kodak Kodachrome 64 (slide)"
  DCP_FILM_VISION3_500T = 13, // $DESCRIPTION: "Kodak Vision3 500T (cinema)"
  DCP_FILM_VISION3_500T_BLEACH = 21, // $DESCRIPTION: "Kodak Vision3 500T, bleach bypass (cinema)"
  DCP_FILM_TRIX_400 = 11,     // $DESCRIPTION: "Kodak Tri-X 400 (black and white)"
  DCP_FILM_TRIX_400_RED = 22, // $DESCRIPTION: "Kodak Tri-X 400, red filter (black and white)"
  DCP_FILM_COUNT = 23
} dt_iop_dcpprofile_film_t;

// by value; NULL for a stock taken out
static const char *const _film_names[DCP_FILM_COUNT]
  = { "Kodak Portra 160", "Kodak Portra 400", "Kodak Ektar 100", "Kodak Gold 200",
      "Fujifilm Pro 400H", NULL, "Fujifilm Provia 100F", "Fujifilm Velvia 100",
      "Kodak Ektachrome 100", "Kodak Kodachrome 64", NULL, "Kodak Tri-X 400",
      "Fujifilm Superia X-TRA 400", "Kodak Vision3 500T", NULL,
      NULL, "Kodak Portra 800 pushed 2 stops", NULL, NULL, NULL,
      "Kodak Portra 400 on cinema print", "Kodak Vision3 500T bleach bypass",
      "Kodak Tri-X 400, red filter" };
static const char *const _film_files[DCP_FILM_COUNT]
  = { "kodak_portra_160", "kodak_portra_400", "kodak_ektar_100", "kodak_gold_200",
      "fujifilm_pro_400h", NULL, "fujifilm_provia_100f", "fujifilm_velvia_100",
      "kodak_ektachrome_100", "kodak_kodachrome_64", NULL, "kodak_trix_400",
      "fujifilm_xtra_400", "kodak_vision3_500t", NULL,
      NULL, "kodak_portra_800_push2", NULL, NULL, NULL,
      "kodak_portra_400_2383", "kodak_vision3_500t_bleach", "kodak_trix_400_red" };

// the stock an edit renders with: a stock taken out becomes its replacement
static int _film_stock(const dt_iop_dcpprofile_film_t stock)
{
  const int k = CLAMPS((int)stock, 0, DCP_FILM_COUNT - 1);
  switch(k)
  {
    case 5: return DCP_FILM_XTRA_400;
    case 14: return DCP_FILM_TRIX_400;
    case 15:
    case 17: return DCP_FILM_PORTRA_400;
    case 10:
    case 18:
    case 19: return DCP_FILM_VISION3_500T;
    default: return k;
  }
}

// the film data a new edit gets (emit_film.py's DATA): 4 = version 3's bake with the
// toe's colour muted (dcpprofile_film.h, step 5), 3 = the positive's white fixed and
// spektrafilm's own couplers (data/film/v3), 2 = its per-stock window and the 0.3.3
// couplers (v2), 1 = the bake of 2026-10-21 (v1). An edit keeps the version it was
// made with until its stock is chosen again
#define DCP_FILM_DATA 4

typedef struct dt_iop_dcpprofile_params_t
{
  float exposure;      // $MIN: -5.0 $MAX: 5.0 $DEFAULT: 0.0 $DESCRIPTION: "exposure"
  gboolean auto_black; // $DEFAULT: TRUE $DESCRIPTION: "automatic black point"
  float black;         // $MIN: 0.0 $MAX: 0.02 $DEFAULT: 0.0 $DESCRIPTION: "black point"
  gboolean look_table; // $DEFAULT: TRUE $DESCRIPTION: "look table"
  gboolean tone_curve; // $DEFAULT: TRUE $DESCRIPTION: "tone curve"
  float highlights;    // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "highlights"
  float shadows;       // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "shadows"
  float whites;        // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "whites"
  float blacks;        // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "blacks"
  gboolean as_shot;    // $DEFAULT: TRUE $DESCRIPTION: "as shot"
  float temperature;   // $MIN: 2000.0 $MAX: 50000.0 $DEFAULT: 5500.0 $DESCRIPTION: "temperature"
  float tint;          // $MIN: -150.0 $MAX: 150.0 $DEFAULT: 0.0 $DESCRIPTION: "tint"
  dt_iop_dcpprofile_profile_t profile; // $DEFAULT: DCP_PROFILE_ADOBE_STANDARD $DESCRIPTION: "profile"
  float clarity;       // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "clarity"
  float dehaze;        // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "dehaze"
  float shadows_hue;   // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 0.0 $DESCRIPTION: "shadows hue"
  float shadows_sat;   // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "shadows saturation"
  float midtones_hue;  // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 0.0 $DESCRIPTION: "midtones hue"
  float midtones_sat;  // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "midtones saturation"
  float highlights_hue; // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 0.0 $DESCRIPTION: "highlights hue"
  float highlights_sat; // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "highlights saturation"
  float global_hue;    // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 0.0 $DESCRIPTION: "global hue"
  float global_sat;    // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "global saturation"
  float blending;      // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 50.0 $DESCRIPTION: "blending"
  float balance;       // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "balance"
  // the GUI's section switches: off renders the section at its defaults
  gboolean wb_on;      // $DEFAULT: TRUE $DESCRIPTION: "white balance"
  gboolean tone_on;    // $DEFAULT: TRUE $DESCRIPTION: "tone"
  gboolean presence_on; // $DEFAULT: TRUE $DESCRIPTION: "presence"
  gboolean grade_on;   // $DEFAULT: FALSE $DESCRIPTION: "color grading"
  // a print's latitude on the profile's tone curve
  gboolean print_on;   // $DEFAULT: FALSE $DESCRIPTION: "print"
  float print_white;   // $MIN: 0.7 $MAX: 1.0 $DEFAULT: 0.9 $DESCRIPTION: "print white"
  float print_black;   // $MIN: 0.0 $MAX: 0.05 $DEFAULT: 0.007 $DESCRIPTION: "print black"
  // the rest of Lightroom's basic panel, and Color Grading's luminance
  float contrast;      // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "contrast"
  float texture;       // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "texture"
  float vibrance;      // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "vibrance"
  float saturation;    // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "saturation"
  float shadows_lum;   // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "shadows luminance"
  float midtones_lum;  // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "midtones luminance"
  float highlights_lum; // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "highlights luminance"
  float global_lum;    // $MIN: -100.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "global luminance"
  // film colour, in the LookTable's slot (dcpprofile_film.h)
  gboolean film_on;    // $DEFAULT: FALSE $DESCRIPTION: "film"
  dt_iop_dcpprofile_film_t film_stock; // $DEFAULT: DCP_FILM_PORTRA_400 $DESCRIPTION: "stock"
  float film_amount;   // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 100.0 $DESCRIPTION: "film strength"
  float film_exposure; // $MIN: -3.0 $MAX: 3.0 $DEFAULT: 0.0 $DESCRIPTION: "film exposure"
  // a preset's section (dt_iop_dcpprofile_section_t + 1), merged into the
  // module's settings by gui_update; 0 everywhere else
  int preset_section;  // $DEFAULT: 0
  int film_data;       // $DEFAULT: DCP_FILM_DATA
} dt_iop_dcpprofile_params_t;

// the print latitude's shoulder, fitted to an Endura print (fits/print_latitude_v1.json),
// whose white (the clip) and black (the paper's D-max) are the defaults above; the
// toe ends at PRINT_TOE_END x black
#define PRINT_KNEE 0.1469f
#define PRINT_TOE_END 3.0f

// Lightroom's basic panel sliders of the tone stage
typedef enum dt_iop_dcpprofile_slider_t
{
  SLIDER_HIGHLIGHTS = 0,
  SLIDER_SHADOWS,
  SLIDER_WHITES,
  SLIDER_BLACKS,
  SLIDER_COUNT
} dt_iop_dcpprofile_slider_t;

// the tone stage's roi padding: the fitted local Laplacian's (its guided
// mask's radius, pyramid and plain blur), kept as it was so an export's
// roi_in stays the whole image, which the ToneMap's mask and statistics are
// built from (FINDINGS 2.37)
#define TONES_MASK_RADIUS 0.04f  // fraction of the long side
#define TONES_PAD_REF_LONG_SIDE 1000.0f
#define TONES_PAD_REF_LEVELS 7
#define TONES_PAD_BLUR_RADIUS 0.0170f
#define TONES_PAD_BLUR_PASSES 3

// Lightroom's adaptive black: Camera Raw's default black, its exposure
// stage's negative blacks (active at Blacks 0). Per channel, a hard offset
// then a soft quadratic toe, with hard + soft = 0.005, the DNG SDK's legacy
// default black (exactly, in both captures). hard follows the image's darkest
// tones; rule fitted on 32 X-T5 photos (basictones-reference/tools/autoblack_fit.py)
#define AUTO_BLACK_K 0.58f
#define AUTO_BLACK_TOTAL 0.0050f
#define AUTO_BLACK_PERCENTILE 0.1f
#define STATS_LONG_EDGE 1000

// Camera Raw's as-shot neutral for the X-T5, relative to darktable's, when the
// raw has no per-unit calibration (_unit_calibration)
#define CCT_NEUTRAL_SCALE_R_XT5 1.0656
#define CCT_NEUTRAL_SCALE_B_XT5 0.9477

// Camera Raw's exposure stage, dcpprofile_exposure.h. Its input is the post-ramp image
// scaled by 2^-(baseline + stage stops): Camera Raw's baseline stops are ours + log2
// of the largest white-balance gain (d->stage_stops; +-0.006 on 32 photos, codex note 18
// section 5d: its stage white-balances by g / g_max, so the stage's image is the
// white-balanced scene / g_max).
//
// The split's statistics come from Camera Raw's own statistics image (note 18 section
// 5d, note 16 sections 3, 4 and 14d; basictones-reference stats_rules.py blend), built
// here from the module's input taken back to raw camera RGB: a proxy of 1/32 of the
// raw's long side, the lens vignetting not corrected, each pixel clipped to the raw
// white. The colour statistics are its channels' log2(cam + eps_image), eps_image =
// 2^-20 x the mean of the planes' means (at most 2^-12); the leading term takes their
// 0.9999 levels through the camera-to-RGB stage (white balance by g / g_max, the
// highlight blend above raw 0.25, ForwardMatrix). The post-ToneMap block is the
// luminance of the stage's output x g_max (the white-balanced scene) through the
// ToneMap, pinned at 1, flare 2^-12. Every quantile from Build's second sample set.
// Against the captured splits of 32 photos: +0.04 / rms 0.15 stop on the 17 exact
// ones, all 15 bounds met, the clipped photos included (the fitted 1.31 stops it
// replaces: +0.60 / 0.80, 5 / 15).
#define CR_STATS_EPS 0x1p-12f
#define CR_STATS_P 0.9999
#define CR_CAM_RAW_FRACTION 32   // the statistics proxy: 1/32 of the raw's long side
#define CR_CAM_BOX_RAW 4         // its first level, per-colour means of 4 x 4 photosites
#define CR_FLARE_FRACTION 0x1p-20f
#define CR_BLEND_KNEE 0.25f      // the highlight blend's knee, raw level

typedef struct dcp_table_t
{
  int hue, sat, val;   // divisions
  int srgb;            // indexed in sRGB gamma (encoding 1)
  float *data;         // [val][hue][sat][3]: hue shift (degrees), sat scale, value scale
} dcp_table_t;

typedef struct dt_iop_dcpprofile_data_t
{
  gboolean valid;
  double cam_to_prophoto[3][3]; // white-balanced camera RGB -> linear ProPhoto
  double neutral[3];            // as-shot camera neutral, green = 1
  dcp_table_t hsm;              // interpolated for the as-shot temperature
  dcp_table_t look;
  float baseline;               // EV
  float exposure;               // EV, user
  gboolean auto_black;
  float black;                  // manual black, exposed units
  gboolean use_look, use_curve;
  float abc_k[3];               // the camera-to-RGB stage's white balance, g / g_max
  float abc_gmax;               // g_max
  float stage_stops;            // Camera Raw's stage scale over ours, log2(g_max)
  dt_imgid_t cam_imgid;         // the image the statistics image was read for
  float *cam;                   // its camera proxy (_raw_camera_proxy), cam_w x cam_h, or NULL
  int cam_w, cam_h;
  float eps_image;              // Camera Raw's image epsilon from it (0: unknown)
  // the tone stage's sliders; tones_local: highlights / shadows in use (the ToneMap runs)
  gboolean active[SLIDER_COUNT], tones_local;
  float values[SLIDER_COUNT];
  float curve[DCP_ACR3_CURVE_SIZE];  // the profile's tone curve (ACR3 without one)
  gboolean no_default_black;    // the profile's DefaultBlackRender is "none"
  // highlights / shadows: Camera Raw's ToneMap (dcpprofile_tonemap.h); its
  // mask is built on a proxy of tm_proxy pixels, from the image without the
  // lens module's vignetting correction (Fuji's embedded data: radius over
  // the half diagonal -> v / 100)
  float clarity;                // positive Clarity, the ToneMap's (/ 100)
  float local_contrast;         // negative Clarity, the LocalContrast stage's (/ 200)
  float dehaze;                 // Dehaze's amount (0.008 per unit)
  gboolean grade;               // Color Grading, after the tone curve
  dt_cg_t cg;
  // the tone curve with the print's latitude, when the print section is on
  gboolean print;
  float print_curve[DCP_ACR3_CURVE_SIZE];
  int tm_proxy;
  int vig_n;
  float vig_r[12], vig_v[12];
  // the rest of the basic panel: Saturation's factor (1 = off), Texture, Vibrance / 100, Contrast and its statistics' proxy, and the
  // long side of Dehaze's airlight image, all from the raw's size
  float saturation, texture, vibrance, contrast;
  int raw_long, con_long, dh_work_long;
  // film colour: the stock's tables (loaded when the stock changes), its exposure (EV) and strength (0 .. 1)
  gboolean film;
  dcp_film_t film_data;
  float film_ev, film_amount;
  // this pipe's last analyses, for its next run with the same input and the
  // same settings up to them (_analyses_cached): an_params hashes the settings
  // they read, the keys what they were made from
  dt_hash_t an_params, an_key_dh, an_key_all;
  struct _cr_analyses_t *an_cache;
  gboolean an_cache_on; // plugins/darkroom/dcpprofile/analysis_cache, for testing (default on)
} dt_iop_dcpprofile_data_t;

typedef struct dt_iop_dcpprofile_global_data_t
{
  int kernel_forward, kernel_dehaze, kernel_tonemap, kernel_exposure, kernel_localcontrast, kernel_final;
  int kernel_resample_x, kernel_resample_y, kernel_blocks, kernel_camblocks;
  int kernel_tex_encode, kernel_tex_load, kernel_tex_products;
  int kernel_tex_box_h, kernel_tex_box_v, kernel_tex_ab, kernel_tex_composite;
} dt_iop_dcpprofile_global_data_t;

// the GUI's sections with an on/off switch
typedef enum dt_iop_dcpprofile_section_t
{
  SECTION_WB,
  SECTION_TONE,
  SECTION_PRESENCE,
  SECTION_GRADE,
  SECTION_PRINT,
  SECTION_FILM,
  SECTION_COUNT
} dt_iop_dcpprofile_section_t;

typedef struct dt_iop_dcpprofile_gui_data_t
{
  GtkWidget *exposure, *status;
  GtkNotebook *notebook;
  GtkWidget *section_on[SECTION_COUNT];  // the section switches
  // the default black's shadow percentile, from the preview pipe
  float percentile;
  // and the exposure stage's statistics: the lead term of the split, and the
  // post-tone-map 1st / 99th / 99.99th percentiles (stops)
  float cr_lead, cr_post[3];
  // and the ToneMap's mask (tm_w x tm_h, the whole image) and statistics,
  // and LocalContrast's mask
  float *tm_mask;
  int tm_w, tm_h;
  dt_tm_stats_t tm_st;
  float *lc_mask;
  int lc_w, lc_h;
  // and Dehaze's transmission map and airlight, and Contrast's statistics
  dt_dh_shared_t dh;
  float con_stats[3];
  dt_hash_t hash;
  // a zoomed-in view gave up waiting for the preview: redraw it when the preview is done
  gboolean resync;
  GtkWidget *highlights, *shadows, *whites, *blacks, *clarity, *dehaze;
  GtkWidget *contrast, *texture, *vibrance, *saturation;
  GtkWidget *as_shot, *temperature, *tint, *profile, *film_stock;
  GtkWidget *cg_hue[4], *cg_sat[4], *cg_wheel[4], *cg_label[4];
  cairo_surface_t *cg_picture; // the wheels' disc, at their size
  enum { CG_DRAG_NONE = 0, CG_DRAG_DISC, CG_DRAG_RIM } cg_drag;
  dt_gui_collapsible_section_t cg_values;
  // the settings before a preset, which changes only its section
  dt_iop_dcpprofile_params_t last;
  dt_imgid_t last_imgid;
} dt_iop_dcpprofile_gui_data_t;

int legacy_params(dt_iop_module_t *self,
                  const void *const old_params,
                  const int old_version,
                  void **new_params,
                  int32_t *new_params_size,
                  int *new_version)
{
  typedef struct dt_iop_dcpprofile_params_v1_t
  {
    float exposure;
    gboolean auto_black;
    float black;
    gboolean look_table;
    gboolean tone_curve;
  } dt_iop_dcpprofile_params_v1_t;

  typedef struct dt_iop_dcpprofile_params_v2_t
  {
    float exposure;
    gboolean auto_black;
    float black;
    gboolean look_table;
    gboolean tone_curve;
    float highlights, shadows, whites, blacks;
  } dt_iop_dcpprofile_params_v2_t;

  typedef struct dt_iop_dcpprofile_params_v3_t
  {
    float exposure;
    gboolean auto_black;
    float black;
    gboolean look_table;
    gboolean tone_curve;
    float highlights, shadows, whites, blacks;
    gboolean as_shot;
    float temperature, tint;
  } dt_iop_dcpprofile_params_v3_t;

  typedef struct dt_iop_dcpprofile_params_v4_t
  {
    float exposure;
    gboolean auto_black;
    float black;
    gboolean look_table;
    gboolean tone_curve;
    float highlights, shadows, whites, blacks;
    gboolean as_shot;
    float temperature, tint;
    dt_iop_dcpprofile_profile_t profile;
  } dt_iop_dcpprofile_params_v4_t;

  typedef struct dt_iop_dcpprofile_params_v5_t
  {
    float exposure;
    gboolean auto_black;
    float black;
    gboolean look_table;
    gboolean tone_curve;
    float highlights, shadows, whites, blacks;
    gboolean as_shot;
    float temperature, tint;
    dt_iop_dcpprofile_profile_t profile;
    float clarity;
  } dt_iop_dcpprofile_params_v5_t;

  typedef struct dt_iop_dcpprofile_params_v6_t
  {
    float exposure;
    gboolean auto_black;
    float black;
    gboolean look_table;
    gboolean tone_curve;
    float highlights, shadows, whites, blacks;
    gboolean as_shot;
    float temperature, tint;
    dt_iop_dcpprofile_profile_t profile;
    float clarity, dehaze;
  } dt_iop_dcpprofile_params_v6_t;

  typedef struct dt_iop_dcpprofile_params_v7_t
  {
    float exposure;
    gboolean auto_black;
    float black;
    gboolean look_table;
    gboolean tone_curve;
    float highlights, shadows, whites, blacks;
    gboolean as_shot;
    float temperature, tint;
    dt_iop_dcpprofile_profile_t profile;
    float clarity, dehaze;
    float shadows_hue, shadows_sat, midtones_hue, midtones_sat;
    float highlights_hue, highlights_sat, global_hue, global_sat;
    float blending, balance;
  } dt_iop_dcpprofile_params_v7_t;

  typedef struct dt_iop_dcpprofile_params_v8_t
  {
    float exposure;
    gboolean auto_black;
    float black;
    gboolean look_table;
    gboolean tone_curve;
    float highlights, shadows, whites, blacks;
    gboolean as_shot;
    float temperature, tint;
    dt_iop_dcpprofile_profile_t profile;
    float clarity, dehaze;
    float shadows_hue, shadows_sat, midtones_hue, midtones_sat;
    float highlights_hue, highlights_sat, global_hue, global_sat;
    float blending, balance;
    gboolean wb_on, tone_on, presence_on, grade_on;
  } dt_iop_dcpprofile_params_v8_t;

  typedef struct dt_iop_dcpprofile_params_v10_t
  {
    dt_iop_dcpprofile_params_v8_t v8;
    gboolean print_on;
    float print_white, print_black;
  } dt_iop_dcpprofile_params_v10_t;

  typedef struct dt_iop_dcpprofile_params_v11_t
  {
    dt_iop_dcpprofile_params_v10_t v10;
    float contrast, texture, vibrance, saturation;
    float shadows_lum, midtones_lum, highlights_lum, global_lum;
  } dt_iop_dcpprofile_params_v11_t;

  typedef struct dt_iop_dcpprofile_params_v12_t
  {
    dt_iop_dcpprofile_params_v11_t v11;
    gboolean film_on;
    dt_iop_dcpprofile_film_t film_stock;
    float film_amount, film_exposure;
    int preset_section;
  } dt_iop_dcpprofile_params_v12_t;

  // version 12 has no film data version: a film edit was made with the first
  // (data/film/v1); with the film off, a later switch-on takes the current one
  if(old_version == 12)
  {
    dt_iop_dcpprofile_params_t *n = calloc(1, sizeof(dt_iop_dcpprofile_params_t));
    memcpy(n, old_params, sizeof(dt_iop_dcpprofile_params_v12_t));
    n->film_data = n->film_on ? 1 : DCP_FILM_DATA;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_dcpprofile_params_t);
    *new_version = 13;
    return 0;
  }

  // version 11 has no film section: off, at its defaults
  if(old_version == 11)
  {
    dt_iop_dcpprofile_params_t *n = calloc(1, sizeof(dt_iop_dcpprofile_params_t));
    memcpy(n, old_params, sizeof(dt_iop_dcpprofile_params_v11_t));
    n->film_on = FALSE;
    n->film_stock = DCP_FILM_PORTRA_400;
    n->film_amount = 100.0f;
    n->film_exposure = 0.0f;
    n->preset_section = 0;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_dcpprofile_params_t);
    *new_version = 12;
    return 0;
  }

  // version 10 has no contrast, texture, vibrance, saturation or lum sliders
  if(old_version == 10)
  {
    dt_iop_dcpprofile_params_t *n = calloc(1, sizeof(dt_iop_dcpprofile_params_t));
    memcpy(n, old_params, sizeof(dt_iop_dcpprofile_params_v10_t));
    *new_params = n;
    *new_params_size = sizeof(dt_iop_dcpprofile_params_t);
    *new_version = 11;
    return 0;
  }

  // version 9's print was a whole film print (paper, negative gamma, print
  // exposure): keep its switch, with the latitude's defaults
  if(old_version == 8 || old_version == 9)
  {
    dt_iop_dcpprofile_params_t *n = calloc(1, sizeof(dt_iop_dcpprofile_params_t));
    memcpy(n, old_params, sizeof(dt_iop_dcpprofile_params_v8_t));
    n->print_on = old_version == 9 ? *(const gboolean *)((const char *)old_params + sizeof(dt_iop_dcpprofile_params_v8_t)) : FALSE;
    n->print_white = 0.853f;
    n->print_black = 0.0055f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_dcpprofile_params_t);
    *new_version = 10;
    return 0;
  }

  // version 7 has no section switches: all on
  if(old_version == 7)
  {
    dt_iop_dcpprofile_params_t *n = calloc(1, sizeof(dt_iop_dcpprofile_params_t));
    memcpy(n, old_params, sizeof(dt_iop_dcpprofile_params_v7_t));
    n->wb_on = n->tone_on = n->presence_on = n->grade_on = TRUE;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_dcpprofile_params_t);
    *new_version = 8;
    return 0;
  }

  // version 6 has no color grading
  if(old_version == 6)
  {
    dt_iop_dcpprofile_params_t *n = calloc(1, sizeof(dt_iop_dcpprofile_params_t));
    memcpy(n, old_params, sizeof(dt_iop_dcpprofile_params_v6_t));
    n->blending = 50.0f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_dcpprofile_params_t);
    *new_version = 7;
    return 0;
  }

  // version 5 has no dehaze
  if(old_version == 5)
  {
    dt_iop_dcpprofile_params_t *n = calloc(1, sizeof(dt_iop_dcpprofile_params_t));
    memcpy(n, old_params, sizeof(dt_iop_dcpprofile_params_v5_t));
    n->dehaze = 0.0f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_dcpprofile_params_t);
    *new_version = 6;
    return 0;
  }

  // version 4 has no clarity
  if(old_version == 4)
  {
    dt_iop_dcpprofile_params_t *n = calloc(1, sizeof(dt_iop_dcpprofile_params_t));
    memcpy(n, old_params, sizeof(dt_iop_dcpprofile_params_v4_t));
    n->clarity = 0.0f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_dcpprofile_params_t);
    *new_version = 5;
    return 0;
  }

  // all three render with Adobe Standard, versions 1 and 2 with the as-shot
  // white balance
  if(old_version == 3)
  {
    dt_iop_dcpprofile_params_t *n = calloc(1, sizeof(dt_iop_dcpprofile_params_t));
    memcpy(n, old_params, sizeof(dt_iop_dcpprofile_params_v3_t));
    n->profile = DCP_PROFILE_ADOBE_STANDARD;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_dcpprofile_params_t);
    *new_version = 4;
    return 0;
  }
  if(old_version == 1 || old_version == 2)
  {
    dt_iop_dcpprofile_params_t *n = calloc(1, sizeof(dt_iop_dcpprofile_params_t));
    if(old_version == 1)
    {
      const dt_iop_dcpprofile_params_v1_t *o = old_params;
      n->exposure = o->exposure;
      n->auto_black = o->auto_black;
      n->black = o->black;
      n->look_table = o->look_table;
      n->tone_curve = o->tone_curve;
    }
    else
      memcpy(n, old_params, sizeof(dt_iop_dcpprofile_params_v2_t));
    n->as_shot = TRUE;
    n->temperature = 5500.0f;
    n->tint = 0.0f;
    n->profile = DCP_PROFILE_ADOBE_STANDARD;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_dcpprofile_params_t);
    *new_version = 4;
    return 0;
  }
  return 1;
}


const char *name()
{
  return _("lightroom develop");
}

const char *aliases()
{
  return _("dcp|camera profile|adobe standard|lightroom|camera raw");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description
    (self, _("render with an Adobe camera profile, the way Lightroom does"),
     _("corrective"),
     _("linear, RGB, scene-referred"),
     _("non-linear, RGB"),
     _("linear, RGB, display-referred"));
}

int default_group()
{
  return IOP_GROUP_BASIC | IOP_GROUP_TONE;
}

int flags()
{
  // no IOP_FLAGS_ALLOW_TILING: the ToneMap's mask, the exposure split, Contrast's
  // key and Dehaze's airlight are whole-image statistics, so the pipe never tiles
  // this module (a tile would get its own)
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_ONE_INSTANCE;
}

// lens.cc's params version (DT_MODULE_INTROSPECTION), for when lens is not
// loaded yet: presets are created as modules load, alphabetically. Check it on
// rebase.
#define LENS_PARAMS_VERSION 10

// the module's defaults, as the introspection's $DEFAULTs give them, for presets
static dt_iop_dcpprofile_params_t _defaults(void)
{
  return (dt_iop_dcpprofile_params_t){ .auto_black = TRUE, .look_table = TRUE, .tone_curve = TRUE,
                                       .as_shot = TRUE, .temperature = 5500.0f,
                                       .profile = DCP_PROFILE_ADOBE_STANDARD, .blending = 50.0f,
                                       .wb_on = TRUE, .tone_on = TRUE, .presence_on = TRUE,
                                       .print_white = 0.9f, .print_black = 0.007f,
                                       .film_stock = DCP_FILM_PORTRA_400, .film_amount = 100.0f,
                                       .film_data = DCP_FILM_DATA };
}

void init_presets(dt_iop_module_so_t *self)
{
  // auto-applied in the camera profile workflow, in place of a tone mapper
  self->pref_based_presets = TRUE;

  // and with it the lens module, for the corrections embedded in the raw, as
  // Lightroom applies them. lens.cc cannot call the presets API (C++), so its
  // preset lives here; delete it first so it goes away with the workflow.
  sqlite3_stmt *stmt;
  DT_DEBUG_SQLITE3_PREPARE_V2(dt_database_get(darktable.db),
                              "DELETE FROM data.presets"
                              " WHERE writeprotect = 1 AND operation = 'lens' AND name = ?1",
                              -1, &stmt, NULL);
  DT_DEBUG_SQLITE3_BIND_TEXT(stmt, 1, BUILTIN_PRESET("camera profile default"), -1,
                             SQLITE_TRANSIENT);
  sqlite3_step(stmt);
  sqlite3_finalize(stmt);

  // Lucas's everyday tone sliders; like every preset here it changes only its
  // section (preset_section, _merge_preset)
  dt_iop_dcpprofile_params_t combo = _defaults();
  combo.highlights = 100.0f;
  combo.shadows = -100.0f;
  combo.whites = -100.0f;
  combo.blacks = 100.0f;
  combo.preset_section = SECTION_TONE + 1;
  dt_gui_presets_add_generic(_("highlights +100, shadows -100, whites -100, blacks +100"), self->op,
                             self->version(), &combo, sizeof(combo), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // a film stock: the film section on with that stock
  for(int k = 0; k < DCP_FILM_COUNT; k++)
  {
    if(!_film_names[k]) continue;
    dt_iop_dcpprofile_params_t film = _defaults();
    film.film_on = TRUE;
    film.film_stock = k;
    film.preset_section = SECTION_FILM + 1;
    gchar *name = g_strdup_printf("%s | %s", _("film"), _film_names[k]);
    (dt_gui_presets_add_generic)(name, self->op, self->version(), &film, sizeof(film), TRUE,
                                 DEVELOP_BLEND_CS_RGB_SCENE);
    g_free(name);
  }

  if(!dt_is_camera_profile_workflow()) return;

  dt_gui_presets_add_generic(_("camera profile default"), self->op, self->version(),
                             NULL, 0, TRUE, DEVELOP_BLEND_CS_RGB_SCENE);
  dt_gui_presets_update_format(BUILTIN_PRESET("camera profile default"), self->op,
                               self->version(), FOR_RAW);
  dt_gui_presets_update_autoapply(BUILTIN_PRESET("camera profile default"),
                                  self->op, self->version(), TRUE);

  // empty params: the lens module's defaults, which prefer embedded metadata
  const dt_dev_operation_t lens_op = "lens";
  const dt_iop_module_so_t *lens = dt_iop_get_module_so(lens_op);
  const int lens_version = lens ? lens->version() : LENS_PARAMS_VERSION;
  dt_gui_presets_add_generic(_("camera profile default"), lens_op, lens_version,
                             NULL, 0, TRUE, DEVELOP_BLEND_CS_RGB_SCENE);
  dt_gui_presets_update_format(BUILTIN_PRESET("camera profile default"), lens_op,
                               lens_version, FOR_RAW);
  dt_gui_presets_update_autoapply(BUILTIN_PRESET("camera profile default"),
                                  lens_op, lens_version, TRUE);
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

/* ---------------------------------------------------------------------- */
/* 3x3 double matrices                                                     */

static void _mat_mul(double out[3][3], const double a[3][3], const double b[3][3])
{
  double t[3][3];
  for(int i = 0; i < 3; i++)
    for(int j = 0; j < 3; j++)
      t[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
  memcpy(out, t, sizeof(t));
}

static gboolean _mat_inv(double out[3][3], const double m[3][3])
{
  const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                     - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                     + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  if(fabs(det) < 1e-12) return FALSE;
  double t[3][3];
  t[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det;
  t[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det;
  t[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
  t[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det;
  t[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
  t[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det;
  t[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det;
  t[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det;
  t[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;
  memcpy(out, t, sizeof(t));
  return TRUE;
}

static void _mat_vec(double out[3], const double m[3][3], const double v[3])
{
  double t[3];
  for(int i = 0; i < 3; i++) t[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
  memcpy(out, t, sizeof(t));
}

// linear ProPhoto (ROMM) <-> XYZ, D50
static const double _prophoto_to_xyz[3][3] = { { 0.7976749, 0.1351917, 0.0313534 },
                                               { 0.2880402, 0.7118741, 0.0000857 },
                                               { 0.0000000, 0.0000000, 0.8252100 } };
static const double _d50[3] = { 0.9642, 1.0, 0.8249 };

/* ---------------------------------------------------------------------- */
/* DCP reading: a TIFF-structured tag set, everything in IFD0              */

typedef struct dcp_profile_t
{
  char name[128];
  int illuminant[2];
  gboolean has_cm[2], has_fm[2], has_cc[2];
  double cm[2][3][3], fm[2][3][3], cc[2][3][3];
  int hsm_dims[3], look_dims[3];
  int hsm_encoding, look_encoding;
  float *hsm[2], *look;
  float *curve;          // ProfileToneCurve, (x, y) pairs
  int curve_n;           // its points
  int default_black_render;  // DefaultBlackRender: 0 auto, 1 none
  float baseline_offset;
} dcp_profile_t;

typedef struct dcp_reader_t
{
  const guchar *buf;
  size_t len;
  gboolean be;
} dcp_reader_t;

static gboolean _rd_ok(const dcp_reader_t *r, const size_t at, const size_t n)
{
  return at + n <= r->len && at + n >= at;
}

static uint16_t _rd16(const dcp_reader_t *r, const size_t at)
{
  const guchar *p = r->buf + at;
  return r->be ? (p[0] << 8) | p[1] : (p[1] << 8) | p[0];
}

static uint32_t _rd32(const dcp_reader_t *r, const size_t at)
{
  const guchar *p = r->buf + at;
  return r->be ? ((uint32_t)p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]
               : ((uint32_t)p[3] << 24) | (p[2] << 16) | (p[1] << 8) | p[0];
}

static const int _type_size[13] = { 0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8 };

// the value of element i of a tag, as a double
static double _rd_value(const dcp_reader_t *r, const int type, const size_t at, const int i)
{
  switch(type)
  {
    case 3: return _rd16(r, at + 2 * i);
    case 4: return _rd32(r, at + 4 * i);
    case 5:
    {
      const uint32_t d = _rd32(r, at + 8 * i + 4);
      return d ? (double)_rd32(r, at + 8 * i) / d : 0.0;
    }
    case 10:
    {
      const int32_t d = (int32_t)_rd32(r, at + 8 * i + 4);
      return d ? (double)(int32_t)_rd32(r, at + 8 * i) / d : 0.0;
    }
    case 11:
    {
      const uint32_t u = _rd32(r, at + 4 * i);
      float f;
      memcpy(&f, &u, sizeof(f));
      return f;
    }
    default: return 0.0;
  }
}

static float *_rd_floats(const dcp_reader_t *r, const int type, const size_t at, const int n)
{
  float *out = g_malloc(sizeof(float) * n);
  for(int i = 0; i < n; i++) out[i] = _rd_value(r, type, at, i);
  return out;
}

static void _dcp_free(dcp_profile_t *p)
{
  g_free(p->hsm[0]);
  g_free(p->hsm[1]);
  g_free(p->look);
  g_free(p->curve);
  memset(p, 0, sizeof(*p));
}

static gboolean _dcp_load(const char *path, dcp_profile_t *p)
{
  memset(p, 0, sizeof(*p));
  gchar *buf = NULL;
  gsize len = 0;
  if(!g_file_get_contents(path, &buf, &len, NULL)) return FALSE;

  dcp_reader_t r = { (const guchar *)buf, len, buf[0] == 'M' };
  gboolean ok = len > 8 && (buf[0] == 'I' || buf[0] == 'M');
  const uint32_t ifd = ok ? _rd32(&r, 4) : 0;
  ok = ok && _rd_ok(&r, ifd, 2);
  const int entries = ok ? _rd16(&r, ifd) : 0;
  ok = ok && _rd_ok(&r, ifd + 2, 12 * (size_t)entries);

  for(int e = 0; ok && e < entries; e++)
  {
    const size_t at = ifd + 2 + 12 * (size_t)e;
    const int tag = _rd16(&r, at), type = _rd16(&r, at + 2);
    const uint32_t n = _rd32(&r, at + 4);
    if(type < 1 || type > 12) continue;
    const size_t size = (size_t)_type_size[type] * n;
    const size_t data = size <= 4 ? at + 8 : _rd32(&r, at + 8);
    if(!_rd_ok(&r, data, size)) continue;

    switch(tag)
    {
      case 50721: case 50722: // ColorMatrix1/2
      case 50964: case 50965: // ForwardMatrix1/2
      case 50723: case 50724: // CameraCalibration1/2
      {
        if(n != 9) break;
        const int k = (tag == 50722 || tag == 50965 || tag == 50724) ? 1 : 0;
        double (*m)[3] = tag <= 50722 ? p->cm[k] : tag >= 50964 ? p->fm[k] : p->cc[k];
        for(int i = 0; i < 9; i++) m[i / 3][i % 3] = _rd_value(&r, type, data, i);
        if(tag <= 50722) p->has_cm[k] = TRUE;
        else if(tag >= 50964) p->has_fm[k] = TRUE;
        else p->has_cc[k] = TRUE;
        break;
      }
      case 50778: p->illuminant[0] = _rd_value(&r, type, data, 0); break;
      case 50779: p->illuminant[1] = _rd_value(&r, type, data, 0); break;
      case 50936: // ProfileName, not necessarily NUL-terminated within the tag
      {
        const size_t l = MIN(size, sizeof(p->name) - 1);
        memcpy(p->name, r.buf + data, l);
        p->name[l] = '\0';
        break;
      }
      case 50937: case 50981: // ProfileHueSatMapDims, ProfileLookTableDims
      {
        int *d = tag == 50937 ? p->hsm_dims : p->look_dims;
        for(int i = 0; i < 3 && i < (int)n; i++) d[i] = _rd_value(&r, type, data, i);
        if(n == 2) d[2] = 1;
        break;
      }
      case 50938: g_free(p->hsm[0]); p->hsm[0] = _rd_floats(&r, type, data, n); p->hsm_dims[2] = p->hsm_dims[2] ? p->hsm_dims[2] : 1;
        if((int)n != 3 * p->hsm_dims[0] * p->hsm_dims[1] * MAX(p->hsm_dims[2], 1)) { g_free(p->hsm[0]); p->hsm[0] = NULL; }
        break;
      case 50939: g_free(p->hsm[1]); p->hsm[1] = _rd_floats(&r, type, data, n);
        if((int)n != 3 * p->hsm_dims[0] * p->hsm_dims[1] * MAX(p->hsm_dims[2], 1)) { g_free(p->hsm[1]); p->hsm[1] = NULL; }
        break;
      case 50982: g_free(p->look); p->look = _rd_floats(&r, type, data, n);
        if((int)n != 3 * p->look_dims[0] * p->look_dims[1] * MAX(p->look_dims[2], 1)) { g_free(p->look); p->look = NULL; }
        break;
      case 50940: // ProfileToneCurve: Adobe Standard has none (the ACR3 default then)
        if(n >= 4 && n % 2 == 0)
        {
          g_free(p->curve);
          p->curve = _rd_floats(&r, type, data, n);
          p->curve_n = n / 2;
        }
        break;
      case 51110: p->default_black_render = _rd_value(&r, type, data, 0); break;
      case 51107: p->hsm_encoding = _rd_value(&r, type, data, 0); break;
      case 51108: p->look_encoding = _rd_value(&r, type, data, 0); break;
      case 51109: p->baseline_offset = _rd_value(&r, type, data, 0); break;
      default: break;
    }
  }
  g_free(buf);
  ok = ok && (p->has_fm[0] || p->has_fm[1]) && (p->has_cm[0] || p->has_cm[1]);
  if(!ok) _dcp_free(p);
  return ok;
}

// the parsed profiles by path, shared by every pipe and image: a .dcp is
// read once, not at every commit. A file replaced on disk (its mtime or
// size changed) is read again; the old parse stays allocated until exit,
// since a commit on another pipe may still be reading it.
typedef struct dcp_cache_entry_t
{
  dcp_profile_t prof;
  gint64 mtime, size;
} dcp_cache_entry_t;

static GHashTable *_dcp_cache = NULL; // path -> dcp_cache_entry_t*
static GList *_dcp_cache_old = NULL;  // replaced entries
static dt_pthread_mutex_t _dcp_cache_lock;

static void _dcp_cache_entry_free(gpointer data)
{
  dcp_cache_entry_t *e = data;
  _dcp_free(&e->prof);
  g_free(e);
}

// takes path out of the cache without freeing its entry
static void _dcp_cache_retire(const char *path, dcp_cache_entry_t *e)
{
  gpointer key = NULL;
  if(g_hash_table_lookup_extended(_dcp_cache, path, &key, NULL) && g_hash_table_steal(_dcp_cache, path))
    g_free(key);
  _dcp_cache_old = g_list_prepend(_dcp_cache_old, e);
}

// the profile at path, or NULL when missing or unreadable. The pointer is
// shared and its tables read only; copy the struct to edit the matrices
// (_calibrate).
static const dcp_profile_t *_dcp_get(const char *path)
{
  GStatBuf st;
  if(!path || g_stat(path, &st)) return NULL;
  dt_pthread_mutex_lock(&_dcp_cache_lock);
  if(!_dcp_cache) _dcp_cache = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, _dcp_cache_entry_free);
  dcp_cache_entry_t *e = g_hash_table_lookup(_dcp_cache, path);
  if(e && e->mtime == (gint64)st.st_mtime && e->size == (gint64)st.st_size)
  {
    dt_pthread_mutex_unlock(&_dcp_cache_lock);
    return &e->prof;
  }
  if(e) _dcp_cache_retire(path, e);
  dcp_cache_entry_t *n = g_malloc0(sizeof(dcp_cache_entry_t));
  if(!_dcp_load(path, &n->prof))
  {
    g_free(n);
    dt_pthread_mutex_unlock(&_dcp_cache_lock);
    return NULL;
  }
  n->mtime = st.st_mtime;
  n->size = st.st_size;
  g_hash_table_insert(_dcp_cache, g_strdup(path), n);
  dt_pthread_mutex_unlock(&_dcp_cache_lock);
  return &n->prof;
}

static void _dcp_cache_cleanup(void)
{
  dt_pthread_mutex_lock(&_dcp_cache_lock);
  if(_dcp_cache) g_hash_table_destroy(_dcp_cache);
  _dcp_cache = NULL;
  g_list_free_full(_dcp_cache_old, _dcp_cache_entry_free);
  _dcp_cache_old = NULL;
  dt_pthread_mutex_unlock(&_dcp_cache_lock);
}

/* ---------------------------------------------------------------------- */
/* white balance and illuminant interpolation, as the DNG SDK does it      */

static double _illuminant_cct(const int code)
{
  switch(code)
  {
    case 1: case 9: case 20: return 5503.0;
    case 2: case 18: return 4874.0;
    case 3: case 17: return 2856.0;
    case 4: return 5500.0;
    case 10: case 21: return 6504.0;
    case 11: case 22: return 7504.0;
    case 19: return 6774.0;
    case 23: return 5003.0;
    case 24: return 3200.0;
    default: return 0.0;
  }
}

// weight of calibration 1, linear in reciprocal temperature
static double _illuminant_weight(const dcp_profile_t *p, const double cct)
{
  const double c1 = _illuminant_cct(p->illuminant[0]), c2 = _illuminant_cct(p->illuminant[1]);
  if(c1 <= 0.0 || c2 <= 0.0 || c1 == c2) return p->has_fm[1] ? 0.0 : 1.0;
  return CLAMPS((1.0 / cct - 1.0 / c2) / (1.0 / c1 - 1.0 / c2), 0.0, 1.0);
}

static void _blend(double out[3][3], const double a[3][3], const gboolean has_a,
                   const double b[3][3], const gboolean has_b, const double w)
{
  for(int i = 0; i < 3; i++)
    for(int j = 0; j < 3; j++)
    {
      if(has_a && has_b) out[i][j] = w * a[i][j] + (1.0 - w) * b[i][j];
      else if(has_a) out[i][j] = a[i][j];
      else if(has_b) out[i][j] = b[i][j];
      else out[i][j] = i == j;
    }
}

// Robertson's isotemperature lines (Wyszecki & Stiles), as in dng_temperature.cpp
static const double _robertson[31][4] = {
  { 0, 0.18006, 0.26352, -0.24341 },   { 10, 0.18066, 0.26589, -0.25479 },
  { 20, 0.18133, 0.26846, -0.26876 },  { 30, 0.18208, 0.27119, -0.28539 },
  { 40, 0.18293, 0.27407, -0.30470 },  { 50, 0.18388, 0.27709, -0.32675 },
  { 60, 0.18494, 0.28021, -0.35156 },  { 70, 0.18611, 0.28342, -0.37915 },
  { 80, 0.18740, 0.28668, -0.40955 },  { 90, 0.18880, 0.28997, -0.44278 },
  { 100, 0.19032, 0.29326, -0.47888 }, { 125, 0.19462, 0.30141, -0.58204 },
  { 150, 0.19962, 0.30921, -0.70471 }, { 175, 0.20525, 0.31647, -0.84901 },
  { 200, 0.21142, 0.32312, -1.0182 },  { 225, 0.21807, 0.32909, -1.2168 },
  { 250, 0.22511, 0.33439, -1.4512 },  { 275, 0.23247, 0.33904, -1.7298 },
  { 300, 0.24010, 0.34308, -2.0637 },  { 325, 0.24792, 0.34655, -2.4681 },
  { 350, 0.25591, 0.34951, -2.9641 },  { 375, 0.26400, 0.35200, -3.5814 },
  { 400, 0.27218, 0.35407, -4.3633 },  { 425, 0.28039, 0.35577, -5.3762 },
  { 450, 0.28863, 0.35714, -6.7262 },  { 475, 0.29685, 0.35823, -8.5955 },
  { 500, 0.30505, 0.35907, -11.324 },  { 525, 0.31320, 0.35968, -15.628 },
  { 550, 0.32129, 0.36011, -23.325 },  { 575, 0.32931, 0.36038, -40.770 },
  { 600, 0.33724, 0.36051, -116.45 } };

static double _cct_from_xy(const double x, const double y)
{
  const double d = 1.5 - x + 6.0 * y;
  const double u = 2.0 * x / d, v = 3.0 * y / d;
  double last_dt = 0.0;
  for(int i = 1; i < 31; i++)
  {
    double du = 1.0, dv = _robertson[i][3];
    const double len = hypot(du, dv);
    du /= len;
    dv /= len;
    double dt = -(u - _robertson[i][1]) * dv + (v - _robertson[i][2]) * du;
    if(dt <= 0.0 || i == 30)
    {
      dt = -MIN(dt, 0.0);
      const double f = i == 1 ? 0.0 : dt / (last_dt + dt);
      const double mired = _robertson[i - 1][0] * f + _robertson[i][0] * (1.0 - f);
      return 1.0e6 / mired;
    }
    last_dt = dt;
  }
  return 6504.0;
}

#define TINT_SCALE (-3000.0)  // dng_temperature's kTintScale

// temperature (K) and tint of a white, the way Lightroom shows them
// (dng_temperature::Set_xy_coord)
static void _temp_tint_from_xy(const double x, const double y, double *const temp, double *const tint)
{
  const double d = 1.5 - x + 6.0 * y;
  const double u = 2.0 * x / d, v = 3.0 * y / d;
  double last_dt = 0.0, last_du = 0.0, last_dv = 0.0;
  for(int i = 1; i < 31; i++)
  {
    double du = 1.0, dv = _robertson[i][3];
    const double len = hypot(du, dv);
    du /= len;
    dv /= len;
    double dt = -(u - _robertson[i][1]) * dv + (v - _robertson[i][2]) * du;
    if(dt <= 0.0 || i == 30)
    {
      dt = -MIN(dt, 0.0);
      const double f = i == 1 ? 0.0 : dt / (last_dt + dt);
      *temp = 1.0e6 / (_robertson[i - 1][0] * f + _robertson[i][0] * (1.0 - f));
      const double uu = u - (_robertson[i - 1][1] * f + _robertson[i][1] * (1.0 - f));
      const double vv = v - (_robertson[i - 1][2] * f + _robertson[i][2] * (1.0 - f));
      du = du * (1.0 - f) + last_du * f;
      dv = dv * (1.0 - f) + last_dv * f;
      const double l = hypot(du, dv);
      *tint = (uu * du / l + vv * dv / l) * TINT_SCALE;
      return;
    }
    last_dt = dt;
    last_du = du;
    last_dv = dv;
  }
}

// and back (dng_temperature::Get_xy_coord)
static void _xy_from_temp_tint(const double temp, const double tint, double *const x, double *const y)
{
  const double r = 1.0e6 / temp, offset = tint / TINT_SCALE;
  for(int i = 0; i < 30; i++)
  {
    if(r < _robertson[i + 1][0] || i == 29)
    {
      const double f = (_robertson[i + 1][0] - r) / (_robertson[i + 1][0] - _robertson[i][0]);
      double u = _robertson[i][1] * f + _robertson[i + 1][1] * (1.0 - f);
      double v = _robertson[i][2] * f + _robertson[i + 1][2] * (1.0 - f);
      const double l1 = hypot(1.0, _robertson[i][3]), l2 = hypot(1.0, _robertson[i + 1][3]);
      double uu = f / l1 + (1.0 - f) / l2;
      double vv = _robertson[i][3] / l1 * f + _robertson[i + 1][3] / l2 * (1.0 - f);
      const double l3 = hypot(uu, vv);
      u += uu / l3 * offset;
      v += vv / l3 * offset;
      *x = 1.5 * u / (u - 4.0 * v + 2.0);
      *y = v / (u - 4.0 * v + 2.0);
      return;
    }
  }
}

// XYZ -> camera for a white of chromaticity (x, y): CameraCalibration x
// ColorMatrix, interpolated at its temperature (dng_color_spec::FindXYZtoCamera)
static gboolean _xyz_to_camera(const dcp_profile_t *p, const double x, const double y, double m[3][3])
{
  const double w = _illuminant_weight(p, _cct_from_xy(x, y));
  double cm[3][3], cc[3][3];
  _blend(cm, p->cm[0], p->has_cm[0], p->cm[1], p->has_cm[1], w);
  _blend(cc, p->cc[0], p->has_cc[0], p->cc[1], p->has_cc[1], w);
  _mat_mul(m, cc, cm);
  return TRUE;
}

// the camera neutral (green = 1) of a white (dng_color_spec::SetWhiteXY)
static gboolean _neutral_from_xy(const dcp_profile_t *p, const double x, const double y, double neutral[3])
{
  double m[3][3];
  if(y <= 0.0 || !_xyz_to_camera(p, x, y, m)) return FALSE;
  const double xyz[3] = { x / y, 1.0, (1.0 - x - y) / y };
  _mat_vec(neutral, m, xyz);
  const double g = neutral[1];
  if(!(g > 0.0)) return FALSE;
  for(int k = 0; k < 3; k++) neutral[k] /= g;
  return neutral[0] > 0.0 && neutral[2] > 0.0;
}

// the chromaticity of a camera neutral, iterating the ColorMatrix
// interpolation (dng_color_spec::NeutralToXY)
static void _white_xy(const dcp_profile_t *p, const double neutral[3], double *const wx, double *const wy)
{
  double x = 0.3457, y = 0.3585;
  for(int it = 0; it < 30; it++)
  {
    const double w = _illuminant_weight(p, _cct_from_xy(x, y));
    double cm[3][3], cc[3][3], m[3][3], inv[3][3], xyz[3];
    _blend(cm, p->cm[0], p->has_cm[0], p->cm[1], p->has_cm[1], w);
    _blend(cc, p->cc[0], p->has_cc[0], p->cc[1], p->has_cc[1], w);
    _mat_mul(m, cc, cm);
    if(!_mat_inv(inv, m)) break;
    _mat_vec(xyz, inv, neutral);
    const double s = xyz[0] + xyz[1] + xyz[2];
    if(s <= 0.0) break;
    const double nx = xyz[0] / s, ny = xyz[1] / s;
    const gboolean done = fabs(nx - x) + fabs(ny - y) < 1e-7;
    x = nx;
    y = ny;
    if(done) break;
  }
  *wx = x;
  *wy = y;
}


/* ---------------------------------------------------------------------- */
/* hue / saturation / value tables                                         */

static inline float _srgb_encode(const float x)
{
  return x <= 0.0031308f ? x * 12.92f : 1.055f * powf(fmaxf(x, 0.0f), 1.0f / 2.4f) - 0.055f;
}

static inline float _srgb_decode(const float x)
{
  return x <= 0.04045f ? x / 12.92f : powf((x + 0.055f) / 1.055f, 2.4f);
}

// RefBaselineHueSatMap: look up (hue shift, sat scale, value scale) by
// trilinear interpolation over hue (wrapping), saturation and value
// a table with sRGB encoding (ProfileLookTableEncoding = 1, the camera-matching
// profiles') takes hue and saturation from linear RGB and only its value axis
// sRGB-encoded, for the lookup and for the value scale (as the DNG SDK's
// RefBaselineHueSatMap does). Encoding all three channels first put PROVIA's
// renders x8 0.94 from Lightroom's, too green; this way 0.40.
static inline void _apply_table(const dcp_table_t *const t, float rgb[3])
{
  float c[3];
  for(int k = 0; k < 3; k++) c[k] = fmaxf(rgb[k], 0.0f);

  const float v = fmaxf(c[0], fmaxf(c[1], c[2]));
  const float gap = v - fminf(c[0], fminf(c[1], c[2]));
  float s = v > 0.0f ? gap / v : 0.0f;
  float h = 0.0f;
  if(gap > 0.0f)
  {
    if(c[0] >= v) h = (c[1] - c[2]) / gap;
    else if(c[1] >= v) h = 2.0f + (c[2] - c[0]) / gap;
    else h = 4.0f + (c[0] - c[1]) / gap;
    h = fmodf(h + 6.0f, 6.0f);
  }

  const float hs = t->hue < 2 ? 0.0f : h * t->hue / 6.0f;
  int h0 = (int)floorf(hs);
  const float hf = hs - h0;
  h0 = ((h0 % t->hue) + t->hue) % t->hue;
  const int h1 = (h0 + 1) % t->hue;

  const float s_scale = t->sat - 1;
  const float ss = CLAMPS(s * s_scale, 0.0f, s_scale);
  const int s0 = CLAMPS((int)floorf(ss), 0, MAX(t->sat - 2, 0));
  const float sf = ss - s0;
  const int s1 = MIN(s0 + 1, t->sat - 1);

  int v0 = 0, v1 = 0;
  float vf = 0.0f;
  if(t->val >= 2)
  {
    const float v_scale = t->val - 1;
    const float vi = t->srgb ? _srgb_encode(v) : v;
    const float vs = CLAMPS(vi * v_scale, 0.0f, v_scale);
    v0 = CLAMPS((int)floorf(vs), 0, t->val - 2);
    vf = vs - v0;
    v1 = v0 + 1;
  }

  float delta[3] = { 0.0f, 0.0f, 0.0f };
  for(int dv = 0; dv < (t->val >= 2 ? 2 : 1); dv++)
    for(int dh = 0; dh < 2; dh++)
      for(int ds = 0; ds < 2; ds++)
      {
        const float w = (dv ? vf : 1.0f - vf) * (dh ? hf : 1.0f - hf) * (ds ? sf : 1.0f - sf);
        const float *e = t->data + 3 * (((size_t)(dv ? v1 : v0) * t->hue + (dh ? h1 : h0)) * t->sat
                                        + (ds ? s1 : s0));
        for(int k = 0; k < 3; k++) delta[k] += w * e[k];
      }

  h = fmodf(h + delta[0] / 60.0f, 6.0f);
  if(h < 0.0f) h += 6.0f;
  s = CLAMPS(s * delta[1], 0.0f, 1.0f);
  const float vv = t->srgb ? _srgb_decode(fmaxf(_srgb_encode(v) * delta[2], 0.0f)) : fmaxf(v * delta[2], 0.0f);

  const int sector = ((int)floorf(h)) % 6;
  const float f = h - floorf(h);
  const float pp = vv * (1.0f - s), q = vv * (1.0f - s * f), tt = vv * (1.0f - s * (1.0f - f));
  float out[3];
  switch(sector)
  {
    case 0: out[0] = vv; out[1] = tt; out[2] = pp; break;
    case 1: out[0] = q; out[1] = vv; out[2] = pp; break;
    case 2: out[0] = pp; out[1] = vv; out[2] = tt; break;
    case 3: out[0] = pp; out[1] = q; out[2] = vv; break;
    case 4: out[0] = tt; out[1] = pp; out[2] = vv; break;
    default: out[0] = vv; out[1] = pp; out[2] = q; break;
  }
  for(int k = 0; k < 3; k++) rgb[k] = out[k];
}

/* ---------------------------------------------------------------------- */
/* tone curve, hue preserving (RefBaselineRGBTone)                         */

// the profile's tone curve, sampled at x = i / (DCP_ACR3_CURVE_SIZE - 1)
static inline float _curve(const float *const lut, const float x)
{
  const float f = CLAMPS(x, 0.0f, 1.0f) * (DCP_ACR3_CURVE_SIZE - 1);
  const int i = MIN((int)f, DCP_ACR3_CURVE_SIZE - 2);
  const float t = f - i;
  return lut[i] + t * (lut[i + 1] - lut[i]);
}

// ProfileToneCurve as the DNG SDK interpolates it (dng_spline_solver: slopes
// from a tridiagonal solve, Hermite segments, clamped at the end points;
// basictones-reference/codex/tools/profile_tone_curve_ref.py), sampled into lut
static void _profile_curve_lut(const float *const pts, const int n, float *const lut)
{
  double *x = g_new(double, n), *y = g_new(double, n), *s = g_new0(double, n);
  double *lo = g_new0(double, n), *up = g_new0(double, n), *rhs = g_new0(double, n);
  for(int i = 0; i < n; i++)
  {
    x[i] = pts[2 * i];
    y[i] = pts[2 * i + 1];
  }
  double width = x[1] - x[0], secant = (y[1] - y[0]) / width;
  s[0] = secant;
  for(int i = 2; i < n; i++)
  {
    const double nw = x[i] - x[i - 1], ns = (y[i] - y[i - 1]) / nw;
    s[i - 1] = (secant * nw + ns * width) / (width + nw);
    width = nw;
    secant = ns;
  }
  s[n - 1] = 2.0 * secant - s[n - 2];
  s[0] = 2.0 * s[0] - s[1];
  if(n > 2)
  {
    up[0] = 0.5;
    lo[n - 1] = 0.5;
    rhs[0] = 0.75 * (s[0] + s[1]);
    rhs[n - 1] = 0.75 * (s[n - 2] + s[n - 1]);
    for(int i = 1; i < n - 1; i++)
    {
      const double span = 2.0 * (x[i + 1] - x[i - 1]);
      lo[i] = (x[i + 1] - x[i]) / span;
      up[i] = (x[i] - x[i - 1]) / span;
      rhs[i] = 1.5 * s[i];
    }
    for(int i = 1; i < n; i++)
    {
      const double div = 1.0 - up[i - 1] * lo[i];
      if(i != n - 1) up[i] /= div;
      rhs[i] = (rhs[i] - rhs[i - 1] * lo[i]) / div;
    }
    for(int i = n - 2; i >= 0; i--) rhs[i] -= up[i] * rhs[i + 1];
    memcpy(s, rhs, sizeof(double) * n);
  }
  int j = 1;
  for(int k = 0; k < DCP_ACR3_CURVE_SIZE; k++)
  {
    const double v = (double)k / (DCP_ACR3_CURVE_SIZE - 1);
    if(v <= x[0]) { lut[k] = y[0]; continue; }
    if(v >= x[n - 1]) { lut[k] = y[n - 1]; continue; }
    while(j < n - 1 && x[j] < v) j++;
    const int l = j - 1;
    const double w = x[j] - x[l], b = (v - x[l]) / w, c = (x[j] - v) / w;
    lut[k] = (y[l] * (2.0 - c + b) + s[l] * w * b) * c * c + (y[j] * (2.0 - b + c) - s[j] * w * c) * b * b;
  }
  g_free(x); g_free(y); g_free(s); g_free(lo); g_free(up); g_free(rhs);
}

// curve the largest and smallest channels, and put the middle one at the
// same relative position between them
static inline void _rgb_tone(float rgb[3], const float *const lut)
{
  const float hi = fmaxf(rgb[0], fmaxf(rgb[1], rgb[2]));
  const float lo = fminf(rgb[0], fminf(rgb[1], rgb[2]));
  const float thi = _curve(lut, hi), tlo = _curve(lut, lo);
  const float span = hi > lo ? hi - lo : 1.0f;
  for(int k = 0; k < 3; k++)
  {
    const float c = rgb[k];
    rgb[k] = c >= hi ? thi : c <= lo ? tlo : tlo + (thi - tlo) * (c - lo) / span;
  }
}

/* ---------------------------------------------------------------------- */

static gchar *_profile_path(const dt_image_t *img, const dt_iop_dcpprofile_profile_t profile)
{
  const char *conf = dt_conf_get_string_const("plugins/darkroom/dcpprofile/path");
  if(conf && *conf) return g_strdup(conf);
  char configdir[PATH_MAX] = { 0 };
  dt_loc_get_user_config_dir(configdir, sizeof(configdir));
  const int k = (int)profile >= 0 && (int)profile < (int)G_N_ELEMENTS(_profile_names) ? (int)profile : 0;
  gchar *file = g_strdup_printf("%s %s %s.dcp", img->camera_maker, img->camera_model, _profile_names[k]);
  gchar *path = g_build_filename(configdir, "dcp", file, NULL);
  g_free(file);
  return path;
}

static void _free_tables(dt_iop_dcpprofile_data_t *d)
{
  dt_free_align(d->hsm.data);
  dt_free_align(d->look.data);
  d->hsm.data = d->look.data = NULL;
}

// Camera Raw reads the X-T5's camera RGB redder and less blue than darktable
// (its as-shot neutral is darktable's times R x1.0656, B x0.9477 over 32
// photos, FINDINGS 2.21): the as-shot temperature is 16.5 mired lower and
// Lightroom's temperature / tint map to darktable's camera RGB through it.
// plugins/darkroom/dcpprofile/cct_neutral_scale="R,B" overrides it ("1,1": off)
static void _camera_rgb_scale(const dt_image_t *img, double *const scale_r, double *const scale_b)
{
  *scale_r = *scale_b = 1.0;
  if(!g_strcmp0(img->camera_maker, "Fujifilm") && !g_strcmp0(img->camera_model, "X-T5"))
  {
    *scale_r = CCT_NEUTRAL_SCALE_R_XT5;
    *scale_b = CCT_NEUTRAL_SCALE_B_XT5;
  }
  const char *scale = dt_conf_get_string_const("plugins/darkroom/dcpprofile/cct_neutral_scale");
  if(scale && *scale)
  {
    gchar *end = NULL;
    const double r = g_ascii_strtod(scale, &end);
    const double b = end && *end == ',' ? g_ascii_strtod(end + 1, NULL) : 0.0;
    if(r > 0.0 && b > 0.0)
    {
      *scale_r = r;
      *scale_b = b;
    }
  }
}

static gboolean _raf_read(FILE *f, const long at, void *buf, const size_t n)
{
  return at >= 0 && fseek(f, at, SEEK_SET) == 0 && fread(buf, 1, n, f) == n;
}

static uint32_t _raf_u(const guchar *b, const int size, const gboolean le)
{
  if(size == 2) return le ? b[0] | b[1] << 8 : b[0] << 8 | b[1];
  return le ? b[0] | b[1] << 8 | b[2] << 16 | (uint32_t)b[3] << 24
            : (uint32_t)b[0] << 24 | b[1] << 16 | b[2] << 8 | b[3];
}

// the FujiIFD's tag (an integer array, up to n values) of a RAF: the TIFF at
// the offset in the RAF header's bytes 100..103, sub-IFD 0xF000; its count
static int _raf_fuji_tag(const char *path, const int want, uint32_t *const out, const int n)
{
  FILE *f = g_fopen(path, "rb");
  if(!f) return 0;
  int found = 0;
  guchar b[12];
  if(_raf_read(f, 0, b, 12) && !memcmp(b, "FUJIFILMCCD-", 12) && _raf_read(f, 100, b, 4))
  {
    const long start = _raf_u(b, 4, FALSE);
    if(_raf_read(f, start, b, 8) && (b[0] == 'I' || b[0] == 'M'))
    {
      const gboolean le = b[0] == 'I';
      long ifd = start + _raf_u(b + 4, 4, le);
      // IFD0's 0xF000, then the wanted tag in that sub-IFD
      for(int level = 0; level < 2 && ifd > start && !found; level++)
      {
        if(!_raf_read(f, ifd, b, 2)) break;
        const int count = _raf_u(b, 2, le);
        long next = 0;
        for(int i = 0; i < count && !found; i++)
        {
          if(!_raf_read(f, ifd + 2 + 12 * i, b, 12)) break;
          const int tag = _raf_u(b, 2, le), type = _raf_u(b + 2, 2, le);
          const uint32_t len = _raf_u(b + 4, 4, le);
          if(level == 0 && tag == 0xF000) next = start + _raf_u(b + 8, 4, le);
          if(level == 1 && tag == want && (type == 3 || type == 4 || type == 13))
          {
            const int size = type == 3 ? 2 : 4;
            const int m = MIN((int)len, n);
            guchar *const v = g_malloc(size * MAX(m, 1));
            const gboolean ok = size * len <= 4 ? (memcpy(v, b + 8, size * m), TRUE)
                                                : _raf_read(f, start + _raf_u(b + 8, 4, le), v, size * m);
            for(int k = 0; ok && k < m; k++) out[k] = _raf_u(v + size * k, size, le);
            found = ok ? m : 0;
            g_free(v);
          }
        }
        ifd = next;
      }
    }
  }
  fclose(f);
  return found;
}

// Camera Raw's per-unit CameraCalibration of a Fujifilm raw (X-T5; codex note
// 12, tools/wb_ref.py): diag(cal_r, 1, cal_b) on both ColorMatrices, from the
// D65 entry (light source 21) of WB_GRBLevelsStandard (FujiIFD 0xF00C)
// against a reference unit's D65 levels (G, R, B) = (302, 615, 499). With it,
// the as-shot neutral is the raw's own (WB_GRBLevels, darktable's as-shot
// coefficients), and all 32 photos round to Lightroom's As Shot (max 1.93
// mired, 0.48 tint). FALSE when the raw has no such entry.
#define XT5_REFERENCE_D65_G 302.0
#define XT5_REFERENCE_D65_R 615.0
#define XT5_REFERENCE_D65_B 499.0
static gboolean _unit_calibration(const dt_image_t *img, double cal[3])
{
  if(g_strcmp0(img->camera_maker, "Fujifilm") || g_strcmp0(img->camera_model, "X-T5")) return FALSE;
  char path[PATH_MAX] = { 0 };
  gboolean from_cache = TRUE;
  dt_image_full_path(img->id, path, sizeof(path), &from_cache);
  uint32_t levels[64];
  const int n = _raf_fuji_tag(path, 0xF00C, levels, 64);
  for(int i = 0; i + 3 < n; i += 4)
    if(levels[i + 3] == 21 && levels[i] > 0 && levels[i + 1] > 0 && levels[i + 2] > 0)
    {
      cal[0] = (XT5_REFERENCE_D65_R / XT5_REFERENCE_D65_G) / ((double)levels[i + 1] / levels[i]);
      cal[1] = 1.0;
      cal[2] = (XT5_REFERENCE_D65_B / XT5_REFERENCE_D65_G) / ((double)levels[i + 2] / levels[i]);
      return TRUE;
    }
  return FALSE;
}

// the camera's colour, as Camera Raw sees it: the per-unit calibration on the
// profile's ColorMatrices when the raw has one (then Camera Raw's camera RGB is
// darktable's), else darktable's camera RGB scaled (_camera_rgb_scale)
static void _calibrate(const dt_image_t *img, dcp_profile_t *prof, double *const scale_r, double *const scale_b)
{
  double cal[3];
  const char *scale = dt_conf_get_string_const("plugins/darkroom/dcpprofile/cct_neutral_scale");
  if(!(scale && *scale) && _unit_calibration(img, cal))
  {
    for(int k = 0; k < 2; k++)
    {
      prof->has_cc[k] = TRUE;
      for(int i = 0; i < 3; i++)
        for(int j = 0; j < 3; j++) prof->cc[k][i][j] = i == j ? cal[i] : 0.0;
    }
    *scale_r = *scale_b = 1.0;
  }
  else
    _camera_rgb_scale(img, scale_r, scale_b);
}

// the image's as-shot neutral (green = 1) in Camera Raw's camera RGB, its
// scale against darktable's
static gboolean _as_shot_neutral(const dt_image_t *img, const double scale_r, const double scale_b,
                                 double neutral[3])
{
  const float *wb = img->wb_coeffs;
  if(!(wb[0] > 0.0f && wb[1] > 0.0f && wb[2] > 0.0f)) return FALSE;
  neutral[0] = scale_r * wb[1] / wb[0];
  neutral[1] = 1.0;
  neutral[2] = scale_b * wb[1] / wb[2];
  return TRUE;
}

// Lightroom's As Shot temperature and tint
static gboolean _as_shot_temp_tint(const dt_image_t *img,
                                   const dt_iop_dcpprofile_profile_t profile,
                                   double *const temp,
                                   double *const tint)
{
  gchar *path = _profile_path(img, profile);
  const dcp_profile_t *const cached = _dcp_get(path);
  g_free(path);
  if(!cached) return FALSE;
  dcp_profile_t prof = *cached; // _calibrate edits the copy's matrices
  double scale_r, scale_b, neutral[3];
  _calibrate(img, &prof, &scale_r, &scale_b);
  if(!_as_shot_neutral(img, scale_r, scale_b, neutral)) return FALSE;
  double x, y;
  _white_xy(&prof, neutral, &x, &y);
  _temp_tint_from_xy(x, y, temp, tint);
  return TRUE;
}

// Camera Raw's statistics image from the raw itself (see CR_STATS_EPS): the
// mosaic's default crop, black-subtracted and normalised to the raw white
// (each photosite at most 1), averaged per colour over CR_CAM_BOX_RAW squared
// photosites (every colour is in a 4 x 4 window of X-Trans or Bayer), then
// halved by the pyramid's dng_resample_gaussian (_tm_pyramid) to
// 1/CR_CAM_RAW_FRACTION: Camera Raw's statistics image is level 5 of the
// demosaiced raw's pyramid (242 x 161 for the X-T5, the same size here). Read once per image: unlike the pipe's input it carries no highlight
// reconstruction or demosaic (which move the channels beside clipped
// photosites, and differ between the CPU and the GPU), no lens correction
// and no vignetting correction, as Camera Raw's. 4 x pw x ph, NULL when the
// image has no 16-bit mosaic.
static float *_raw_camera_proxy(const dt_image_t *img, int *const pw, int *const ph)
{
  if(!dt_image_is_raw(img) || img->raw_white_point <= img->raw_black_level) return NULL;
  const uint32_t filters = img->buf_dsc.filters;
  if(!filters) return NULL;
  dt_mipmap_buffer_t buf;
  dt_mipmap_cache_get(&buf, img->id, DT_MIPMAP_FULL, DT_MIPMAP_BLOCKING, 'r');
  float *cam = NULL;
  if(buf.buf && img->buf_dsc.datatype == TYPE_UINT16 && img->buf_dsc.channels == 1)
  {
    const uint16_t *const raw = (const uint16_t *)buf.buf;
    const uint8_t(*const xtrans)[6] = (const uint8_t(*const)[6])img->buf_dsc.xtrans;
    // the maker's default crop when the loader knows it (Camera Raw's area: the
    // X-T5's active area has 12 - 13 more columns and rows each side, whose
    // borders lift the extreme highlights' statistics), else the active area
    // (the loader sets it when it reads the raw: the cached image's, not the
    // pipe's copy, which may predate that)
    int ix = 0, iy = 0, iw = 0, ih = 0;
    const dt_image_t *const cached = dt_image_cache_get(img->id, 'r');
    if(cached)
    {
      ix = cached->inset_x;
      iy = cached->inset_y;
      iw = cached->inset_width;
      ih = cached->inset_height;
      dt_image_cache_read_release(cached);
    }
    const gboolean inset = iw > 0 && ix + iw <= buf.width && iy + ih <= buf.height;
    const int x0 = inset ? ix : MAX(img->crop_x, 0), y0 = inset ? iy : MAX(img->crop_y, 0);
    const int aw = inset ? iw : buf.width - x0 - MAX(img->crop_right, 0);
    const int ah = inset ? ih : buf.height - y0 - MAX(img->crop_bottom, 0);
    const int bs = CR_CAM_BOX_RAW;
    dt_print(DT_DEBUG_PIPE, "[dcpprofile cr] raw statistics image from %dx%d at %d,%d of %dx%d",
             aw, ah, x0, y0, buf.width, buf.height);
    const int bw = aw / bs, bh = ah / bs;
    float *const box = bw > 0 && bh > 0 ? dt_alloc_align_float((size_t)4 * bw * bh) : NULL;
    if(box)
    {
      const float white = img->raw_white_point;
      DT_OMP_FOR(collapse(2))
      for(int y = 0; y < bh; y++)
        for(int x = 0; x < bw; x++)
        {
          float acc[3] = { 0.0f, 0.0f, 0.0f };
          int count[3] = { 0, 0, 0 };
          for(int j = y0 + y * bs; j < y0 + (y + 1) * bs; j++)
            for(int i = x0 + x * bs; i < x0 + (x + 1) * bs; i++)
            {
              int c = filters == 9u ? FCNxtrans(j, i, xtrans) : FC(j, i, filters);
              if(c == 3) c = 1;
              const float black = filters == 9u ? img->raw_black_level
                                                : img->raw_black_level_separate[((j & 1) << 1) | (i & 1)];
              acc[c] += CLAMPS((raw[(size_t)j * buf.width + i] - black) / (white - black), 0.0f, 1.0f);
              count[c]++;
            }
          float *const b = box + 4 * ((size_t)y * bw + x);
          for(int c = 0; c < 3; c++) b[c] = count[c] ? acc[c] / count[c] : 0.0f;
          b[3] = 0.0f;
        }
      // the pyramid's ceil halvings down to 1/CR_CAM_RAW_FRACTION
      int halvings = 0;
      while((CR_CAM_BOX_RAW << halvings) < CR_CAM_RAW_FRACTION) halvings++;
      const size_t bn = (size_t)bw * bh;
      float *const plane = dt_alloc_align_float(bn);
      _tm_pyramid_t py[3] = { { 0 } };
      gboolean ok = plane != NULL;
      for(int c = 0; c < 3 && ok; c++)
      {
        for(size_t k = 0; k < bn; k++) plane[k] = box[4 * k + c];
        ok = _tm_pyramid(plane, bw, bh, halvings + 1, &py[c]) && py[c].levels == halvings + 1;
      }
      if(ok)
      {
        *pw = py[0].w[halvings];
        *ph = py[0].h[halvings];
        const size_t m = (size_t)*pw * *ph;
        cam = dt_alloc_align_float(4 * m);
        if(cam)
          for(size_t k = 0; k < m; k++)
          {
            for(int c = 0; c < 3; c++) cam[4 * k + c] = py[c].p[halvings][k];
            cam[4 * k + 3] = 0.0f;
          }
      }
      for(int c = 0; c < 3; c++) _tm_pyramid_free(&py[c]);
      dt_free_align(plane);
      dt_free_align(box);
    }
  }
  dt_mipmap_cache_release(&buf);
  return cam;
}

// the last few images' statistics images, for the process: every pipe of an
// image (preview, full, thumbnails, exports) would read the same one from the
// mosaic, 1.5 s of CPU time each. Keyed by what _raw_camera_proxy reads
// besides the mosaic itself
#define CR_CAM_CACHE_SIZE 4

typedef struct _cam_key_t
{
  dt_imgid_t id;
  uint32_t filters, white;
  uint16_t black, black_sep[4];
  int32_t crop[4], inset[4];
} _cam_key_t;

typedef struct _cam_entry_t
{
  _cam_key_t key;
  float *cam; // 4 x w x h
  int w, h;
  uint64_t used;
} _cam_entry_t;

static _cam_entry_t _cam_cache[CR_CAM_CACHE_SIZE];
static uint64_t _cam_cache_clock = 0;
static dt_pthread_mutex_t _cam_cache_lock;

static void _cam_cache_key(const dt_image_t *img, _cam_key_t *const k)
{
  memset(k, 0, sizeof(*k)); // the padding too: compared with memcmp
  k->id = img->id;
  k->filters = img->buf_dsc.filters;
  k->white = img->raw_white_point;
  k->black = img->raw_black_level;
  for(int i = 0; i < 4; i++) k->black_sep[i] = img->raw_black_level_separate[i];
  k->crop[0] = img->crop_x;
  k->crop[1] = img->crop_y;
  k->crop[2] = img->crop_right;
  k->crop[3] = img->crop_bottom;
  const dt_image_t *const cached = dt_image_cache_get(img->id, 'r');
  if(cached)
  {
    k->inset[0] = cached->inset_x;
    k->inset[1] = cached->inset_y;
    k->inset[2] = cached->inset_width;
    k->inset[3] = cached->inset_height;
    dt_image_cache_read_release(cached);
  }
}

// _raw_camera_proxy through the cache; the result is the caller's. Only
// proxies are kept: no proxy is either quick to find (not a raw) or a
// failure to read the mosaic, which the next pipe should retry
static float *_raw_camera_proxy_cached(const dt_image_t *img, int *const pw, int *const ph)
{
  _cam_key_t key;
  _cam_cache_key(img, &key);
  float *cam = NULL;
  dt_pthread_mutex_lock(&_cam_cache_lock);
  for(int i = 0; i < CR_CAM_CACHE_SIZE; i++)
  {
    _cam_entry_t *const e = &_cam_cache[i];
    if(e->cam && !memcmp(&e->key, &key, sizeof(key)))
    {
      e->used = ++_cam_cache_clock;
      if((cam = dt_alloc_align_float((size_t)4 * e->w * e->h)))
      {
        memcpy(cam, e->cam, sizeof(float) * 4 * e->w * e->h);
        *pw = e->w;
        *ph = e->h;
      }
      break;
    }
  }
  dt_pthread_mutex_unlock(&_cam_cache_lock);
  if(cam) return cam;

  cam = _raw_camera_proxy(img, pw, ph);
  float *const keep = cam ? dt_alloc_align_float((size_t)4 * *pw * *ph) : NULL;
  if(!keep) return cam;
  memcpy(keep, cam, sizeof(float) * 4 * *pw * *ph);
  dt_pthread_mutex_lock(&_cam_cache_lock);
  _cam_entry_t *oldest = &_cam_cache[0];
  for(int i = 1; i < CR_CAM_CACHE_SIZE; i++)
    if(_cam_cache[i].used < oldest->used) oldest = &_cam_cache[i];
  dt_free_align(oldest->cam);
  *oldest = (_cam_entry_t){ .key = key, .cam = keep, .w = *pw, .h = *ph, .used = ++_cam_cache_clock };
  dt_pthread_mutex_unlock(&_cam_cache_lock);
  return cam;
}

static void _cam_cache_cleanup(void)
{
  dt_pthread_mutex_lock(&_cam_cache_lock);
  for(int i = 0; i < CR_CAM_CACHE_SIZE; i++)
  {
    dt_free_align(_cam_cache[i].cam);
    _cam_cache[i] = (_cam_entry_t){ 0 };
  }
  dt_pthread_mutex_unlock(&_cam_cache_lock);
}

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *p1,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  // a switched-off section renders at its defaults
  dt_iop_dcpprofile_params_t eff = *(dt_iop_dcpprofile_params_t *)p1;
  if(!eff.wb_on) eff.as_shot = TRUE;
  if(!eff.tone_on)
    eff.exposure = eff.contrast = eff.highlights = eff.shadows = eff.whites = eff.blacks = 0.0f;
  if(!eff.presence_on) eff.texture = eff.clarity = eff.dehaze = eff.vibrance = eff.saturation = 0.0f;
  if(!eff.grade_on)
    eff.shadows_sat = eff.midtones_sat = eff.highlights_sat = eff.global_sat
      = eff.shadows_lum = eff.midtones_lum = eff.highlights_lum = eff.global_lum = 0.0f;
  const dt_iop_dcpprofile_params_t *p = &eff;
  dt_iop_dcpprofile_data_t *d = piece->data;
  const dt_image_t *img = &pipe->image;
  {
    // the settings the analyses read: all but those of the stages after the
    // last of them (LocalContrast's mask), which a change there leaves alone
    dt_iop_dcpprofile_params_t k = eff;
    k.look_table = k.tone_curve = k.grade_on = k.print_on = k.film_on = FALSE;
    k.shadows_hue = k.shadows_sat = k.midtones_hue = k.midtones_sat = k.highlights_hue = k.highlights_sat
      = k.global_hue = k.global_sat = k.blending = k.balance = k.shadows_lum = k.midtones_lum
      = k.highlights_lum = k.global_lum = 0.0f;
    k.print_white = k.print_black = k.contrast = k.vibrance = k.film_amount = k.film_exposure = 0.0f;
    k.film_stock = 0;
    k.preset_section = k.film_data = 0;
    d->an_params = dt_hash(DT_INITHASH, &k, sizeof(k));
    d->an_cache_on = !dt_conf_key_exists("plugins/darkroom/dcpprofile/analysis_cache")
                     || dt_conf_get_bool("plugins/darkroom/dcpprofile/analysis_cache");
  }

  _free_tables(d);
  d->valid = FALSE;
  d->exposure = p->exposure;
  d->auto_black = p->auto_black;
  d->black = p->black;
  d->use_look = p->look_table;
  d->use_curve = p->tone_curve;
  // film colour, in place of the LookTable: the stock's tables, read when the stock
  // or the data version changes
  d->film = p->film_on;
  d->film_ev = CLAMPS(p->film_exposure, -3.0f, 3.0f);
  d->film_amount = CLAMPS(p->film_amount, 0.0f, 100.0f) / 100.0f;
  const int stock = _film_stock(p->film_stock);
  // a replaced stock has only the current data
  const int version = stock != (int)p->film_stock ? DCP_FILM_DATA : CLAMPS(p->film_data, 1, DCP_FILM_DATA);
  if(d->film && (d->film_data.stock != stock || d->film_data.version != version))
  {
    // plugins/darkroom/dcpprofile/film_dir=DIR: the stocks' folder, for testing an uninstalled build
    gchar *dir = NULL;
    if(dt_conf_key_not_empty("plugins/darkroom/dcpprofile/film_dir"))
      dir = dt_conf_get_string("plugins/darkroom/dcpprofile/film_dir");
    else
    {
      char datadir[PATH_MAX] = { 0 };
      dt_loc_get_datadir(datadir, sizeof(datadir));
      dir = g_build_filename(datadir, "film", NULL);
    }
    gchar *file = g_strconcat(_film_files[stock], ".film", NULL);
    gchar *sub = version == DCP_FILM_DATA ? g_strdup("") : g_strdup_printf("v%d", version);
    gchar *path = g_build_filename(dir, sub, file, NULL);
    if(!_film_load(&d->film_data, path, stock, version))
    {
      // the darkroom says it once, from the preview; an export renders without the film
      if(dt_pipe_is_preview(pipe))
        dt_control_log(_("lightroom develop: cannot read %s"), path);
      else
        dt_print(DT_DEBUG_ALWAYS, "[dcpprofile] cannot read %s: the film is off", path);
    }
    g_free(path);
    g_free(sub);
    g_free(file);
    g_free(dir);
  }
  if(d->film_data.stock < 0) d->film = FALSE;
  // Adobe's BaselineExposure for Fujifilm raws is the DR compensation
  d->baseline = img->exif_highlight_preservation + 0.02f;
  d->stage_stops = 1.0f;

  // tone stage
  const float values[SLIDER_COUNT] = { p->highlights, p->shadows, p->whites, p->blacks };
  for(int k = 0; k < SLIDER_COUNT; k++)
  {
    d->values[k] = values[k];
    d->active[k] = values[k] != 0.0f;
  }
  d->tones_local = d->active[SLIDER_HIGHLIGHTS] || d->active[SLIDER_SHADOWS];
  memcpy(d->curve, _dcp_acr3_curve, sizeof(d->curve));
  d->print = p->print_on;
  d->clarity = CLAMPS(p->clarity / 100.0f, 0.0f, 1.0f);
  d->local_contrast = CLAMPS(p->clarity / 200.0f, -0.5f, 0.0f);
  d->dehaze = DH_AMOUNT * CLAMPS(p->dehaze, -100.0f, 100.0f);
  d->grade = p->shadows_sat > 0.0f || p->midtones_sat > 0.0f || p->highlights_sat > 0.0f || p->global_sat > 0.0f
             || p->shadows_lum != 0.0f || p->midtones_lum != 0.0f || p->highlights_lum != 0.0f
             || p->global_lum != 0.0f;
  {
    const float lum[3] = { VIB_KR, VIB_KG, 0.0f };
    _cg_uniforms(&d->cg, p->shadows_hue, p->shadows_sat, p->shadows_lum,
                 p->highlights_hue, p->highlights_sat, p->highlights_lum,
                 p->midtones_hue, p->midtones_sat, p->midtones_lum,
                 p->global_hue, p->global_sat, p->global_lum,
                 p->blending, p->balance, lum);
  }
  d->saturation = 1.0f + CLAMPS(p->saturation, -100.0f, 100.0f) / 100.0f;
  d->texture = CLAMPS(p->texture, -100.0f, 100.0f);
  d->vibrance = CLAMPS(p->vibrance, -100.0f, 100.0f) / 100.0f;
  d->contrast = CLAMPS(roundf(p->contrast), -100.0f, 100.0f);
  {
    // the preview pipe's input is a downscaled copy
    const int raw_long = d->raw_long
      = MAX(MAX(img->p_width, img->p_height), MAX(piece->buf_in.width, piece->buf_in.height));
    d->con_long = MAX(raw_long / CON_STATS_RAW_FRACTION, 16);
    d->dh_work_long = dt_conf_key_exists("plugins/darkroom/dcpprofile/dehaze_work")
                      ? MAX(dt_conf_get_int("plugins/darkroom/dcpprofile/dehaze_work"), 0)
                      : raw_long / DH_AIRLIGHT_RAW_FRACTION;
  }
  // the statistics image, once per image
  if(d->cam_imgid != img->id)
  {
    dt_free_align(d->cam);
    d->cam = _raw_camera_proxy_cached(img, &d->cam_w, &d->cam_h);
    d->cam_imgid = img->id;
    // the image epsilon, a flare term (CalculateFlareForLog, codex note 16 section 4)
    d->eps_image = 0.0f;
    if(d->cam)
    {
      double sum = 0.0;
      const size_t n = (size_t)d->cam_w * d->cam_h;
      for(size_t k = 0; k < n; k++) sum += d->cam[4 * k] + d->cam[4 * k + 1] + d->cam[4 * k + 2];
      d->eps_image = CLAMPS((float)(sum / (3.0 * n)) * CR_FLARE_FRACTION, 1e-30f, CR_STATS_EPS);
    }
  }
  d->tm_proxy = dt_conf_key_exists("plugins/darkroom/dcpprofile/tonemap_proxy")
                ? MAX(dt_conf_get_int("plugins/darkroom/dcpprofile/tonemap_proxy"), 0) : TM_PROXY_LONG_SIDE;
  d->vig_n = 0;
  if(img->exif_correction_type == CORRECTION_TYPE_FUJI)
  {
    const int nc = MIN(img->exif_correction_data.fuji.nc, 11);
    if(img->exif_correction_data.fuji.knots[0] > 0.0f)
    {
      d->vig_r[0] = 0.0f;
      d->vig_v[0] = 1.0f;
      d->vig_n = 1;
    }
    for(int i = 0; i < nc; i++, d->vig_n++)
    {
      d->vig_r[d->vig_n] = img->exif_correction_data.fuji.cropf * img->exif_correction_data.fuji.knots[i];
      d->vig_v[d->vig_n] = img->exif_correction_data.fuji.vignetting[i] / 100.0f;
    }
  }

  // the white, in Camera Raw's camera RGB (green = 1): as shot, or from
  // Lightroom's temperature / tint through the profile's ColorMatrix
  gchar *path = _profile_path(img, p->profile);
  const dcp_profile_t *const cached = _dcp_get(path);
  if(!cached)
  {
    if(dt_pipe_is_preview(pipe))
      dt_control_log(_("lightroom develop: cannot read %s"), path);
    g_free(path);
    return;
  }
  g_free(path);
  dcp_profile_t prof = *cached; // _calibrate edits the copy's matrices; the tables stay shared
  double scale_r, scale_b, neutral[3];
  _calibrate(img, &prof, &scale_r, &scale_b);
  if(!_as_shot_neutral(img, scale_r, scale_b, neutral)) return;

  double x, y;
  if(p->as_shot)
    _white_xy(&prof, neutral, &x, &y);
  else
  {
    _xy_from_temp_tint(CLAMPS(p->temperature, 2000.0f, 50000.0f), CLAMPS(p->tint, -150.0f, 150.0f), &x, &y);
    if(!_neutral_from_xy(&prof, x, y, neutral)) _white_xy(&prof, neutral, &x, &y);
  }
  {
    double t, tt;
    _temp_tint_from_xy(x, y, &t, &tt);
    dt_print(DT_DEBUG_PARAMS, "[dcpprofile wb] %s: temperature %.3f K, tint %+.4f, xy %.6f %.6f, neutral %.5f %.5f",
             p->as_shot ? "as shot" : "user", t, tt, x, y, neutral[0], neutral[2]);
  }
  // the colour temperature weights the profile's two illuminants
  const double w = _illuminant_weight(&prof, _cct_from_xy(x, y));
  // and the white balance: darktable's camera RGB is Camera Raw's without its scale
  d->neutral[0] = neutral[0] / scale_r;
  d->neutral[1] = 1.0;
  d->neutral[2] = neutral[2] / scale_b;
  // the camera-to-RGB stage's gains: round(4096 / v) / 4096, v the neutral over
  // its largest entry; the reference channel gets 1
  {
    const double nmax = MAX(MAX(d->neutral[0], d->neutral[1]), d->neutral[2]);
    double g[3], gmax = 0.0;
    for(int c = 0; c < 3; c++)
    {
      g[c] = MIN(round(4096.0 * nmax / d->neutral[c]), 65535.0) / 4096.0;
      gmax = MAX(gmax, g[c]);
    }
    for(int c = 0; c < 3; c++) d->abc_k[c] = g[c] / gmax;
    d->abc_gmax = gmax;
    d->stage_stops = log2f(gmax);
  }

  // ForwardMatrix, rows scaled so that camera white maps to D50
  double fm[3][3], to_prophoto[3][3];
  _blend(fm, prof.fm[0], prof.has_fm[0], prof.fm[1], prof.has_fm[1], w);
  for(int i = 0; i < 3; i++)
  {
    const double row = fm[i][0] + fm[i][1] + fm[i][2];
    for(int j = 0; j < 3; j++) fm[i][j] *= _d50[i] / row;
  }
  _mat_inv(to_prophoto, _prophoto_to_xyz);
  _mat_mul(d->cam_to_prophoto, to_prophoto, fm);
  d->baseline += prof.baseline_offset;

  // a camera-matching profile brings its own tone curve, and may turn the
  // default black off (DefaultBlackRender = 1, as PROVIA does)
  if(prof.curve)
  {
    _profile_curve_lut(prof.curve, prof.curve_n, d->curve);
  }
  // the print's latitude on the tone curve: the paper's toe, then its shoulder
  if(d->print)
  {
    const float white = CLAMPS(p->print_white, 0.7f, 1.0f), black = CLAMPS(p->print_black, 0.0f, 0.05f);
    const float toe_end = PRINT_TOE_END * black;
    const float bend = 1.0f / (white - PRINT_KNEE) - 1.0f / (1.0f - PRINT_KNEE);
    for(int i = 0; i < DCP_ACR3_CURVE_SIZE; i++)
    {
      float v = fmaxf(d->curve[i], 0.0f);
      if(v < toe_end)
      {
        const float u = 1.0f - v / toe_end;
        v += black * u * u * u;
      }
      const float t = v - PRINT_KNEE;
      d->print_curve[i] = t > 0.0f ? PRINT_KNEE + t / (1.0f + t * bend) : v;
    }
  }
  d->no_default_black = prof.default_black_render == 1;
  if(d->no_default_black) d->auto_black = FALSE;

  const int hn = prof.hsm_dims[0] * prof.hsm_dims[1] * MAX(prof.hsm_dims[2], 1) * 3;
  if(prof.hsm[0] || prof.hsm[1])
  {
    d->hsm = (dcp_table_t){ prof.hsm_dims[0], prof.hsm_dims[1], MAX(prof.hsm_dims[2], 1),
                            prof.hsm_encoding == 1, dt_alloc_align_float(hn) };
    for(int i = 0; i < hn; i++)
      d->hsm.data[i] = prof.hsm[0] && prof.hsm[1] ? w * prof.hsm[0][i] + (1.0 - w) * prof.hsm[1][i]
                       : prof.hsm[0] ? prof.hsm[0][i] : prof.hsm[1][i];
  }
  if(prof.look)
  {
    const int ln = prof.look_dims[0] * prof.look_dims[1] * MAX(prof.look_dims[2], 1) * 3;
    d->look = (dcp_table_t){ prof.look_dims[0], prof.look_dims[1], MAX(prof.look_dims[2], 1),
                             prof.look_encoding == 1, dt_alloc_align_float(ln) };
    memcpy(d->look.data, prof.look, sizeof(float) * ln);
  }
  d->valid = TRUE;
}

void init_pipe(dt_iop_module_t *self,
               dt_dev_pixelpipe_t *pipe,
               dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = dt_calloc1_align_type(dt_iop_dcpprofile_data_t);
  ((dt_iop_dcpprofile_data_t *)piece->data)->cam_imgid = NO_IMGID;
  ((dt_iop_dcpprofile_data_t *)piece->data)->film_data.stock = -1;
}

static void _analyses_uncache(dt_iop_dcpprofile_data_t *const d);

void cleanup_pipe(dt_iop_module_t *self,
                  dt_dev_pixelpipe_t *pipe,
                  dt_dev_pixelpipe_iop_t *piece)
{
  _free_tables(piece->data);
  _film_free(&((dt_iop_dcpprofile_data_t *)piece->data)->film_data);
  _analyses_uncache(piece->data);
  dt_free_align(((dt_iop_dcpprofile_data_t *)piece->data)->cam);
  dt_free_align(piece->data);
  piece->data = NULL;
}

// the statistics' blocks: the image block-summed to about 1000 px on the long
// edge, ds x ds pixels per block, ds_w x ds_h blocks
static void _blocks_size(const size_t width, const size_t height, int *const ds, size_t *const ds_w,
                         size_t *const ds_h)
{
  *ds = MAX((int)(MAX(width, height) / STATS_LONG_EDGE), 1);
  *ds_w = MAX(width / *ds, 1);
  *ds_h = MAX(height / *ds, 1);
}

// each block's sums of R, G, B and of the ProPhoto luminance (4 x ds_w x
// ds_h, allocated here)
static float *_blocks(const float *const restrict pp, const size_t width, const size_t height)
{
  int ds;
  size_t ds_w, ds_h;
  _blocks_size(width, height, &ds, &ds_w, &ds_h);
  float *const blocks = dt_alloc_align_float(4 * ds_w * ds_h);
  if(!blocks) return NULL;
  const float y_row[3] = { _prophoto_to_xyz[1][0], _prophoto_to_xyz[1][1], _prophoto_to_xyz[1][2] };
  DT_OMP_FOR(collapse(2))
  for(size_t y = 0; y < ds_h; y++)
    for(size_t x = 0; x < ds_w; x++)
    {
      float acc[3] = { 0.0f, 0.0f, 0.0f }, lum = 0.0f;
      for(size_t j = y * ds; j < (y + 1) * ds; j++)
        for(size_t i = x * ds; i < (x + 1) * ds; i++)
        {
          const float *px = pp + 4 * (j * width + i);
          for(int c = 0; c < 3; c++) acc[c] += px[c];
          lum += y_row[0] * px[0] + y_row[1] * px[1] + y_row[2] * px[2];
        }
      float *const b = blocks + 4 * (y * ds_w + x);
      for(int c = 0; c < 3; c++) b[c] = acc[c];
      b[3] = lum;
    }
  return blocks;
}

// a low luminance percentile of the image (pct in %) from its blocks, block-
// averaged like the photos the black point was fitted on
static float _shadow_percentile(const float *const restrict blocks,
                                const size_t width,
                                const size_t height,
                                const float pct)
{
  int ds;
  size_t ds_w, ds_h;
  _blocks_size(width, height, &ds, &ds_w, &ds_h);
  // a log2 histogram, 1/256 EV per bin, from -24 to +4 EV
  enum { BINS = 28 * 256 };
  uint32_t *hist = calloc(BINS, sizeof(uint32_t));
  if(!hist) return 0.0f;

  DT_OMP_FOR(reduction(+ : hist[:BINS]) collapse(2))
  for(size_t y = 0; y < ds_h; y++)
    for(size_t x = 0; x < ds_w; x++)
    {
      const float acc = blocks[4 * (y * ds_w + x) + 3];
      const float ev = log2f(fmaxf(acc / (ds * ds), 0x1p-24f));
      hist[CLAMPS((int)((ev + 24.0f) * 256.0f), 0, BINS - 1)]++;
    }

  const double target = pct / 100.0 * ds_w * ds_h;
  double seen = 0.0;
  float result = 0.0f;
  for(int b = 0; b < BINS; b++)
  {
    if(seen + hist[b] >= target)
    {
      const float f = hist[b] ? (target - seen) / hist[b] : 0.0f;
      result = exp2f((b + f) / 256.0f - 24.0f);
      break;
    }
    seen += hist[b];
  }
  free(hist);
  return result;
}

// Camera Raw's default black and Blacks: the minus-blacks curve's hard part
// and hard + soft, and the plus-blacks constants (codex note 14 section 7).
// The sum depends on the slider alone: 0.005 (1 - B/25) down to Blacks +25,
// and below 0 the captured knots at -25 / -50 / -75 / -100 (interpolated in
// log2 between). Against it, the photo's level s0 (the default black's hard
// part at Blacks 0, its 0.005 cap included): hard = min(s0, sum), the rest is
// soft. Above +25 the lift C1 = 2^-((B - 25) / 75) / 8, C2 = 1/8 (captured at
// 50 / 75 / 100).
static void _cr_blacks(const float blacks,
                       const float s0,
                       float *const hard,
                       float *const sum,
                       float *const c1,
                       float *const c2)
{
  static const float knots[5] = { 0.005f, 0.0113553358f, 0.0211868952f, 0.0364891286f, 0.0625f };
  *c1 = *c2 = 0.0f;
  if(blacks <= 0.0f)
  {
    const float t = CLAMPS(-blacks / 25.0f, 0.0f, 4.0f);
    const int i = MIN((int)t, 3);
    *sum = exp2f(log2f(knots[i]) + (t - i) * (log2f(knots[i + 1]) - log2f(knots[i])));
  }
  else if(blacks < 25.0f)
    *sum = AUTO_BLACK_TOTAL * (1.0f - blacks / 25.0f);
  else
  {
    *sum = 0.0f;
    if(blacks > 25.0f)
    {
      *c2 = 0.125f;
      *c1 = *c2 * exp2f(-(fminf(blacks, 100.0f) - 25.0f) / 75.0f);
    }
  }
  *hard = fminf(s0, *sum);
}

// pyramid levels of the tone stage's roi padding for an image whose long
// side is long_side px at this pipe's scale (TONES_PAD_*)
static int _pad_levels(const float long_side)
{
  return MAX(TONES_PAD_REF_LEVELS + (int)lroundf(log2f(fmaxf(long_side, 1.0f) / TONES_PAD_REF_LONG_SIDE)), 2);
}

// the render's scale against the raw's pixels (in the preview pipe, buf_in is smaller)
static inline float _raw_scale(const dt_dev_pixelpipe_iop_t *piece, const float roi_scale)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  return roi_scale * MAX(piece->buf_in.width, piece->buf_in.height) / MAX(d->raw_long, 1);
}

// box radius of the tone stage's guided mask, in pixels of the current roi
static int _tones_mask_radius_px(const dt_dev_pixelpipe_iop_t *piece, const float scale)
{
  const int long_side = MAX(piece->buf_in.width, piece->buf_in.height);
  return MAX((int)roundf(TONES_MASK_RADIUS * long_side * scale), 1);
}

void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *roi_out,
                   dt_iop_roi_t *roi_in)
{
  *roi_in = *roi_out;
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  // the ToneMap needs no context, but the pad makes an export's roi_in the
  // whole image, which its mask and statistics are built from (TONES_PAD_*);
  // Texture's two boxes on its proxy and the resamplers' taps
  const gboolean tones = d->tones_local;
  if(!tones && d->texture == 0.0f) return;

  const float long_side = MAX(piece->buf_in.width, piece->buf_in.height) * roi_in->scale;
  const int levels = _pad_levels(long_side);
  int pad = tones ? MAX(2 * _tones_mask_radius_px(piece, roi_in->scale), 3 * (1 << (levels - 1)))
                    + TONES_PAD_BLUR_PASSES * MAX((int)roundf(TONES_PAD_BLUR_RADIUS * long_side), 1)
                  : 0;
  if(d->texture != 0.0f)
  {
    int proxy, r;
    _tex_geometry(d->texture, _raw_scale(piece, roi_in->scale), &proxy, &r);
    pad = MAX(pad, proxy * (2 * r + 6));
  }
  const float scwidth = piece->buf_in.width * roi_in->scale;
  const float scheight = piece->buf_in.height * roi_in->scale;
  const int x = MAX(roi_out->x - pad, 0);
  const int y = MAX(roi_out->y - pad, 0);
  roi_in->x = x;
  roi_in->y = y;
  roi_in->width = MIN(roi_out->x + roi_out->width + pad, (int)(scwidth + .5f)) - x;
  roi_in->height = MIN(roi_out->y + roi_out->height + pad, (int)(scheight + .5f)) - y;
}

// Camera Raw's default black on one channel (1.0 = white): t = (v - hard) /
// (1 - hard) in [0, 1], then a quadratic toe up to 0.5 + soft / 2 and the
// line (t - soft) / (1 - soft) above it. Transcribed from the exposure stage
// (basictones-reference/codex/tools/exposure_ref.py) with its clip at 0; every
// constant follows from hard and soft.
typedef struct _auto_black_t
{
  float hard, hard_inv, soft, soft_inv, clip, knee, a4, b, bb;
} _auto_black_t;

// clip: everything up to it goes to 0 (0 for the default black; Blacks < 0
// sets it to soft / 2, captured). The shader's constants follow:
// a = 0.5 - 1.5 soft + clip, b = 2 (soft - clip), checked on the captures.
static _auto_black_t _auto_black_params(const float hard, const float total, const float clip)
{
  const float soft = fmaxf(total - hard, 0.0f);
  const float c = CLAMPS(clip, 0.0f, soft);
  const float a = 0.5f - 1.5f * soft + c, b = 2.0f * (soft - c);
  return (_auto_black_t){ .hard = hard, .hard_inv = 1.0f / (1.0f - hard), .soft = soft,
                          .soft_inv = 1.0f / (1.0f - soft), .clip = c, .knee = 0.5f + 0.5f * soft,
                          .a4 = 4.0f * a, .b = b, .bb = b * b };
}

static inline float _auto_black_channel(const float v, const _auto_black_t *const k)
{
  const float t = CLAMPS((v - k->hard) * k->hard_inv, 0.0f, 1.0f);
  if(k->soft <= 0.0f) return t;
  if(t <= k->clip) return 0.0f;
  if(t >= k->knee) return (t - k->soft) * k->soft_inv;
  // the shader's root candidate is always negative here (b >= 0), so it takes
  // the division one
  const float q = t - k->clip;
  const float half = 0.5f * (sqrtf(k->a4 * q + k->bb) + k->b);
  const float r = half > 0.0f ? CLAMPS(q / half, 0.0f, 1.0f) : 0.0f;
  return 0.5f * r * r;
}

// Camera Raw's exposure stage on one pixel (stage scale in, 1.0 = white out)
static inline void _cr_exposure_rgb(float rgb[3],
                                    const dt_cr_exposure_t *const k,
                                    const _auto_black_t *const black)
{
  for(int c = 0; c < 3; c++) rgb[c] *= k->gain;
  if(k->plus_whites) _cr_plus_whites_rgb(rgb, k);
  if(k->rolloff) _cr_rolloff_rgb(rgb, k);
  if(k->minus_whites)
  {
    const float y = 0.25f * rgb[0] + 0.5f * rgb[1] + 0.25f * rgb[2];
    if(y > 0.0f)
    {
      const float g = (y + powf(y, k->white_reduce + 1.0f) - y * y) / fmaxf(y, 1e-10f);
      for(int c = 0; c < 3; c++) rgb[c] *= g;
    }
  }
  if(k->minus_blacks)
    for(int c = 0; c < 3; c++) rgb[c] = _auto_black_channel(rgb[c], black);
  if(k->plus_blacks)
  {
    const float y = 0.25f * rgb[0] + 0.5f * rgb[1] + 0.25f * rgb[2];
    const float f = (k->c1 + 1.0f) / (y + k->c1) * (y + k->c2) / (k->c2 + 1.0f);
    const float g = (y * (y + f * (1.0f - y))) / fmaxf(y, 1e-10f);
    for(int c = 0; c < 3; c++) rgb[c] = fminf(rgb[c] * g, 1.0f);
  }
}

// the ToneMap's mask and statistics for the whole image, handed from the
// preview pipe to a zoomed-in view
typedef struct dt_tm_shared_t
{
  float *mask;
  int w, h;
  dt_tm_stats_t st;
} dt_tm_shared_t;

// Camera Raw corrects the lens vignetting before ToneMap, but builds the
// ToneMap's mask from the uncorrected image: is the lens module correcting it
// upstream?
static gboolean _lens_vignetting(const dt_dev_pixelpipe_t *pipe)
{
  for(const GList *l = pipe->nodes; l; l = g_list_next(l))
  {
    const dt_dev_pixelpipe_iop_t *pc = l->data;
    if(pc->enabled && pc->module && !g_strcmp0(pc->module->op, "lens")) return TRUE;
  }
  return FALSE;
}

// the whole-image analyses: the black point's percentile, the exposure
// split's statistics (the leading term, the post-ToneMap percentiles),
// Contrast's, the ToneMap's mask and LocalContrast's, Dehaze's map. NAN /
// NULL until computed, or borrowed from the preview pipe for a zoomed-in view.
typedef struct _cr_analyses_t
{
  float p, lead, post[3], con[3];
  dt_tm_shared_t tm, lc;
  dt_dh_shared_t dh;
  float *cam;          // the statistics image's camera proxy (_cam_blocks), cam_w x cam_h
  int cam_w, cam_h;
} _cr_analyses_t;

static void _analyses_init(_cr_analyses_t *const a)
{
  *a = (_cr_analyses_t){ .p = NAN, .lead = NAN, .post = { NAN, NAN, NAN }, .con = { NAN, NAN, NAN } };
}

static void _analyses_free(_cr_analyses_t *const a)
{
  dt_free_align(a->tm.mask);
  dt_free_align(a->lc.mask);
  dt_free_align(a->dh.map);
  dt_free_align(a->cam);
  a->tm.mask = a->lc.mask = a->dh.map = a->cam = NULL;
}

static float *_analyses_dup(const float *const src, const size_t n)
{
  float *const dst = src ? dt_alloc_align_float(n) : NULL;
  if(dst) memcpy(dst, src, sizeof(float) * n);
  return dst;
}

// a deep copy of src into dst (initialised); a buffer it cannot copy stays
// NULL, and is rebuilt
static void _analyses_copy(_cr_analyses_t *const dst, const _cr_analyses_t *const src)
{
  _analyses_free(dst);
  *dst = *src;
  dst->tm.mask = _analyses_dup(src->tm.mask, (size_t)src->tm.w * src->tm.h);
  dst->lc.mask = _analyses_dup(src->lc.mask, (size_t)src->lc.w * src->lc.h);
  dst->dh.map = _analyses_dup(src->dh.map, (size_t)src->dh.w * src->dh.h);
  dst->cam = _analyses_dup(src->cam, (size_t)4 * src->cam_w * src->cam_h);
}

static void _analyses_uncache(dt_iop_dcpprofile_data_t *const d)
{
  if(d->an_cache) _analyses_free(d->an_cache);
  free(d->an_cache);
  d->an_cache = NULL;
  d->an_key_dh = d->an_key_all = DT_INVALID_HASH;
}

// what this run's analyses are made from: the module's input (the pipe up to
// it, the roi, CPU or device: their proxies differ in the last bits) and, for
// Dehaze's map, the forward matrix, the stage scale and the vignetting; for
// all of them also the settings they read (an_params) and the image's own
// constants
static void _analyses_keys(dt_dev_pixelpipe_iop_t *piece, const dt_iop_roi_t *const roi_in,
                           const float fwd[3][3], const gboolean device,
                           dt_hash_t *const key_dh, dt_hash_t *const key_all)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  dt_hash_t h = dt_dev_pixelpipe_piece_hash(piece, roi_in, FALSE);
  h = dt_hash(h, &device, sizeof(device));
  h = dt_hash(h, fwd, sizeof(float) * 9);
  const int vig = d->vig_n > 1 && _lens_vignetting(piece->pipe);
  h = dt_hash(h, &vig, sizeof(vig));
  h = dt_hash(h, &d->vig_n, sizeof(d->vig_n));
  h = dt_hash(h, d->vig_r, sizeof(d->vig_r));
  h = dt_hash(h, d->vig_v, sizeof(d->vig_v));
  h = dt_hash(h, &d->stage_stops, sizeof(d->stage_stops));
  h = dt_hash(h, &d->dh_work_long, sizeof(d->dh_work_long));
  const char *forced = dt_conf_get_string_const("plugins/darkroom/dcpprofile/dehaze_airlight");
  if(forced) h = dt_hash(h, forced, strlen(forced));
  *key_dh = h;
  h = dt_hash(h, &d->an_params, sizeof(d->an_params));
  const float f[] = { d->baseline, d->eps_image, d->abc_k[0], d->abc_k[1], d->abc_k[2], d->abc_gmax };
  const int i[] = { d->tm_proxy, d->con_long, d->raw_long, d->cam_imgid, d->cam != NULL };
  h = dt_hash(h, f, sizeof(f));
  h = dt_hash(h, i, sizeof(i));
  // the HueSatMap, interpolated afresh by every commit_params: by value
  const int hd[] = { d->hsm.hue, d->hsm.sat, d->hsm.val, d->hsm.srgb };
  h = dt_hash(h, hd, sizeof(hd));
  if(d->hsm.data) h = dt_hash(h, d->hsm.data, sizeof(float) * 3 * d->hsm.hue * d->hsm.sat * d->hsm.val);
  *key_all = h;
}

// the analyses of this pipe's last run when it was made from the same input
// and settings: all of them, or (other settings) only Dehaze's map. What it
// took, for -d pipe
static const char *_analyses_cached(const dt_iop_dcpprofile_data_t *const d, const dt_hash_t key_dh,
                                    const dt_hash_t key_all, _cr_analyses_t *const a)
{
  if(!d->an_cache || !d->an_cache_on) return "built";
  if(key_all == d->an_key_all)
  {
    _analyses_copy(a, d->an_cache);
    return "cached";
  }
  if(key_dh == d->an_key_dh && d->an_cache->dh.map && d->dehaze != 0.0f)
  {
    a->dh = d->an_cache->dh;
    a->dh.map = _analyses_dup(d->an_cache->dh.map, (size_t)a->dh.w * a->dh.h);
    return "dehaze map cached";
  }
  return "built";
}

static double _analyses_sum(const float *const x, const size_t n)
{
  double s = 0.0;
  if(x)
    for(size_t k = 0; k < n; k++) s += x[k];
  return s;
}

// keeps this run's analyses for the next; -d pipe prints them with the
// module's params hash, so that runs on the same params can be compared
static void _analyses_keep(const dt_dev_pixelpipe_iop_t *piece, const dt_hash_t key_dh, const dt_hash_t key_all,
                           const _cr_analyses_t *const a, const char *how)
{
  dt_iop_dcpprofile_data_t *const d = piece->data;
  dt_print(DT_DEBUG_PIPE, "[dcpprofile analyses] %s: %s; params %" PRIx64 "; keys %" PRIx64 " %" PRIx64
           "; p %.9g lead %.9g post %.9g %.9g %.9g con %.9g %.9g %.9g dehaze %.12g tm %.12g lc %.12g",
           dt_dev_pixelpipe_type_to_str(piece->pipe->type), how, piece->hash, key_dh, key_all, a->p, a->lead,
           a->post[0], a->post[1], a->post[2],
           a->con[0], a->con[1], a->con[2], _analyses_sum(a->dh.map, (size_t)a->dh.w * a->dh.h),
           _analyses_sum(a->tm.mask, (size_t)a->tm.w * a->tm.h), _analyses_sum(a->lc.mask, (size_t)a->lc.w * a->lc.h));
  if(!d->an_cache)
  {
    d->an_cache = malloc(sizeof(_cr_analyses_t));
    if(!d->an_cache) return;
    _analyses_init(d->an_cache);
  }
  _analyses_copy(d->an_cache, a);
  d->an_key_dh = key_dh;
  d->an_key_all = key_all;
}

// the statistics image's camera proxy is a level of the raw's Gaussian pyramid
// in Camera Raw (161 x 242 for the X-T5): here ds x ds blocks of the whole image
// (iw x ih), ds = CR_CAM_BOX_RAW raw pixels at the roi's scale, each pixel
// clipped first (_cam_blocks), then dng_resample_gaussian to 1/CR_CAM_RAW_FRACTION
// of the raw (_cam_proxy). A box at the proxy's size instead keeps a few
// specular blocks at full strength, and the 0.9999 level sits on them.
static void _cam_size(const dt_dev_pixelpipe_iop_t *piece, const float roi_scale, const size_t iw,
                      const size_t ih, int *const ds, int *const bw, int *const bh)
{
  *ds = MAX((int)lroundf(CR_CAM_BOX_RAW * _raw_scale(piece, roi_scale)), 1);
  *bw = MAX((int)(iw / *ds), 1);
  *bh = MAX((int)(ih / *ds), 1);
}

// the camera proxy (4 x pw x ph) from the blocks box (4 x bw x bh), which it frees
static float *_cam_proxy(const dt_dev_pixelpipe_iop_t *piece, float *const box, const int bw, const int bh,
                         int *const pw, int *const ph)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  if(!box) return NULL;
  _tm_size(bw, bh, MAX(d->raw_long / CR_CAM_RAW_FRACTION, 1), pw, ph);
  const size_t m = (size_t)*pw * *ph;
  float *const planes = dt_alloc_align_float(3 * m);
  float *cam = dt_alloc_align_float(4 * m);
  gboolean ok = planes && cam;
  for(int c = 0; c < 3 && ok; c++) ok = _tm_resample(box + c, bw, bh, 4, planes + c * m, *pw, *ph);
  if(ok)
    for(size_t k = 0; k < m; k++)
    {
      for(int c = 0; c < 3; c++) cam[4 * k + c] = planes[c * m + k];
      cam[4 * k + 3] = 0.0f;
    }
  dt_free_align(planes);
  dt_free_align(box);
  if(ok) return cam;
  dt_free_align(cam);
  return NULL;
}

// each block's lens vignetting (bw x bh, allocated here; 1 when the lens
// module doesn't correct it): Camera Raw's statistics image is the raw's,
// before the correction
static float *_cam_vignetting(const dt_dev_pixelpipe_iop_t *piece, const int bw, const int bh)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  const gboolean vig = d->vig_n > 1 && _lens_vignetting(piece->pipe);
  float *const v = dt_alloc_align_float((size_t)bw * bh);
  if(!v) return NULL;
  const float inv = 1.0f / hypotf(0.5f * bw, 0.5f * bh);
  for(int y = 0; y < bh; y++)
    for(int x = 0; x < bw; x++)
      v[(size_t)y * bw + x] = vig ? _tm_vignette(d->vig_r, d->vig_v, d->vig_n,
                                                 hypotf(x + 0.5f - 0.5f * bw, y + 0.5f - 0.5f * bh) * inv)
                                  : 1.0f;
  return v;
}

// the camera proxy (4 x bw x bh) from the module's input in (the whole
// image, iw wide): each block's mean of the raw camera RGB to_raw x in, times
// the vignetting, clipped to the raw white per pixel
static float *_cam_blocks(const float *const restrict in, const size_t iw, const int ds, const int bw,
                          const int bh, const float to_raw[3][3], const float *const vig)
{
  float *const cam = dt_alloc_align_float((size_t)4 * bw * bh);
  if(!cam) return NULL;
  const float norm = 1.0f / (ds * ds);
  DT_OMP_FOR(collapse(2))
  for(int y = 0; y < bh; y++)
    for(int x = 0; x < bw; x++)
    {
      const float v = vig[(size_t)y * bw + x];
      float acc[3] = { 0.0f, 0.0f, 0.0f };
      for(size_t j = (size_t)y * ds; j < (size_t)(y + 1) * ds; j++)
        for(size_t i = (size_t)x * ds; i < (size_t)(x + 1) * ds; i++)
        {
          const float *const px = in + 4 * (j * iw + i);
          for(int c = 0; c < 3; c++)
            acc[c] += CLAMPS(v * (to_raw[c][0] * px[0] + to_raw[c][1] * px[1] + to_raw[c][2] * px[2]),
                             0.0f, 1.0f);
        }
      float *const b = cam + 4 * ((size_t)y * bw + x);
      for(int c = 0; c < 3; c++) b[c] = acc[c] * norm;
      b[3] = 0.0f;
    }
  return cam;
}

// Camera Raw's camera-to-RGB stage on raw camera RGB t (cr_stage_ABCtoRGB_local,
// codex note 18 section 5d, exact on 137 dumped tiles): white balance by
// k = g / g_max, then above raw CR_BLEND_KNEE the two highest-gain channels
// pulled towards the larger of the pair and the reference channel towards
// their mean, by a squared ramp of the raw level; ProPhoto out
static void _cr_abc(const dt_iop_dcpprofile_data_t *const d, const float t[3], float rgb[3])
{
  int hi = 0, lo = 0;
  for(int c = 1; c < 3; c++)
  {
    if(d->abc_k[c] > d->abc_k[hi]) hi = c;
    if(d->abc_k[c] < d->abc_k[lo]) lo = c;
  }
  if(hi == lo) lo = (hi + 1) % 3;
  const int mid = 3 - hi - lo;
  float sc[3], w[3];
  for(int c = 0; c < 3; c++)
  {
    sc[c] = d->abc_k[c] * t[c];
    const float r = fmaxf((t[c] - CR_BLEND_KNEE) / (1.0f - CR_BLEND_KNEE), 0.0f);
    w[c] = r * r;
  }
  const float m = fmaxf(sc[hi], sc[mid]);
  const float s_hi = sc[hi] + w[hi] * (m - sc[hi]);
  const float s_mid = sc[mid] + w[mid] * (m - sc[mid]);
  sc[lo] += w[lo] * (fmaxf(0.5f * (s_hi + s_mid), sc[lo]) - sc[lo]);
  sc[hi] = s_hi;
  sc[mid] = s_mid;
  for(int i = 0; i < 3; i++)
    rgb[i] = d->cam_to_prophoto[i][0] * sc[0] + d->cam_to_prophoto[i][1] * sc[1]
             + d->cam_to_prophoto[i][2] * sc[2];
}

// the p quantile (sorted[floor(m p)]) of the sorted log2 samples v (n, in
// place) after Build's second sample set takes them (_tm_second_set)
static float _cr_quantile(float *const v, const size_t n, const float eps, const double p)
{
  qsort(v, n, sizeof(float), _tm_cmp);
  const size_t m = MAX(_tm_second_set(v, n, eps), 1);
  return v[MIN((size_t)floor(m * p), m - 1)];
}

// the split's statistics from the statistics image (see CR_STATS_EPS): the
// raw's (d->cam), or the pipe's input taken back to camera RGB (a->cam),
// unless known: a->lead, log2(Y / X) of the colour 0.9999 levels through the
// camera-to-RGB stage, and a->post, the 0.01, 0.99 and 0.9999 quantiles of the
// post-ToneMap luminance. With tm's mask, the ToneMap runs on the proxy (each
// block at its centre's mask value) in its stage domain, the scene x to_stage.
static void _cr_split_stats(const dt_dev_pixelpipe_iop_t *piece, const dt_iop_roi_t *const roi_in,
                            const dt_tm_shared_t *const tm, const float to_stage, _cr_analyses_t *const a)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  const float *const cam = d->cam ? d->cam : a->cam;
  const int bw = d->cam ? d->cam_w : a->cam_w, bh = d->cam ? d->cam_h : a->cam_h;
  const size_t n = (size_t)bw * bh;
  float *const v = cam ? dt_alloc_align_float(n) : NULL;
  if(!v) return;
  const float w[3] = { 0.30f, 0.59f, 0.11f };

  if(dt_isnan(a->lead))
  {
    // the image's epsilon, a flare term (CalculateFlareForLog, note 16 section 4)
    double sum = 0.0;
    for(size_t k = 0; k < n; k++) sum += cam[4 * k] + cam[4 * k + 1] + cam[4 * k + 2];
    const float eps = d->cam ? d->eps_image
                             : CLAMPS((float)(sum / (3.0 * n)) * CR_FLARE_FRACTION, 1e-30f, CR_STATS_EPS);
    float t[3], rgb[3];
    for(int c = 0; c < 3; c++)
    {
      for(size_t k = 0; k < n; k++) v[k] = log2f(cam[4 * k + c] + eps);
      t[c] = fmaxf(exp2f(_cr_quantile(v, n, eps, CR_STATS_P)) - eps, 0.0f);
    }
    _cr_abc(d, t, rgb);
    const float X = fmaxf(fmaxf(rgb[0], rgb[1]), rgb[2]);
    const float Y = w[0] * rgb[0] + w[1] * rgb[1] + w[2] * rgb[2];
    a->lead = log2f((Y + CR_STATS_EPS) / (X + CR_STATS_EPS));
    dt_print(DT_DEBUG_PIPE, "[dcpprofile cr] statistics image %dx%d, eps %.4g, colour 0.9999 levels %.4f %.4f %.4f",
             bw, bh, eps, t[0], t[1], t[2]);
  }

  if(dt_isnan(a->post[0]) || dt_isnan(a->post[1]) || dt_isnan(a->post[2]))
  {
    const gboolean tonemap = tm && tm->mask;
    const float hl = d->values[SLIDER_HIGHLIGHTS] / 100.0f, sh = d->values[SLIDER_SHADOWS] / 100.0f;
    const float full_w = piece->buf_in.width * roi_in->scale, full_h = piece->buf_in.height * roi_in->scale;
    const float sx = full_w / bw, sy = full_h / bh;
    DT_OMP_FOR(collapse(2))
    for(int y = 0; y < bh; y++)
      for(int x = 0; x < bw; x++)
      {
        const size_t k = (size_t)y * bw + x;
        float rgb[3];
        _cr_abc(d, cam + 4 * k, rgb);
        for(int c = 0; c < 3; c++) rgb[c] *= d->abc_gmax;
        if(tonemap)
        {
          for(int c = 0; c < 3; c++) rgb[c] *= to_stage;
          const float mk = _tm_mask_at(tm->mask, tm->w, tm->h, full_w, full_h,
                                       (x + 0.5f) * sx - 0.5f, (y + 0.5f) * sy - 0.5f);
          _tm_pixel(rgb, mk, &tm->st, hl, sh, d->clarity);
          for(int c = 0; c < 3; c++) rgb[c] /= to_stage;
        }
        const float Y = w[0] * rgb[0] + w[1] * rgb[1] + w[2] * rgb[2];
        v[k] = log2f(CLAMPS(Y, 0.0f, 1.0f) + CR_STATS_EPS);
      }
    // three quantiles of one second set: sort and take it once
    qsort(v, n, sizeof(float), _tm_cmp);
    const size_t m = MAX(_tm_second_set(v, n, CR_STATS_EPS), 1);
    const double p[3] = { 0.01, 0.99, CR_STATS_P };
    for(int i = 0; i < 3; i++) a->post[i] = v[MIN((size_t)floor(m * p[i]), m - 1)];
  }
  dt_free_align(v);
}

// a zoomed-in view only sees part of the image: take the whole image's
// black point and statistics from the preview pipe. When the whole image is
// in view there is nothing to borrow, so don't wait for the preview. TRUE
// when it borrowed.
static gboolean _analyses_borrow(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece,
                                 const dt_iop_roi_t *const roi_in, _cr_analyses_t *const a)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  dt_iop_dcpprofile_gui_data_t *const g = self->gui_data;
  const gboolean gui = self->dev->gui_attached && g;
  const gboolean hq = darktable.develop->late_scaling.enabled;
  const gboolean whole = roi_in->x <= 0 && roi_in->y <= 0
                         && roi_in->width >= (int)(piece->buf_in.width * roi_in->scale) - 1
                         && roi_in->height >= (int)(piece->buf_in.height * roi_in->scale) - 1;
  if(!gui || !dt_pipe_is_canvas(piece->pipe) || hq || whole) return FALSE;
  // the preview may still be busy (it runs on the CPU while this view runs on
  // the GPU), or not have run yet: this render takes its last analyses, and the
  // view is redrawn with the new ones once the preview finishes
  const dt_hash_t now = _preview_sync_hash(self->dev, piece->pipe, self->iop_order);
  dt_iop_gui_enter_critical_section(self);
  if(g->hash != now) g->resync = TRUE;
  a->p = g->percentile;
  a->lead = g->cr_lead;
  memcpy(a->post, g->cr_post, sizeof(a->post));
  memcpy(a->con, g->con_stats, sizeof(a->con));
  if(g->tm_mask)
  {
    a->tm.mask = dt_alloc_align_float((size_t)g->tm_w * g->tm_h);
    if(a->tm.mask)
    {
      memcpy(a->tm.mask, g->tm_mask, sizeof(float) * g->tm_w * g->tm_h);
      a->tm.w = g->tm_w;
      a->tm.h = g->tm_h;
      a->tm.st = g->tm_st;
    }
  }
  if(g->lc_mask && d->local_contrast < 0.0f)
  {
    a->lc.mask = dt_alloc_align_float((size_t)g->lc_w * g->lc_h);
    if(a->lc.mask)
    {
      memcpy(a->lc.mask, g->lc_mask, sizeof(float) * g->lc_w * g->lc_h);
      a->lc.w = g->lc_w;
      a->lc.h = g->lc_h;
    }
  }
  if(g->dh.map && d->dehaze != 0.0f)
  {
    a->dh = g->dh;
    a->dh.map = dt_alloc_align_float((size_t)g->dh.w * g->dh.h);
    if(a->dh.map) memcpy(a->dh.map, g->dh.map, sizeof(float) * g->dh.w * g->dh.h);
  }
  dt_iop_gui_leave_critical_section(self);
  return TRUE;
}

// the preview pipe keeps its analyses for the zoomed-in views (and takes
// over the maps), with the history they were made from (_preview_sync_hash
// when it started)
static void _analyses_share(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece, _cr_analyses_t *const a,
                            const dt_hash_t hash)
{
  dt_iop_dcpprofile_gui_data_t *const g = self->gui_data;
  if(!self->dev->gui_attached || !g || !dt_pipe_is_preview(piece->pipe)) return;
  dt_iop_gui_enter_critical_section(self);
  g->percentile = a->p;
  g->cr_lead = a->lead;
  memcpy(g->cr_post, a->post, sizeof(a->post));
  memcpy(g->con_stats, a->con, sizeof(a->con));
  dt_free_align(g->tm_mask);
  g->tm_mask = a->tm.mask;
  g->tm_w = a->tm.w;
  g->tm_h = a->tm.h;
  g->tm_st = a->tm.st;
  dt_free_align(g->lc_mask);
  g->lc_mask = a->lc.mask;
  g->lc_w = a->lc.w;
  g->lc_h = a->lc.h;
  dt_free_align(g->dh.map);
  g->dh = a->dh;
  a->tm.mask = a->lc.mask = a->dh.map = NULL;
  g->hash = hash;
  dt_iop_gui_leave_critical_section(self);
}

// the image an analysis reads, the whole image at the stage it runs on: the
// stage's buffer on the host (buf), or (buf NULL) its image on the device,
// of which only the proxies the analyses need come to the host
typedef struct _cr_src_t
{
  const float *buf;
  size_t iw, ih;
#ifdef HAVE_OPENCL
  const dt_iop_dcpprofile_global_data_t *gd;
  int devid;
  cl_mem img;
#endif
} _cr_src_t;

#ifdef HAVE_OPENCL
static cl_mem _upload(const int devid, const void *const host, const size_t size)
{
  return dt_opencl_copy_host_to_device_constant(devid, size, (void *)host);
}

// a resampling kernel's taps on the device
static gboolean _tm_kernel_cl(const int devid, const int src_n, const int dst_n, const gboolean bicubic,
                              int *const taps, cl_mem *const index, cl_mem *const weight)
{
  _tm_kernel_t k = { 0 };
  if(!_tm_kernel(src_n, dst_n, bicubic, &k)) return FALSE;
  *taps = k.taps;
  *index = _upload(devid, k.index, sizeof(int) * dst_n * k.taps);
  *weight = _upload(devid, k.weight, sizeof(float) * dst_n * k.taps);
  _tm_kernel_free(&k);
  return *index && *weight;
}

// a resample on the device (_tm_resample_k's) from in (sw x sh) to out (a
// buffer, dw x dh, 4 channels); each sample scale x the pixel or, with lc,
// LocalContrast's encoding of it
static cl_int _resample_cl(const dt_iop_dcpprofile_global_data_t *const gd, const int devid, cl_mem in,
                           const int sw, const int sh, cl_mem out, const int dw, const int dh,
                           const gboolean bicubic, const int lc, const float scale)
{
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  int xt = 0, yt = 0;
  cl_mem xi = NULL, xw = NULL, yi = NULL, yw = NULL;
  cl_mem tmp = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * dw * sh);
  if(tmp && _tm_kernel_cl(devid, sw, dw, bicubic, &xt, &xi, &xw) && _tm_kernel_cl(devid, sh, dh, bicubic, &yt, &yi, &yw))
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_resample_x, dw, sh,
                                           CLARG(in), CLARG(tmp), CLARG(sh), CLARG(dw), CLARG(xi), CLARG(xw),
                                           CLARG(xt), CLARG(lc), CLARG(scale));
  if(err == CL_SUCCESS)
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_resample_y, dw, dh,
                                           CLARG(tmp), CLARG(out), CLARG(dw), CLARG(dh), CLARG(yi), CLARG(yw),
                                           CLARG(yt));
  dt_opencl_release_mem_object(tmp);
  dt_opencl_release_mem_object(xi);
  dt_opencl_release_mem_object(xw);
  dt_opencl_release_mem_object(yi);
  dt_opencl_release_mem_object(yw);
  return err;
}
#endif

// the device image resampled to w x h as planes (3 x w x h, and `extra` more
// planes' room, allocated here), as the builders' wrappers resample the host
// buffer; NULL on failure
static float *_src_planes(const _cr_src_t *const src, const int w, const int h, const int extra,
                          const gboolean bicubic, const int lc, const float scale)
{
#ifdef HAVE_OPENCL
  const size_t m = (size_t)w * h;
  float *rgb = dt_alloc_align_float((3 + extra) * m);
  float *host = dt_alloc_align_float(4 * m);
  cl_mem out = dt_opencl_alloc_device_buffer(src->devid, sizeof(float) * 4 * m);
  gboolean ok = rgb && host && out
    && _resample_cl(src->gd, src->devid, src->img, src->iw, src->ih, out, w, h, bicubic, lc, scale) == CL_SUCCESS
    && dt_opencl_read_buffer_from_device(src->devid, host, out, 0, sizeof(float) * 4 * m, TRUE) == CL_SUCCESS;
  if(ok)
  {
    DT_OMP_FOR()
    for(size_t k = 0; k < m; k++)
      for(int c = 0; c < 3; c++) rgb[c * m + k] = host[4 * k + c];
  }
  dt_opencl_release_mem_object(out);
  dt_free_align(host);
  if(ok) return rgb;
  dt_free_align(rgb);
#endif
  return NULL;
}

// the statistics' blocks of src (_blocks), allocated here
static float *_src_blocks(const _cr_src_t *const src)
{
  if(src->buf) return _blocks(src->buf, src->iw, src->ih);
#ifdef HAVE_OPENCL
  int ds;
  size_t ds_w, ds_h;
  _blocks_size(src->iw, src->ih, &ds, &ds_w, &ds_h);
  const int bw = ds_w, bh = ds_h;
  float *blocks = dt_alloc_align_float(4 * ds_w * ds_h);
  cl_mem out = dt_opencl_alloc_device_buffer(src->devid, sizeof(float) * 4 * ds_w * ds_h);
  const dt_aligned_pixel_t y = { _prophoto_to_xyz[1][0], _prophoto_to_xyz[1][1], _prophoto_to_xyz[1][2], 0.0f };
  const gboolean ok = blocks && out
    && dt_opencl_enqueue_kernel_2d_args(src->devid, src->gd->kernel_blocks, bw, bh,
                                        CLARG(src->img), CLARG(out), CLARG(ds), CLARG(bw), CLARG(bh),
                                        CLARG(y)) == CL_SUCCESS
    && dt_opencl_read_buffer_from_device(src->devid, blocks, out, 0, sizeof(float) * 4 * ds_w * ds_h, TRUE)
         == CL_SUCCESS;
  dt_opencl_release_mem_object(out);
  if(ok) return blocks;
  dt_free_align(blocks);
#endif
  return NULL;
}

#ifdef HAVE_OPENCL
// the camera proxy (_cam_blocks, _cam_proxy) of the module's input on the
// device (the whole image, iw x ih), pw x ph; NULL on failure
static float *_cam_blocks_cl(const dt_iop_dcpprofile_global_data_t *const gd, const int devid, cl_mem in,
                             const dt_dev_pixelpipe_iop_t *piece, const dt_iop_roi_t *const roi_in,
                             const int iw, const int ih, const float to_raw[3][3], int *const pw,
                             int *const ph)
{
  int ds, bw, bh;
  _cam_size(piece, roi_in->scale, iw, ih, &ds, &bw, &bh);
  const size_t m = (size_t)bw * bh;
  float *const vig = _cam_vignetting(piece, bw, bh);
  float *cam = dt_alloc_align_float(4 * m);
  cl_mem dev_vig = vig ? _upload(devid, vig, sizeof(float) * m) : NULL;
  cl_mem out = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * m);
  const dt_aligned_pixel_t r0 = { to_raw[0][0], to_raw[0][1], to_raw[0][2], 0.0f };
  const dt_aligned_pixel_t r1 = { to_raw[1][0], to_raw[1][1], to_raw[1][2], 0.0f };
  const dt_aligned_pixel_t r2 = { to_raw[2][0], to_raw[2][1], to_raw[2][2], 0.0f };
  const gboolean ok = cam && dev_vig && out
    && dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_camblocks, bw, bh, CLARG(in), CLARG(out), CLARG(ds),
                                        CLARG(bw), CLARG(bh), CLARG(r0), CLARG(r1), CLARG(r2), CLARG(dev_vig))
         == CL_SUCCESS
    && dt_opencl_read_buffer_from_device(devid, cam, out, 0, sizeof(float) * 4 * m, TRUE) == CL_SUCCESS;
  dt_opencl_release_mem_object(out);
  dt_opencl_release_mem_object(dev_vig);
  dt_free_align(vig);
  if(ok) return _cam_proxy(piece, cam, bw, bh, pw, ph);
  dt_free_align(cam);
  return NULL;
}
#endif

// the ToneMap's mask and uniforms in tm, from the stage's input src at in_scale
static void _cr_tonemap_mask(dt_dev_pixelpipe_iop_t *piece,
                             const _cr_src_t *const src,
                             const float in_scale,
                             dt_tm_shared_t *const tm)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  const gboolean vig = d->vig_n > 1 && _lens_vignetting(piece->pipe);
  if(src->buf)
  {
    const size_t n = src->iw * src->ih;
    float *const tmp = dt_alloc_align_float(4 * n);
    if(!tmp) return;
    DT_OMP_FOR()
    for(size_t k = 0; k < 4 * n; k++) tmp[k] = src->buf[k] * in_scale;
    tm->mask = _tm_build(tmp, src->iw, src->ih, d->tm_proxy, d->vig_r, d->vig_v, vig ? d->vig_n : 0, d->eps_image,
                         &tm->w, &tm->h, &tm->st);
    dt_free_align(tmp);
  }
  else
  {
    int w, h;
    _tm_size(src->iw, src->ih, d->tm_proxy, &w, &h);
    float *const rgb = _src_planes(src, w, h, 0, FALSE, 0, in_scale);
    tm->mask = rgb ? _tm_build_from(rgb, w, h, d->vig_r, d->vig_v, vig ? d->vig_n : 0, d->eps_image, &tm->w,
                                    &tm->h, &tm->st)
                   : NULL;
  }
  if(tm->mask)
    dt_print(DT_DEBUG_PIPE, "[dcpprofile tonemap] %s: proxy %dx%d%s, mid %.4f lo1 %.4f hi1 %.4f flare 2^%.2f max offset %.4f pin %.3f",
             dt_dev_pixelpipe_type_to_str(piece->pipe->type), tm->w, tm->h, vig ? " (vignetting undone)" : "",
             tm->st.mid, tm->st.lo1, tm->st.hi1, log2f(tm->st.flare), tm->st.max_abs_offset, tm->st.pin);
}

// Camera Raw's ToneMap (highlights / shadows) on buf at the stage scale
// in_scale; the mask is tm's when set (the preview's), built here otherwise
// (then buf must be the whole image) and returned in tm
static void _cr_tonemap(dt_iop_module_t *self,
                        dt_dev_pixelpipe_iop_t *piece,
                        float *const restrict buf,
                        const size_t iw,
                        const size_t ih,
                        const dt_iop_roi_t *const roi_in,
                        const float in_scale,
                        dt_tm_shared_t *const tm)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  if(!tm->mask) _cr_tonemap_mask(piece, &(_cr_src_t){ .buf = buf, .iw = iw, .ih = ih }, in_scale, tm);
  if(!tm->mask)
  {
    dt_control_log(_("lightroom develop: tones skipped, out of memory"));
    return;
  }
  const float hl = d->values[SLIDER_HIGHLIGHTS] / 100.0f, sh = d->values[SLIDER_SHADOWS] / 100.0f;
  const float full_w = piece->buf_in.width * roi_in->scale, full_h = piece->buf_in.height * roi_in->scale;
  const float out_scale = 1.0f / in_scale;
  const dt_tm_shared_t t = *tm;
  DT_OMP_FOR(collapse(2))
  for(size_t j = 0; j < ih; j++)
    for(size_t i = 0; i < iw; i++)
    {
      float *const px = buf + 4 * (j * iw + i);
      float c[3] = { px[0] * in_scale, px[1] * in_scale, px[2] * in_scale };
      const float m = _tm_mask_at(t.mask, t.w, t.h, full_w, full_h, roi_in->x + i, roi_in->y + j);
      _tm_pixel(c, m, &t.st, hl, sh, d->clarity);
      for(int ch = 0; ch < 3; ch++) px[ch] = c[ch] * out_scale;
    }
}

// Dehaze's map and airlight in dh, from the stage's input src at in_scale
static void _cr_dehaze_map(dt_dev_pixelpipe_iop_t *piece,
                           const _cr_src_t *const src,
                           const float in_scale,
                           dt_dh_shared_t *const dh)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  const gboolean vig = d->vig_n > 1 && _lens_vignetting(piece->pipe);
  // plugins/darkroom/dcpprofile/dehaze_airlight=R,G,B: a given airlight, for testing
  const char *conf = dt_conf_get_string_const("plugins/darkroom/dcpprofile/dehaze_airlight");
  gchar **forced = g_strsplit(conf ? conf : "", ",", 3);
  float a[3];
  const gboolean force = g_strv_length(forced) == 3;
  for(int c = 0; c < 3 && force; c++) a[c] = g_ascii_strtod(forced[c], NULL);
  g_strfreev(forced);
  if(src->buf)
  {
    const size_t n = src->iw * src->ih;
    float *const tmp = dt_alloc_align_float(4 * n);
    if(!tmp) return;
    DT_OMP_FOR()
    for(size_t k = 0; k < 4 * n; k++) tmp[k] = src->buf[k] * in_scale;
    dh->map = _dh_build(tmp, src->iw, src->ih, d->vig_r, d->vig_v, vig ? d->vig_n : 0, force ? a : NULL,
                        d->dh_work_long,
                        &dh->w, &dh->h, dh->a);
    dt_free_align(tmp);
  }
  else
  {
    // the proxy, and the working image of the export's airlight
    int w, h, ww = 0, wh = 0;
    _dh_size(src->iw, src->ih, &w, &h);
    float *const rgb = _src_planes(src, w, h, 0, FALSE, 0, in_scale);
    float *work = NULL;
    if(rgb && !force && d->dh_work_long > 0)
    {
      _dh_work_size(src->iw, src->ih, d->dh_work_long, &ww, &wh);
      work = _src_planes(src, ww, wh, 1, TRUE, 0, in_scale);
    }
    dh->map = rgb ? _dh_build_from(rgb, w, h, work, ww, wh, d->vig_r, d->vig_v, vig ? d->vig_n : 0,
                                   force ? a : NULL, &dh->w, &dh->h, dh->a)
                  : NULL;
  }
  if(!dh->map) return;
  double sum = 0.0;
  float lo = 1.0f;
  for(size_t k = 0; k < (size_t)dh->w * dh->h; k++)
  {
    sum += dh->map[k];
    lo = fminf(lo, dh->map[k]);
  }
  dt_print(DT_DEBUG_PIPE, "[dcpprofile dehaze] %s: proxy %dx%d%s, airlight %.5f %.5f %.5f, map min %.3f mean %.3f",
           dt_dev_pixelpipe_type_to_str(piece->pipe->type), dh->w, dh->h, vig ? " (vignetting undone)" : "",
           dh->a[0], dh->a[1], dh->a[2], lo, sum / ((double)dh->w * dh->h));
}

// Camera Raw's Dehaze on buf at the stage scale in_scale, first of the cr
// stages, before the HueSatMap. Map and step both work on the image
// before the lens module's vignetting correction, which is undone and redone
// around them. The map is dh's when set (the preview's), built here otherwise
// (then buf must be the whole image) and returned in dh.
static void _cr_dehaze(dt_dev_pixelpipe_iop_t *piece,
                       float *const restrict buf,
                       const size_t iw,
                       const size_t ih,
                       const dt_iop_roi_t *const roi_in,
                       const float in_scale,
                       dt_dh_shared_t *const dh)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  const gboolean vig = d->vig_n > 1 && _lens_vignetting(piece->pipe);
  if(!dh->map) _cr_dehaze_map(piece, &(_cr_src_t){ .buf = buf, .iw = iw, .ih = ih }, in_scale, dh);
  if(!dh->map)
  {
    dt_control_log(_("lightroom develop: dehaze skipped, out of memory"));
    return;
  }
  const float full_w = piece->buf_in.width * roi_in->scale, full_h = piece->buf_in.height * roi_in->scale;
  const float inv_diag = 1.0f / hypotf(0.5f * full_w, 0.5f * full_h);
  const float amount = d->dehaze;
  // the image epsilon is the stage domain's, where the fused step works
  const float flare = d->eps_image > 0.0f ? d->eps_image : DH_FLARE;
  const dt_dh_shared_t t = *dh;
  DT_OMP_FOR(collapse(2))
  for(size_t j = 0; j < ih; j++)
    for(size_t i = 0; i < iw; i++)
    {
      const float x = roi_in->x + i, y = roi_in->y + j;
      const float v = vig ? _tm_vignette(d->vig_r, d->vig_v, d->vig_n,
                                         hypotf(x + 0.5f - 0.5f * full_w, y + 0.5f - 0.5f * full_h) * inv_diag)
                          : 1.0f;
      float *const px = buf + 4 * (j * iw + i);
      float c[3] = { px[0] * in_scale * v, px[1] * in_scale * v, px[2] * in_scale * v };
      _dh_pixel(c, _tm_mask_at(t.map, t.w, t.h, full_w, full_h, x, y), t.a, amount, flare);
      const float out_scale = 1.0f / (in_scale * v);
      for(int ch = 0; ch < 3; ch++) px[ch] = c[ch] * out_scale;
    }
}

// Contrast's pivot, from the gray-log of the ToneMap's input src, unless known
static void _cr_con_stats(dt_dev_pixelpipe_iop_t *piece,
                          const _cr_src_t *const src,
                          float *const con)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  if(d->contrast == 0.0f || !dt_isnan(con[0])) return;
  const gboolean vig = d->vig_n > 1 && _lens_vignetting(piece->pipe);
  // the image epsilon belongs to the stage's domain, src is at 2^(baseline + stage stops) of it
  const float flare = d->eps_image * exp2f(d->baseline + d->stage_stops);
  gboolean ok;
  if(src->buf)
    ok = _con_stats(src->buf, src->iw, src->ih, d->con_long, d->vig_r, d->vig_v, vig ? d->vig_n : 0,
                    flare, con, con + 1, con + 2);
  else
  {
    int w, h;
    _con_size(src->iw, src->ih, d->con_long, &w, &h);
    float *const rgb = _src_planes(src, w, h, 0, FALSE, 0, 1.0f);
    ok = rgb && _con_stats_from(rgb, w, h, d->vig_r, d->vig_v, vig ? d->vig_n : 0, flare, con, con + 1, con + 2);
  }
  if(ok)
    dt_print(DT_DEBUG_PIPE, "[dcpprofile contrast] %s: proxy %d%s, mean %.4f p0001 %.4f p9999 %.4f -> key %.6f",
             dt_dev_pixelpipe_type_to_str(piece->pipe->type), d->con_long, vig ? " (vignetting undone)" : "",
             con[0], con[1], con[2], _con_key(con[0], con[1], con[2]));
  else
    dt_control_log(_("lightroom develop: contrast skipped, out of memory"));
}

// the shadow percentile of src (after the ToneMap), unless known
static void _cr_post(const _cr_src_t *const src, _cr_analyses_t *const a)
{
  if(!dt_isnan(a->p)) return;
  float *const blocks = _src_blocks(src);
  if(blocks) a->p = _shadow_percentile(blocks, src->iw, src->ih, AUTO_BLACK_PERCENTILE);
  dt_free_align(blocks);
}

// the exposure stage from the statistics: the global / rolloff split, the
// default black, Whites and Blacks
static void _cr_exposure_setup(const dt_iop_dcpprofile_data_t *const d,
                               const _cr_analyses_t *const a,
                               dt_cr_exposure_t *const k,
                               _auto_black_t *const black)
{
  const float whites = d->values[SLIDER_WHITES], blacks = d->values[SLIDER_BLACKS];
  const float baseline_stops = d->baseline + d->stage_stops;
  const float candidate = a->lead - a->post[2];
  const float total = baseline_stops + d->exposure;
  float global, rolloff;
  _cr_split(candidate, total, whites, &global, &rolloff);

  // the default black's level, at the output's scale: it follows the
  // exposure curve's gain (Camera Raw's doubles per stop up to the 0.005 cap)
  float hard = 0.0f, sum = 0.0f, c1 = 0.0f, c2 = 0.0f;
  if(d->auto_black)
    _cr_blacks(blacks, fminf(AUTO_BLACK_K * a->p * exp2f(global + rolloff - baseline_stops), AUTO_BLACK_TOTAL),
               &hard, &sum, &c1, &c2);
  else if(blacks > 25.0f)
    _cr_blacks(blacks, 0.0f, &hard, &sum, &c1, &c2);
  // positive Whites reads the post block in the stage's domain, the white-balanced
  // scene / g_max (DSCF5942's captured level -3.924, -3.904 here; the split reads it
  // at the scene's scale)
  *k = _cr_exposure_params(global, rolloff, whites, a->post[0] - d->stage_stops, a->post[1] - d->stage_stops,
                           hard, sum, c1, c2);
  // negative Blacks clips at half its soft part (captured at -25 .. -100)
  *black = _auto_black_params(k->hard, k->black_sum,
                              blacks < 0.0f ? 0.5f * fmaxf(k->black_sum - k->hard, 0.0f) : 0.0f);

  dt_print(DT_DEBUG_PIPE, "[dcpprofile cr] lead %.4f p01 %.4f p99 %.4f p9999 %.4f candidate %.4f total %.4f -> global %.4f rolloff %.4f, black %.6f / %.6f, whites clip^-2 %.4f",
           a->lead, a->post[0], a->post[1], a->post[2], candidate, total, global, rolloff, hard, sum,
           k->plus_clip_sqr_inv);
}

// from the profile's output (ProPhoto, scene) to the exposure stage's (1.0 =
// white): the ramp without the user's exposure, highlights / shadows (Camera
// Raw's ToneMap), then Camera Raw's exposure stage, Saturation, Texture and
// LocalContrast. The whole-image analyses are taken from a when set (the
// preview's) and returned there otherwise.
static void _process_cr(dt_iop_module_t *self,
                        dt_dev_pixelpipe_iop_t *piece,
                        float *const restrict buf,
                        const size_t iw,
                        const size_t ih,
                        const dt_iop_roi_t *const roi_in,
                        _cr_analyses_t *const a,
                        _stage_timer_t *const st)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  const size_t n = iw * ih;
  const float base = exp2f(d->baseline);
  const float b_scene = d->auto_black ? 0.0f : d->black / exp2f(d->baseline + d->exposure);
  DT_OMP_FOR()
  for(size_t k = 0; k < 4 * n; k++)
    if((k & 3) != 3) buf[k] = (buf[k] - b_scene) * base;

  const _cr_src_t src = { .buf = buf, .iw = iw, .ih = ih };
  _cr_con_stats(piece, &src, a->con);

  const gboolean tonemap = d->tones_local || d->clarity > 0.0f;
  if(tonemap) _cr_tonemap(self, piece, buf, iw, ih, roi_in, exp2f(-(d->baseline + d->stage_stops)), &a->tm);
  _stage_mark(st, "tonemap");
  // the split's statistics from the statistics image, the shadow percentile
  // after the tone map
  _cr_split_stats(piece, roi_in, tonemap ? &a->tm : NULL, exp2f(-d->stage_stops), a);
  _stage_mark(st, "split");
  _cr_post(&src, a);
  _stage_mark(st, "post");

  dt_cr_exposure_t k;
  _auto_black_t black;
  _cr_exposure_setup(d, a, &k, &black);

  // Saturation runs in the same dispatch, after Exposure
  const float saturation = d->saturation;
  const float in_scale = exp2f(-(d->baseline + d->stage_stops));
  DT_OMP_FOR()
  for(size_t i = 0; i < n; i++)
  {
    float c[3] = { buf[4 * i] * in_scale, buf[4 * i + 1] * in_scale, buf[4 * i + 2] * in_scale };
    _cr_exposure_rgb(c, &k, &black);
    if(saturation != 1.0f) _sat_apply(c, saturation);
    for(int ch = 0; ch < 3; ch++) buf[4 * i + ch] = c[ch];
  }
  _stage_mark(st, "exposure");

  // Texture: its own chain, before LocalContrast
  if(d->texture != 0.0f)
  {
    if(!_tex_apply(buf, iw, ih, _raw_scale(piece, roi_in->scale), d->texture))
      dt_control_log(_("lightroom develop: texture skipped, out of memory"));
    _stage_mark(st, "texture");
  }

  // negative Clarity: Camera Raw's LocalContrast, after the exposure stage
  if(d->local_contrast < 0.0f)
  {
    if(!a->lc.mask) a->lc.mask = _lc_build(buf, iw, ih, &a->lc.w, &a->lc.h);
    if(!a->lc.mask)
    {
      dt_control_log(_("lightroom develop: clarity skipped, out of memory"));
      return;
    }
    const float full_w = piece->buf_in.width * roi_in->scale, full_h = piece->buf_in.height * roi_in->scale;
    const dt_tm_shared_t t = a->lc;
    const float amount = d->local_contrast;
    DT_OMP_FOR(collapse(2))
    for(size_t j = 0; j < ih; j++)
      for(size_t i = 0; i < iw; i++)
      {
        float *const px = buf + 4 * (j * iw + i);
        _lc_pixel(px, _lc_mask_at(t.mask, t.w, t.h, full_w, full_h, roi_in->x + i, roi_in->y + j), amount);
      }
    _stage_mark(st, "lc");
  }
}

// working RGB -> the camera RGB colorin received -> raw camera RGB ->
// balanced to the as-shot neutral -> ProPhoto, folded into fwd; ProPhoto ->
// XYZ D50 -> working RGB in back; working RGB -> raw camera RGB (1 = the raw
// white, before any white balance) in to_raw. FALSE without the pipe's profiles.
static gboolean _matrices(dt_dev_pixelpipe_iop_t *piece, float fwd[3][3], float back[3][3],
                          float to_raw[3][3])
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  const dt_iop_order_iccprofile_info_t *const work = dt_ioppr_get_pipe_work_profile_info(piece->pipe);
  const dt_iop_order_iccprofile_info_t *const input = dt_ioppr_get_pipe_input_profile_info(piece->pipe);
  if(!work || !input) return FALSE;
  double m_work[3][3], m_cam[3][3], wb[3][3] = { { 0 } }, m[3][3], b[3][3], tmp[3][3];
  for(int i = 0; i < 3; i++)
    for(int j = 0; j < 3; j++)
    {
      m_work[i][j] = work->matrix_in[i][j];  // work -> XYZ D50
      m_cam[i][j] = input->matrix_out[i][j]; // XYZ D50 -> camera
    }
  const float *applied = piece->pipe->dsc.temperature.coeffs;
  const gboolean have_applied = piece->pipe->dsc.temperature.enabled
                                && applied[0] > 0.0f && applied[1] > 0.0f && applied[2] > 0.0f;
  for(int k = 0; k < 3; k++)
  {
    const double a = have_applied ? applied[k] : 1.0;
    wb[k][k] = 1.0 / (a * d->neutral[k]);
  }
  _mat_mul(tmp, m_cam, m_work);
  for(int i = 0; i < 3; i++)
    for(int j = 0; j < 3; j++)
      to_raw[i][j] = tmp[i][j] / (have_applied ? applied[i] : 1.0);
  _mat_mul(tmp, wb, tmp);
  _mat_mul(m, d->cam_to_prophoto, tmp);
  _mat_inv(tmp, (const double(*)[3])m_work);
  _mat_mul(b, tmp, _prophoto_to_xyz);
  for(int i = 0; i < 3; i++)
    for(int j = 0; j < 3; j++)
    {
      fwd[i][j] = m[i][j];
      back[i][j] = b[i][j];
    }
  return TRUE;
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
  _stage_timer_t st;
  _stage_start(&st, -1);
  // the history this render is made from, for the preview's analyses
  const dt_hash_t sync = dt_pipe_is_preview(piece->pipe)
                         ? _preview_sync_hash(self->dev, piece->pipe, self->iop_order) : DT_INVALID_HASH;

  const dt_iop_dcpprofile_data_t *const d = piece->data;
  const float *const restrict in = DT_IS_ALIGNED((const float *const)ivoid);
  float *const restrict out = DT_IS_ALIGNED((float *const)ovoid);
  const size_t iw = roi_in->width, ih = roi_in->height, n = iw * ih;
  const size_t ow = roi_out->width, oh = roi_out->height;
  const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;

  float fwd[3][3], back[3][3], to_raw[3][3];
  const gboolean ok = d->valid && _matrices(piece, fwd, back, to_raw);
  float *const restrict buf = ok ? dt_alloc_align_float(4 * n) : NULL;
  if(!buf)
  {
    dt_iop_copy_image_roi(out, in, 4, roi_in, roi_out);
    return;
  }
  dt_colormatrix_t fwd_t, back_t;
  for(int i = 0; i < 3; i++)
  {
    for(int j = 0; j < 3; j++)
    {
      fwd_t[j][i] = fwd[i][j];
      back_t[j][i] = back[i][j];
    }
    fwd_t[3][i] = back_t[3][i] = 0.0f;
    fwd_t[i][3] = back_t[i][3] = 0.0f;
  }
  fwd_t[3][3] = back_t[3][3] = 0.0f;

  // camera -> ProPhoto, then (after Dehaze, see below) the HueSatMap
  const gboolean dehaze = d->dehaze != 0.0f;
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
  {
    dt_aligned_pixel_t px;
    dt_apply_transposed_color_matrix(in + 4 * k, fwd_t, px);
    float c[3] = { px[0], px[1], px[2] };
    if(d->hsm.data && !dehaze) _apply_table(&d->hsm, c);
    buf[4 * k] = c[0];
    buf[4 * k + 1] = c[1];
    buf[4 * k + 2] = c[2];
    buf[4 * k + 3] = in[4 * k + 3];
  }
  _stage_mark(&st, "forward");

  _cr_analyses_t a;
  _analyses_init(&a);
  const gboolean borrowed = _analyses_borrow(self, piece, roi_in, &a);
  dt_hash_t key_dh = DT_INVALID_HASH, key_all = DT_INVALID_HASH;
  const char *how = "borrowed";
  if(!borrowed)
  {
    _analyses_keys(piece, roi_in, (const float(*)[3])fwd, FALSE, &key_dh, &key_all);
    how = _analyses_cached(d, key_dh, key_all, &a);
  }
  // without the raw's statistics image, one from the module's input, when the
  // split's statistics are to be measured
  if(!d->cam && (dt_isnan(a.lead) || dt_isnan(a.post[0])))
  {
    int ds, bw, bh;
    _cam_size(piece, roi_in->scale, iw, ih, &ds, &bw, &bh);
    float *const vig = _cam_vignetting(piece, bw, bh);
    float *const box = vig ? _cam_blocks(in, iw, ds, bw, bh, (const float(*)[3])to_raw, vig) : NULL;
    a.cam = _cam_proxy(piece, box, bw, bh, &a.cam_w, &a.cam_h);
    dt_free_align(vig);
  }
  _stage_mark(&st, "borrow");

  // Camera Raw's Dehaze reads the ForwardMatrix's output, before the
  // HueSatMap: its captured input follows that within 0.7 % per channel, the
  // HueSatMap's output is 5-10 % off (FINDINGS 2.33)
  if(dehaze)
  {
    _cr_dehaze(piece, buf, iw, ih, roi_in, exp2f(-d->stage_stops), &a.dh);
    if(d->hsm.data)
    {
      DT_OMP_FOR()
      for(size_t k = 0; k < n; k++) _apply_table(&d->hsm, buf + 4 * k);
    }
    _stage_mark(&st, "dehaze");
  }

  _process_cr(self, piece, buf, iw, ih, roi_in, &a, &st);
  if(!borrowed) _analyses_keep(piece, key_dh, key_all, &a, how);
  _analyses_share(self, piece, &a, sync);
  const float con_key = _con_key(a.con[0], a.con[1], a.con[2]);
  const gboolean con = d->contrast != 0.0f && !dt_isnan(a.con[0]);
  _analyses_free(&a);

  // clip -> LookTable (or the film) -> Vibrance -> tone curve (with the print's
  // latitude) -> Contrast -> Color Grading -> working RGB, cropped to roi_out
  const gboolean use_look = d->use_look && d->look.data;
  const gboolean film = d->film;
  const dcp_film_t *const film_data = &d->film_data;
  const float film_ev = d->film_ev, film_amount = d->film_amount;
  const gboolean use_curve = d->use_curve;
  const gboolean grade = d->grade;
  const gboolean print = d->print;
  const float vibrance = d->vibrance;
  float *const con_table = con ? dt_alloc_align_float(CON_TABLE_SIZE) : NULL;
  if(con_table) _con_table(d->contrast, con_key, con_table);
  DT_OMP_FOR(collapse(2))
  for(size_t j = 0; j < oh; j++)
    for(size_t i = 0; i < ow; i++)
    {
      const float *const px = buf + 4 * ((j + oy) * iw + (i + ox));
      float c[3];
      for(int ch = 0; ch < 3; ch++) c[ch] = CLAMPS(px[ch], 0.0f, 1.0f);
      if(film)
        _film_apply(film_data, c, film_ev, film_amount);
      else if(use_look)
      {
        _apply_table(&d->look, c);
        for(int ch = 0; ch < 3; ch++) c[ch] = CLAMPS(c[ch], 0.0f, 1.0f);
      }
      if(vibrance != 0.0f) _vib_apply(c, vibrance);
      if(print)
        _rgb_tone(c, d->print_curve);
      else if(use_curve)
        _rgb_tone(c, d->curve);
      if(con_table) _con_apply(c, con_table);
      if(grade) _cg_apply(c, &d->cg);
      dt_aligned_pixel_t pp = { c[0], c[1], c[2], 0.0f }, res;
      dt_apply_transposed_color_matrix(pp, back_t, res);
      float *const po = out + 4 * (j * ow + i);
      po[0] = res[0];
      po[1] = res[1];
      po[2] = res[2];
      po[3] = px[3];
    }
  dt_free_align(con_table);
  dt_free_align(buf);
  _stage_mark(&st, "final");
  _stage_end(&st, piece);
}

#ifdef HAVE_OPENCL
// the structs dcpprofile.cl mirrors
_Static_assert(sizeof(dt_cr_exposure_t) == 25 * sizeof(float), "cr_exposure_t in dcpprofile.cl");
_Static_assert(sizeof(_auto_black_t) == 9 * sizeof(float), "auto_black_t in dcpprofile.cl");
_Static_assert(sizeof(dt_tm_stats_t) == 10 * sizeof(float), "tm_stats_t in dcpprofile.cl");
_Static_assert(sizeof(dt_cg_t) == 19 * sizeof(float), "cg_t in dcpprofile.cl");
_Static_assert(offsetof(dcp_film_t, name) == 57 * sizeof(float), "film_t in dcpprofile.cl");

// a table's dims (hue 0: none) and data on the device
static cl_mem _table_cl(const int devid, const dcp_table_t *const t, int dims[4])
{
  dims[0] = dims[1] = dims[2] = dims[3] = 0;
  if(!t->data) return NULL;
  dims[0] = t->hue;
  dims[1] = t->sat;
  dims[2] = t->val;
  dims[3] = t->srgb;
  return _upload(devid, t->data, sizeof(float) * 3 * MAX(t->val, 1) * t->hue * t->sat);
}

// _tex_apply from in to out (iw x ih); in is overwritten
static cl_int _tex_apply_cl(const dt_iop_dcpprofile_global_data_t *const gd, const int devid,
                            cl_mem in, cl_mem out, const int iw, const int ih,
                            const float scale, const float texture)
{
  int proxy, r;
  _tex_geometry(texture, scale, &proxy, &r);
  const float f = _tex_cr_scale(scale) / (scale * proxy);
  const int pw = MAX((int)ceilf(iw * f - 1e-3f), 1), ph = MAX((int)ceilf(ih * f - 1e-3f), 1);
  const int resampled = pw != iw || ph != ih;
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  cl_mem s0 = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * pw * ph);
  cl_mem s1 = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * pw * ph);
  cl_mem t = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * pw * ph);
  cl_mem xi = NULL, xw = NULL, yi = NULL, yw = NULL;
  int xtaps = 0, ytaps = 0;
  if(!s0 || !s1 || !t) goto error;

  // the encoded YCC in out, the proxy in s0
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_tex_encode, iw, ih,
                                         CLARG(in), CLARG(out), CLARG(iw), CLARG(ih));
  if(err != CL_SUCCESS) goto error;
  if(resampled)
    err = _resample_cl(gd, devid, out, iw, ih, s0, pw, ph, FALSE, 0, 1.0f);
  else
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_tex_load, pw, ph,
                                           CLARG(out), CLARG(s0), CLARG(pw), CLARG(ph));
  if(err != CL_SUCCESS) goto error;

  // the guided filter: box means of the planes and products, a and b, their means
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_tex_products, pw, ph,
                                         CLARG(s0), CLARG(s1), CLARG(pw), CLARG(ph));
  for(int pass = 0; pass < 2 && err == CL_SUCCESS; pass++)
  {
    for(int b = 0; b < 2 && err == CL_SUCCESS; b++)
    {
      cl_mem s = b ? s1 : s0;
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_tex_box_h, pw, ph,
                                             CLARG(s), CLARG(t), CLARG(pw), CLARG(ph), CLARG(r));
      if(err == CL_SUCCESS)
        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_tex_box_v, pw, ph,
                                               CLARG(t), CLARG(s), CLARG(pw), CLARG(ph), CLARG(r));
    }
    if(pass == 0 && err == CL_SUCCESS)
    {
      const float eps = TEX_EPS;
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_tex_ab, pw, ph,
                                             CLARG(s0), CLARG(s1), CLARG(pw), CLARG(ph), CLARG(eps));
    }
  }
  if(err != CL_SUCCESS) goto error;

  // back to the render, the composite, decoded, into in
  err = DT_OPENCL_DEFAULT_ERROR;
  if(resampled)
  {
    if(!_tm_kernel_cl(devid, pw, iw, FALSE, &xtaps, &xi, &xw) || !_tm_kernel_cl(devid, ph, ih, FALSE, &ytaps, &yi, &yw))
      goto error;
  }
  else
  {
    // unused: a tap's worth
    const int zero = 0;
    const float one = 1.0f;
    xi = _upload(devid, &zero, sizeof(int));
    yi = _upload(devid, &zero, sizeof(int));
    xw = _upload(devid, &one, sizeof(float));
    yw = _upload(devid, &one, sizeof(float));
    if(!xi || !yi || !xw || !yw) goto error;
  }
  const float g = _tex_gain(texture);
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_tex_composite, iw, ih,
                                         CLARG(out), CLARG(in), CLARG(iw), CLARG(ih), CLARG(s0), CLARG(s1),
                                         CLARG(pw), CLARG(resampled), CLARG(xi), CLARG(xw), CLARG(xtaps),
                                         CLARG(yi), CLARG(yw), CLARG(ytaps), CLARG(g));
error:
  dt_opencl_release_mem_object(s0);
  dt_opencl_release_mem_object(s1);
  dt_opencl_release_mem_object(t);
  dt_opencl_release_mem_object(xi);
  dt_opencl_release_mem_object(xw);
  dt_opencl_release_mem_object(yi);
  dt_opencl_release_mem_object(yw);
  return err;
}

#define SWAP_CL(a, b) { cl_mem _t = a; a = b; b = _t; }

int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  const dt_iop_dcpprofile_data_t *const d = piece->data;
  const dt_iop_dcpprofile_global_data_t *const gd = self->global_data;
  const int devid = piece->pipe->devid;
  _stage_timer_t st;
  _stage_start(&st, devid);
  const dt_hash_t sync = dt_pipe_is_preview(piece->pipe)
                         ? _preview_sync_hash(self->dev, piece->pipe, self->iop_order) : DT_INVALID_HASH;
  const int iw = roi_in->width, ih = roi_in->height;
  const int ow = roi_out->width, oh = roi_out->height;
  const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;
  float fwd[3][3], back[3][3], to_raw[3][3];
  if(!d->valid || !_matrices(piece, fwd, back, to_raw))
  {
    size_t origin_in[] = { ox, oy, 0 }, origin_out[] = { 0, 0, 0 }, region[] = { ow, oh, 1 };
    return dt_opencl_enqueue_copy_image(devid, dev_in, dev_out, origin_in, origin_out, region);
  }

  // as process(): the stages on the device, ping-ponging between a and b,
  // the whole-image analyses on the host from a copy of the stage they read
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  float *con_table = NULL;
  cl_mem a = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
  cl_mem b = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
  cl_mem dummy = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 16);
  cl_mem dev_hsm = NULL, dev_map = NULL, dev_vig = NULL, dev_mask = NULL, dev_st = NULL, dev_k = NULL,
         dev_black = NULL, dev_lc = NULL, dev_look = NULL, dev_curve = NULL, dev_con = NULL, dev_cg = NULL,
         dev_film = NULL, dev_curves = NULL, dev_curves0 = NULL, dev_G = NULL, dev_table = NULL;
  _cr_analyses_t an;
  _analyses_init(&an);
  if(!a || !b || !dummy) goto error;
  const gboolean borrowed = _analyses_borrow(self, piece, roi_in, &an);
  dt_hash_t key_dh = DT_INVALID_HASH, key_all = DT_INVALID_HASH;
  const char *how = "borrowed";
  if(!borrowed)
  {
    _analyses_keys(piece, roi_in, (const float(*)[3])fwd, TRUE, &key_dh, &key_all);
    how = _analyses_cached(d, key_dh, key_all, &an);
  }
  if(!d->cam && (dt_isnan(an.lead) || dt_isnan(an.post[0])))
    an.cam = _cam_blocks_cl(gd, devid, dev_in, piece, roi_in, iw, ih, (const float(*)[3])to_raw, &an.cam_w,
                            &an.cam_h);
  _stage_mark(&st, "borrow");

  const float full_w = piece->buf_in.width * roi_in->scale, full_h = piece->buf_in.height * roi_in->scale;
  const int rx = roi_in->x, ry = roi_in->y;
  const gboolean dehaze = d->dehaze != 0.0f;
  const float base = exp2f(d->baseline);
  const float b_scene = d->auto_black ? 0.0f : d->black / exp2f(d->baseline + d->exposure);
  int hsm_dims[4];
  dev_hsm = _table_cl(devid, &d->hsm, hsm_dims);
  if(d->hsm.data && !dev_hsm) goto error;
  cl_mem hsm_arg = dev_hsm ? dev_hsm : dummy;

  // camera -> ProPhoto, then the HueSatMap and the stage's scale (after
  // Dehaze, when it runs)
  {
    const dt_aligned_pixel_t m0 = { fwd[0][0], fwd[0][1], fwd[0][2], 0.0f };
    const dt_aligned_pixel_t m1 = { fwd[1][0], fwd[1][1], fwd[1][2], 0.0f };
    const dt_aligned_pixel_t m2 = { fwd[2][0], fwd[2][1], fwd[2][2], 0.0f };
    const int finish = !dehaze;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_forward, iw, ih,
                                           CLARG(dev_in), CLARG(a), CLARG(iw), CLARG(ih), CLARG(m0), CLARG(m1),
                                           CLARG(m2), CLARG(hsm_dims), CLARG(hsm_arg), CLARG(finish),
                                           CLARG(b_scene), CLARG(base));
    if(err != CL_SUCCESS) goto error;
    _stage_mark(&st, "forward");
  }

  if(dehaze)
  {
    const float in_scale = exp2f(-d->stage_stops);
    if(!an.dh.map)
      _cr_dehaze_map(piece, &(_cr_src_t){ .iw = iw, .ih = ih, .gd = gd, .devid = devid, .img = a }, in_scale,
                     &an.dh);
    if(!an.dh.map) dt_control_log(_("lightroom develop: dehaze skipped, out of memory"));
    _stage_mark(&st, "dhmap");
    const int use = an.dh.map != NULL;
    const gboolean vig = d->vig_n > 1 && _lens_vignetting(piece->pipe);
    const int vig_n = use && vig ? d->vig_n : 0;
    float vr[24];
    memcpy(vr, d->vig_r, sizeof(float) * 12);
    memcpy(vr + 12, d->vig_v, sizeof(float) * 12);
    err = DT_OPENCL_DEFAULT_ERROR;
    dev_map = use ? _upload(devid, an.dh.map, sizeof(float) * an.dh.w * an.dh.h) : NULL;
    dev_vig = _upload(devid, vr, sizeof(vr));
    if((use && !dev_map) || !dev_vig) goto error;
    cl_mem map_arg = dev_map ? dev_map : dummy;
    const dt_aligned_pixel_t airlight = { an.dh.a[0], an.dh.a[1], an.dh.a[2], 0.0f };
    const float amount = d->dehaze;
    const float dh_flare = d->eps_image > 0.0f ? d->eps_image : DH_FLARE;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_dehaze, iw, ih,
                                           CLARG(a), CLARG(b), CLARG(iw), CLARG(ih), CLARG(map_arg),
                                           CLARG(an.dh.w), CLARG(an.dh.h), CLARG(airlight), CLARG(amount), CLARG(dh_flare),
                                           CLARG(use), CLARG(dev_vig), CLARG(vig_n), CLARG(rx), CLARG(ry),
                                           CLARG(full_w), CLARG(full_h), CLARG(in_scale), CLARG(hsm_dims),
                                           CLARG(hsm_arg), CLARG(b_scene), CLARG(base));
    if(err != CL_SUCCESS) goto error;
    _stage_mark(&st, "dehaze");
    SWAP_CL(a, b);
  }

  // the statistics before the ToneMap, its mask
  const float stage_scale = exp2f(-(d->baseline + d->stage_stops));
  const gboolean tonemap = d->tones_local || d->clarity > 0.0f;
  {
    const _cr_src_t src = { .iw = iw, .ih = ih, .gd = gd, .devid = devid, .img = a };
    _cr_con_stats(piece, &src, an.con);
    if(tonemap && !an.tm.mask) _cr_tonemap_mask(piece, &src, stage_scale, &an.tm);
    _stage_mark(&st, "tmmask");
  }
  if(tonemap && !an.tm.mask)
    dt_control_log(_("lightroom develop: tones skipped, out of memory"));
  else if(tonemap)
  {
    err = DT_OPENCL_DEFAULT_ERROR;
    dev_mask = _upload(devid, an.tm.mask, sizeof(float) * an.tm.w * an.tm.h);
    dev_st = _upload(devid, &an.tm.st, sizeof(dt_tm_stats_t));
    if(!dev_mask || !dev_st) goto error;
    const float hl = d->values[SLIDER_HIGHLIGHTS] / 100.0f, sh = d->values[SLIDER_SHADOWS] / 100.0f;
    const float out_scale = 1.0f / stage_scale;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_tonemap, iw, ih,
                                           CLARG(a), CLARG(b), CLARG(iw), CLARG(ih), CLARG(dev_mask),
                                           CLARG(an.tm.w), CLARG(an.tm.h), CLARG(dev_st), CLARG(hl), CLARG(sh),
                                           CLARG(d->clarity), CLARG(rx), CLARG(ry), CLARG(full_w), CLARG(full_h),
                                           CLARG(stage_scale), CLARG(out_scale));
    if(err != CL_SUCCESS) goto error;
    _stage_mark(&st, "tonemap");
    SWAP_CL(a, b);
  }

  // the statistics after it, the exposure stage and Saturation
  _cr_split_stats(piece, roi_in, tonemap ? &an.tm : NULL, exp2f(-d->stage_stops), &an);
  _stage_mark(&st, "split");
  _cr_post(&(_cr_src_t){ .iw = iw, .ih = ih, .gd = gd, .devid = devid, .img = a }, &an);
  _stage_mark(&st, "post");
  {
    dt_cr_exposure_t k;
    _auto_black_t black;
    _cr_exposure_setup(d, &an, &k, &black);
    err = DT_OPENCL_DEFAULT_ERROR;
    dev_k = _upload(devid, &k, sizeof(k));
    dev_black = _upload(devid, &black, sizeof(black));
    if(!dev_k || !dev_black) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_exposure, iw, ih,
                                           CLARG(a), CLARG(b), CLARG(iw), CLARG(ih), CLARG(dev_k),
                                           CLARG(dev_black), CLARG(stage_scale), CLARG(d->saturation));
    if(err != CL_SUCCESS) goto error;
    _stage_mark(&st, "exposure");
    SWAP_CL(a, b);
  }

  // Texture (its result back in a), then negative Clarity
  if(d->texture != 0.0f)
  {
    err = _tex_apply_cl(gd, devid, a, b, iw, ih, _raw_scale(piece, roi_in->scale), d->texture);
    if(err != CL_SUCCESS) goto error;
    _stage_mark(&st, "texture");
  }
  if(d->local_contrast < 0.0f)
  {
    if(!an.lc.mask)
    {
      int w, h;
      _lc_size(iw, ih, &w, &h);
      float *const rgb = _src_planes(&(_cr_src_t){ .iw = iw, .ih = ih, .gd = gd, .devid = devid, .img = a },
                                     w, h, 0, TRUE, 1, 1.0f);
      an.lc.mask = rgb ? _lc_build_from(rgb, w, h, &an.lc.w, &an.lc.h) : NULL;
    }
    if(!an.lc.mask)
      dt_control_log(_("lightroom develop: clarity skipped, out of memory"));
    else
    {
      err = DT_OPENCL_DEFAULT_ERROR;
      dev_lc = _upload(devid, an.lc.mask, sizeof(float) * an.lc.w * an.lc.h);
      if(!dev_lc) goto error;
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_localcontrast, iw, ih,
                                             CLARG(a), CLARG(b), CLARG(iw), CLARG(ih), CLARG(dev_lc),
                                             CLARG(an.lc.w), CLARG(an.lc.h), CLARG(d->local_contrast), CLARG(rx),
                                             CLARG(ry), CLARG(full_w), CLARG(full_h));
      if(err != CL_SUCCESS) goto error;
      SWAP_CL(a, b);
    }
    _stage_mark(&st, "lc");
  }

  if(!borrowed) _analyses_keep(piece, key_dh, key_all, &an, how);
  _analyses_share(self, piece, &an, sync);

  // clip -> LookTable (or the film) -> Vibrance -> tone curve -> Contrast ->
  // Color Grading -> working RGB, cropped to roi_out
  {
    err = DT_OPENCL_DEFAULT_ERROR;
    const dcp_film_t *const fd = &d->film_data;
    const int film = d->film;
    int look_dims[4];
    dev_look = d->use_look && !film ? _table_cl(devid, &d->look, look_dims) : NULL;
    if(!dev_look) look_dims[0] = 0;
    const int use_curve = d->print || d->use_curve;
    dev_curve = _upload(devid, d->print ? d->print_curve : d->curve, sizeof(float) * DCP_ACR3_CURVE_SIZE);
    const int use_con = d->contrast != 0.0f && !dt_isnan(an.con[0]);
    con_table = use_con ? dt_alloc_align_float(CON_TABLE_SIZE) : NULL;
    if(con_table) _con_table(d->contrast, _con_key(an.con[0], an.con[1], an.con[2]), con_table);
    dev_con = con_table ? _upload(devid, con_table, sizeof(float) * CON_TABLE_SIZE) : NULL;
    dev_cg = _upload(devid, &d->cg, sizeof(dt_cg_t));
    dev_film = _upload(devid, fd, offsetof(dcp_film_t, name));
    if(film)
    {
      dev_G = _upload(devid, fd->G, sizeof(float) * fd->g_n * fd->g_n * fd->g_c);
      if(!fd->bw)
      {
        dev_curves = _upload(devid, fd->curves, sizeof(float) * 3 * fd->n_logE);
        dev_curves0 = _upload(devid, fd->curves0, sizeof(float) * 3 * fd->n_logE);
        dev_table = _upload(devid, fd->table, sizeof(float) * 3 * fd->t_n * fd->t_n * fd->t_n);
      }
      if(!dev_G || (!fd->bw && (!dev_curves || !dev_curves0 || !dev_table))) goto error;
    }
    if(!dev_curve || (use_con && !dev_con) || !dev_cg || !dev_film) goto error;
    cl_mem look_arg = dev_look ? dev_look : dummy;
    cl_mem con_arg = dev_con ? dev_con : dummy;
    cl_mem curves_arg = dev_curves ? dev_curves : dummy, curves0_arg = dev_curves0 ? dev_curves0 : dummy;
    cl_mem G_arg = dev_G ? dev_G : dummy, table_arg = dev_table ? dev_table : dummy;
    const int grade = d->grade;
    const dt_aligned_pixel_t b0 = { back[0][0], back[0][1], back[0][2], 0.0f };
    const dt_aligned_pixel_t b1 = { back[1][0], back[1][1], back[1][2], 0.0f };
    const dt_aligned_pixel_t b2 = { back[2][0], back[2][1], back[2][2], 0.0f };
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_final, ow, oh,
                                           CLARG(a), CLARG(dev_out), CLARG(ow), CLARG(oh), CLARG(ox), CLARG(oy),
                                           CLARG(film), CLARG(dev_film), CLARG(curves_arg), CLARG(curves0_arg),
                                           CLARG(G_arg), CLARG(table_arg), CLARG(d->film_ev), CLARG(d->film_amount),
                                           CLARG(look_dims), CLARG(look_arg), CLARG(d->vibrance), CLARG(use_curve),
                                           CLARG(dev_curve), CLARG(use_con), CLARG(con_arg), CLARG(grade),
                                           CLARG(dev_cg), CLARG(b0), CLARG(b1), CLARG(b2));
    if(err == CL_SUCCESS)
    {
      _stage_mark(&st, "final");
      _stage_end(&st, piece);
    }
  }

error:
  _analyses_free(&an);
  dt_free_align(con_table);
  cl_mem all[] = { a, b, dummy, dev_hsm, dev_map, dev_vig, dev_mask, dev_st, dev_k, dev_black, dev_lc,
                   dev_look, dev_curve, dev_con, dev_cg, dev_film, dev_curves, dev_curves0, dev_G, dev_table };
  for(size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) dt_opencl_release_mem_object(all[i]);
  return err;
}
#undef SWAP_CL
#endif

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  // never tiled (see flags()): the sizes only say whether the device can take it.
  // in + out + the stage's buffer and an analysis's copy; on the device two
  // stage images and Texture's proxy planes (the analyses' proxies are small)
  tiling->factor = 4.0f;
  tiling->factor_cl = 5.5f;
  tiling->maxbuf = 1.0f;
  tiling->overhead = 0;
  tiling->overlap = 0;
  tiling->align = 1;
}

void init_global(dt_iop_module_so_t *self)
{
  const int program = 56; // dcpprofile.cl, from programs.conf
  dt_pthread_mutex_init(&_dcp_cache_lock);
  dt_pthread_mutex_init(&_cam_cache_lock);
  dt_iop_dcpprofile_global_data_t *gd = malloc(sizeof(dt_iop_dcpprofile_global_data_t));
  self->data = gd;
  gd->kernel_forward = dt_opencl_create_kernel(program, "dcpprofile_forward");
  gd->kernel_dehaze = dt_opencl_create_kernel(program, "dcpprofile_dehaze");
  gd->kernel_tonemap = dt_opencl_create_kernel(program, "dcpprofile_tonemap");
  gd->kernel_exposure = dt_opencl_create_kernel(program, "dcpprofile_exposure");
  gd->kernel_localcontrast = dt_opencl_create_kernel(program, "dcpprofile_localcontrast");
  gd->kernel_final = dt_opencl_create_kernel(program, "dcpprofile_final");
  gd->kernel_tex_encode = dt_opencl_create_kernel(program, "dcpprofile_tex_encode");
  gd->kernel_resample_x = dt_opencl_create_kernel(program, "dcpprofile_resample_x");
  gd->kernel_resample_y = dt_opencl_create_kernel(program, "dcpprofile_resample_y");
  gd->kernel_blocks = dt_opencl_create_kernel(program, "dcpprofile_blocks");
  gd->kernel_camblocks = dt_opencl_create_kernel(program, "dcpprofile_camblocks");
  gd->kernel_tex_load = dt_opencl_create_kernel(program, "dcpprofile_tex_load");
  gd->kernel_tex_products = dt_opencl_create_kernel(program, "dcpprofile_tex_products");
  gd->kernel_tex_box_h = dt_opencl_create_kernel(program, "dcpprofile_tex_box_h");
  gd->kernel_tex_box_v = dt_opencl_create_kernel(program, "dcpprofile_tex_box_v");
  gd->kernel_tex_ab = dt_opencl_create_kernel(program, "dcpprofile_tex_ab");
  gd->kernel_tex_composite = dt_opencl_create_kernel(program, "dcpprofile_tex_composite");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  _dcp_cache_cleanup();
  dt_pthread_mutex_destroy(&_dcp_cache_lock);
  _cam_cache_cleanup();
  dt_pthread_mutex_destroy(&_cam_cache_lock);
  dt_iop_dcpprofile_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_forward);
  dt_opencl_free_kernel(gd->kernel_dehaze);
  dt_opencl_free_kernel(gd->kernel_tonemap);
  dt_opencl_free_kernel(gd->kernel_exposure);
  dt_opencl_free_kernel(gd->kernel_localcontrast);
  dt_opencl_free_kernel(gd->kernel_final);
  dt_opencl_free_kernel(gd->kernel_tex_encode);
  dt_opencl_free_kernel(gd->kernel_resample_x);
  dt_opencl_free_kernel(gd->kernel_resample_y);
  dt_opencl_free_kernel(gd->kernel_blocks);
  dt_opencl_free_kernel(gd->kernel_camblocks);
  dt_opencl_free_kernel(gd->kernel_tex_load);
  dt_opencl_free_kernel(gd->kernel_tex_products);
  dt_opencl_free_kernel(gd->kernel_tex_box_h);
  dt_opencl_free_kernel(gd->kernel_tex_box_v);
  dt_opencl_free_kernel(gd->kernel_tex_ab);
  dt_opencl_free_kernel(gd->kernel_tex_composite);
  free(self->data);
  self->data = NULL;
}

// color grading's wheels, as Lightroom's: the angle is the hue (red to the right,
// counterclockwise), the distance the saturation. The square root gives the
// low saturations a grade is made of most of the disc. A knob on the rim shows
// and sets the hue alone, at saturation 0 too
static const char *const _cg_names[4] = { N_("shadows"), N_("midtones"), N_("highlights"), N_("global") };
#define CG_RIM 7.0 // the rim's width around the disc, in GUI pixels

static void _wheel_params(dt_iop_dcpprofile_params_t *p, const int range, float **hue, float **sat)
{
  float *const h[4] = { &p->shadows_hue, &p->midtones_hue, &p->highlights_hue, &p->global_hue };
  float *const s[4] = { &p->shadows_sat, &p->midtones_sat, &p->highlights_sat, &p->global_sat };
  *hue = h[range];
  *sat = s[range];
}

static double _wheel_radius(GtkWidget *w)
{
  const int size = MIN(gtk_widget_get_allocated_width(w), gtk_widget_get_allocated_height(w));
  return MAX(0.5 * size - DT_PIXEL_APPLY_DPI(CG_RIM + 2.0), 1.0);
}

static void _wheels_update(dt_iop_module_t *self)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  for(int r = 0; r < 4; r++)
  {
    float *hue, *sat;
    _wheel_params(self->params, r, &hue, &sat);
    gchar *text = g_strdup_printf("%s  %.0f°  %.0f", _(_cg_names[r]), *hue, *sat);
    gtk_label_set_text(GTK_LABEL(g->cg_label[r]), text);
    g_free(text);
    gtk_widget_queue_draw(g->cg_wheel[r]);
  }
}

// the disc and its rim, one picture for the four wheels
static cairo_surface_t *_wheel_picture(const int size, const double radius, const double rim)
{
  cairo_surface_t *cs = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, size, size);
  unsigned char *const data = cairo_image_surface_get_data(cs);
  const int stride = cairo_image_surface_get_stride(cs);
  cairo_surface_flush(cs);
  for(int y = 0; y < size; y++)
  {
    uint32_t *const row = (uint32_t *)(data + (size_t)y * stride);
    for(int x = 0; x < size; x++)
    {
      const float dx = x + 0.5f - 0.5f * size, dy = 0.5f * size - y - 0.5f;
      const float d = hypotf(dx, dy);
      // coverage of the disc, and of a thin ring at the rim's outer edge
      const float disc = CLAMPS(radius - d + 0.5f, 0.0f, 1.0f);
      const float ring = CLAMPS(1.5f - fabsf(d - (float)(radius + 0.5 * rim)), 0.0f, 1.0f);
      const float alpha = MAX(disc, ring);
      float rgb[3];
      _cg_hsv(atan2f(dy, dx) * (float)(180.0 / M_PI), rgb);
      const float chroma = disc > 0.0f ? MIN(d / (float)radius, 1.0f) : 1.0f;
      uint32_t v = (uint32_t)(255.0f * alpha + 0.5f) << 24;
      for(int c = 0; c < 3; c++)
      {
        const float full = 0.2f + 0.6f * rgb[c];
        v |= (uint32_t)(255.0f * alpha * (0.45f + chroma * (full - 0.45f)) + 0.5f) << (16 - 8 * c);
      }
      row[x] = v;
    }
  }
  cairo_surface_mark_dirty(cs);
  return cs;
}

static void _wheel_knob(cairo_t *cr, const double x, const double y, const double r, const float hue,
                        const float chroma)
{
  float rgb[3];
  _cg_hsv(hue, rgb);
  for(int c = 0; c < 3; c++) rgb[c] = 0.45f + chroma * (0.2f + 0.6f * rgb[c] - 0.45f);
  cairo_arc(cr, x, y, r, 0.0, 2.0 * M_PI);
  cairo_set_source_rgb(cr, rgb[0], rgb[1], rgb[2]);
  cairo_fill_preserve(cr);
  cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(3.0));
  cairo_set_source_rgba(cr, 0.0, 0.0, 0.0, 0.6);
  cairo_stroke_preserve(cr);
  cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(1.5));
  cairo_set_source_rgb(cr, 1.0, 1.0, 1.0);
  cairo_stroke(cr);
}

static gboolean _wheel_draw(GtkWidget *w, cairo_t *cr, dt_iop_module_t *self)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  const dt_iop_dcpprofile_params_t *p = self->params;
  const int range = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(w), "dcpprofile-range"));
  float *hue, *sat;
  _wheel_params(self->params, range, &hue, &sat);

  const double radius = _wheel_radius(w), rim = DT_PIXEL_APPLY_DPI(CG_RIM);
  const double scale = gtk_widget_get_scale_factor(w);
  const int size = (int)ceil(2.0 * (radius + rim + 1.0) * scale);
  if(!g->cg_picture || cairo_image_surface_get_width(g->cg_picture) != size)
  {
    if(g->cg_picture) cairo_surface_destroy(g->cg_picture);
    g->cg_picture = _wheel_picture(size, radius * scale, rim * scale);
  }
  cairo_translate(cr, 0.5 * gtk_widget_get_allocated_width(w), 0.5 * gtk_widget_get_allocated_height(w));
  cairo_save(cr);
  cairo_scale(cr, 1.0 / scale, 1.0 / scale);
  cairo_set_source_surface(cr, g->cg_picture, -0.5 * size, -0.5 * size);
  cairo_paint_with_alpha(cr, p->grade_on ? 1.0 : 0.4);
  cairo_restore(cr);

  const double a = *hue * M_PI / 180.0, d = radius * sqrt(*sat / 100.0f), e = radius + 0.5 * rim;
  _wheel_knob(cr, e * cos(a), -e * sin(a), DT_PIXEL_APPLY_DPI(3.0), *hue, 1.0f);
  _wheel_knob(cr, d * cos(a), -d * sin(a), DT_PIXEL_APPLY_DPI(4.5), *hue, d / radius);
  return TRUE;
}

// a range's new hue and saturation: the params and sliders at once, as one edit
static void _wheel_set(dt_iop_module_t *self, const int range, const float hue, const float sat)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  float *h, *s;
  _wheel_params(self->params, range, &h, &s);
  if(*h == hue && *s == sat) return;
  *h = hue;
  *s = sat;
  ++darktable.gui->reset;
  dt_bauhaus_slider_set(g->cg_hue[range], hue);
  dt_bauhaus_slider_set(g->cg_sat[range], sat);
  --darktable.gui->reset;
  dt_iop_gui_changed(DT_ACTION(self), g->cg_sat[range], NULL);
}

static void _wheel_point(dt_iop_module_t *self, GtkWidget *w, const double x, const double y)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  const int range = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(w), "dcpprofile-range"));
  float *h, *s;
  _wheel_params(self->params, range, &h, &s);
  const double dx = x - 0.5 * gtk_widget_get_allocated_width(w);
  const double dy = 0.5 * gtk_widget_get_allocated_height(w) - y;
  const double r = MIN(hypot(dx, dy) / _wheel_radius(w), 1.0);
  const GdkModifierType state = dt_key_modifier_state();
  const gboolean hue_only = g->cg_drag == CG_DRAG_RIM || dt_modifier_is(state, GDK_CONTROL_MASK);
  const gboolean sat_only = !hue_only && dt_modifier_is(state, GDK_SHIFT_MASK);
  float hue = *h, sat = *s;
  // at the very center the angle means nothing: keep the hue
  if(!sat_only && r > 0.02)
  {
    hue = roundf(atan2(dy, dx) * 180.0 / M_PI);
    if(hue < 0.0f) hue += 360.0f;
  }
  if(!hue_only) sat = roundf(100.0 * r * r);
  _wheel_set(self, range, hue, sat);
}

static void _wheel_pressed(GtkGestureSingle *gesture, const int n_press, const double x, const double y,
                           dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  if(dt_gui_current_button(gesture) != GDK_BUTTON_PRIMARY) return;
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  GtkWidget *w = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(gesture));
  dt_iop_request_focus(self);
  if(n_press == 2)
  {
    g->cg_drag = CG_DRAG_NONE;
    _wheel_set(self, GPOINTER_TO_INT(g_object_get_data(G_OBJECT(w), "dcpprofile-range")), 0.0f, 0.0f);
    return;
  }
  const double d = hypot(x - 0.5 * gtk_widget_get_allocated_width(w), y - 0.5 * gtk_widget_get_allocated_height(w));
  const double radius = _wheel_radius(w);
  if(d > radius + DT_PIXEL_APPLY_DPI(CG_RIM + 3.0)) return;
  g->cg_drag = d > radius ? CG_DRAG_RIM : CG_DRAG_DISC;
  _wheel_point(self, w, x, y);
}

static void _wheel_released(GtkGestureSingle *gesture, const int n_press, const double x, const double y,
                            dt_iop_module_t *self)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  g->cg_drag = CG_DRAG_NONE;
}

static void _wheel_motion(GtkEventControllerMotion *controller, const double x, const double y,
                          dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  if(g->cg_drag != CG_DRAG_NONE)
    _wheel_point(self, gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(controller)), x, y);
}

// with "as shot", the temperature / tint sliders show Lightroom's As Shot
// values (also their defaults, for a double-click reset)
static void _show_as_shot(dt_iop_module_t *self)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  dt_iop_dcpprofile_params_t *p = self->params;
  double temp, tint;
  if(!_as_shot_temp_tint(&self->dev->image_storage, p->profile, &temp, &tint)) return;
  dt_bauhaus_slider_set_default(g->temperature, temp);
  dt_bauhaus_slider_set_default(g->tint, tint);
  if(!p->as_shot) return;
  p->temperature = temp;
  p->tint = tint;
  ++darktable.gui->reset;
  dt_bauhaus_slider_set(g->temperature, temp);
  dt_bauhaus_slider_set(g->tint, tint);
  --darktable.gui->reset;
}

// the stock's tooltip, which says so when the edit keeps an older bake of the film data
static void _film_stock_tooltip(dt_iop_module_t *self)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  const dt_iop_dcpprofile_params_t *p = self->params;
  const char *base = _("color negatives printed on their paper, slides viewed as they are,\n"
                       "a cinema negative on its print film, or a black and white film's\n"
                       "own channel mixer\n\n"
                       "in the list, the stock under the pointer shows in the image:\n"
                       "a click keeps it, escape or leaving the list goes back");
  if(p->film_on && p->film_data < DCP_FILM_DATA)
  {
    gchar *text = g_strdup_printf("%s\n\n%s", base,
                                  _("this edit keeps an older version of the film data; its film\n"
                                    "preset or another stock takes the current one"));
    gtk_widget_set_tooltip_text(g->film_stock, text);
    g_free(text);
  }
  else
    gtk_widget_set_tooltip_text(g->film_stock, base);
}

// a preset's params carry their section: the rest stays as it was. The tone
// preset sets the four basic sliders (not exposure or contrast), a film preset
// the stock (not its strength or exposure)
static void _merge_preset(dt_iop_dcpprofile_params_t *p, const dt_iop_dcpprofile_params_t *last)
{
  const int section = p->preset_section - 1;
  dt_iop_dcpprofile_params_t n = *last;
  if(section == SECTION_TONE)
  {
    n.highlights = p->highlights;
    n.shadows = p->shadows;
    n.whites = p->whites;
    n.blacks = p->blacks;
    n.tone_on = p->tone_on;
  }
  else if(section == SECTION_FILM)
  {
    n.film_on = p->film_on;
    n.film_stock = p->film_stock;
    n.film_data = p->film_data;
  }
  else
    n = *p;
  n.preset_section = 0;
  *p = n;
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  dt_iop_dcpprofile_params_t *p = self->params;
  // a preset was just applied (dt_gui_presets_apply_preset: params, then
  // gui_update, then the history item): keep the other sections
  if(p->preset_section)
  {
    if(g->last_imgid == self->dev->image_storage.id)
    {
      _merge_preset(p, &g->last);
      ++darktable.gui->reset;
      dt_bauhaus_update_from_field(self, NULL, NULL, NULL);
      --darktable.gui->reset;
    }
    else
      p->preset_section = 0;
  }
  g->last = *p;
  g->last_imgid = self->dev->image_storage.id;
  _wheels_update(self);
  _show_as_shot(self);
  _film_stock_tooltip(self);

  const dt_image_t *img = &self->dev->image_storage;
  gchar *path = _profile_path(img, p->profile);
  // the status line only speaks up when the profile is missing
  const gboolean found = _dcp_get(path) != NULL;
  if(!found)
  {
    gchar *text = g_strdup_printf(_("profile not found:\n%s"), path);
    gtk_label_set_text(GTK_LABEL(g->status), text);
    g_free(text);
  }
  gtk_widget_set_visible(g->status, !found);
  g_free(path);
}

// warn about enabled modules that work against this one: a second tone
// mapper or color calibration (dt_camera_profile_workflow_clash, hidden in
// this workflow), and exposure without a mask (exposure belongs here, where
// Camera Raw applies it)
static void _set_trouble_messages(dt_iop_module_t *self)
{
  // the white balance module still runs (highlight reconstruction needs it),
  // but this module renders with its own white balance: say so when the white
  // balance module is moved off as shot
  dt_iop_module_t *const temperature = self->dev->chroma.temperature;
  if(temperature)
  {
    const dt_dev_chroma_t *chr = &self->dev->chroma;
    const gboolean moved = self->enabled && temperature->enabled && chr->as_shot[1] > 0.0
                           && chr->wb.coeffs[1] > 0.0f
                           && (fabs(chr->wb.coeffs[0] / chr->wb.coeffs[1] / (chr->as_shot[0] / chr->as_shot[1]) - 1.0) > 0.002
                               || fabs(chr->wb.coeffs[2] / chr->wb.coeffs[1] / (chr->as_shot[2] / chr->as_shot[1]) - 1.0) > 0.002);
    dt_iop_set_module_trouble_message
      (temperature, moved ? _("white balance is set in lightroom develop") : NULL,
       moved ? _("the camera profile module renders with its own white balance\n"
                 "(as shot, or Lightroom's temperature / tint): changes here\n"
                 "only affect highlight reconstruction. keep this module as shot.")
             : NULL,
       NULL);
  }

  if(!self->enabled)
  {
    dt_iop_set_module_trouble_message(self, NULL, NULL, NULL);
    return;
  }
  GString *names = g_string_new(NULL);
  for(const GList *l = self->dev->iop; l; l = g_list_next(l))
  {
    const dt_iop_module_t *m = l->data;
    if(m == self || !m->enabled) continue;
    const gboolean global_exposure = !g_strcmp0(m->op, "exposure") && m->blend_params
                                     && m->blend_params->mask_mode == DEVELOP_MASK_DISABLED;
    static const char *const clash[] = { "filmicrgb", "sigmoid", "agx", "basecurve", "basicadj",
                                         "channelmixerrgb", NULL };
    gboolean bad = global_exposure;
    for(int i = 0; clash[i] && !bad; i++) bad = !g_strcmp0(m->op, clash[i]);
    if(!bad) continue;
    gchar *name = dt_history_item_get_name(m);
    g_string_append_printf(names, "%s%s", names->len ? ", " : "", name);
    g_free(name);
  }
  if(names->len)
  {
    gchar *msg = g_strdup_printf(_("also active: %s"), names->str);
    dt_iop_set_module_trouble_message
      (self, msg,
       _("these modules work against the camera profile:\n"
         "a second tone mapper tone-maps its output again,\n"
         "color calibration fights its white balance, and exposure belongs\n"
         "in this module, where Lightroom applies it (exposure with a mask,\n"
         "as a local adjustment, is fine)."),
       NULL);
    g_free(msg);
  }
  else
    dt_iop_set_module_trouble_message(self, NULL, NULL, NULL);
  g_string_free(names, TRUE);
}

static void _preview_pipe_finished_callback(gpointer instance, dt_iop_module_t *self)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  if(!g) return;
  _set_trouble_messages(self);
  dt_iop_gui_enter_critical_section(self);
  const gboolean resync = g->resync;
  g->resync = FALSE;
  dt_iop_gui_leave_critical_section(self);
  if(resync) dt_dev_reprocess_center(self->dev, self->iop_order);
}

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  dt_iop_dcpprofile_params_t *p = self->params;
  // editing a control of a switched-off section switches it back on
  const int section = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(w), "dcpprofile-section")) - 1;
  if(section >= 0)
  {
    gboolean *const on[SECTION_COUNT] = { &p->wb_on, &p->tone_on, &p->presence_on, &p->grade_on,
                                          &p->print_on, &p->film_on };
    if(!*on[section])
    {
      *on[section] = TRUE;
      ++darktable.gui->reset;
      dt_bauhaus_toggle_set(g->section_on[section], TRUE);
      --darktable.gui->reset;
      if(section == SECTION_FILM) p->film_data = DCP_FILM_DATA;
    }
  }
  // a stock chosen, or the film switched on, takes the current film data; its
  // strength and exposure keep the edit's
  if(w == g->film_stock || (w == g->section_on[SECTION_FILM] && p->film_on))
    p->film_data = DCP_FILM_DATA;
  if(w == g->film_stock || w == g->section_on[SECTION_FILM]) _film_stock_tooltip(self);
  // moving temperature or tint leaves "as shot", as in Lightroom
  if((w == g->temperature || w == g->tint) && p->as_shot)
  {
    p->as_shot = FALSE;
    ++darktable.gui->reset;
    dt_bauhaus_toggle_set(g->as_shot, FALSE);
    --darktable.gui->reset;
  }
  if(w == g->as_shot) _show_as_shot(self);
  if(section == SECTION_GRADE || w == g->section_on[SECTION_GRADE]) _wheels_update(self);
  if(w == g->profile)
  {
    // the status line and the as-shot values follow the profile
    ++darktable.gui->reset;
    gui_update(self);
    --darktable.gui->reset;
  }
  g->last = *p;
  g->last_imgid = self->dev->image_storage.id;
}

// a section's header: its name and its on/off switch, a bauhaus toggle from
// the params drawn without its label; the framework sets it from the params
// before gui_update (dt_iop_gui_update, then dt_bauhaus_update_from_field
// again after a preset's merge)
static GtkWidget *_section_header(dt_iop_module_t *self, const char *label, const char *param)
{
  GtkWidget *button = g_object_ref(dt_bauhaus_toggle_from_params(self, param));
  gtk_container_remove(GTK_CONTAINER(self->widget), button);
  dt_bauhaus_widget_set_label_text(button, NULL);
  gtk_widget_set_tooltip_text(button, _("switch the section off to compare: it renders at its defaults"));
  GtkWidget *head = dt_gui_hbox(dt_gui_expand(dt_ui_section_label_new(label)), button);
  g_object_unref(button);
  dt_gui_box_add(self->widget, head);
  return button;
}

// tags a control with its section, for gui_changed
static GtkWidget *_in_section(GtkWidget *w, const dt_iop_dcpprofile_section_t section)
{
  g_object_set_data(G_OBJECT(w), "dcpprofile-section", GINT_TO_POINTER(section + 1));
  return w;
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_dcpprofile_gui_data_t *g = IOP_GUI_ALLOC(dcpprofile);
  g->percentile = NAN;
  g->tm_mask = NULL;
  g->lc_mask = NULL;
  g->dh.map = NULL;
  g->con_stats[0] = g->con_stats[1] = g->con_stats[2] = NAN;
  g->last_imgid = NO_IMGID;
  g->hash = DT_INVALID_HASH;

  // the *_from_params helpers only create self->widget when it is missing
  GtkWidget *box = self->widget = dt_gui_vbox();
  g->status = dt_ui_label_new("");
  gtk_widget_set_no_show_all(g->status, TRUE);
  gtk_label_set_line_wrap(GTK_LABEL(g->status), TRUE);
  dt_gui_box_add(box, g->status);

  g->profile = dt_bauhaus_combobox_from_params(self, "profile");
  gtk_widget_set_tooltip_text(g->profile,
                              _("Adobe Standard or one of Adobe's camera-matching profiles,\n"
                                "read from the dcp folder of darktable's config directory"));

  static dt_action_def_t notebook_def = { };
  g->notebook = dt_ui_notebook_new(&notebook_def);
  dt_action_define_iop(self, NULL, N_("page"), GTK_WIDGET(g->notebook), &notebook_def);
  dt_gui_box_add(box, GTK_WIDGET(g->notebook));

  // everything a photo usually needs on one page: the film stock, the print's
  // white and black, then Lightroom's basic panel (white balance, tone, presence)
  self->widget = dt_ui_notebook_page(g->notebook, N_("basic"),
                                     _("film, print, white balance, tone and presence"));

  // not Lightroom's: film color, in the LookTable's slot
  g->section_on[SECTION_FILM] = _section_header(self, C_("section", "film"), "film_on");
  gtk_widget_set_tooltip_text(g->section_on[SECTION_FILM],
                              _("a film stock's color, from its datasheets: how its layers see the\n"
                                "scene and how its dyes and its paper (or the slide itself) render it.\n"
                                "the tone stays the profile's, the overall saturation the photo's"));
  g->film_stock = _in_section(dt_bauhaus_combobox_from_params(self, "film_stock"), SECTION_FILM);
  // the stocks by kind, black and white apart from color, rather than in the enum's
  // order (which is the params'); each entry keeps its enum value as its data
  static const struct { const char *section; int stocks[10]; } kinds[] = {
    { NC_("section", "color negative"), { DCP_FILM_PORTRA_160, DCP_FILM_PORTRA_400, DCP_FILM_PORTRA_400_2383,
                                          DCP_FILM_PORTRA_800_P2, DCP_FILM_EKTAR_100, DCP_FILM_GOLD_200,
                                          DCP_FILM_PRO_400H, DCP_FILM_XTRA_400, -1 } },
    { NC_("section", "color slide"), { DCP_FILM_PROVIA_100F, DCP_FILM_VELVIA_100, DCP_FILM_EKTACHROME_100,
                                       DCP_FILM_KODACHROME_64, -1 } },
    { NC_("section", "cinema"), { DCP_FILM_VISION3_500T, DCP_FILM_VISION3_500T_BLEACH, -1 } },
    { NC_("section", "black and white"), { DCP_FILM_TRIX_400, DCP_FILM_TRIX_400_RED, -1 } } };
  dt_bauhaus_combobox_clear(g->film_stock);
  for(int s = 0; s < G_N_ELEMENTS(kinds); s++)
  {
    dt_bauhaus_combobox_add_section(g->film_stock, Q_(kinds[s].section));
    for(const int *k = kinds[s].stocks; *k >= 0; k++)
      dt_bauhaus_combobox_add_full(g->film_stock, _film_names[*k], DT_BAUHAUS_COMBOBOX_ALIGN_RIGHT,
                                   GINT_TO_POINTER(*k), NULL, TRUE);
  }
  dt_bauhaus_combobox_set_hover_preview(g->film_stock, TRUE);

  // not Lightroom's: a print's latitude on the profile's tone curve
  g->section_on[SECTION_PRINT] = _section_header(self, C_("section", "print"), "print_on");
  gtk_widget_set_tooltip_text(g->section_on[SECTION_PRINT],
                              _("a print's latitude: the paper's toe lifts the blacks to its black\n"
                                "and its shoulder rolls the whites off short of white. the midtones\n"
                                "and colors stay as the profile renders them"));
  GtkWidget *white = _in_section(dt_bauhaus_slider_from_params(self, "print_white"), SECTION_PRINT);
  dt_bauhaus_slider_set_factor(white, 100.0f);
  dt_bauhaus_slider_set_format(white, "%");
  dt_bauhaus_slider_set_digits(white, 1);
  gtk_widget_set_tooltip_text(white, _("where the clipped highlights land, the shoulder's end.\n"
                                       "85 % is an Endura print's, 100 % leaves the whites alone"));
  GtkWidget *black = _in_section(dt_bauhaus_slider_from_params(self, "print_black"), SECTION_PRINT);
  dt_bauhaus_slider_set_factor(black, 100.0f);
  dt_bauhaus_slider_set_format(black, "%");
  dt_bauhaus_slider_set_digits(black, 2);
  gtk_widget_set_tooltip_text(black, _("the paper's black, where the deepest shadows land; only the\n"
                                       "darkest tones move (up to three times this level).\n"
                                       "0.55 % is Kodak Endura's, 0.95 % Ilford Multigrade's, 0 leaves them alone"));

  g->section_on[SECTION_WB] = _section_header(self, C_("section", "white balance"), "wb_on");
  g->as_shot = _in_section(dt_bauhaus_toggle_from_params(self, "as_shot"), SECTION_WB);
  gtk_widget_set_tooltip_text(g->as_shot, _("the camera's white balance, as Lightroom reads it"));
  g->temperature = _in_section(dt_bauhaus_slider_from_params(self, "temperature"), SECTION_WB);
  dt_bauhaus_slider_set_soft_range(g->temperature, 2000.0, 12000.0);
  dt_bauhaus_slider_set_digits(g->temperature, 0);
  dt_bauhaus_slider_set_format(g->temperature, " K");
  gtk_widget_set_tooltip_text(g->temperature,
                              _("Lightroom's temperature: the white's correlated color\n"
                                "temperature, through the profile's color matrices"));
  g->tint = _in_section(dt_bauhaus_slider_from_params(self, "tint"), SECTION_WB);
  dt_bauhaus_slider_set_digits(g->tint, 0);
  gtk_widget_set_tooltip_text(g->tint, _("Lightroom's tint: green (-) to magenta (+)"));

  g->section_on[SECTION_TONE] = _section_header(self, C_("section", "tone"), "tone_on");
  g->exposure = _in_section(dt_bauhaus_slider_from_params(self, "exposure"), SECTION_TONE);
  dt_bauhaus_slider_set_format(g->exposure, _(" EV"));
  dt_bauhaus_slider_set_digits(g->exposure, 2);
  gtk_widget_set_tooltip_text(g->exposure,
                              _("Lightroom's exposure, on top of the profile's baseline\n"
                                "(the camera's DR mode)"));
  g->contrast = _in_section(dt_bauhaus_slider_from_params(self, "contrast"), SECTION_TONE);
  dt_bauhaus_slider_set_digits(g->contrast, 0);
  gtk_widget_set_tooltip_text(g->contrast, _("Lightroom's contrast: an S curve after the profile's tone curve,\n"
                                             "pivoting on a midtone taken from the image"));
  g->highlights = _in_section(dt_bauhaus_slider_from_params(self, "highlights"), SECTION_TONE);
  dt_bauhaus_slider_set_digits(g->highlights, 0);
  gtk_widget_set_tooltip_text(g->highlights, _("Lightroom's highlights, applied inside the profile"));
  g->shadows = _in_section(dt_bauhaus_slider_from_params(self, "shadows"), SECTION_TONE);
  dt_bauhaus_slider_set_digits(g->shadows, 0);
  gtk_widget_set_tooltip_text(g->shadows, _("Lightroom's shadows, applied inside the profile"));
  g->whites = _in_section(dt_bauhaus_slider_from_params(self, "whites"), SECTION_TONE);
  dt_bauhaus_slider_set_digits(g->whites, 0);
  gtk_widget_set_tooltip_text(g->whites, _("Lightroom's whites, applied inside the profile"));
  g->blacks = _in_section(dt_bauhaus_slider_from_params(self, "blacks"), SECTION_TONE);
  dt_bauhaus_slider_set_digits(g->blacks, 0);
  gtk_widget_set_tooltip_text(g->blacks, _("Lightroom's blacks, applied inside the profile"));

  g->section_on[SECTION_PRESENCE] = _section_header(self, C_("section", "presence"), "presence_on");
  g->clarity = _in_section(dt_bauhaus_slider_from_params(self, "clarity"), SECTION_PRESENCE);
  dt_bauhaus_slider_set_digits(g->clarity, 0);
  gtk_widget_set_tooltip_text(g->clarity, _("Lightroom's clarity: Camera Raw's tone map above 0,\n"
                                            "its local contrast stage below"));
  g->dehaze = _in_section(dt_bauhaus_slider_from_params(self, "dehaze"), SECTION_PRESENCE);
  dt_bauhaus_slider_set_digits(g->dehaze, 0);
  gtk_widget_set_tooltip_text(g->dehaze, _("Lightroom's dehaze: removes haze above 0,\n"
                                           "adds it below (Camera Raw's dark-channel haze model)"));
  g->vibrance = _in_section(dt_bauhaus_slider_from_params(self, "vibrance"), SECTION_PRESENCE);
  dt_bauhaus_slider_set_digits(g->vibrance, 0);
  gtk_widget_set_tooltip_text(g->vibrance, _("Lightroom's vibrance: more saturation for the duller colors,\n"
                                             "less for skin tones"));
  g->saturation = _in_section(dt_bauhaus_slider_from_params(self, "saturation"), SECTION_PRESENCE);
  dt_bauhaus_slider_set_digits(g->saturation, 0);
  gtk_widget_set_tooltip_text(g->saturation, _("Lightroom's saturation: every color's chroma, after exposure"));

  // Lightroom's panel order: shadows, midtones, highlights, global
  self->widget = dt_ui_notebook_page(g->notebook, N_("color grading"), _("Lightroom's color grading"));
  g->section_on[SECTION_GRADE] = _section_header(self, C_("section", "color grading"), "grade_on");
  for(int r = 0; r < 4; r++)
  {
    GtkWidget *wheel = g->cg_wheel[r] = dtgtk_drawing_area_new_with_aspect_ratio(1.0);
    g_object_set_data(G_OBJECT(wheel), "dcpprofile-range", GINT_TO_POINTER(r));
    g_signal_connect(G_OBJECT(wheel), "draw", G_CALLBACK(_wheel_draw), self);
    dt_gui_connect_click(wheel, _wheel_pressed, _wheel_released, self);
    dt_gui_connect_motion(wheel, _wheel_motion, NULL, NULL, self);
    gtk_widget_set_tooltip_text(wheel, _("the tint of this range: its hue around the wheel, its strength outwards.\n"
                                         "drag the rim, or hold ctrl, for the hue alone; hold shift for\n"
                                         "the strength alone. double-click to reset"));
    g->cg_label[r] = gtk_label_new("");
  }
  // shadows and highlights, the split tone, first
  static const int rows[2][2] = { { 0, 2 }, { 1, 3 } };
  for(int k = 0; k < 2; k++)
  {
    const int a = rows[k][0], b = rows[k][1];
    GtkWidget *row = dt_gui_hbox(dt_gui_expand(dt_gui_vbox(g->cg_wheel[a], g->cg_label[a])),
                                 dt_gui_expand(dt_gui_vbox(g->cg_wheel[b], g->cg_label[b])));
    gtk_box_set_homogeneous(GTK_BOX(row), TRUE);
    dt_gui_box_add(self->widget, row);
  }
  GtkWidget *blending = _in_section(dt_bauhaus_slider_from_params(self, "blending"), SECTION_GRADE);
  dt_bauhaus_slider_set_digits(blending, 0);
  gtk_widget_set_tooltip_text(blending, _("how far the shadows' and highlights' tints overlap"));
  GtkWidget *balance = _in_section(dt_bauhaus_slider_from_params(self, "balance"), SECTION_GRADE);
  dt_bauhaus_slider_set_digits(balance, 0);
  gtk_widget_set_tooltip_text(balance, _("moves the split between shadows and highlights:\n"
                                         "above 0 the highlights' tint reaches lower"));

  // the wheels' numbers, to type or to nudge
  GtkWidget *values = dt_gui_vbox();
  dt_gui_box_add(self->widget, values);
  dt_gui_new_collapsible_section(&g->cg_values, "plugins/darkroom/dcpprofile/expand_grade_values",
                                 _("hue and saturation"), GTK_BOX(values), DT_ACTION(self));
  self->widget = GTK_WIDGET(g->cg_values.container);
  static const char *const cg_hue[4] = { "shadows_hue", "midtones_hue", "highlights_hue", "global_hue" };
  static const char *const cg_sat[4] = { "shadows_sat", "midtones_sat", "highlights_sat", "global_sat" };
  for(int r = 0; r < 4; r++)
  {
    g->cg_hue[r] = _in_section(dt_bauhaus_slider_from_params(self, cg_hue[r]), SECTION_GRADE);
    dt_bauhaus_slider_set_digits(g->cg_hue[r], 0);
    dt_bauhaus_slider_set_format(g->cg_hue[r], "°");
    dt_bauhaus_slider_set_feedback(g->cg_hue[r], 0);
    for(int i = 0; i < DT_BAUHAUS_SLIDER_MAX_STOPS; i++)
    {
      const float stop = (float)i / (float)(DT_BAUHAUS_SLIDER_MAX_STOPS - 1);
      float rgb[3];
      _cg_hsv(360.0f * stop, rgb);
      dt_bauhaus_slider_set_stop(g->cg_hue[r], stop, 0.25f + 0.5f * rgb[0], 0.25f + 0.5f * rgb[1], 0.25f + 0.5f * rgb[2]);
    }
    g->cg_sat[r] = _in_section(dt_bauhaus_slider_from_params(self, cg_sat[r]), SECTION_GRADE);
    dt_bauhaus_slider_set_digits(g->cg_sat[r], 0);
    gtk_widget_set_tooltip_text(g->cg_hue[r], _("Lightroom's color grading: the hue of this range's tint"));
    gtk_widget_set_tooltip_text(g->cg_sat[r], _("Lightroom's color grading: the strength of this range's tint"));
  }

  // the seldom used controls of the first page's sections
  self->widget = dt_ui_notebook_page(g->notebook, N_("details"),
                                     _("the finer controls of film and presence"));
  GtkWidget *amount = _in_section(dt_bauhaus_slider_from_params(self, "film_amount"), SECTION_FILM);
  dt_bauhaus_slider_set_digits(amount, 0);
  dt_bauhaus_slider_set_format(amount, "%");
  gtk_widget_set_tooltip_text(amount, _("how much of the film's color: 100 % is the stock"));
  GtkWidget *film_ev = _in_section(dt_bauhaus_slider_from_params(self, "film_exposure"), SECTION_FILM);
  dt_bauhaus_slider_set_format(film_ev, _(" EV"));
  dt_bauhaus_slider_set_digits(film_ev, 2);
  gtk_widget_set_tooltip_text(film_ev, _("over- or under-expose the film (push / pull): its color changes\n"
                                         "as it does on film, the image's brightness stays; a black and\n"
                                         "white film has no color, so there it brightens or darkens"));
  g->texture = _in_section(dt_bauhaus_slider_from_params(self, "texture"), SECTION_PRESENCE);
  dt_bauhaus_slider_set_digits(g->texture, 0);
  gtk_widget_set_tooltip_text(g->texture, _("Lightroom's texture: scales the fine detail above a\n"
                                            "guided-filter base (16 raw pixels below 0, 8 above)"));

  self->widget = box;

  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_PREVIEW_PIPE_FINISHED, _preview_pipe_finished_callback);
}

void gui_cleanup(dt_iop_module_t *self)
{
  dt_iop_dcpprofile_gui_data_t *g = self->gui_data;
  if(g->cg_picture) cairo_surface_destroy(g->cg_picture);
  g->cg_picture = NULL;
  dt_free_align(g->tm_mask);
  g->tm_mask = NULL;
  dt_free_align(g->lc_mask);
  g->lc_mask = NULL;
  dt_free_align(g->dh.map);
  g->dh.map = NULL;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
