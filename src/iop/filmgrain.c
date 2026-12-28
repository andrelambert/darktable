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
 * film grain: the grain of a photographic emulsion, from its physics
 * (basictones-reference/FILM_GRAIN_RESEARCH_2026-10-19.md; Python twin
 * tools/filmgrain_model.py).
 *
 * The image is taken as a print from a negative, or for slides as the film
 * itself, and the grain is a fluctuation of the emulsion's optical density:
 *
 * - density: a negative is reached through the inverse of a print paper's
 *   curve, a slide is its own density. The grain is added there and the
 *   pixel goes back through the same curve, so the paper's toe and shoulder
 *   compress it in the print's whites and blacks, as on a real print. The
 *   papers (Kodak Endura for colour, Ilford Multigrade for black and white)
 *   are film_paper.h's, the curves lightroom develop's print section renders
 *   with.
 * - amplitude over density, as measured: colour negatives after the Kodak
 *   Vision3 50D / 500T per-layer curves (H-1-5203, H-1-5219: a bump in the
 *   toe, a plateau, a decline in the shoulder), black and white as D^0.3
 *   (Higgins & Stultz, JOSA 49 (1959): exponents 0.21-0.34), slides as
 *   D^1.1 of the gross density (Ektachrome 100D, H-1-7294: highlights nearly
 *   grainless). The amount is the film's published RMS granularity
 *   (sigma_D x 1000 at density 1.0 through a 48 um aperture); the
 *   blue-sensitive layer is 2.3x (negative) / 2.1x (slide) the green one.
 * - resolution: Selwyn's law. Grain size and pixel pitch are both in um of
 *   the film format, and the variance at the pixel is that of the grain
 *   field (Gaussian autocovariance) integrated over a square pixel, scaled
 *   from the 48 um aperture's (as a square of the same area), so the grain
 *   is the same at every zoom and export size, as in a scan.
 * - texture: Gaussian white noise from a hash of the pixel's coordinates at
 *   the current scale, blurred to the autocovariance of disc grains
 *   (Gaussian of sigma r / 2) averaged over each pixel's square: per axis
 *   the kernel is the zero-phase spectral square root of that
 *   autocorrelation, so neighbouring pixels share the grains they straddle
 *   exactly as the variance above assumes. Two sizes for the log-normal
 *   spread of grain sizes (variance-weighted, so "grain size" is the size
 *   one sees).
 * - optics: the grain is seen through a scan (or an enlarger), a Gaussian of
 *   "scan blur" um on the film (3 um: a drum / Flextight / HS-1800 class
 *   scan), which widens every grain's autocovariance to s' = sqrt(s^2 + b^2)
 *   and lowers its variance by s^2 / s'^2; the 48 um figure, far wider, is
 *   the film's as published. This is what makes the grain soft clumps
 *   instead of pixel-sized specks.
 * - shape: the Cornish-Fisher skew of a binomial count of grains in the
 *   pixel's footprint (sparse clumps), fading as more grains are averaged.
 * - colour: three dye layers, each its own field, mixed with a common one
 *   by "color grain"; black and white film grains the luminance only.
 *
 * Scan (basictones-reference/docs/SCAN_AND_ORDER_RESEARCH_2026-10-21.md,
 * FILM_LOOK §8.4): a real scan blurs the image with the same PSF as the
 * grain, so the image gets it too:
 * - scan blur b: the scanner's optics. The digital image is taken to carry
 *   FG_CAPTURE_BLUR um of it already (an X-T5 pixel is 4.7 um of 35 mm film,
 *   its lens and sensor about 0.65 px), so the image is blurred by
 *   sqrt(b^2 - 3^2) and the default 3 um leaves it untouched, as version 1
 *   did; the grain always gets all of b.
 * - scan size: the scan's pixels on the long side. When the view or export
 *   is finer than the scan, its pixel and the resampling (box + linear
 *   interpolation, p^2 / 12 + p^2 / 6) blur image and grain by
 *   (p_scan^2 - p^2) / 4 more; at or below the scan's size nothing changes.
 * - lab sharpening: an unsharp mask of one scan pixel (the raw's pixel when
 *   the scan size is off) on the display encoding (power 1 / 2.2), after the
 *   grain: the crisp edges and "crunchy" grain of a lab scan at 100 %, no
 *   numbers published, 0.5 taken as a Frontier's "normal".
 * The image is blurred before the grain is laid, and the grain field carries
 * the same blur in its kernel and variance (as the analytic Selwyn path
 * needs), so the grain is not blurred twice.
 ***/

#include "bauhaus/bauhaus.h"
#include "common/darktable.h"
#include "common/gaussian.h"
#include "common/iop_profile.h"
#include "common/opencl.h"
#include "control/control.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/tiling.h"
#include "gui/accelerators.h"
#include "gui/gtk.h"
#include "gui/presets.h"
#include "iop/film_paper.h"
#include "iop/iop_api.h"
#include "iop/stage_timer.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

DT_MODULE_INTROSPECTION(3, dt_iop_filmgrain_params_t)

#define FG_LOG2_10 3.32192809f
#define FG_APERTURE 42.539f        // side of a square of the 48 um aperture's area, um
#define FG_SUBLAYERS 4.0f           // emulsion sublayers of the grain-count skew
#define FG_FOG 0.1f                 // fog density, grain-bearing, of the skew's coverage
#define FG_NEG_DMAX 3.0f            // the negative's net density range
#define FG_SLIDE_DMIN 0.2f          // a slide's minimum (gross) density, Ektachrome
#define FG_SLIDE_DMAX 3.6f
#define FG_CAPTURE_BLUR 3.0f        // the scan blur the digital image already has, um
#define FG_USM_GAMMA 2.2f           // the lab sharpening's encoding
#define FG_DIRECT_SIGMA 20.0f       // the scan's blurs as direct kernels up to this many px
#define FG_WHITE_SIGMA 0.1f         // grain kernels below this many pixels are white noise
#define FG_MAX_RADIUS 64

typedef enum dt_iop_filmgrain_film_t
{
  DT_FILMGRAIN_COLOR_NEGATIVE = 0, // $DESCRIPTION: "color negative"
  DT_FILMGRAIN_COLOR_SLIDE = 1,    // $DESCRIPTION: "color slide"
  DT_FILMGRAIN_BW_NEGATIVE = 2,    // $DESCRIPTION: "black and white negative"
} dt_iop_filmgrain_film_t;

typedef enum dt_iop_filmgrain_format_t
{
  DT_FILMGRAIN_HALF_FRAME = 0, // $DESCRIPTION: "half frame (24 mm)"
  DT_FILMGRAIN_135 = 1,        // $DESCRIPTION: "35 mm (36 mm)"
  DT_FILMGRAIN_645 = 2,        // $DESCRIPTION: "645 (56 mm)"
  DT_FILMGRAIN_67 = 3,         // $DESCRIPTION: "6x7 (70 mm)"
  DT_FILMGRAIN_69 = 4,         // $DESCRIPTION: "6x9 (84 mm)"
  DT_FILMGRAIN_45 = 5,         // $DESCRIPTION: "4x5 in (121 mm)"
} dt_iop_filmgrain_format_t;

// the long side of each format's image area, mm
static const float _format_mm[] = { 24.0f, 36.0f, 56.0f, 70.0f, 84.0f, 121.0f };

typedef struct dt_iop_filmgrain_params_t
{
  dt_iop_filmgrain_film_t film;     // $DEFAULT: DT_FILMGRAIN_COLOR_NEGATIVE $DESCRIPTION: "film"
  dt_iop_filmgrain_format_t format; // $DEFAULT: DT_FILMGRAIN_135 $DESCRIPTION: "format"
  float granularity; // $MIN: 0.0 $MAX: 50.0 $DEFAULT: 4.0 $DESCRIPTION: "granularity"
  float size;        // $MIN: 1.0 $MAX: 40.0 $DEFAULT: 12.0 $DESCRIPTION: "grain size"
  float spread;      // $MIN: 0.0 $MAX: 0.8 $DEFAULT: 0.45 $DESCRIPTION: "size variation"
  float color;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.6 $DESCRIPTION: "color grain"
  float scan_blur;   // $MIN: 0.0 $MAX: 30.0 $DEFAULT: 10.0 $DESCRIPTION: "scan blur"
  // no widgets (Lucas's call); kept for the sidecar tools and older edits
  float scan_size;   // $MIN: 0.0 $MAX: 20000.0 $DEFAULT: 0.0 $DESCRIPTION: "scan size"
  float sharpen;     // $MIN: 0.0 $MAX: 2.0 $DEFAULT: 0.0 $DESCRIPTION: "lab sharpening"
  // the GUI's section switches: off, the section does nothing. They start
  // off, the values ready for when one is switched on (Portra 400's
  // granularity, a lab scan's blur)
  gboolean grain_on; // $DEFAULT: FALSE $DESCRIPTION: "grain on"
  gboolean scan_on;  // $DEFAULT: FALSE $DESCRIPTION: "scan on"
  // a preset's section (dt_iop_filmgrain_section_t + 1), merged into the
  // module's settings by gui_update; 0 everywhere else
  int preset_section; // $DEFAULT: 0
} dt_iop_filmgrain_params_t;

typedef struct dt_iop_filmgrain_data_t
{
  dt_iop_filmgrain_params_t p;  // switched-off sections zeroed
} dt_iop_filmgrain_data_t;

typedef struct dt_iop_filmgrain_global_data_t
{
  int kernel_blur_h, kernel_blur_v, kernel_noise, kernel_conv_h, kernel_conv_v, kernel_white;
  int kernel_color, kernel_mono, kernel_encode, kernel_usm;
} dt_iop_filmgrain_global_data_t;

// the GUI's sections with an on/off switch
typedef enum dt_iop_filmgrain_section_t
{
  SECTION_GRAIN,
  SECTION_SCAN,
  SECTION_COUNT
} dt_iop_filmgrain_section_t;

typedef struct dt_iop_filmgrain_gui_data_t
{
  GtkWidget *film, *format, *granularity, *size, *spread, *color;
  GtkWidget *scan_blur;
  GtkWidget *section_on[SECTION_COUNT];
  // the settings before a preset, which changes only its section
  dt_iop_filmgrain_params_t last;
  dt_imgid_t last_imgid;
} dt_iop_filmgrain_gui_data_t;

// the dye layers of a colour film (cyan, magenta and yellow image, i.e. red,
// green and blue light) and the common field they share as "color grain" goes
// to 0: grain size and granularity relative to the film's, which is the
// green layer's (the visual filter's). Granularity at density 1.0: Vision3
// 50D / 500T R 4.6 / 6.4, G 4.4 / 7.1, B 8.3 / 19.2; Ektachrome 100D R 19.0,
// G 13.7, B 29.0. The blue-sensitive layer is the fastest, the coarsest.
static const float _layer_size[4] = { 1.0f, 1.0f, 1.25f, 1.0f };
static const float _layer_amount[2][4] = { { 0.97f, 1.0f, 2.3f, 1.0f },    // negative
                                           { 1.39f, 1.0f, 2.1f, 1.0f } };  // slide
#define FG_COMMON 3

// a colour negative's granularity over its net density, relative to net
// 1.0: Vision3 50D and 500T's R, G and B curves, each relative to its own
// value at 1.0, averaged (3.0 extrapolated)
static const float _law_neg_d[] = { 0.0f, 0.1f, 0.3f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 3.0f };
static const float _law_neg[] = { 0.76f, 1.49f, 1.39f, 1.19f, 1.06f, 1.0f, 0.98f, 0.72f, 0.5f };


const char *name()
{
  return _("film grain");
}

const char *aliases()
{
  return _("grain|noise|film|emulsion");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description
    (self, _("simulate the grain of photographic film from its physics"),
     _("creative"),
     _("linear, RGB, display-referred"),
     _("non-linear, RGB"),
     _("linear, RGB, display-referred"));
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

int legacy_params(dt_iop_module_t *self,
                  const void *const old_params,
                  const int old_version,
                  void **new_params,
                  int32_t *new_params_size,
                  int *new_version)
{
  typedef struct dt_iop_filmgrain_params_v1_t
  {
    dt_iop_filmgrain_film_t film;
    dt_iop_filmgrain_format_t format;
    float granularity, size, spread, color;
  } dt_iop_filmgrain_params_v1_t;

  // version 1 had the 3 um scan blur on the grain only, which is version
  // 2's default: the image keeps the capture's own
  if(old_version == 1)
  {
    const dt_iop_filmgrain_params_v1_t *o = old_params;
    dt_iop_filmgrain_params_t *n = calloc(1, sizeof(dt_iop_filmgrain_params_t));
    n->film = o->film;
    n->format = o->format;
    n->granularity = o->granularity;
    n->size = o->size;
    n->spread = o->spread;
    n->color = o->color;
    n->scan_blur = FG_CAPTURE_BLUR;
    n->scan_size = 0.0f;
    n->sharpen = 0.0f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_filmgrain_params_t);
    *new_version = 2;
    return 0;
  }
  // version 2 had no switches: a section in use comes in on, an unused one
  // off at the defaults' values
  if(old_version == 2)
  {
    dt_iop_filmgrain_params_t *n = calloc(1, sizeof(dt_iop_filmgrain_params_t));
    memcpy(n, old_params, 9 * sizeof(float));
    n->grain_on = n->granularity > 0.0f;
    if(!n->grain_on) n->granularity = 4.0f;
    n->scan_on = n->scan_blur > 0.0f || n->scan_size > 0.0f || n->sharpen > 0.0f;
    if(!n->scan_on) n->scan_blur = 10.0f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_filmgrain_params_t);
    *new_version = 3;
    return 0;
  }
  return 1;
}

// the film's um per pixel of this roi: the format over the sensor's long
// side, times the sensor pixels per roi pixel
static float _pitch_um(const dt_dev_pixelpipe_iop_t *piece, const float scale,
                       const dt_iop_filmgrain_params_t *p)
{
  const int sensor = MAX(MAX(piece->pipe->image.width, piece->pipe->image.height), 1);
  return 1000.0f * _format_mm[CLAMPS((int)p->format, 0, 5)] / sensor * piece->iscale / fmaxf(scale, 1e-6f);
}

// the scan at this pitch: the grain's extra variance (um^2), the image's
// blur and the unsharp mask's radius (pixels), its amount
typedef struct _scan_t
{
  float grain_var, blur_px, usm_px, amount;
} _scan_t;

static _scan_t _scan(const dt_dev_pixelpipe_iop_t *piece, const dt_iop_filmgrain_params_t *p, const float pitch)
{
  const float mm = 1000.0f * _format_mm[CLAMPS((int)p->format, 0, 5)];
  const int sensor = MAX(MAX(piece->pipe->image.width, piece->pipe->image.height), 1);
  const float p_scan = p->scan_size > 0.0f ? mm / p->scan_size : 0.0f;
  // the scan's sampling, beyond the output's own
  const float sampling = fmaxf(p_scan * p_scan - pitch * pitch, 0.0f) / 4.0f;
  _scan_t s;
  s.grain_var = p->scan_blur * p->scan_blur + sampling;
  s.blur_px = sqrtf(fmaxf(p->scan_blur * p->scan_blur - FG_CAPTURE_BLUR * FG_CAPTURE_BLUR, 0.0f) + sampling) / pitch;
  s.usm_px = (p_scan > 0.0f ? p_scan : mm / sensor) / pitch;
  s.amount = p->sharpen;
  return s;
}

static gboolean _scan_active(const _scan_t *const s)
{
  return s->blur_px >= 0.05f || s->amount > 0.0f;
}

// the pixels the scan's blur and sharpening reach
static int _scan_pad(const _scan_t *const s)
{
  if(!_scan_active(s)) return 0;
  return (s->blur_px >= 0.05f ? (int)ceilf(3.0f * s->blur_px) + 1 : 0)
         + (s->amount > 0.0f ? (int)ceilf(3.0f * s->usm_px) + 1 : 0);
}

// the direct Gaussian's taps k[0..r] for sigma pixels (at most
// FG_DIRECT_SIGMA): a variance-matched 3-tap kernel below 0.8 px, where a
// sampled Gaussian is wrong. Returns r.
static int _blur_taps(const float sigma, float *const k)
{
  const int r = sigma < 0.8f ? 1 : (int)ceilf(3.0f * sigma);
  if(sigma < 0.8f)
  {
    k[1] = 0.5f * sigma * sigma;
    k[0] = 1.0f - 2.0f * k[1];
  }
  else
  {
    float sum = 0.0f;
    for(int t = 0; t <= r; t++)
    {
      k[t] = expf(-0.5f * t * t / (sigma * sigma));
      sum += t ? 2.0f * k[t] : k[t];
    }
    for(int t = 0; t <= r; t++) k[t] /= sum;
  }
  return r;
}

// a Gaussian of sigma pixels on a 4-channel buffer, in place, edges
// clamped: direct, recursive beyond FG_DIRECT_SIGMA
static gboolean _blur(float *const restrict buf, const int w, const int h, const float sigma)
{
  if(sigma > FG_DIRECT_SIGMA)
  {
    const float range = 1.0e9f;
    const dt_aligned_pixel_t maxv = { range, range, range, range };
    const dt_aligned_pixel_t minv = { -range, -range, -range, -range };
    dt_gaussian_t *g = dt_gaussian_init(w, h, 4, maxv, minv, sigma, 0);
    if(!g) return FALSE;
    dt_gaussian_blur_4c(g, buf, buf);
    dt_gaussian_free(g);
    return TRUE;
  }
  float k[3 * (int)FG_DIRECT_SIGMA + 2];
  const int r = _blur_taps(sigma, k);
  float *const restrict tmp = dt_alloc_align_float((size_t)4 * w * h);
  if(!tmp) return FALSE;
  DT_OMP_FOR()
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      dt_aligned_pixel_t acc;
      for_four_channels(c) acc[c] = k[0] * buf[4 * ((size_t)j * w + i) + c];
      for(int t = 1; t <= r; t++)
      {
        const float *const a = buf + 4 * ((size_t)j * w + MAX(i - t, 0));
        const float *const b = buf + 4 * ((size_t)j * w + MIN(i + t, w - 1));
        for_four_channels(c) acc[c] += k[t] * (a[c] + b[c]);
      }
      copy_pixel(tmp + 4 * ((size_t)j * w + i), acc);
    }
  DT_OMP_FOR()
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      dt_aligned_pixel_t acc;
      for_four_channels(c) acc[c] = k[0] * tmp[4 * ((size_t)j * w + i) + c];
      for(int t = 1; t <= r; t++)
      {
        const float *const a = tmp + 4 * ((size_t)MAX(j - t, 0) * w + i);
        const float *const b = tmp + 4 * ((size_t)MIN(j + t, h - 1) * w + i);
        for_four_channels(c) acc[c] += k[t] * (a[c] + b[c]);
      }
      copy_pixel(buf + 4 * ((size_t)j * w + i), acc);
    }
  dt_free_align(tmp);
  return TRUE;
}

void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *roi_out,
                   dt_iop_roi_t *roi_in)
{
  *roi_in = *roi_out;
  const dt_iop_filmgrain_data_t *const d = piece->data;
  const _scan_t s = _scan(piece, &d->p, _pitch_um(piece, roi_in->scale, &d->p));
  const int pad = _scan_pad(&s);
  if(!pad) return;
  const float scwidth = piece->buf_in.width * roi_in->scale;
  const float scheight = piece->buf_in.height * roi_in->scale;
  const int x = MAX(roi_out->x - pad, 0);
  const int y = MAX(roi_out->y - pad, 0);
  roi_in->x = x;
  roi_in->y = y;
  roi_in->width = MIN(roi_out->x + roi_out->width + pad, (int)(scwidth + .5f)) - x;
  roi_in->height = MIN(roi_out->y + roi_out->height + pad, (int)(scheight + .5f)) - y;
}

// granularity relative to density 1.0 at density D: net for negatives,
// gross for slides
static inline float _law(const dt_iop_filmgrain_film_t film, const float D)
{
  if(film == DT_FILMGRAIN_COLOR_SLIDE) return powf(fmaxf(D, 0.0f), 1.1f);
  if(film == DT_FILMGRAIN_BW_NEGATIVE) return powf((fmaxf(D, 0.0f) + 0.1f) / 1.1f, 0.3f);
  const int n = sizeof(_law_neg) / sizeof(_law_neg[0]);
  if(D <= 0.0f) return _law_neg[0];
  for(int i = 1; i < n; i++)
    if(D <= _law_neg_d[i])
    {
      const float t = (D - _law_neg_d[i - 1]) / (_law_neg_d[i] - _law_neg_d[i - 1]);
      return _law_neg[i - 1] + t * (_law_neg[i] - _law_neg[i - 1]);
    }
  return _law_neg[n - 1];
}

static inline uint32_t _mix(uint32_t h)
{
  h ^= h >> 16;
  h *= 0x7feb352dU;
  h ^= h >> 15;
  h *= 0x846ca68bU;
  h ^= h >> 16;
  return h;
}

// a standard normal sample for the pixel (x, y) of field `seed`
static inline float _gauss(const int x, const int y, const uint32_t seed)
{
  const uint32_t h1 = _mix((uint32_t)x * 0x8da6b343U ^ _mix((uint32_t)y * 0xd8163841U ^ _mix(seed)));
  const uint32_t h2 = _mix(h1 ^ 0x9e3779b9U);
  const float u1 = ((h1 >> 8) + 0.5f) * 0x1p-24f, u2 = (h2 >> 8) * 0x1p-24f;
  return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
}

// one axis of the grain kernel for Gaussian grain of s_px pixels: the
// autocorrelation of the grain field averaged over pixels,
//   R(l) = integral of (1 - |u|) exp(-(l - u)^2 / (4 s^2)) over u in -1..1,
// and k its zero-phase square root (k * k = R / R(0)), so the 2-D field from
// unit white noise has unit variance. Returns the radius (0: white noise).
static int _grain_kernel(const float s_px, float *const k)
{
  if(s_px < FG_WHITE_SIGMA) return 0;
  const int r = MIN((int)ceilf(3.0f * s_px + 1.0f), FG_MAX_RADIUS);
  const int lags = 2 * r, n = 8 * (r + 1);
  double R[2 * FG_MAX_RADIUS + 1];
  for(int l = 0; l <= lags; l++)
  {
    double acc = 0.0;
    for(int i = 0; i < 64; i++)
    {
      const double u = -1.0 + 2.0 * (i + 0.5) / 64;
      acc += (1.0 - fabs(u)) * exp(-(l - u) * (l - u) / (4.0 * s_px * s_px));
    }
    R[l] = acc;
  }
  double norm = 0.0;
  for(int t = 0; t <= r; t++) k[t] = 0.0f;
  for(int j = 0; j < n; j++)
  {
    const double w = 2.0 * M_PI * j / n;
    double spec = R[0];
    for(int l = 1; l <= lags; l++) spec += 2.0 * R[l] * cos(w * l);
    const double amp = sqrt(fmax(spec / R[0], 0.0)) / n;
    for(int t = 0; t <= r; t++) k[t] += (float)(amp * cos(w * t));
  }
  for(int t = 0; t <= r; t++) norm += (t ? 2.0 : 1.0) * k[t] * k[t];
  for(int t = 0; t <= r; t++) k[t] /= (float)sqrt(norm);
  return r;
}

// adds `weight` x a unit-variance field to out (w x h, top left at x0, y0 of
// the image at this scale): white noise through _grain_kernel
static gboolean _add_field(float *const restrict out, const int w, const int h, const int x0, const int y0,
                           const uint32_t seed, const float s_px, const float weight)
{
  float k[FG_MAX_RADIUS + 1];
  const int r = _grain_kernel(s_px, k);
  const int ww = w + 2 * r, hh = h + 2 * r;
  float *const restrict white = dt_alloc_align_float((size_t)ww * hh);
  float *const restrict tmp = r ? dt_alloc_align_float((size_t)w * hh) : NULL;
  if(!white || (r && !tmp))
  {
    dt_free_align(white);
    dt_free_align(tmp);
    return FALSE;
  }
  DT_OMP_FOR()
  for(int j = 0; j < hh; j++)
    for(int i = 0; i < ww; i++)
      white[(size_t)j * ww + i] = _gauss(x0 + i - r, y0 + j - r, seed);

  if(!r)
  {
    DT_OMP_FOR()
    for(size_t i = 0; i < (size_t)w * h; i++) out[i] += weight * white[i];
    dt_free_align(white);
    return TRUE;
  }

  DT_OMP_FOR()
  for(int j = 0; j < hh; j++)
    for(int i = 0; i < w; i++)
    {
      const float *const row = white + (size_t)j * ww + i + r;
      float acc = k[0] * row[0];
      for(int t = 1; t <= r; t++) acc += k[t] * (row[-t] + row[t]);
      tmp[(size_t)j * w + i] = acc;
    }
  DT_OMP_FOR()
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      const float *const col = tmp + (size_t)(j + r) * w + i;
      float acc = k[0] * col[0];
      for(int t = 1; t <= r; t++) acc += k[t] * (col[-(ptrdiff_t)t * w] + col[(ptrdiff_t)t * w]);
      out[(size_t)j * w + i] += weight * acc;
    }
  dt_free_align(white);
  dt_free_align(tmp);
  return TRUE;
}

// the variance of a field with autocovariance exp(-d^2 / (4 s^2)) averaged
// over a square of side p, relative to the field's own: per axis
// (2 / p^2) * integral_0^p (p - d) exp(-d^2 / a^2) dd, a = 2 s
static float _box_variance(const float p, const float s)
{
  const double a = 2.0 * s, x = p / a;
  if(x < 1e-4) return 1.0f;
  const double f = (sqrt(M_PI) * x * erf(x) - (1.0 - exp(-x * x))) / (x * x);
  return (float)(f * f);
}

// one layer's grain at this scale
typedef struct _layer_t
{
  dt_iop_filmgrain_film_t film;
  float sigma;  // RMS density at the pixel at D = 1
  float cells;  // grain sites in the pixel's footprint, all sublayers
  float s_px[2];  // the two kernel sizes, pixels
  float range, k, centre;  // the paper (negatives)
} _layer_t;

static _layer_t _layer(const dt_iop_filmgrain_params_t *const p, const int layer, const float pitch,
                       const float scan_var)
{
  const float mono = p->film == DT_FILMGRAIN_BW_NEGATIVE;
  const float c = mono ? 0.0f : p->color;
  const float r = 0.5f * p->size * _layer_size[layer];
  _layer_t l;
  float ac = 0.0f, v_pix = 0.0f, v_ap = 0.0f;
  for(int i = 0; i < 2; i++)
  {
    // log-normal sizes, the two-point quadrature at -1 / +1 sigma
    const float s = 0.5f * r * expf(i ? p->spread : -p->spread);
    const float sb = sqrtf(s * s + scan_var);
    l.s_px[i] = sb / pitch;
    ac += 0.5f * 4.0f * (float)M_PI * sb * sb;
    v_pix += _box_variance(pitch, sb);
    v_ap += _box_variance(FG_APERTURE, sb);
  }
  const float amount = 1.0f + c * (_layer_amount[p->film == DT_FILMGRAIN_COLOR_SLIDE][layer] - 1.0f);
  l.film = p->film;
  l.sigma = p->granularity / 1000.0f * amount * sqrtf(v_pix / v_ap);
  l.cells = FG_SUBLAYERS * (pitch * pitch + ac) / ((float)M_PI * r * r);
  const dt_film_paper_t *const paper = mono ? &dt_film_paper_multigrade : &dt_film_paper_endura;
  l.range = paper->range;
  l.k = paper->k;
  l.centre = dt_film_paper_centre(paper);
  return l;
}

// a binomial count's skew on z, for grain coverage at density dg
static inline float _skew(const float z, const float dg, const float cells)
{
  const float u = 1.0f - exp2f(-FG_LOG2_10 * dg / FG_SUBLAYERS);
  const float var = cells * u * (1.0f - u);
  const float g = var > 1e-6f ? CLAMPS((1.0f - 2.0f * u) / sqrtf(var), -1.0f, 1.0f) : 1.0f;
  return z + g / 6.0f * (z * z - 1.0f);
}

// one value (a channel, or the luminance) through the film with noise z
static inline float _grain(const float v, const float z, const _layer_t *const l)
{
  if(!(v > 0.0f)) return v;
  if(l->film == DT_FILMGRAIN_COLOR_SLIDE)
  {
    const float D = CLAMPS(-log10f(v), 0.0f, FG_SLIDE_DMAX - FG_SLIDE_DMIN) + FG_SLIDE_DMIN;
    const float dd = l->sigma * _law(l->film, D) * _skew(z, D, l->cells);
    return v * exp2f(-FG_LOG2_10 * dd);
  }
  // the print's density above paper white, inside the paper's range
  const float dp = CLAMPS(-log10f(v), 1e-3f * l->range, 0.995f * l->range);
  const float dnet = CLAMPS(l->centre + logf(l->range / dp - 1.0f) / l->k, 0.0f, FG_NEG_DMAX);
  const float dn = dnet + l->sigma * _law(l->film, dnet) * _skew(z, dnet + FG_FOG, l->cells);
  const float dp2 = l->range / (1.0f + expf(l->k * (dn - l->centre)));
  // back from the clamped density, so the clamps don't change the image
  const float dp0 = l->range / (1.0f + expf(l->k * (dnet - l->centre)));
  return v * exp2f(FG_LOG2_10 * (dp0 - dp2));
}

// the fields in use (the common one unless the layers are independent, the
// layers' unless they share it) and the layers at this scale
static void _layers(const dt_iop_filmgrain_params_t *const p, const float pitch, const float scan_var,
                    gboolean use[4], _layer_t layer[4])
{
  const gboolean mono = p->film == DT_FILMGRAIN_BW_NEGATIVE;
  const float c = mono ? 0.0f : p->color;
  for(int f = 0; f < 4; f++)
  {
    use[f] = f == FG_COMMON ? c < 1.0f : !mono && c > 0.0f;
    layer[f] = _layer(p, f, pitch, scan_var);
  }
}

// black and white film's luminance: the working profile's Y row
static void _mono_lum(const dt_dev_pixelpipe_iop_t *const piece, dt_aligned_pixel_t lum)
{
  const dt_iop_order_iccprofile_info_t *const work = dt_ioppr_get_pipe_work_profile_info(piece->pipe);
  const dt_aligned_pixel_t rec2020 = { 0.2627f, 0.6780f, 0.0593f, 0.0f }; // linear Rec2020
  for_four_channels(ch) lum[ch] = work && ch < 3 ? work->matrix_in[1][ch] : rec2020[ch];
}

// the grain over a w x h buffer whose top left is (x0, y0) of the image at
// this scale, from in to out
static gboolean _apply_grain(const dt_dev_pixelpipe_iop_t *const piece,
                             const dt_iop_filmgrain_params_t *const p,
                             const float *const restrict in,
                             float *const restrict out,
                             const int w, const int h, const int x0, const int y0,
                             const float pitch, const float scan_var)
{
  const size_t n = (size_t)w * h;
  if(p->granularity <= 0.0f)
  {
    if(out != in) dt_iop_image_copy(out, in, 4 * n);
    return TRUE;
  }
  const gboolean mono = p->film == DT_FILMGRAIN_BW_NEGATIVE;
  const float c = mono ? 0.0f : p->color;
  gboolean use[4];
  _layer_t layer[4];
  _layers(p, pitch, scan_var, use, layer);
  float *field[4] = { NULL, NULL, NULL, NULL };
  gboolean ok = TRUE;
  const uint32_t seed = (uint32_t)piece->pipe->image.id * 0x9e3779b9U;
  for(int f = 0; f < 4 && ok; f++)
  {
    if(!use[f]) continue;
    field[f] = dt_calloc_align_float(n);
    ok = field[f] != NULL;
    for(int i = 0; i < 2 && ok; i++)
      ok = _add_field(field[f], w, h, x0, y0, seed + 2 * f + i, layer[f].s_px[i], sqrtf(0.5f));
  }
  if(!ok)
  {
    for(int f = 0; f < 4; f++) dt_free_align(field[f]);
    return FALSE;
  }

  if(mono)
  {
    dt_aligned_pixel_t lum;
    _mono_lum(piece, lum);
    const float *const restrict z = field[FG_COMMON];
    const _layer_t l = layer[FG_COMMON];
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++)
    {
      const float *const px = in + 4 * k;
      const float y = lum[0] * px[0] + lum[1] * px[1] + lum[2] * px[2];
      const float ratio = y > 0.0f ? _grain(y, z[k], &l) / y : 1.0f;
      for(int ch = 0; ch < 3; ch++) out[4 * k + ch] = px[ch] * ratio;
      out[4 * k + 3] = px[3];
    }
  }
  else
  {
    const float a = sqrtf(1.0f - c), b = sqrtf(c);
    const _layer_t l[3] = { layer[0], layer[1], layer[2] };
    const float *const restrict common = field[FG_COMMON];
    const float *const restrict own[3] = { field[0], field[1], field[2] };
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++)
    {
      for(int ch = 0; ch < 3; ch++)
      {
        const float z = (common ? a * common[k] : 0.0f) + (own[ch] ? b * own[ch][k] : 0.0f);
        out[4 * k + ch] = _grain(in[4 * k + ch], z, &l[ch]);
      }
      out[4 * k + 3] = in[4 * k + 3];
    }
  }
  for(int f = 0; f < 4; f++) dt_free_align(field[f]);
  return TRUE;
}

// the lab's unsharp mask on the display encoding, in place
static gboolean _sharpen(float *const restrict buf, const int w, const int h, const float sigma,
                         const float amount)
{
  const size_t n = (size_t)4 * w * h;
  float *const restrict enc = dt_alloc_align_float(n);
  float *const restrict soft = dt_alloc_align_float(n);
  gboolean ok = enc && soft;
  if(ok)
  {
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++) enc[k] = soft[k] = powf(fmaxf(buf[k], 0.0f), 1.0f / FG_USM_GAMMA);
    ok = _blur(soft, w, h, sigma);
  }
  if(ok)
  {
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++)
      if((k & 3) != 3)
        buf[k] = powf(fmaxf(enc[k] + amount * (enc[k] - soft[k]), 0.0f), FG_USM_GAMMA);
  }
  dt_free_align(enc);
  dt_free_align(soft);
  return ok;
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

  const dt_iop_filmgrain_data_t *const d = piece->data;
  const dt_iop_filmgrain_params_t *const p = &d->p;
  const float *const restrict in = DT_IS_ALIGNED((const float *const)ivoid);
  float *const restrict out = DT_IS_ALIGNED((float *const)ovoid);
  const float pitch = _pitch_um(piece, roi_in->scale, p);
  const _scan_t sc = _scan(piece, p, pitch);
  _stage_timer_t st;
  _stage_start(&st, -1);

  gboolean ok;
  if(!_scan_active(&sc))
  {
    // the grain alone: roi_in is roi_out
    ok = _apply_grain(piece, p, in, out, roi_out->width, roi_out->height, roi_out->x, roi_out->y,
                      pitch, sc.grain_var);
    _stage_mark(&st, "grain");
  }
  else
  {
    // the scan's blur on the image, the grain (carrying the same blur), the
    // lab's sharpening, over roi_in; then roi_out's part of it
    const int iw = roi_in->width, ih = roi_in->height;
    const size_t n = (size_t)4 * iw * ih;
    float *const restrict a = dt_alloc_align_float(n);
    float *const restrict b = dt_alloc_align_float(n);
    ok = a && b;
    if(ok)
    {
      dt_iop_image_copy(a, in, n);
      if(sc.blur_px >= 0.05f) ok = _blur(a, iw, ih, sc.blur_px);
      _stage_mark(&st, "scan");
    }
    if(ok) ok = _apply_grain(piece, p, a, b, iw, ih, roi_in->x, roi_in->y, pitch, sc.grain_var);
    _stage_mark(&st, "grain");
    if(ok && sc.amount > 0.0f) ok = _sharpen(b, iw, ih, sc.usm_px, sc.amount);
    if(ok)
    {
      const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;
      const size_t ow = roi_out->width;
      DT_OMP_FOR()
      for(int j = 0; j < roi_out->height; j++)
        memcpy(out + 4 * (size_t)j * ow, b + 4 * ((size_t)(j + oy) * iw + ox), sizeof(float) * 4 * ow);
    }
    dt_free_align(a);
    dt_free_align(b);
    _stage_mark(&st, "final");
  }
  if(!ok)
  {
    dt_control_log(_("film grain failed to allocate memory, check your RAM settings"));
    dt_iop_copy_image_roi(out, in, 4, roi_in, roi_out);
  }
  else
    _stage_end(&st, piece);
}

#ifdef HAVE_OPENCL
// _blur from src to dst (w x h)
static cl_int _blur_cl(const dt_iop_filmgrain_global_data_t *const gd, const int devid,
                       cl_mem src, cl_mem dst, const int w, const int h, const float sigma)
{
  if(sigma > FG_DIRECT_SIGMA)
  {
    const float range = 1.0e9f;
    const dt_aligned_pixel_t maxv = { range, range, range, range };
    const dt_aligned_pixel_t minv = { -range, -range, -range, -range };
    dt_gaussian_cl_t *g = dt_gaussian_init_cl(devid, w, h, 4, maxv, minv, sigma, 0);
    if(!g) return DT_OPENCL_PROCESS_CL;
    const cl_int err = dt_gaussian_blur_cl(g, src, dst);
    dt_gaussian_free_cl(g);
    return err;
  }
  float k[3 * (int)FG_DIRECT_SIGMA + 2];
  const int r = _blur_taps(sigma, k);
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  cl_mem dev_k = dt_opencl_copy_host_to_device_constant(devid, sizeof(float) * (r + 1), k);
  cl_mem tmp = dt_opencl_alloc_device(devid, w, h, sizeof(float) * 4);
  if(dev_k && tmp)
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_blur_h, w, h,
                                           CLARG(src), CLARG(tmp), CLARG(dev_k), CLARG(r), CLARG(w), CLARG(h));
  if(err == CL_SUCCESS)
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_blur_v, w, h,
                                           CLARG(tmp), CLARG(dst), CLARG(dev_k), CLARG(r), CLARG(w), CLARG(h));
  dt_opencl_release_mem_object(dev_k);
  dt_opencl_release_mem_object(tmp);
  return err;
}

// _add_field on the device: weight x a unit-variance field to field (w x h),
// set instead of added when first
static cl_int _add_field_cl(const dt_iop_filmgrain_global_data_t *const gd, const int devid,
                            cl_mem field, const int w, const int h, const int x0, const int y0,
                            const uint32_t seed, const float s_px, const float weight, const int first)
{
  float k[FG_MAX_RADIUS + 1];
  const int r = _grain_kernel(s_px, k);
  const int ww = w + 2 * r, hh = h + 2 * r;
  const int nx = x0 - r, ny = y0 - r;
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  cl_mem white = dt_opencl_alloc_device_buffer(devid, sizeof(float) * ww * hh);
  cl_mem tmp = r ? dt_opencl_alloc_device_buffer(devid, sizeof(float) * w * hh) : NULL;
  cl_mem dev_k = r ? dt_opencl_copy_host_to_device_constant(devid, sizeof(float) * (r + 1), k) : NULL;
  if(white && (!r || (tmp && dev_k)))
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_noise, ww, hh,
                                           CLARG(white), CLARG(ww), CLARG(hh), CLARG(nx), CLARG(ny),
                                           CLARG(seed));
  if(err == CL_SUCCESS && !r)
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_white, w, h,
                                           CLARG(white), CLARG(field), CLARG(w), CLARG(h), CLARG(weight),
                                           CLARG(first));
  else if(err == CL_SUCCESS)
  {
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_conv_h, w, hh,
                                           CLARG(white), CLARG(tmp), CLARG(dev_k), CLARG(r), CLARG(w), CLARG(hh));
    if(err == CL_SUCCESS)
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_conv_v, w, h,
                                             CLARG(tmp), CLARG(field), CLARG(dev_k), CLARG(r), CLARG(w), CLARG(h),
                                             CLARG(weight), CLARG(first));
  }
  dt_opencl_release_mem_object(white);
  dt_opencl_release_mem_object(tmp);
  dt_opencl_release_mem_object(dev_k);
  return err;
}

// _apply_grain on the device
static cl_int _apply_grain_cl(const dt_dev_pixelpipe_iop_t *const piece,
                              const dt_iop_filmgrain_global_data_t *const gd,
                              const dt_iop_filmgrain_params_t *const p,
                              cl_mem in, cl_mem out, const int w, const int h, const int x0, const int y0,
                              const float pitch, const float scan_var)
{
  const int devid = piece->pipe->devid;
  if(p->granularity <= 0.0f)
  {
    size_t origin[] = { 0, 0, 0 }, region[] = { w, h, 1 };
    return dt_opencl_enqueue_copy_image(devid, in, out, origin, origin, region);
  }
  const gboolean mono = p->film == DT_FILMGRAIN_BW_NEGATIVE;
  const float c = mono ? 0.0f : p->color;
  gboolean use[4];
  _layer_t layer[4];
  _layers(p, pitch, scan_var, use, layer);
  cl_mem field[4] = { NULL, NULL, NULL, NULL };
  cl_int err = CL_SUCCESS;
  const uint32_t seed = (uint32_t)piece->pipe->image.id * 0x9e3779b9U;
  for(int f = 0; f < 4 && err == CL_SUCCESS; f++)
  {
    if(!use[f]) continue;
    field[f] = dt_opencl_alloc_device_buffer(devid, sizeof(float) * w * h);
    if(!field[f]) err = DT_OPENCL_DEFAULT_ERROR;
    for(int i = 0; i < 2 && err == CL_SUCCESS; i++)
      err = _add_field_cl(gd, devid, field[f], w, h, x0, y0, seed + 2 * f + i, layer[f].s_px[i], sqrtf(0.5f),
                          i == 0);
  }
  const _layer_t *const lc = &layer[FG_COMMON];
  const int film = p->film;
  if(err == CL_SUCCESS && mono)
  {
    dt_aligned_pixel_t lum;
    _mono_lum(piece, lum);
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_mono, w, h,
                                           CLARG(in), CLARG(out), CLARG(w), CLARG(h), CLARG(field[FG_COMMON]),
                                           CLARG(lum), CLARG(lc->sigma), CLARG(lc->cells), CLARG(film),
                                           CLARG(lc->range), CLARG(lc->k), CLARG(lc->centre));
  }
  else if(err == CL_SUCCESS)
  {
    const float a = sqrtf(1.0f - c), b = sqrtf(c);
    const int use_common = use[FG_COMMON], use_own = use[0];
    // an unused field's argument: any buffer in use
    cl_mem any = use_common ? field[FG_COMMON] : field[0];
    cl_mem common = use_common ? field[FG_COMMON] : any;
    cl_mem own[3];
    for(int ch = 0; ch < 3; ch++) own[ch] = use_own ? field[ch] : any;
    const dt_aligned_pixel_t sigma = { layer[0].sigma, layer[1].sigma, layer[2].sigma, 0.0f };
    const dt_aligned_pixel_t cells = { layer[0].cells, layer[1].cells, layer[2].cells, 0.0f };
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_color, w, h,
                                           CLARG(in), CLARG(out), CLARG(w), CLARG(h), CLARG(common),
                                           CLARG(own[0]), CLARG(own[1]), CLARG(own[2]), CLARG(use_common),
                                           CLARG(use_own), CLARG(a), CLARG(b), CLARG(sigma), CLARG(cells),
                                           CLARG(film), CLARG(lc->range), CLARG(lc->k), CLARG(lc->centre));
  }
  for(int f = 0; f < 4; f++) dt_opencl_release_mem_object(field[f]);
  return err;
}

int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  const dt_iop_filmgrain_data_t *const d = piece->data;
  const dt_iop_filmgrain_global_data_t *const gd = self->global_data;
  const dt_iop_filmgrain_params_t *const p = &d->p;
  const int devid = piece->pipe->devid;
  const float pitch = _pitch_um(piece, roi_in->scale, p);
  const _scan_t sc = _scan(piece, p, pitch);
  _stage_timer_t st;
  _stage_start(&st, devid);

  if(!_scan_active(&sc))
  {
    const cl_int e = _apply_grain_cl(piece, gd, p, dev_in, dev_out, roi_out->width, roi_out->height,
                                     roi_out->x, roi_out->y, pitch, sc.grain_var);
    if(e == CL_SUCCESS)
    {
      _stage_mark(&st, "grain");
      _stage_end(&st, piece);
    }
    return e;
  }

  // as process(): the scan's blur, the grain, the lab's sharpening, over
  // roi_in; then roi_out's part of it
  const int iw = roi_in->width, ih = roi_in->height;
  const int ow = roi_out->width, oh = roi_out->height;
  const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  cl_mem a = NULL, b = NULL, soft = NULL;
  cl_mem src = dev_in;
  if(sc.blur_px >= 0.05f)
  {
    a = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
    if(!a) goto error;
    err = _blur_cl(gd, devid, dev_in, a, iw, ih, sc.blur_px);
    if(err != CL_SUCCESS) goto error;
    src = a;
    _stage_mark(&st, "scan");
  }
  b = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
  if(!b) goto error;
  err = _apply_grain_cl(piece, gd, p, src, b, iw, ih, roi_in->x, roi_in->y, pitch, sc.grain_var);
  if(err != CL_SUCCESS) goto error;
  _stage_mark(&st, "grain");
  if(sc.amount > 0.0f)
  {
    // the encoding in a, its blur in soft, the mask from both to roi_out
    err = DT_OPENCL_DEFAULT_ERROR;
    if(!a) a = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
    soft = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
    if(!a || !soft) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_encode, iw, ih,
                                           CLARG(b), CLARG(a), CLARG(iw), CLARG(ih));
    if(err == CL_SUCCESS) err = _blur_cl(gd, devid, a, soft, iw, ih, sc.usm_px);
    if(err == CL_SUCCESS)
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_usm, ow, oh,
                                             CLARG(a), CLARG(soft), CLARG(b), CLARG(dev_out), CLARG(ow), CLARG(oh),
                                             CLARG(ox), CLARG(oy), CLARG(sc.amount));
  }
  else
  {
    size_t origin_in[] = { ox, oy, 0 }, origin_out[] = { 0, 0, 0 }, region[] = { ow, oh, 1 };
    err = dt_opencl_enqueue_copy_image(devid, b, dev_out, origin_in, origin_out, region);
  }
  if(err == CL_SUCCESS)
  {
    _stage_mark(&st, "final");
    _stage_end(&st, piece);
  }

error:
  dt_opencl_release_mem_object(a);
  dt_opencl_release_mem_object(b);
  dt_opencl_release_mem_object(soft);
  return err;
}
#endif

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  const dt_iop_filmgrain_data_t *const d = piece->data;
  const _scan_t s = _scan(piece, &d->p, _pitch_um(piece, roi_in->scale, &d->p));
  // in + out + four single-channel fields + a padded noise plane and its
  // blur; the scan adds two buffers and the sharpening's two
  tiling->factor = 2.0f + 6.0f / 4.0f + (_scan_active(&s) ? 4.0f : 0.0f);
  // on the device: the scan's blur and grain images (and a blur's), or the
  // sharpening's two more
  tiling->factor_cl = 2.0f + 6.0f / 4.0f + (_scan_active(&s) ? (s.amount > 0.0f ? 4.0f : 3.0f) : 0.0f);
  tiling->maxbuf = 1.0f;
  tiling->overhead = 0;
  // the noise comes from the coordinates, not the input: only the scan's
  // blurs need an overlap
  tiling->overlap = _scan_pad(&s);
  tiling->align = 1;
}

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *p1,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_filmgrain_data_t *d = piece->data;
  d->p = *(dt_iop_filmgrain_params_t *)p1;
  // a switched-off section does nothing
  if(!d->p.grain_on) d->p.granularity = 0.0f;
  if(!d->p.scan_on) d->p.scan_blur = d->p.scan_size = d->p.sharpen = 0.0f;
  // no grain and no scan beyond the capture's: nothing to do
  if(d->p.granularity <= 0.0f && d->p.scan_blur <= FG_CAPTURE_BLUR && d->p.scan_size <= 0.0f
     && d->p.sharpen <= 0.0f)
    piece->enabled = FALSE;
}

void init_global(dt_iop_module_so_t *self)
{
  const int program = 54; // filmgrain.cl, from programs.conf
  dt_iop_filmgrain_global_data_t *gd = malloc(sizeof(dt_iop_filmgrain_global_data_t));
  self->data = gd;
  gd->kernel_blur_h = dt_opencl_create_kernel(program, "filmgrain_blur_h");
  gd->kernel_blur_v = dt_opencl_create_kernel(program, "filmgrain_blur_v");
  gd->kernel_noise = dt_opencl_create_kernel(program, "filmgrain_noise");
  gd->kernel_conv_h = dt_opencl_create_kernel(program, "filmgrain_conv_h");
  gd->kernel_conv_v = dt_opencl_create_kernel(program, "filmgrain_conv_v");
  gd->kernel_white = dt_opencl_create_kernel(program, "filmgrain_white");
  gd->kernel_color = dt_opencl_create_kernel(program, "filmgrain_color");
  gd->kernel_mono = dt_opencl_create_kernel(program, "filmgrain_mono");
  gd->kernel_encode = dt_opencl_create_kernel(program, "filmgrain_encode");
  gd->kernel_usm = dt_opencl_create_kernel(program, "filmgrain_usm");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_filmgrain_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_blur_h);
  dt_opencl_free_kernel(gd->kernel_blur_v);
  dt_opencl_free_kernel(gd->kernel_noise);
  dt_opencl_free_kernel(gd->kernel_conv_h);
  dt_opencl_free_kernel(gd->kernel_conv_v);
  dt_opencl_free_kernel(gd->kernel_white);
  dt_opencl_free_kernel(gd->kernel_color);
  dt_opencl_free_kernel(gd->kernel_mono);
  dt_opencl_free_kernel(gd->kernel_encode);
  dt_opencl_free_kernel(gd->kernel_usm);
  free(self->data);
  self->data = NULL;
}

void init_pipe(dt_iop_module_t *self,
               dt_dev_pixelpipe_t *pipe,
               dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = dt_calloc1_align_type(dt_iop_filmgrain_data_t);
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
  // auto-applied in the lightroom workflow, both sections off
  self->pref_based_presets = TRUE;

  // each preset changes only the grain section (_merge_preset). Their
  // published RMS granularity (48 um, density 1.0): Kodak's and Fujifilm's
  // datasheets for black and white and Fujifilm's negatives, Vision3. Kodak
  // gives only the Print Grain Index for its still colour negatives (e4050
  // etc., 35 mm at 8x10); they are converted with Kodak's graininess scale
  // (80 log sigma per PGI unit, US5629769) from Portra 400 = 4, Fujifilm Pro
  // 400H's figure. Ilford publishes no granularity. The grain sizes are not
  // published: faster emulsions have larger clumps, tabular grains (T-Max,
  // Acros) smaller ones. Through the scan blur the sizes all but vanish, so
  // the presets are a ladder of strengths a third or more apart, and half
  // frame, enlarged more, is the one with a coarser grain.
  static const struct
  {
    const char *name;
    dt_iop_filmgrain_film_t film;
    dt_iop_filmgrain_format_t format;
    float granularity, size, spread, color;
  } presets[] = {
    { "Kodak Ektar 100", DT_FILMGRAIN_COLOR_NEGATIVE, DT_FILMGRAIN_135, 2.2f, 7.0f, 0.4f, 0.6f },    // PGI 38
    { "Kodak Portra 400", DT_FILMGRAIN_COLOR_NEGATIVE, DT_FILMGRAIN_135, 4.0f, 10.0f, 0.4f, 0.6f },  // PGI 59
    { "Kodak Portra 800", DT_FILMGRAIN_COLOR_NEGATIVE, DT_FILMGRAIN_135, 5.5f, 12.0f, 0.45f, 0.6f }, // PGI 70
    { "Kodak Portra 800, half frame", DT_FILMGRAIN_COLOR_NEGATIVE, DT_FILMGRAIN_HALF_FRAME, 5.5f, 12.0f, 0.45f, 0.6f },
    // Vision3 500T's green layer (7.1), rated at 800
    { "CineStill 800T", DT_FILMGRAIN_COLOR_NEGATIVE, DT_FILMGRAIN_135, 7.5f, 12.0f, 0.45f, 0.6f },
    { "Fujifilm Acros 100 II", DT_FILMGRAIN_BW_NEGATIVE, DT_FILMGRAIN_135, 7.0f, 6.0f, 0.35f, 0.0f },
    { "Kodak T-Max 400", DT_FILMGRAIN_BW_NEGATIVE, DT_FILMGRAIN_135, 10.0f, 8.0f, 0.35f, 0.0f },
    { "Kodak Tri-X 400", DT_FILMGRAIN_BW_NEGATIVE, DT_FILMGRAIN_135, 17.0f, 12.0f, 0.45f, 0.0f },
  };
  dt_database_start_transaction(darktable.db);
  for(int i = 0; i < (int)(sizeof(presets) / sizeof(presets[0])); i++)
  {
    const dt_iop_filmgrain_params_t p = { presets[i].film, presets[i].format, presets[i].granularity,
                                          presets[i].size, presets[i].spread, presets[i].color,
                                          10.0f, 0.0f, 0.0f, TRUE, FALSE, SECTION_GRAIN + 1 };
    // the function, not the macro: stock names are not translated
    (dt_gui_presets_add_generic)(presets[i].name, self->op, self->version(), &p, sizeof(p), TRUE,
                                 DEVELOP_BLEND_CS_RGB_DISPLAY);
  }

  if(dt_is_camera_profile_workflow())
  {
    dt_gui_presets_add_generic(_("camera profile default"), self->op, self->version(),
                               NULL, 0, TRUE, DEVELOP_BLEND_CS_RGB_DISPLAY);
    dt_gui_presets_update_autoapply(BUILTIN_PRESET("camera profile default"),
                                    self->op, self->version(), TRUE);
  }
  dt_database_release_transaction(darktable.db);
}

// a preset's params carry their section: the rest stays as it was
static void _merge_preset(dt_iop_filmgrain_params_t *p, const dt_iop_filmgrain_params_t *last)
{
  dt_iop_filmgrain_params_t n = *last;
  if(p->preset_section - 1 == SECTION_GRAIN)
  {
    n.film = p->film;
    n.format = p->format;
    n.granularity = p->granularity;
    n.size = p->size;
    n.spread = p->spread;
    n.color = p->color;
    n.grain_on = p->grain_on;
  }
  else if(p->preset_section - 1 == SECTION_SCAN)
  {
    n.scan_blur = p->scan_blur;
    n.scan_size = p->scan_size;
    n.sharpen = p->sharpen;
    n.scan_on = p->scan_on;
  }
  else
    n = *p;
  n.preset_section = 0;
  *p = n;
}

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  dt_iop_filmgrain_gui_data_t *g = self->gui_data;
  dt_iop_filmgrain_params_t *p = self->params;
  // editing a control of a switched-off section switches it back on
  const int section = w ? GPOINTER_TO_INT(g_object_get_data(G_OBJECT(w), "filmgrain-section")) - 1 : -1;
  if(section >= 0)
  {
    gboolean *const on[SECTION_COUNT] = { &p->grain_on, &p->scan_on };
    if(!*on[section])
    {
      *on[section] = TRUE;
      ++darktable.gui->reset;
      dt_bauhaus_toggle_set(g->section_on[section], TRUE);
      --darktable.gui->reset;
    }
  }
  if(!w || w == g->film) gtk_widget_set_visible(g->color, p->film != DT_FILMGRAIN_BW_NEGATIVE);
  g->last = *p;
  g->last_imgid = self->dev->image_storage.id;
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_filmgrain_gui_data_t *g = self->gui_data;
  dt_iop_filmgrain_params_t *p = self->params;
  // a preset was just applied (dt_gui_presets_apply_preset: params, then
  // gui_update, then the history item): keep the other section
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
  gui_changed(self, NULL, NULL);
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
static GtkWidget *_in_section(GtkWidget *w, const dt_iop_filmgrain_section_t section)
{
  g_object_set_data(G_OBJECT(w), "filmgrain-section", GINT_TO_POINTER(section + 1));
  return w;
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_filmgrain_gui_data_t *g = IOP_GUI_ALLOC(filmgrain);

  g->last_imgid = NO_IMGID;

  g->format = dt_bauhaus_combobox_from_params(self, "format");
  gtk_widget_set_tooltip_text(g->format,
                              _("the film the image is taken to be on, by the long side of its frame:\n"
                                "a larger format makes the same grain finer in the image"));

  g->section_on[SECTION_GRAIN] = _section_header(self, C_("section", "grain"), "grain_on");
  g->film = _in_section(dt_bauhaus_combobox_from_params(self, "film"), SECTION_GRAIN);
  gtk_widget_set_tooltip_text(g->film,
                              _("color and black and white negatives are seen through a print,\n"
                                "whose paper curve hides the grain in whites and blacks;\n"
                                "a slide is the film itself"));

  g->granularity = _in_section(dt_bauhaus_slider_from_params(self, "granularity"), SECTION_GRAIN);
  dt_bauhaus_slider_set_digits(g->granularity, 1);
  gtk_widget_set_tooltip_text(g->granularity,
                              _("the film's RMS granularity as published by Kodak and Fujifilm:\n"
                                "the density's standard deviation x 1000 at density 1.0,\n"
                                "through a 48 µm aperture (4 for Portra 400 and Fujifilm's\n"
                                "negatives, 8 for slides and T-Max 100, 17 for Tri-X)"));

  g->size = _in_section(dt_bauhaus_slider_from_params(self, "size"), SECTION_GRAIN);
  dt_bauhaus_slider_set_digits(g->size, 1);
  dt_bauhaus_slider_set_format(g->size, _(" µm"));
  gtk_widget_set_tooltip_text(g->size,
                              _("the size of the grain clumps on the film"));

  g->spread = _in_section(dt_bauhaus_slider_from_params(self, "spread"), SECTION_GRAIN);
  dt_bauhaus_slider_set_digits(g->spread, 2);
  gtk_widget_set_tooltip_text(g->spread,
                              _("how much the grain sizes vary (log-normal):\n"
                                "more variation mixes fine grain with coarser clumps"));

  g->color = _in_section(dt_bauhaus_slider_from_params(self, "color"), SECTION_GRAIN);
  dt_bauhaus_slider_set_format(g->color, "%");
  dt_bauhaus_slider_set_factor(g->color, 100.0f);
  dt_bauhaus_slider_set_digits(g->color, 0);
  gtk_widget_set_tooltip_text(g->color,
                              _("how independent the three dye layers' grain is:\n"
                                "0% is the same grain in every layer, 100% three separate ones"));

  g->section_on[SECTION_SCAN] = _section_header(self, C_("section", "scan"), "scan_on");
  g->scan_blur = _in_section(dt_bauhaus_slider_from_params(self, "scan_blur"), SECTION_SCAN);
  dt_bauhaus_slider_set_soft_range(g->scan_blur, 0.0, 20.0);
  dt_bauhaus_slider_set_digits(g->scan_blur, 1);
  dt_bauhaus_slider_set_format(g->scan_blur, _(" µm"));
  gtk_widget_set_tooltip_text(g->scan_blur,
                              _("the scanner's blur on the film, on the image and the grain:\n"
                                "drum / Flextight 2.5 µm, Noritsu / Coolscan 4, Frontier 5, a lab's\n"
                                "3000 px scan 6, a flatbed 11. the image is taken to have 3 µm of it\n"
                                "already, so 3 blurs only the grain"));
}
