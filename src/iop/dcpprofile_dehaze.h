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

#pragma once

/***
 * Camera Raw's Dehaze, for dcpprofile.c's "cr" engine: the transmission map
 * built from the image and the fused shader's per-pixel step, both signs.
 * Transcribed from a running Lightroom (basictones-reference/codex note 19
 * sections 5-7, tools/dehaze_ref.py: every build stage and both pixel
 * functions exact against the GPU dumps); the Python twin is
 * basictones-reference/tools/dehaze_port.py. Needs dcpprofile_tonemap.h.
 *
 * Camera Raw runs it first in the fused develop shader, before the vignette
 * correction, ToneMap and Exposure, at the stage scale. Its input is the
 * ForwardMatrix's linear ProPhoto *before* the profile's HueSatMap, and before
 * the lens vignetting correction: the captured build input and tile input
 * follow that image within 0.7 % per channel and flat in radius, while the
 * HueSatMap's output is 5-10 % off per channel and the corrected image falls
 * to 0.6 in the corners (basictones-reference FINDINGS 2.33).
 *
 * The map, once per photo, on a proxy of 1024 px on the long side, pinned to
 * [0, 1]:
 *   dark channel = 11x11 minimum of min(R, G, B) (edge replicated)
 *   airlight: the 0.1 % of pixels with the highest dark channel; each of
 *     R, G, B and L = 0.299 R + 0.587 G + 0.114 B sorted on its own over them,
 *     the entries a quarter of the way up taken (174 of 700),
 *     A = RGB * L / (0.299 R + 0.587 G + 0.114 B)
 *   t_raw = clamp(1 - min_11x11(min_c I_c / A_c), 0.2, 1)
 *   guide Y = 0.29901 R + 0.58698 G + 0.11401 B
 *   guided filter of t_raw by Y, r 85, eps 0.01, clamp [0.2, 1], then the
 *     luminance floor t >= 1 - (Y - 0.000391) / A_y (the guide's luminance
 *     never recovers below black), A_y = 0.299 A_r + 0.587 A_g + 0.114 A_b
 *   guided filter again, r 6, eps 1e-4, clamp [0.2, 1]
 * Boxes are means over an edge-replicated apron with the fixed (2r + 1)^2
 * normaliser. Radii are per 1024 px of the long side.
 *
 * The step, s = 0.008 Dehaze:
 *   s < 0: k = max(1.25 s, -1), w = (t - 7.97e-4)^5 / t, H = A + w (I - A),
 *     O = 2^(log2(I + f) - k (log2(H + f) - log2(I + f))) - f, f = 3.19e-8:
 *     per channel a geometric blend towards the hazed image (O = H at -100)
 *   s > 0: J = A + (1 + s (1 / t - 1)) (I - A), then J's HSV hue and value
 *     with its saturation capped at sat_I + 0.6 (1 - sat_I)
 *
 * The airlight on that proxy is the rule of Camera Raw's GPU rebuild, but the
 * export state's comes from its develop preview (_dh_airlight, codex D1d):
 * on DSCF5942 (0.1480, 0.1433, 0.1408) against the proxy's (0.145, 0.143,
 * 0.149), a B/G cast of 8 % at -100. plugins/darkroom/dcpprofile/dehaze_airlight
 * =R,G,B forces one, for testing. Not Lightroom's yet: the map's upsample from the proxy to the render
 * (bilinear here; Camera Raw's is unread, a smooth one), the lens warp of the
 * map, the 16-bit dither that breaks ties among the airlight candidates.
 */

#define DH_PROXY_LONG_SIDE 1024
#define DH_DARK_RADIUS 5
#define DH_T0 0.2f
#define DH_GUIDE1_RADIUS 85
#define DH_GUIDE1_EPS 0.01
#define DH_GUIDE2_RADIUS 6
#define DH_GUIDE2_EPS 1e-4
#define DH_FLOOR_OFFSET 0.000391
#define DH_FLOOR_DARK 0.003906
#define DH_CANDIDATES 0.001        // fraction of the proxy's pixels
#define DH_AIRLIGHT_PIXELS 1048576 // the airlight's ranking image, at most
#define DH_AIRLIGHT_RAW_FRACTION 4 // its working image: the raw's long side / 4
#define DH_AMOUNT 0.008f           // per Dehaze unit
#define DH_STRENGTH_INV 1.25f      // maxStrengthFudgeFactorInv
#define DH_MAX_BLACK_EPS 7.973634055815637e-4f
#define DH_FLARE 3.1894536789423e-8f // DSCF5942's image epsilon: the fallback when the image's is unknown
#define DH_MAX_SAT_FRAC 0.6f
#define DH_LOG_BIG 1.329228e36f
#define DH_BOX_STRIP 64            // columns per strip of the box filter's vertical pass

// the map (pw x ph) and the airlight, for the preview pipe to hand to a
// zoomed-in view
typedef struct dt_dh_shared_t
{
  float *map;
  int w, h;
  float a[3];
} dt_dh_shared_t;

// the stored 16-bit proxy and guide (R16_UNORM)
static inline float _dh_unorm16(const float x)
{
  return roundf(CLAMPS(x, 0.0f, 1.0f) * 65535.0f) / 65535.0f;
}

// (2r + 1)^2 minimum, edge replicated (separable: exact for a square). Both
// passes walk rows, a tap at a time over the whole row, so they vectorize;
// a minimum does not depend on the order it is taken in
static void _dh_min_filter(const float *const in, float *const out, float *const tmp,
                           const int w, const int h, const int r)
{
  DT_OMP_FOR()
  for(int y = 0; y < h; y++)
  {
    const float *const row = in + (size_t)y * w;
    float *const m = tmp + (size_t)y * w;
    for(int x = 0; x < w; x++) m[x] = row[x];
    for(int d = 1; d <= r; d++)
    {
      for(int x = 0; x < w; x++)
        m[x] = fminf(m[x], fminf(row[MAX(x - d, 0)], row[MIN(x + d, w - 1)]));
    }
  }
  DT_OMP_FOR()
  for(int y = 0; y < h; y++)
  {
    float *const m = out + (size_t)y * w;
    const float *const row = tmp + (size_t)y * w;
    for(int x = 0; x < w; x++) m[x] = row[x];
    for(int d = 1; d <= r; d++)
    {
      const float *const up = tmp + (size_t)MAX(y - d, 0) * w;
      const float *const down = tmp + (size_t)MIN(y + d, h - 1) * w;
      for(int x = 0; x < w; x++) m[x] = fminf(m[x], fminf(up[x], down[x]));
    }
  }
}

// mean over (2r + 1)^2, edge-replicated apron, running sums in double
static void _dh_box(const double *const in, double *const out, double *const tmp,
                    const int w, const int h, const int r)
{
  DT_OMP_FOR()
  for(int y = 0; y < h; y++)
  {
    const double *const row = in + (size_t)y * w;
    double sum = 0.0;
    for(int d = -r; d <= r; d++) sum += row[CLAMPS(d, 0, w - 1)];
    for(int x = 0; x < w; x++)
    {
      tmp[(size_t)y * w + x] = sum;
      sum += row[MIN(x + r + 1, w - 1)] - row[MAX(x - r, 0)];
    }
  }
  // the vertical pass a strip of columns at a time, row by row: each column's
  // running sum takes the same additions in the same order as walking the
  // column, without striding across the plane for every pixel
  const double norm = 1.0 / ((2.0 * r + 1.0) * (2.0 * r + 1.0));
  DT_OMP_FOR()
  for(int x0 = 0; x0 < w; x0 += DH_BOX_STRIP)
  {
    const int nx = MIN(DH_BOX_STRIP, w - x0);
    double sum[DH_BOX_STRIP];
    for(int x = 0; x < nx; x++) sum[x] = 0.0;
    for(int d = -r; d <= r; d++)
    {
      const double *const row = tmp + (size_t)CLAMPS(d, 0, h - 1) * w + x0;
      for(int x = 0; x < nx; x++) sum[x] += row[x];
    }
    for(int y = 0; y < h; y++)
    {
      double *const o = out + (size_t)y * w + x0;
      const double *const add = tmp + (size_t)MIN(y + r + 1, h - 1) * w + x0;
      const double *const sub = tmp + (size_t)MAX(y - r, 0) * w + x0;
      for(int x = 0; x < nx; x++)
      {
        o[x] = sum[x] * norm;
        sum[x] += add[x] - sub[x];
      }
    }
  }
}

// q = mean(a) Y + mean(b), a = cov(Y, p) / (var Y + eps), b = mean p - a mean Y;
// work holds 6 planes of w x h doubles
static void _dh_guided(const float *const guide, const float *const p, float *const q,
                       const int w, const int h, const int r, const double eps, double *const work)
{
  const size_t n = (size_t)w * h;
  double *const a = work, *const b = work + n, *const c = work + 2 * n, *const e = work + 3 * n;
  double *const f = work + 4 * n, *const tmp = work + 5 * n;
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
  {
    a[k] = guide[k];
    b[k] = p[k];
    c[k] = (double)guide[k] * p[k];
    e[k] = (double)guide[k] * guide[k];
  }
  _dh_box(a, a, tmp, w, h, r);  // mean Y
  _dh_box(b, b, tmp, w, h, r);  // mean p
  _dh_box(c, c, tmp, w, h, r);  // mean Yp
  _dh_box(e, e, tmp, w, h, r);  // mean Y^2
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
  {
    const double ak = (c[k] - a[k] * b[k]) / (e[k] - a[k] * a[k] + eps);
    f[k] = b[k] - ak * a[k];
    c[k] = ak;
  }
  _dh_box(c, c, tmp, w, h, r);
  _dh_box(f, f, tmp, w, h, r);
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++) q[k] = CLAMPS((float)(c[k] * guide[k] + f[k]), DH_T0, 1.0f);
}

// the indices of the count highest values of v (n of them, finite), ties
// going to the lower index: the set a full sort by value, then index, puts
// first, in index order (the callers sort each plane over the set afterwards,
// so only the set matters). A selection, not a sort: up to 2^20 candidates
// for 0.1 % of them. scratch holds n floats
static void _dh_top(const float *const v, const int n, const int count, float *const scratch,
                    int *const idx)
{
  memcpy(scratch, v, sizeof(float) * n);
  // Hoare quickselect, descending: scratch[k] becomes the count-th highest
  const int k = count - 1;
  int lo = 0, hi = n - 1;
  while(lo < hi)
  {
    const float a = scratch[lo], b = scratch[lo + (hi - lo) / 2], c = scratch[hi];
    const float pivot = fmaxf(fminf(a, b), fminf(fmaxf(a, b), c)); // median of three
    int i = lo, j = hi;
    while(i <= j)
    {
      while(scratch[i] > pivot) i++;
      while(scratch[j] < pivot) j--;
      if(i <= j)
      {
        const float t = scratch[i];
        scratch[i++] = scratch[j];
        scratch[j--] = t;
      }
    }
    if(k <= j)
      hi = j;
    else if(k >= i)
      lo = i;
    else
      break; // between j and i everything equals the pivot
  }
  const float t = scratch[k];
  int m = 0;
  for(int i = 0; i < n && m < count; i++)
    if(v[i] > t) idx[m++] = i;
  for(int i = 0; i < n && m < count; i++)
    if(v[i] == t) idx[m++] = i;
}

static int _dh_cmp_float(const void *x, const void *y)
{
  const float a = *(const float *)x, b = *(const float *)y;
  return (a > b) - (a < b);
}

// the airlight of the export state: Camera Raw builds it on its develop
// preview, a working image of a quarter of the raw's long side (1932 px for
// the X-T5; work_long here), not on the map's proxy. On it the dark channel
// (radius 5 per 1024 px: 9), then both the dark channel (16-bit) and the RGB
// resampled to at most 2^20 pixels (the DNG bicubic, exact against the dumped
// 8-tap weights), the 0.1 % highest of the resampled dark channel, and the
// entry round(n / 4) - 1 of each sorted plane (261 of 1049): on the dumped
// working image that is the captured airlight to 1.5e-8 (FINDINGS 2.37). The
// working image is resampled with the DNG bicubic too: it gives ours the fine
// detail of Camera Raw's (high-pass rms 0.0064 against 0.0063; the Gaussian's
// 0.0054 raised the dark channel's minima), which the candidates depend on.
// On our images the airlight's cast is within 0.3-4 % of the captured one
// (8 photos, mean 1.8 %, the proxy's rule 1.6 %): what is left is our image
// in its brightest neutral areas (66 % of the candidates shared), not the
// rule. FALSE when out of memory.
static void _dh_work_size(const size_t iw, const size_t ih, const int work_long, int *const w, int *const h)
{
  const float s = (float)work_long / MAX(iw, ih);
  *w = MAX((int)roundf(iw * s), 1);
  *h = MAX((int)roundf(ih * s), 1);
}

// _dh_airlight from the working image's planes rgb (4 x w x h, _dh_work_size's,
// the first three the input resampled by the bicubic), which it frees
static gboolean _dh_airlight_from(float *const rgb, const int w, const int h,
                                  const float *const vig_r, const float *const vig_v, const int vig_n,
                                  float airlight[3])
{
  const size_t n = (size_t)w * h;
  const double rs = MIN(sqrt((double)DH_AIRLIGHT_PIXELS / n), 1.0);
  const int rw = MAX((int)(w * rs), 1), rh = MAX((int)(h * rs), 1);
  const size_t rn = (size_t)rw * rh;
  float *const tmp = dt_alloc_align_float(2 * n);
  float *const small = dt_alloc_align_float(4 * rn);
  const int count = MAX((int)ceil(rn * DH_CANDIDATES), 1), pick = MAX((int)lround(count / 4.0) - 1, 0);
  int *const cand = malloc(sizeof(int) * count);
  gboolean ok = rgb && tmp && small && cand;
  if(ok)
  {
    const float inv = 1.0f / hypotf(0.5f * w, 0.5f * h);
    DT_OMP_FOR(collapse(2))
    for(int y = 0; y < h; y++)
      for(int x = 0; x < w; x++)
      {
        const size_t k = (size_t)y * w + x;
        const float v = vig_n > 0
          ? _tm_vignette(vig_r, vig_v, vig_n, hypotf(x + 0.5f - 0.5f * w, y + 0.5f - 0.5f * h) * inv)
          : 1.0f;
        for(int c = 0; c < 3; c++) rgb[c * n + k] = _dh_unorm16(rgb[c * n + k] * v);
        tmp[k] = fminf(fminf(rgb[k], rgb[n + k]), rgb[2 * n + k]);
      }
    float *const dark = rgb + 3 * n;
    _dh_min_filter(tmp, dark, tmp + n, w, h, (int)(DH_DARK_RADIUS * (float)MAX(w, h) / DH_PROXY_LONG_SIDE));
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++) dark[k] = _dh_unorm16(dark[k]);
    for(int c = 0; c < 4 && ok; c++) ok = _tm_resample_k(rgb + c * n, w, h, 1, small + c * rn, rw, rh, TRUE);
  }
  if(ok)
  {
    // the scratch: tmp, 2 n >= rn floats
    _dh_top(small + 3 * rn, (int)rn, count, tmp, cand);
    float *const planes = tmp;  // 4 x count <= 2 n
    for(int j = 0; j < count; j++)
    {
      const size_t k = cand[j];
      const float r = small[k], g = small[rn + k], b = small[2 * rn + k];
      planes[j] = r;
      planes[count + j] = g;
      planes[2 * count + j] = b;
      planes[3 * count + j] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
    for(int c = 0; c < 4; c++) qsort(planes + c * count, count, sizeof(float), _dh_cmp_float);
    const double pr = planes[pick], pg = planes[count + pick], pb = planes[2 * count + pick];
    const double luma = 0.299 * pr + 0.587 * pg + 0.114 * pb;
    const double scale = luma > 0.0 ? planes[3 * count + pick] / luma : 1.0;
    airlight[0] = (float)(pr * scale);
    airlight[1] = (float)(pg * scale);
    airlight[2] = (float)(pb * scale);
  }
  dt_free_align(rgb);
  dt_free_align(tmp);
  dt_free_align(small);
  free(cand);
  return ok;
}

// the transmission map (pw x ph, allocated here) and the airlight from the
// stage's input (4 channels, iw x ih, the whole image at Camera Raw's stage
// scale, after the lens module's vignetting correction, which vig_n > 0 knots
// undo as for _tm_build); with forced set, that airlight instead of the image's,
// which comes from a working image of work_long (_dh_airlight; 0: the proxy's
// rule, Camera Raw's GPU rebuild)
static void _dh_size(const size_t iw, const size_t ih, int *const w, int *const h)
{
  const float s = (float)DH_PROXY_LONG_SIDE / MAX(iw, ih);
  *w = MAX((int)roundf(iw * s), 1);
  *h = MAX((int)roundf(ih * s), 1);
}

// _dh_build from the proxy's planes rgb (3 x w x h, _dh_size's, the input
// resampled by _tm_resample) and, for the export's airlight, the working
// image's planes (as _dh_airlight_from takes them, ww x wh; NULL: the proxy's
// rule), both freed here
static float *_dh_build_from(float *const rgb, const int w, const int h, float *const work_rgb,
                             const int ww, const int wh,
                             const float *const vig_r, const float *const vig_v, const int vig_n,
                             const float *const forced, int *const pw, int *const ph, float airlight[3])
{
  const size_t n = (size_t)w * h;
  float *const guide = dt_alloc_align_float(n);
  float *const t = dt_alloc_align_float(n);
  float *const tmp = dt_alloc_align_float(2 * n);
  double *const work = dt_alloc_align_type(double, 6 * n);
  const int count = MAX((int)ceil(n * DH_CANDIDATES), 1), pick = (count - 1) / 4;
  int *const cand = malloc(sizeof(int) * count);
  float *map = NULL;
  gboolean ok = rgb && guide && t && tmp && work && cand;
  if(!ok)
  {
    dt_free_align(work_rgb);
    goto done;
  }

  const float inv = 1.0f / hypotf(0.5f * w, 0.5f * h);
  DT_OMP_FOR()
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const size_t k = (size_t)y * w + x;
      const float v = vig_n > 0
        ? _tm_vignette(vig_r, vig_v, vig_n, hypotf(x + 0.5f - 0.5f * w, y + 0.5f - 0.5f * h) * inv)
        : 1.0f;
      for(int c = 0; c < 3; c++) rgb[c * n + k] = _dh_unorm16(rgb[c * n + k] * v);
      guide[k] = _dh_unorm16(0.29901123046875f * rgb[k] + 0.58697509765625f * rgb[n + k]
                             + 0.114013671875f * rgb[2 * n + k]);
      tmp[k] = fminf(fminf(rgb[k], rgb[n + k]), rgb[2 * n + k]);
    }

  float export_a[3];
  const gboolean exported = !forced && work_rgb
                            && _dh_airlight_from(work_rgb, ww, wh, vig_r, vig_v, vig_n, export_a);
  if(forced) dt_free_align(work_rgb);

  // without either: the proxy's own airlight, from the brightest 0.1 % of
  // its dark channel
  double prgb[3] = { 0.0, 0.0, 0.0 }, scale = 1.0;
  if(!forced && !exported)
  {
    _dh_min_filter(tmp, t, tmp + n, w, h, DH_DARK_RADIUS);
    _dh_top(t, (int)n, count, tmp, cand);
    float *const planes = tmp;  // 4 x count <= 2 n
    for(int j = 0; j < count; j++)
    {
      const size_t k = cand[j];
      planes[j] = rgb[k];
      planes[count + j] = rgb[n + k];
      planes[2 * count + j] = rgb[2 * n + k];
      planes[3 * count + j] = 0.299f * rgb[k] + 0.587f * rgb[n + k] + 0.114f * rgb[2 * n + k];
    }
    for(int c = 0; c < 4; c++) qsort(planes + c * count, count, sizeof(float), _dh_cmp_float);
    for(int c = 0; c < 3; c++) prgb[c] = planes[c * count + pick];
    const double pl = planes[3 * count + pick];
    const double luma = 0.299 * prgb[0] + 0.587 * prgb[1] + 0.114 * prgb[2];
    scale = luma > 0.0 ? pl / luma : 1.0;
  }
  float recip[3];
  for(int c = 0; c < 3; c++)
  {
    airlight[c] = fmaxf(forced ? forced[c] : exported ? export_a[c] : (float)(prgb[c] * scale), 1e-6f);
    recip[c] = 1.0f / airlight[c];
  }
  const double ay = 0.299 * airlight[0] + 0.587 * airlight[1] + 0.114 * airlight[2];
  const double ay_inv = 1.0 / ay, th2_ay_inv = (1.0 / 256.0) / ay;

  // the raw transmission
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
    tmp[k] = fminf(fminf(rgb[k] * recip[0], rgb[n + k] * recip[1]), rgb[2 * n + k] * recip[2]);
  _dh_min_filter(tmp, t, tmp + n, w, h, DH_DARK_RADIUS);
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++) t[k] = CLAMPS(1.0f - t[k], DH_T0, 1.0f);

  // refined: guided filter, the luminance floor, guided filter again
  _dh_guided(guide, t, tmp, w, h, DH_GUIDE1_RADIUS, DH_GUIDE1_EPS, work);
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
  {
    const double y = guide[k] + FLT_EPSILON;
    const double z = 1.0 - (y - DH_FLOOR_OFFSET) * ay_inv;
    const double low = y < DH_FLOOR_DARK ? (1.0 - y * ay_inv) / (1.0 - y * th2_ay_inv) : z;
    t[k] = (float)MIN(MAX(low, MAX(z, (double)tmp[k])), 1.0);
  }
  map = dt_alloc_align_float(n);
  if(map) _dh_guided(guide, t, map, w, h, DH_GUIDE2_RADIUS, DH_GUIDE2_EPS, work);
  *pw = w;
  *ph = h;

done:
  dt_free_align(rgb);
  dt_free_align(guide);
  dt_free_align(t);
  dt_free_align(tmp);
  dt_free_align(work);
  free(cand);
  return map;
}

static float *_dh_build(const float *const in, const size_t iw, const size_t ih,
                        const float *const vig_r, const float *const vig_v, const int vig_n,
                        const float *const forced, const int work_long,
                        int *const pw, int *const ph, float airlight[3])
{
  int w, h, ww = 0, wh = 0;
  _dh_size(iw, ih, &w, &h);
  const size_t n = (size_t)w * h;
  float *const rgb = dt_alloc_align_float(3 * n);
  gboolean ok = rgb != NULL;
  for(int c = 0; c < 3 && ok; c++) ok = _tm_resample(in + c, iw, ih, 4, rgb + c * n, w, h);
  float *work_rgb = NULL;
  if(ok && !forced && work_long > 0)
  {
    _dh_work_size(iw, ih, work_long, &ww, &wh);
    const size_t wn = (size_t)ww * wh;
    work_rgb = dt_alloc_align_float(4 * wn);
    // out of memory: the proxy's rule, as before
    gboolean wok = work_rgb != NULL;
    for(int c = 0; c < 3 && wok; c++) wok = _tm_resample_k(in + c, iw, ih, 4, work_rgb + c * wn, ww, wh, TRUE);
    if(!wok)
    {
      dt_free_align(work_rgb);
      work_rgb = NULL;
    }
  }
  if(!ok)
  {
    dt_free_align(rgb);
    return NULL;
  }
  return _dh_build_from(rgb, w, h, work_rgb, ww, wh, vig_r, vig_v, vig_n, forced, pw, ph, airlight);
}

// the fused step on one pixel (stage scale, before the vignetting
// correction): t the map there, a the airlight, s = 0.008 Dehaze, flare the
// image epsilon (CalculateFlareForLog, in the stage's domain)
static inline void _dh_pixel(float rgb[3], const float t, const float a[3], const float s, const float flare)
{
  float x[3];
  for(int c = 0; c < 3; c++) x[c] = fmaxf(rgb[c], 0.0f);
  if(s < 0.0f)
  {
    const float k = fmaxf(s * DH_STRENGTH_INV, -1.0f);
    const float w = powf(t - DH_MAX_BLACK_EPS, 5.0f) / t;
    for(int c = 0; c < 3; c++)
    {
      const float hz = a[c] + w * (x[c] - a[c]);
      const float li = log2f(fminf(x[c], DH_LOG_BIG) + flare);
      const float lh = log2f(fminf(fmaxf(hz, 0.0f), DH_LOG_BIG) + flare);
      rgb[c] = fmaxf(exp2f(CLAMPS(li - k * (lh - li), -120.0f, 120.0f)) - flare, 0.0f);
    }
    return;
  }
  if(s <= 0.0f)
  {
    for(int c = 0; c < 3; c++) rgb[c] = x[c];
    return;
  }
  const float mx = fmaxf(fmaxf(x[0], x[1]), x[2]), mn = fminf(fminf(x[0], x[1]), x[2]);
  const float sat_in = mx > 0.0f ? (mx - mn) / mx : 0.0f;
  const float k = 1.0f + s * (1.0f / t - 1.0f);
  float j[3];
  for(int c = 0; c < 3; c++) j[c] = a[c] + k * (x[c] - a[c]);
  const float jmx = fmaxf(fmaxf(j[0], j[1]), j[2]), jmn = fminf(fminf(j[0], j[1]), j[2]);
  const float delta = jmx - jmn, v = fmaxf(jmx, 0.0f);
  if(v <= 0.0f)
  {
    rgb[0] = rgb[1] = rgb[2] = 0.0f;
    return;
  }
  float hue = 0.0f;
  if(delta > 0.0f)
  {
    const float id = 1.0f / delta;
    if(j[0] == jmx)
    {
      hue = (j[1] - j[2]) * id;
      if(hue < 0.0f) hue += 6.0f;
    }
    else if(j[1] == jmx)
      hue = (j[2] - j[0]) * id + 2.0f;
    else
      hue = (j[0] - j[1]) * id + 4.0f;
  }
  if(hue >= 6.0f) hue -= 6.0f;
  const float sat = fminf(sat_in + DH_MAX_SAT_FRAC * (1.0f - sat_in), delta / v);
  const int i = (int)floorf(hue);
  const float f = hue - i;
  const float p = v * (1.0f - sat), q = v * (1.0f - sat * f), u = v * (1.0f - sat * (1.0f - f));
  switch(i)
  {
    case 0: rgb[0] = v; rgb[1] = u; rgb[2] = p; break;
    case 1: rgb[0] = q; rgb[1] = v; rgb[2] = p; break;
    case 2: rgb[0] = p; rgb[1] = v; rgb[2] = u; break;
    case 3: rgb[0] = p; rgb[1] = q; rgb[2] = v; break;
    case 4: rgb[0] = u; rgb[1] = p; rgb[2] = v; break;
    default: rgb[0] = v; rgb[1] = p; rgb[2] = q; break;
  }
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
