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
 * Lightroom's Contrast, for dcpprofile.c: Camera Raw's RGBTone2 block, after
 * the profile's LookTable and tone curve and before Color Grading.
 * Transcribed from a running Lightroom (basictones-reference/codex note 23
 * section 4, tools/contrast_ref.py: the dumped tables reproduced with error
 * 0). Needs dcpprofile_tonemap.h.
 *
 * The curve pivots on a key from the image, the pre-tone luminance block:
 * the gray-log log2(0.30 R + 0.59 G + 0.11 B + eps) of the ToneMap's input on
 * a proxy of 1/32 of the raw's long side (161 x 242 for the X-T5), with
 *   key = 0.18 4^((2 mean - p0001 - p9999) / (p9999 - p0001))
 * bounded to 0.18 / 16 .. 0.18 x 16 (0.18 when p0001 >= p9999); the builder
 * also stores the key clamped to 0.09 .. 0.36, but the curve doesn't read it
 * (DSCF5989's -50 table pivots on 0.0892; note 23 section 4). The key is a ratio of differences of log2 statistics, so
 * the stage scale drops out.
 *   p = ln(1/2) / ln(key), F(y) = inner(y^p)^(1/p)   (key -> 1/2 and back)
 *   C > 0: inner(s) = s + k ((4 (s - 1/4))^2 - 1) below 1/2,
 *          s + k (1 - (4 (s - 3/4))^2) above, k = 0.00095 C
 *   C < 0: with a = 2^(C / 100): m s / (m a - (a - 1) s) below m = 1/2,
 *          m + (1 - m) a (s - m) / ((a - 1)(s - m) + (1 - m)) above
 * tabled as srgb_encode(F(srgb_decode(x))) at 4097 points.
 *
 * Applied like the hue-preserving tone curve but on the smooth max / min:
 * each channel sRGB-encoded, ranked hi >= mid >= lo with t = (mid - lo) /
 * (hi - lo), hi' = hi + t^2 / 2 (mid - hi), lo' = lo + (1 - t)^2 / 2 (mid - lo)
 * through the table, the smoothing inverted at the same t, mid = lo + t (hi -
 * lo), decoded. A neutral follows the curve; a colour keeps its rank ratio.
 ***/

#define CON_TABLE_SIZE 4097
#define CON_STATS_RAW_FRACTION 32

static inline double _con_srgb_encode(const double v)
{
  return v <= 0.0031308 ? 12.92 * v : 1.055 * pow(fmax(v, 0.0), 1.0 / 2.4) - 0.055;
}

static inline double _con_srgb_decode(const double v)
{
  return v <= 0.04045 ? v / 12.92 : pow((fmax(v, 0.0) + 0.055) / 1.055, 2.4);
}

// the key from the block's mean, 0.0001 and 0.9999 quantiles (log2)
static float _con_key(const float mean, const float p0001, const float p9999)
{
  float stat = 0.18f;
  if(p0001 < p9999)
  {
    const float t = (2.0f * mean - p0001 - p9999) / (p9999 - p0001);
    stat = CLAMPS(0.18f * powf(4.0f, t), 0.18f / 16.0f, 0.18f * 16.0f);
  }
  return stat;
}

// row 2 of RGBTone2 for Contrast c (-100 .. 100) around key
static void _con_table(const float c, const float key, float table[CON_TABLE_SIZE])
{
  const double p = log(0.5) / log(key);
  const double k = 0.00095 * c, a = exp2(c / 100.0), m = 0.5;
  for(int i = 0; i < CON_TABLE_SIZE; i++)
  {
    const double s = pow(_con_srgb_decode(i / (CON_TABLE_SIZE - 1.0)), p);
    double q;
    if(c > 0.0f)
      q = s <= 0.5 ? s + k * ((4.0 * (s - 0.25)) * (4.0 * (s - 0.25)) - 1.0)
                   : s + k * (1.0 - (4.0 * (s - 0.75)) * (4.0 * (s - 0.75)));
    else
      q = s <= m ? m * s / (m * a - (a - 1.0) * s)
                 : m + (1.0 - m) * a * (s - m) / ((a - 1.0) * (s - m) + (1.0 - m));
    table[i] = (float)_con_srgb_encode(pow(fmax(q, 0.0), 1.0 / p));
  }
}

static inline float _con_lookup(const float table[CON_TABLE_SIZE], const float x)
{
  const float f = CLAMPS(x, 0.0f, 1.0f) * (CON_TABLE_SIZE - 1);
  const int i = MIN((int)f, CON_TABLE_SIZE - 2);
  return table[i] + (f - i) * (table[i + 1] - table[i]);
}

// RGBTone2 on one display-referred pixel, in place
static inline void _con_apply(float rgb[3], const float table[CON_TABLE_SIZE])
{
  float e[3];
  for(int c = 0; c < 3; c++) e[c] = (float)_con_srgb_encode(CLAMPS(rgb[c], 0.0f, 1.0f));
  // ranks, ties in channel order as a stable sort
  int hi = 0, lo = 0;
  for(int c = 1; c < 3; c++)
  {
    if(e[c] > e[hi]) hi = c;
    if(e[c] <= e[lo]) lo = c;
  }
  if(hi == lo) lo = hi == 2 ? 1 : 2;
  const int md = 3 - hi - lo;
  const float vh = e[hi], vm = e[md], vl = e[lo];
  const float span = vh - vl;
  const float t = span == 0.0f ? 0.0f : (vm - vl) / span;
  const float fhi = _con_lookup(table, vh + 0.5f * t * t * (vm - vh));
  const float flo = _con_lookup(table, vl + 0.5f * (1.0f - t) * (1.0f - t) * (vm - vl));
  const float den = t * t - t + 2.0f;
  const float nhi = CLAMPS((flo * t * t * (t - 1.0f) - (t * t * t - 2.0f * t * t + t - 2.0f) * fhi) / den, 0.0f, 1.0f);
  const float nlo = CLAMPS((flo * (t * t * t - t * t + 2.0f) - t * (t - 1.0f) * (t - 1.0f) * fhi) / den, 0.0f, 1.0f);
  e[hi] = nhi;
  e[md] = nlo + t * (nhi - nlo);
  e[lo] = nlo;
  for(int c = 0; c < 3; c++) rgb[c] = (float)_con_srgb_decode(e[c]);
}

// the block's mean, 0.0001 and 0.9999 quantiles of the stage's input (4
// channels, iw x ih, the whole image) on a proxy of long_side; the vignetting
// undone as for _tm_build. FALSE when out of memory.
static void _con_size(const size_t iw, const size_t ih, const int long_side, int *const w, int *const h)
{
  const float s = MIN((float)long_side / MAX(iw, ih), 1.0f);
  *w = MAX((int)roundf(iw * s), 1);
  *h = MAX((int)roundf(ih * s), 1);
}

// _con_stats from the proxy's planes rgb (3 x w x h, _con_size's, the input
// resampled by _tm_resample), which it frees
static gboolean _con_stats_from(float *const rgb, const int w, const int h,
                                const float *const vig_r, const float *const vig_v, const int vig_n,
                                const float flare, float *const mean, float *const p0001, float *const p9999)
{
  const size_t n = (size_t)w * h;
  float *const g0 = dt_alloc_align_float(n);
  gboolean ok = rgb && g0;
  if(ok)
  {
    const float inv = 1.0f / hypotf(0.5f * w, 0.5f * h);
    double sum = 0.0;
    DT_OMP_FOR(reduction(+ : sum) collapse(2))
    for(int y = 0; y < h; y++)
      for(int x = 0; x < w; x++)
      {
        const size_t k = (size_t)y * w + x;
        const float v = vig_n > 0
          ? _tm_vignette(vig_r, vig_v, vig_n, hypotf(x + 0.5f - 0.5f * w, y + 0.5f - 0.5f * h) * inv)
          : 1.0f;
        g0[k] = fmaxf(v * (0.30f * rgb[k] + 0.59f * rgb[n + k] + 0.11f * rgb[2 * n + k]), 0.0f);
        sum += g0[k];
      }
    // the image's epsilon at the input's scale, as the ToneMap's flare
    const float eps = flare > 0.0f ? flare : fmaxf((float)(sum / n), 1e-12f) * exp2f(-TM_FLARE_STOPS);
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++) g0[k] = log2f(g0[k] + eps);
    _tm_block_t b;
    ok = _tm_block(g0, n, eps, &b);
    if(ok)
    {
      *mean = b.mean0;
      *p0001 = b.p0001;
      *p9999 = b.p9999;
    }
  }
  dt_free_align(rgb);
  dt_free_align(g0);
  return ok;
}

static gboolean _con_stats(const float *const in, const size_t iw, const size_t ih, const int long_side,
                           const float *const vig_r, const float *const vig_v, const int vig_n,
                           const float flare, float *const mean, float *const p0001, float *const p9999)
{
  int w, h;
  _con_size(iw, ih, long_side, &w, &h);
  const size_t n = (size_t)w * h;
  float *const rgb = dt_alloc_align_float(3 * n);
  gboolean ok = rgb != NULL;
  for(int c = 0; c < 3 && ok; c++) ok = _tm_resample(in + c, iw, ih, 4, rgb + c * n, w, h);
  if(!ok)
  {
    dt_free_align(rgb);
    return FALSE;
  }
  return _con_stats_from(rgb, w, h, vig_r, vig_v, vig_n, flare, mean, p0001, p9999);
}
