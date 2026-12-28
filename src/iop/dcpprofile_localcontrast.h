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
 * Camera Raw's LocalContrast stage (negative Clarity), for dcpprofile.c's
 * "cr" engine. It runs after the Exposure stage, on its 0..1 output.
 *
 * The composite is transcribed from the fused shader's fHasLocalContrast
 * block (basictones-reference/codex/private/shaders/050e9390...asm; Python
 * twin tools/localcontrast_check.py):
 *
 *   Y = 0.25 R + 0.50 G + 0.25 B, M = the mask at the pixel (bilinear)
 *   n(v) = (sqrt(v + 1/256) - 1/16) / 0.939451       n(0) = 0, n(1) = 1
 *   a = min(1 + clarity / 200, 1), k = a ((1 + a) / 2)^2 - 1
 *   w = (1 - (2 n(Y) - 1)^4)^4
 *   n' = max(n(Y) + w k (n(Y) - n(M)), 0)
 *   RGB * min(n^-1(min(n', 1)) / max(Y, 1.5e-5), 2), clipped to 1
 *
 * The mask, traced (codex note 21, tools/localcontrast_ref.py, rms 1.3e-5
 * against the captured one): a fixed LC_MASK_LONG_SIDE image of the frame,
 *   n() per channel, the DNG bicubic (A = -0.5) to the mask size, n^-1,
 *   Y, then a separable Gaussian exp(-(x / 5.12)^2) in mask pixels as
 *   Camera Raw's integer weights (radius 14, edges replicated), in 0..1;
 * sampled at u = clamp(x / W, 0, 1) (w - 1), likewise v.
 ***/

#define LC_MASK_LONG_SIDE 256
#define LC_BLUR_RADIUS 14
#define LC_E0 (1.0f / 256.0f)
#define LC_E1 (1.0f / 16.0f)
#define LC_ENC 0.939451f

// the blur's weights out of 16384, centre first (localcontrast_ref.blur_weights)
static const int _lc_blur_weights[LC_BLUR_RADIUS + 1]
  = { 1800, 1733, 1546, 1279, 981, 698, 460, 281, 159, 84, 41, 18, 8, 3, 1 };

static inline float _lc_enc(const float v)
{
  return (sqrtf(fmaxf(v, 0.0f) + LC_E0) - LC_E1) / LC_ENC;
}

static inline float _lc_dec(const float n)
{
  const float t = n * LC_ENC + LC_E1;
  return t * t - LC_E0;
}

static void _lc_size(const size_t iw, const size_t ih, int *const w, int *const h)
{
  *w = iw >= ih ? LC_MASK_LONG_SIDE : MAX((int)roundf((float)iw * LC_MASK_LONG_SIDE / ih), 1);
  *h = iw >= ih ? MAX((int)roundf((float)ih * LC_MASK_LONG_SIDE / iw), 1) : LC_MASK_LONG_SIDE;
}

// the mask (allocated here, w x h) from the proxy's planes rgb (3 x w x h,
// _lc_size's: the encoded image resampled by the bicubic), which it frees
static float *_lc_build_from(float *const rgb, const int w, const int h, int *const pw, int *const ph)
{
  const size_t m = (size_t)w * h;
  float *const y = dt_alloc_align_float(m);
  float *const tmp = dt_alloc_align_float(m);
  gboolean ok = rgb && y && tmp;
  float *mask = NULL;
  if(ok)
  {
    DT_OMP_FOR()
    for(size_t k = 0; k < m; k++)
    {
      float v[3];
      for(int c = 0; c < 3; c++) v[c] = _lc_dec(CLAMPS(rgb[c * m + k], 0.0f, 1.0f));
      y[k] = 0.25f * v[0] + 0.5f * v[1] + 0.25f * v[2];
    }
    // the blur, rows then columns, edges replicated
    DT_OMP_FOR(shared(_lc_blur_weights))
    for(int j = 0; j < h; j++)
      for(int i = 0; i < w; i++)
      {
        float acc = _lc_blur_weights[0] * y[(size_t)j * w + i];
        for(int t = 1; t <= LC_BLUR_RADIUS; t++)
          acc += _lc_blur_weights[t] * (y[(size_t)j * w + MAX(i - t, 0)] + y[(size_t)j * w + MIN(i + t, w - 1)]);
        tmp[(size_t)j * w + i] = acc / 16384.0f;
      }
    DT_OMP_FOR(shared(_lc_blur_weights))
    for(int j = 0; j < h; j++)
      for(int i = 0; i < w; i++)
      {
        float acc = _lc_blur_weights[0] * tmp[(size_t)j * w + i];
        for(int t = 1; t <= LC_BLUR_RADIUS; t++)
          acc += _lc_blur_weights[t] * (tmp[(size_t)MAX(j - t, 0) * w + i] + tmp[(size_t)MIN(j + t, h - 1) * w + i]);
        y[(size_t)j * w + i] = CLAMPS(acc / 16384.0f, 0.0f, 1.0f);
      }
    mask = y;
    *pw = w;
    *ph = h;
  }
  else
    dt_free_align(y);
  dt_free_align(rgb);
  dt_free_align(tmp);
  return mask;
}

// the mask from the whole image (4 channels, iw x ih); allocated here (pw x ph)
static float *_lc_build(const float *const in, const size_t iw, const size_t ih, int *const pw, int *const ph)
{
  const size_t n = iw * ih;
  int w, h;
  _lc_size(iw, ih, &w, &h);
  const size_t m = (size_t)w * h;
  float *const enc = dt_alloc_align_float(n);
  float *const rgb = dt_alloc_align_float(3 * m);
  gboolean ok = enc && rgb;
  for(int c = 0; c < 3 && ok; c++)
  {
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++) enc[k] = _lc_enc(CLAMPS(in[4 * k + c], 0.0f, 1.0f));
    ok = _tm_resample_k(enc, iw, ih, 1, rgb + c * m, w, h, TRUE);
  }
  dt_free_align(enc);
  if(!ok)
  {
    dt_free_align(rgb);
    return NULL;
  }
  return _lc_build_from(rgb, w, h, pw, ph);
}

// the mask at pixel (x, y) of a full_w x full_h image, as the composite samples it
static inline float _lc_mask_at(const float *const mask, const int pw, const int ph,
                                const float full_w, const float full_h, const float x, const float y)
{
  const float mx = CLAMPS(x / full_w, 0.0f, 1.0f) * (pw - 1), my = CLAMPS(y / full_h, 0.0f, 1.0f) * (ph - 1);
  const int x0 = MIN((int)mx, pw - 1), y0 = MIN((int)my, ph - 1);
  const int x1 = MIN(x0 + 1, pw - 1), y1 = MIN(y0 + 1, ph - 1);
  const float fx = mx - x0, fy = my - y0;
  const float top = mask[y0 * pw + x0] + fx * (mask[y0 * pw + x1] - mask[y0 * pw + x0]);
  const float bot = mask[y1 * pw + x0] + fx * (mask[y1 * pw + x1] - mask[y1 * pw + x0]);
  return top + fy * (bot - top);
}

// one pixel of the composite; clarity in -0.5..0 (Lightroom's / 200)
static inline void _lc_pixel(float rgb[3], const float m, const float clarity)
{
  const float a = fminf(1.0f + clarity, 1.0f);
  if(a >= 1.0f) return;
  float x[3];
  for(int c = 0; c < 3; c++) x[c] = CLAMPS(rgb[c], 0.0f, 1.0f);
  const float y = 0.25f * x[0] + 0.5f * x[1] + 0.25f * x[2];
  const float k = a * (0.5f * a + 0.5f) * (0.5f * a + 0.5f) - 1.0f;
  const float ny = _lc_enc(y), nm = _lc_enc(m);
  const float t = 2.0f * ny - 1.0f, t2 = t * t;
  const float w1 = 1.0f - t2 * t2, w2 = w1 * w1;
  const float out = fmaxf(ny + w2 * w2 * k * (ny - nm), 0.0f);
  const float ratio = fminf(_lc_dec(fminf(out, 1.0f)) / fmaxf(y, 1.5e-5f), 2.0f);
  for(int c = 0; c < 3; c++) rgb[c] = fminf(x[c] * ratio, 1.0f);
}
