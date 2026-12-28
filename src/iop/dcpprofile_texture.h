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
 * Lightroom's Texture, for dcpprofile.c: Camera Raw's own GPU chain between
 * Exposure / Saturation and the LookTable, before LocalContrast (negative
 * Clarity). Transcribed from a running Lightroom (basictones-reference/codex
 * note 23 section 3, tools/texture_ref.py: every stage of a dumped tile
 * within 2.2e-7). Needs dcpprofile_tonemap.h.
 *
 *   RGB pinned to [0, 1], each channel through a perceptual encoding (a
 *     rational P5 / P3 below 1, ENC_*), Y = 0.25 R' + 0.75 G',
 *     C1 = (Y - R') / 2 + 1/2, C2 = (Y - B') / 2 + 1/2
 *   a x1/2 proxy (the resampler's 8 taps, dng_resample_gaussian here)
 *   a guided filter of (Y, C1, C2) guided by Y: over a (2r + 1)^2 box,
 *     a_c = cov(Y, p_c) / (var(Y) + 1/320), b_c = mean(p_c) - a_c mean(Y),
 *     then the box mean of a and b, back to the render (4 taps)
 *   base_c = clamp(a_c Y + b_c, 0, 1); the image and the base back to encoded
 *     RGB, out' = base' + w (orig' - base'), decoded (degree 8, clipped)
 *   w = 1 - 2 g (1 - 0.4), g = sign(u) (1 - 2^-|u|), u = -k Texture / 100,
 *     k 1.25 below 0, 1.6 above (w 0.929 at -7, 0.578 at -50, 1.511 at +50)
 * The radius is 16 raw pixels for either sign, whatever the render scale, on
 * the x1/2 proxy (radius 4 there at the half-size develop view, 8 at 1:1;
 * captured at render scales 1/16 .. 1/2, note 23 section 3.3: the 8 px once
 * read for Texture > 0 was a 1/4-scale frame); no image statistic, so nothing
 * to share with the preview pipe.
 * Camera Raw renders at power-of-two scales (its Develop view at Fit: 1/2),
 * so the proxy here is built at the power of two at or above the render's
 * scale, whatever the render's: the boxes keep Camera Raw's integer radii at
 * any zoom (a high-quality export renders at 1 anyway).
 * Not Lightroom's: the tabled 8 / 4-tap resamplers (the Gaussian ones here;
 * the stage's detail within 1.4 % of a dumped tile), the proxy rule at other
 * scales than 1 and 1/2 (kept), the box apron at the image's border (edge
 * replicated here). Open: positive Texture scores worse than none against the
 * exports (dE00 1.16 against 0.90 at +50, tone unchanged), probably the chroma
 * noise Lightroom's default colour noise reduction removes before Texture.
 ***/

#define TEX_EPS (1.0f / 320.0f)
#define TEX_SCALE 0.4f
#define TEX_RADIUS 16.0f   // raw pixels

static inline float _tex_encode(const float x)
{
  const float v = fmaxf(x, 0.0f);
  if(v > 1.0f) return 0.212745f * v + 0.787255f;
  const float num = (((((-254.649307f * v + 1163.065186f) * v + 5989.896973f) * v + 1033.529297f) * v
                      + 21.488216f) * v + 0.000002f);
  const float den = ((5938.120117f * v + 1917.611084f) * v + 97.229477f) * v + 1.0f;
  return num / den;
}

static inline float _tex_decode(const float y)
{
  const float v = fmaxf(y, 0.0f);
  const float p = (((((((0.388861f * v - 0.582884f) * v + 0.724054f) * v - 0.094304f) * v + 0.253228f) * v
                     + 0.157056f) * v + 0.107446f) * v + 0.046513f) * v;
  return CLAMPS(p, 0.0f, 1.0f);
}

static inline float _tex_gain(const float texture)
{
  const float t = texture / 100.0f;
  const float u = -(t > 0.0f ? 1.6f : 1.25f) * t;
  const float g = copysignf(1.0f - exp2f(-fabsf(u)), u);
  return 1.0f - 2.0f * g * (1.0f - TEX_SCALE);
}

// Camera Raw's render scale for a render at scale (of the raw): a power of two
static inline float _tex_cr_scale(const float scale)
{
  return fminf(exp2f(ceilf(log2f(fmaxf(scale, 1e-3f)) - 1e-4f)), 1.0f);
}

// the proxy factor and the box radius there, at Camera Raw's render scale
// for a render at scale (of the raw)
static inline void _tex_geometry(const float texture, const float scale, int *const proxy, int *const radius)
{
  const float r = TEX_RADIUS * _tex_cr_scale(scale);
  *proxy = r > 2.0f ? 2 : 1;
  *radius = MAX((int)roundf(r / *proxy), 1);
}

// box mean of `planes` interleaved planes (w x h), radius r, edge replicated
static void _tex_box(const float *const in, float *const out, float *const tmp,
                     const int w, const int h, const int planes, const int r)
{
  const float norm = 1.0f / (2 * r + 1);
  DT_OMP_FOR()
  for(int y = 0; y < h; y++)
    for(int c = 0; c < planes; c++)
    {
      const float *const row = in + (size_t)y * w * planes + c;
      double acc = 0.0;
      for(int d = -r; d <= r; d++) acc += row[(size_t)CLAMPS(d, 0, w - 1) * planes];
      for(int x = 0; x < w; x++)
      {
        tmp[((size_t)y * w + x) * planes + c] = (float)acc * norm;
        acc += row[(size_t)MIN(x + r + 1, w - 1) * planes] - row[(size_t)MAX(x - r, 0) * planes];
      }
    }
  DT_OMP_FOR()
  for(int x = 0; x < w; x++)
    for(int c = 0; c < planes; c++)
    {
      const float *const col = tmp + (size_t)x * planes + c;
      const size_t stride = (size_t)w * planes;
      double acc = 0.0;
      for(int d = -r; d <= r; d++) acc += col[CLAMPS(d, 0, h - 1) * stride];
      for(int y = 0; y < h; y++)
      {
        out[((size_t)y * w + x) * planes + c] = (float)acc * norm;
        acc += col[MIN(y + r + 1, h - 1) * stride] - col[MAX(y - r, 0) * stride];
      }
    }
}

// Texture on buf (4 channels, iw x ih, the exposure stage's output, 1.0 =
// white) in place, for a render at scale. FALSE when out of memory, before
// any change.
static gboolean _tex_apply(float *const restrict buf, const size_t iw, const size_t ih,
                           const float scale, const float texture)
{
  int proxy, r;
  _tex_geometry(texture, scale, &proxy, &r);
  // the proxy at Camera Raw's resolution: its render scale over the proxy factor
  const float f = _tex_cr_scale(scale) / (scale * proxy);
  const int pw = MAX((int)ceilf(iw * f - 1e-3f), 1), ph = MAX((int)ceilf(ih * f - 1e-3f), 1);
  const gboolean resampled = pw != (int)iw || ph != (int)ih;
  const size_t pn = (size_t)pw * ph;
  float *const sums = dt_alloc_align_float(6 * pn);  // Y, C1, C2, YY, YC1, YC2, then a, b
  float *const tmp = dt_alloc_align_float(6 * pn);
  float *const plane = dt_alloc_align_float(pn);
  if(!sums || !tmp || !plane)
  {
    dt_free_align(tmp);
    dt_free_align(plane);
    return FALSE;
  }
  const size_t n = iw * ih;

  // the encoded YCC, in place of the RGB
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
  {
    float *const px = buf + 4 * k;
    const float er = _tex_encode(CLAMPS(px[0], 0.0f, 1.0f));
    const float eg = _tex_encode(CLAMPS(px[1], 0.0f, 1.0f));
    const float eb = _tex_encode(CLAMPS(px[2], 0.0f, 1.0f));
    const float y = 0.25f * er + 0.75f * eg;
    px[0] = y;
    px[1] = 0.5f * (y - er) + 0.5f;
    px[2] = 0.5f * (y - eb) + 0.5f;
  }

  // the proxy, then the products for the guided filter
  gboolean ok = TRUE;
  for(int c = 0; c < 3 && ok; c++)
  {
    if(resampled)
      ok = _tm_resample(buf + c, iw, ih, 4, plane, pw, ph);
    else
      for(size_t k = 0; k < pn; k++) plane[k] = buf[4 * k + c];
    for(size_t k = 0; ok && k < pn; k++) sums[6 * k + c] = plane[k];
  }
  if(ok)
  {
    DT_OMP_FOR()
    for(size_t k = 0; k < pn; k++)
      for(int c = 0; c < 3; c++) sums[6 * k + 3 + c] = sums[6 * k] * sums[6 * k + c];
    _tex_box(sums, sums, tmp, pw, ph, 6, r);
    // a_c, b_c (a in ycc, b in sums' first three), then their box means
    DT_OMP_FOR()
    for(size_t k = 0; k < pn; k++)
    {
      float *const s = sums + 6 * k;
      const float my = s[0], var = s[3] - my * my;
      float a[3], b[3];
      for(int c = 0; c < 3; c++)
      {
        a[c] = (s[3 + c] - my * s[c]) / (var + TEX_EPS);
        b[c] = s[c] - a[c] * my;
      }
      for(int c = 0; c < 3; c++)
      {
        s[c] = a[c];
        s[3 + c] = b[c];
      }
    }
    _tex_box(sums, sums, tmp, pw, ph, 6, r);
  }
  dt_free_align(tmp);
  dt_free_align(plane);
  if(!ok)
  {
    dt_free_align(sums);
    return FALSE;
  }

  // back to the render, the composite, decoded
  const float w = _tex_gain(texture);
  _tm_kernel_t kx = { 0 }, ky = { 0 };
  const gboolean up = resampled;
  if(up && (!_tm_kernel(pw, iw, FALSE, &kx) || !_tm_kernel(ph, ih, FALSE, &ky)))
  {
    _tm_kernel_free(&kx);
    _tm_kernel_free(&ky);
    dt_free_align(sums);
    return FALSE;
  }
  DT_OMP_FOR(collapse(2))
  for(size_t j = 0; j < ih; j++)
    for(size_t i = 0; i < iw; i++)
    {
      float ab[6] = { 0.0f };
      if(up)
      {
        for(int ty = 0; ty < ky.taps; ty++)
        {
          const float wy = ky.weight[j * ky.taps + ty];
          const float *const row = sums + (size_t)ky.index[j * ky.taps + ty] * pw * 6;
          for(int tx = 0; tx < kx.taps; tx++)
          {
            const float wt = wy * kx.weight[i * kx.taps + tx];
            const float *const s = row + (size_t)kx.index[i * kx.taps + tx] * 6;
            for(int c = 0; c < 6; c++) ab[c] += wt * s[c];
          }
        }
      }
      else
        for(int c = 0; c < 6; c++) ab[c] = sums[6 * (j * iw + i) + c];
      float *const px = buf + 4 * (j * iw + i);
      const float y = px[0];
      float q[3];
      for(int c = 0; c < 3; c++) q[c] = CLAMPS(ab[c] * y + ab[3 + c], 0.0f, 1.0f);
      // YCC -> encoded RGB, for the image and the base
      const float o_r = y - (2.0f * px[1] - 1.0f), o_b = y - (2.0f * px[2] - 1.0f);
      const float o_g = (y - 0.25f * o_r) * 1.33333f;
      const float br = q[0] - (2.0f * q[1] - 1.0f), bb = q[0] - (2.0f * q[2] - 1.0f);
      const float bg = (q[0] - 0.25f * br) * 1.33333f;
      px[0] = _tex_decode(br + w * (o_r - br));
      px[1] = _tex_decode(bg + w * (o_g - bg));
      px[2] = _tex_decode(bb + w * (o_b - bb));
    }
  _tm_kernel_free(&kx);
  _tm_kernel_free(&ky);
  dt_free_align(sums);
  return TRUE;
}
