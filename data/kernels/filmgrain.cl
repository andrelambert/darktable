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

// film grain (src/iop/filmgrain.c): the same steps as its process(), one
// kernel each

#include "common.h"

#define FG_LOG2_10 3.32192809f
#define FG_SUBLAYERS 4.0f
#define FG_FOG 0.1f
#define FG_NEG_DMAX 3.0f
#define FG_SLIDE_DMIN 0.2f
#define FG_SLIDE_DMAX 3.6f
#define FG_USM_GAMMA 2.2f

#define FG_COLOR_SLIDE 1
#define FG_BW_NEGATIVE 2

constant float _law_neg_d[9] = { 0.0f, 0.1f, 0.3f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 3.0f };
constant float _law_neg[9] = { 0.76f, 1.49f, 1.39f, 1.19f, 1.06f, 1.0f, 0.98f, 0.72f, 0.5f };

// a Gaussian's taps k[0..r], edges clamped: one pass per axis
kernel void
filmgrain_blur_h(read_only image2d_t in, write_only image2d_t out, global const float *k,
                 const int r, const int width, const int height)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= width || y >= height) return;
  float4 acc = k[0] * read_imagef(in, sampleri, (int2)(x, y));
  for(int t = 1; t <= r; t++)
    acc += k[t] * (read_imagef(in, sampleri, (int2)(max(x - t, 0), y))
                   + read_imagef(in, sampleri, (int2)(min(x + t, width - 1), y)));
  write_imagef(out, (int2)(x, y), acc);
}

kernel void
filmgrain_blur_v(read_only image2d_t in, write_only image2d_t out, global const float *k,
                 const int r, const int width, const int height)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= width || y >= height) return;
  float4 acc = k[0] * read_imagef(in, sampleri, (int2)(x, y));
  for(int t = 1; t <= r; t++)
    acc += k[t] * (read_imagef(in, sampleri, (int2)(x, max(y - t, 0)))
                   + read_imagef(in, sampleri, (int2)(x, min(y + t, height - 1))));
  write_imagef(out, (int2)(x, y), acc);
}

static inline uint _mix(uint h)
{
  h ^= h >> 16;
  h *= 0x7feb352dU;
  h ^= h >> 15;
  h *= 0x846ca68bU;
  h ^= h >> 16;
  return h;
}

static inline float _gauss(const int x, const int y, const uint seed)
{
  const uint h1 = _mix((uint)x * 0x8da6b343U ^ _mix((uint)y * 0xd8163841U ^ _mix(seed)));
  const uint h2 = _mix(h1 ^ 0x9e3779b9U);
  const float u1 = ((h1 >> 8) + 0.5f) * 0x1p-24f, u2 = (h2 >> 8) * 0x1p-24f;
  return sqrt(-2.0f * log(u1)) * cos(2.0f * M_PI_F * u2);
}

// white noise over the field and its kernel's margin (ww x hh, top left at
// x0, y0 of the image at this scale)
kernel void
filmgrain_noise(global float *white, const int ww, const int hh, const int x0, const int y0,
                const unsigned int seed)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= ww || j >= hh) return;
  white[(size_t)j * ww + i] = _gauss(x0 + i, y0 + j, seed);
}

// the grain kernel along x: white (w + 2r wide, hh high) to tmp (w x hh)
kernel void
filmgrain_conv_h(global const float *white, global float *tmp, global const float *k,
                 const int r, const int w, const int hh)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= hh) return;
  global const float *row = white + (size_t)j * (w + 2 * r) + i + r;
  float acc = k[0] * row[0];
  for(int t = 1; t <= r; t++) acc += k[t] * (row[-t] + row[t]);
  tmp[(size_t)j * w + i] = acc;
}

// along y, weight x the result to the field (set on the first pass)
kernel void
filmgrain_conv_v(global const float *tmp, global float *field, global const float *k,
                 const int r, const int w, const int h, const float weight, const int first)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  global const float *col = tmp + (size_t)(j + r) * w + i;
  float acc = k[0] * col[0];
  for(int t = 1; t <= r; t++) acc += k[t] * (col[-(ptrdiff_t)t * w] + col[(ptrdiff_t)t * w]);
  const size_t q = (size_t)j * w + i;
  field[q] = first ? weight * acc : field[q] + weight * acc;
}

// a field of white noise (no kernel)
kernel void
filmgrain_white(global const float *white, global float *field, const int w, const int h,
                const float weight, const int first)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t q = (size_t)j * w + i;
  field[q] = first ? weight * white[q] : field[q] + weight * white[q];
}

static inline float _law(const int film, const float D)
{
  if(film == FG_COLOR_SLIDE) return pow(fmax(D, 0.0f), 1.1f);
  if(film == FG_BW_NEGATIVE) return pow((fmax(D, 0.0f) + 0.1f) / 1.1f, 0.3f);
  if(D <= 0.0f) return _law_neg[0];
  for(int i = 1; i < 9; i++)
    if(D <= _law_neg_d[i])
    {
      const float t = (D - _law_neg_d[i - 1]) / (_law_neg_d[i] - _law_neg_d[i - 1]);
      return _law_neg[i - 1] + t * (_law_neg[i] - _law_neg[i - 1]);
    }
  return _law_neg[8];
}

static inline float _skew(const float z, const float dg, const float cells)
{
  const float u = 1.0f - exp2(-FG_LOG2_10 * dg / FG_SUBLAYERS);
  const float var = cells * u * (1.0f - u);
  const float g = var > 1e-6f ? clamp((1.0f - 2.0f * u) / sqrt(var), -1.0f, 1.0f) : 1.0f;
  return z + g / 6.0f * (z * z - 1.0f);
}

static inline float _grain(const float v, const float z, const int film, const float sigma,
                           const float cells, const float range, const float k, const float centre)
{
  if(!(v > 0.0f)) return v;
  if(film == FG_COLOR_SLIDE)
  {
    const float D = clamp(-log10(v), 0.0f, FG_SLIDE_DMAX - FG_SLIDE_DMIN) + FG_SLIDE_DMIN;
    const float dd = sigma * _law(film, D) * _skew(z, D, cells);
    return v * exp2(-FG_LOG2_10 * dd);
  }
  const float dp = clamp(-log10(v), 1e-3f * range, 0.995f * range);
  const float dnet = clamp(centre + log(range / dp - 1.0f) / k, 0.0f, FG_NEG_DMAX);
  const float dn = dnet + sigma * _law(film, dnet) * _skew(z, dnet + FG_FOG, cells);
  const float dp2 = range / (1.0f + exp(k * (dn - centre)));
  const float dp0 = range / (1.0f + exp(k * (dnet - centre)));
  return v * exp2(FG_LOG2_10 * (dp0 - dp2));
}

// a colour film: each channel through its layer, with the common field
// (weight a) and the layer's own (weight b)
kernel void
filmgrain_color(read_only image2d_t in, write_only image2d_t out, const int w, const int h,
                global const float *common, global const float *own0, global const float *own1,
                global const float *own2, const int use_common, const int use_own,
                const float a, const float b, const float4 sigma, const float4 cells,
                const int film, const float range, const float k, const float centre)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t q = (size_t)j * w + i;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  const float c = use_common ? a * common[q] : 0.0f;
  const float z0 = c + (use_own ? b * own0[q] : 0.0f);
  const float z1 = c + (use_own ? b * own1[q] : 0.0f);
  const float z2 = c + (use_own ? b * own2[q] : 0.0f);
  const float4 o = (float4)(_grain(px.x, z0, film, sigma.x, cells.x, range, k, centre),
                            _grain(px.y, z1, film, sigma.y, cells.y, range, k, centre),
                            _grain(px.z, z2, film, sigma.z, cells.z, range, k, centre), px.w);
  write_imagef(out, (int2)(i, j), o);
}

// black and white: the luminance through the film, the channels scaled with it
kernel void
filmgrain_mono(read_only image2d_t in, write_only image2d_t out, const int w, const int h,
               global const float *z, const float4 lum, const float sigma, const float cells,
               const int film, const float range, const float k, const float centre)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  const float y = lum.x * px.x + lum.y * px.y + lum.z * px.z;
  const float ratio = y > 0.0f ? _grain(y, z[(size_t)j * w + i], film, sigma, cells, range, k, centre) / y
                               : 1.0f;
  write_imagef(out, (int2)(i, j), (float4)(px.x * ratio, px.y * ratio, px.z * ratio, px.w));
}

// the lab sharpening's display encoding
kernel void
filmgrain_encode(read_only image2d_t in, write_only image2d_t out, const int w, const int h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  write_imagef(out, (int2)(i, j), pow(fmax(px, 0.0f), 1.0f / FG_USM_GAMMA));
}

// the unsharp mask, written to roi_out (w x h, at ox, oy of the inputs)
kernel void
filmgrain_usm(read_only image2d_t enc, read_only image2d_t soft, read_only image2d_t orig,
              write_only image2d_t out, const int w, const int h, const int ox, const int oy,
              const float amount)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const int2 q = (int2)(i + ox, j + oy);
  const float4 e = read_imagef(enc, sampleri, q);
  const float4 s = read_imagef(soft, sampleri, q);
  float4 o = pow(fmax(e + amount * (e - s), 0.0f), FG_USM_GAMMA);
  o.w = read_imagef(orig, sampleri, q).w;
  write_imagef(out, (int2)(i, j), o);
}
