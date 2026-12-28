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

// film optics (src/iop/filmoptics.c): the full-size steps of its process();
// the glow and the veil's pyramid stay on the host, on the proxy

#include "common.h"

// filmoptics.c's
#define FO_CLIP_LO 0.92f
#define FO_CLIP_HI 0.94f

// how far a pixel is into the sensor's clipping (0..1): its brightest raw
// camera channel (rows r0..r2 of working RGB -> raw, filmoptics.c _clip_init)
static inline float _clipped(const float4 px, const float4 r0, const float4 r1, const float4 r2)
{
  const float4 q = (float4)(px.x, px.y, px.z, 0.0f);
  const float m = fmax(dot(r0, q), fmax(dot(r1, q), dot(r2, q)));
  const float t = clamp((m - FO_CLIP_LO) / (FO_CLIP_HI - FO_CLIP_LO), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// the light the lens and the film see: e with the clipped light of in boosted
kernel void
filmoptics_source(read_only image2d_t in, read_only image2d_t e, write_only image2d_t out,
                  const int w, const int h, const float gain, const float4 r0, const float4 r1,
                  const float4 r2)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float s = 1.0f + gain * _clipped(read_imagef(in, sampleri, (int2)(i, j)), r0, r1, r2);
  write_imagef(out, (int2)(i, j), read_imagef(e, sampleri, (int2)(i, j)) * s);
}

// area means along x: in (w x h) to tmp (ow x h)
kernel void
filmoptics_box_h(read_only image2d_t in, global float4 *tmp, const int w, const int h, const int ow)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= ow || j >= h) return;
  const float rx = (float)w / ow;
  const float a = i * rx, b = (i + 1) * rx;
  float4 acc = 0.0f;
  for(int x = (int)a; x < min((int)ceil(b), w); x++)
  {
    const float wt = fmin(b, x + 1.0f) - fmax(a, (float)x);
    acc += wt * read_imagef(in, sampleri, (int2)(x, j));
  }
  tmp[(size_t)j * ow + i] = acc / rx;
}

// and along y: tmp (ow x h) to out (ow x oh)
kernel void
filmoptics_box_v(global const float4 *tmp, global float4 *out, const int ow, const int h, const int oh)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= ow || j >= oh) return;
  const float ry = (float)h / oh;
  const float a = j * ry, b = (j + 1) * ry;
  float4 acc = 0.0f;
  for(int y = (int)a; y < min((int)ceil(b), h); y++)
  {
    const float wt = fmin(b, y + 1.0f) - fmax(a, (float)y);
    acc += wt * tmp[(size_t)y * ow + i];
  }
  out[(size_t)j * ow + i] = acc / ry;
}

// the aperture halo's Gaussian, a kernel per channel (k: r + 1 taps of 4),
// edges clamped, one pass per axis
kernel void
filmoptics_halo_h(read_only image2d_t in, write_only image2d_t out, global const float4 *k,
                  const int r, const int w, const int h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  float4 acc = k[0] * read_imagef(in, sampleri, (int2)(i, j));
  for(int t = 1; t <= r; t++)
    acc += k[t] * (read_imagef(in, sampleri, (int2)(max(i - t, 0), j))
                   + read_imagef(in, sampleri, (int2)(min(i + t, w - 1), j)));
  write_imagef(out, (int2)(i, j), acc);
}

// one channel of a 4-channel image as a plane, and three planes back
kernel void
filmoptics_plane(read_only image2d_t in, write_only image2d_t out, const int w, const int h, const int c)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  write_imagef(out, (int2)(i, j), (float4)(c == 0 ? px.x : c == 1 ? px.y : px.z, 0.0f, 0.0f, 0.0f));
}

kernel void
filmoptics_merge(read_only image2d_t r, read_only image2d_t g, read_only image2d_t b,
                 write_only image2d_t out, const int w, const int h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const int2 q = (int2)(i, j);
  write_imagef(out, q, (float4)(read_imagef(r, sampleri, q).x, read_imagef(g, sampleri, q).x,
                                read_imagef(b, sampleri, q).x, 0.0f));
}

// the lens: E + keep [f_c K * S + v M(S) - (f_c + v) E] from the proxy wide
// (ww x wh, its first pixel at x0, y0 and its pitch dx, dy, fractions of
// the frame fw x fh), then the aperture halo's share of halo - E, the halo
// the vertical pass (taps k, radius r) of its horizontal one, hx
kernel void
filmoptics_lensed(read_only image2d_t in, global const float4 *wide, read_only image2d_t hx,
                  global const float4 *k, write_only image2d_t out, const int iw, const int ih,
                  const int use_wide, const int ww, const int wh, const float x0, const float y0,
                  const float dx, const float dy, const int rx, const int ry, const float fw,
                  const float fh, const float4 f, const float v, const float share, const int r,
                  const float gain, const float4 r0, const float4 r1, const float4 r2)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= iw || j >= ih) return;
  const float4 e = read_imagef(in, sampleri, (int2)(i, j));
  // the light a pixel receives over its own boost: a flat field stays as it is
  const float cv = _clipped(e, r0, r1, r2);
  const float keep = 1.0f - cv, inv = 1.0f / (1.0f + gain * cv);
  float4 wv = 0.0f;
  if(use_wide)
  {
    const float u = (rx + i + 0.5f) / fw, vv = (ry + j + 0.5f) / fh;
    const float fx = clamp((u - x0) / dx - 0.5f, 0.0f, (float)(ww - 1));
    const float fy = clamp((vv - y0) / dy - 0.5f, 0.0f, (float)(wh - 1));
    const int xa = (int)fx, xb = min(xa + 1, ww - 1), ya = (int)fy, yb = min(ya + 1, wh - 1);
    const float tx = fx - xa, ty = fy - ya;
    const float4 a = wide[(size_t)ya * ww + xa], b = wide[(size_t)ya * ww + xb];
    const float4 c = wide[(size_t)yb * ww + xa], d = wide[(size_t)yb * ww + xb];
    wv = (1.0f - ty) * ((1.0f - tx) * a + tx * b) + ty * ((1.0f - tx) * c + tx * d);
  }
  float4 o = e + keep * (wv * inv - (f + v) * e);
  if(share > 0.0f)
  {
    float4 acc = k[0] * read_imagef(hx, sampleri, (int2)(i, j));
    for(int t = 1; t <= r; t++)
      acc += k[t] * (read_imagef(hx, sampleri, (int2)(i, max(j - t, 0)))
                     + read_imagef(hx, sampleri, (int2)(i, min(j + t, ih - 1))));
    o += share * keep * (acc * inv - e);
  }
  o.w = e.w;
  write_imagef(out, (int2)(i, j), o);
}

// halation, one channel at a time: the light the film would have seen
// (e with the clipped light of in boosted) as a plane
kernel void
filmoptics_source_plane(read_only image2d_t in, read_only image2d_t e, write_only image2d_t out,
                        const int w, const int h, const float gain, const int c, const float4 r0,
                        const float4 r1, const float4 r2)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float s = 1.0f + gain * _clipped(read_imagef(in, sampleri, (int2)(i, j)), r0, r1, r2);
  const float4 px = read_imagef(e, sampleri, (int2)(i, j));
  write_imagef(out, (int2)(i, j), (float4)((c == 0 ? px.x : c == 1 ? px.y : px.z) * s, 0.0f, 0.0f, 0.0f));
}

// the bounces' sum, channel c of halo (+)= weight x the blurred plane
kernel void
filmoptics_accum(global float *halo, read_only image2d_t blurred, const int w, const int h,
                 const float weight, const int first, const int c)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t q = 4 * ((size_t)j * w + i) + c;
  const float b = weight * read_imagef(blurred, sampleri, (int2)(i, j)).x;
  halo[q] = first ? b : halo[q] + b;
}

// halation through the base (weak or no anti-halation layer, filmoptics.c
// _ring_halo): the source's f x f blocks' means
kernel void
filmoptics_ring_shrink(read_only image2d_t in, global float4 *out, const int iw, const int ih,
                       const int pw, const int ph, const int f)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= pw || j >= ph) return;
  const int x1 = min((i + 1) * f, iw), y1 = min((j + 1) * f, ih);
  float4 acc = (float4)0.0f;
  for(int y = j * f; y < y1; y++)
    for(int x = i * f; x < x1; x++) acc += read_imagef(in, sampleri, (int2)(x, y));
  out[(size_t)j * pw + i] = acc / (float)((x1 - i * f) * (y1 - j * f));
}

// the taps { dx, dy, weight, 0 } on a proxy, edges clamped
kernel void
filmoptics_ring_gather(global const float4 *in, global float4 *out, const int pw, const int ph,
                       global const float4 *taps, const int n)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= pw || j >= ph) return;
  float4 acc = (float4)0.0f;
  for(int k = 0; k < n; k++)
  {
    const float4 t = taps[k];
    const int x = clamp(i + (int)t.x, 0, pw - 1), y = clamp(j + (int)t.y, 0, ph - 1);
    acc += t.z * in[(size_t)y * pw + x];
  }
  out[(size_t)j * pw + i] = acc;
}

// halo (+)= the proxy back at the roi's size, bilinear
kernel void
filmoptics_ring_add(global float4 *halo, global const float4 *in, const int iw, const int ih,
                    const int pw, const int ph, const int f, const int first, const float weight)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= iw || j >= ih) return;
  const float x = clamp((i + 0.5f) / f - 0.5f, 0.0f, pw - 1.0f);
  const float y = clamp((j + 0.5f) / f - 0.5f, 0.0f, ph - 1.0f);
  const int x0 = min((int)x, pw - 1), y0 = min((int)y, ph - 1);
  const int x1 = min(x0 + 1, pw - 1), y1 = min(y0 + 1, ph - 1);
  const float tx = x - x0, ty = y - y0;
  const float4 v = weight * ((1.0f - ty) * ((1.0f - tx) * in[(size_t)y0 * pw + x0] + tx * in[(size_t)y0 * pw + x1])
                             + ty * ((1.0f - tx) * in[(size_t)y1 * pw + x0] + tx * in[(size_t)y1 * pw + x1]));
  const size_t q = (size_t)j * iw + i;
  halo[q] = first ? v : halo[q] + v;
}

// halation, [E + a_c halo] / (1 + a_c) with the clipped pixels kept, to
// roi_out (w x h, at ox, oy of the inputs); channels without a leak have no
// halo; the alpha is the input's
kernel void
filmoptics_final(read_only image2d_t in, read_only image2d_t e, global const float4 *halo,
                 write_only image2d_t out, const int w, const int h, const int ox, const int oy,
                 const int iw, const float4 a, const float gain, const float4 r0, const float4 r1,
                 const float4 r2)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const int2 q = (int2)(i + ox, j + oy);
  const float4 px = read_imagef(in, sampleri, q);
  const float cv = _clipped(px, r0, r1, r2);
  const float keep = 1.0f - cv;
  const float4 hv = (a.x > 0.0f || a.y > 0.0f || a.z > 0.0f) ? halo[(size_t)q.y * iw + q.x] : (float4)0.0f;
  const float4 hl = (float4)(a.x > 0.0f ? hv.x : 0.0f, a.y > 0.0f ? hv.y : 0.0f, a.z > 0.0f ? hv.z : 0.0f, 0.0f)
                    / (1.0f + gain * cv);
  float4 o = (read_imagef(e, sampleri, q) + keep * a * hl) / (1.0f + keep * a);
  o.w = px.w;
  write_imagef(out, (int2)(i, j), o);
}
