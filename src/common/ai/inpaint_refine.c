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

#include "common/ai/inpaint_refine.h"
#include "common/darktable.h"
#include "common/math.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

// --- resampling ---

void dt_inpaint_shrink(const float *in,
                       const int w,
                       const int h,
                       const int ch,
                       float *out,
                       const int tw,
                       const int th)
{
  const float sx = (float)w / tw, sy = (float)h / th;
  DT_OMP_FOR()
  for(int y = 0; y < th; y++)
  {
    const float y0 = y * sy, y1 = (y + 1) * sy;
    for(int x = 0; x < tw; x++)
    {
      const float x0 = x * sx, x1 = (x + 1) * sx;
      float acc[4] = { 0.0f };
      float wsum = 0.0f;
      for(int j = (int)y0; j < h && j < y1; j++)
      {
        const float wy = fminf(y1, j + 1.0f) - fmaxf(y0, (float)j);
        for(int i = (int)x0; i < w && i < x1; i++)
        {
          const float wgt = wy * (fminf(x1, i + 1.0f) - fmaxf(x0, (float)i));
          const float *p = in + ch * ((size_t)j * w + i);
          for(int c = 0; c < ch; c++) acc[c] += wgt * p[c];
          wsum += wgt;
        }
      }
      float *o = out + ch * ((size_t)y * tw + x);
      for(int c = 0; c < ch; c++) o[c] = wsum > 0.0f ? acc[c] / wsum : 0.0f;
    }
  }
}

static inline float _cubic(const float t, const float a, const float b, const float c, const float d)
{
  // Catmull-Rom through b and c
  return b + 0.5f * t * (c - a + t * (2.0f * a - 5.0f * b + 4.0f * c - d
                                      + t * (3.0f * (b - c) + d - a)));
}

void dt_inpaint_enlarge(const float *in,
                        const int w,
                        const int h,
                        float *out,
                        const int tw,
                        const int th,
                        const gboolean signed_values)
{
  const float sx = (float)w / tw, sy = (float)h / th;
  DT_OMP_FOR()
  for(int y = 0; y < th; y++)
  {
    const float fy = (y + 0.5f) * sy - 0.5f;
    const int iy = (int)floorf(fy);
    const float ty = fy - iy;
    int rows[4];
    for(int k = 0; k < 4; k++) rows[k] = CLAMP(iy - 1 + k, 0, h - 1);
    for(int x = 0; x < tw; x++)
    {
      const float fx = (x + 0.5f) * sx - 0.5f;
      const int ix = (int)floorf(fx);
      const float tx = fx - ix;
      int cols[4];
      for(int k = 0; k < 4; k++) cols[k] = CLAMP(ix - 1 + k, 0, w - 1);
      float *o = out + 3 * ((size_t)y * tw + x);
      for(int c = 0; c < 3; c++)
      {
        float r[4];
        for(int k = 0; k < 4; k++)
        {
          const float *row = in + 3 * (size_t)rows[k] * w;
          r[k] = _cubic(tx, row[3 * cols[0] + c], row[3 * cols[1] + c],
                        row[3 * cols[2] + c], row[3 * cols[3] + c]);
        }
        const float v = _cubic(ty, r[0], r[1], r[2], r[3]);
        o[c] = signed_values ? v : CLIP(v);
      }
    }
  }
}

void dt_inpaint_box_mean(float *m, const int w, const int h, const int r, float *buf)
{
  DT_OMP_FOR()
  for(int y = 0; y < h; y++)
  {
    const float *row = m + (size_t)y * w;
    float *o = buf + (size_t)y * w;
    double acc = 0.0;
    int n = 0;
    for(int x = 0; x < MIN(r, w); x++, n++) acc += row[x];
    for(int x = 0; x < w; x++)
    {
      if(x + r < w) { acc += row[x + r]; n++; }
      if(x - r - 1 >= 0) { acc -= row[x - r - 1]; n--; }
      o[x] = (float)(acc / n);
    }
  }
  DT_OMP_FOR()
  for(int x = 0; x < w; x++)
  {
    double acc = 0.0;
    int n = 0;
    for(int y = 0; y < MIN(r, h); y++, n++) acc += buf[(size_t)y * w + x];
    for(int y = 0; y < h; y++)
    {
      if(y + r < h) { acc += buf[(size_t)(y + r) * w + x]; n++; }
      if(y - r - 1 >= 0) { acc -= buf[(size_t)(y - r - 1) * w + x]; n--; }
      m[(size_t)y * w + x] = (float)(acc / n);
    }
  }
}

// three box blurs of radius r are close to a Gaussian of sigma
// sqrt(r * (r + 1)): the radius for a sigma
static int _box_radius(const float sigma)
{
  return MAX(1, (int)lroundf((sqrtf(1.0f + 4.0f * sigma * sigma) - 1.0f) / 2.0f));
}

// the triple box blur of 3 interleaved channels
static gboolean _blur3(const float *in, const int w, const int h, const int r, float *out)
{
  const size_t n = (size_t)w * h;
  float *plane = dt_alloc_align_float(n);
  float *buf = dt_alloc_align_float(n);
  if(plane && buf)
    for(int c = 0; c < 3; c++)
    {
      for(size_t k = 0; k < n; k++) plane[k] = in[3 * k + c];
      for(int pass = 0; pass < 3; pass++) dt_inpaint_box_mean(plane, w, h, r, buf);
      for(size_t k = 0; k < n; k++) out[3 * k + c] = plane[k];
    }
  const gboolean ok = plane && buf;
  dt_free_align(plane);
  dt_free_align(buf);
  return ok;
}

static inline float _lum(const float *p)
{
  return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
}

// --- the grain ---

// the fill is made at a fraction of the crop's scale and enlarged, so it
// lacks the sensor grain the crop around the hole has. that band is added
// back in windows copied from positions drawn at random from the ring
// around the hole and matched by brightness alone: a random draw cannot
// assemble fragments of the context into shapes, which a match on
// structure did. windows overlap by half and are Hann-weighted, the sum
// renormalized for incoherent addition
#define GRAIN_SIGMA 1.5f
#define GRAIN_LUM_SIGMA 4.0f
#define GRAIN_PATCH 24
#define GRAIN_RING 0.3f
#define GRAIN_RING_MIN 32
#define GRAIN_RING_GAP 4
#define GRAIN_RANK 200
#define GRAIN_NEAR 24
#define GRAIN_CAP 3.0f
#define GRAIN_EDGE 2
// the mid band reaches GRAIN_MID of the model's pixels, and at least
// GRAIN_MID_MIN_PX of the image's: pebbles and sand grains live there
// even when the model ran at the image's scale, and the model renders
// such texture as a smooth blob
#define GRAIN_MID 8.0f
#define GRAIN_MID_MIN_PX 24.0f
#define GRAIN_MID_WIN_MAX 192
// the band is copied only where the ring's band is grain-like: its
// luminance has no heavy tails (edges) and no dominant orientation
// (lattices, lines). measured on seven cases: sand 5.4 / 0.03, pebbles
// 3.7 / 0.11, concrete 4.2 / 0.04 against a chain-link fence 5.5 / 0.18,
// a smooth wall with leaves 14 / 0.48, water with fish 20 / 0.02 and a
// metal ledge 19 / 0.17
#define GRAIN_MID_KURTOSIS 7.0f
#define GRAIN_MID_COHERENCE 0.15f

static inline uint32_t _rnd(uint32_t *s)
{
  uint32_t x = *s;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return *s = x;
}

typedef struct _src_t
{
  float lum;
  int k;
} _src_t;

static int _cmp_src(const void *a, const void *b)
{
  const float fa = ((const _src_t *)a)->lum, fb = ((const _src_t *)b)->lum;
  return (fa > fb) - (fa < fb);
}

typedef struct _cand_t
{
  float dist;
  int i;
} _cand_t;

static int _cmp_cand(const void *a, const void *b)
{
  const float fa = ((const _cand_t *)a)->dist, fb = ((const _cand_t *)b)->dist;
  return (fa > fb) - (fa < fb);
}

// the luminance of 3-channel pixels, blurred to sigma
static gboolean _lum_blur(const float *in, const int w, const int h, const float sigma, float *out)
{
  const size_t n = (size_t)w * h;
  float *buf = dt_alloc_align_float(n);
  if(!buf) return FALSE;
  for(size_t k = 0; k < n; k++) out[k] = _lum(in + 3 * k);
  const int r = _box_radius(sigma);
  for(int pass = 0; pass < 3; pass++) dt_inpaint_box_mean(out, w, h, r, buf);
  dt_free_align(buf);
  return TRUE;
}

// the residual of one band on the ring around the hole and in the fill:
// its spread per channel, and on the ring the kurtosis of its luminance,
// which tells grain (near 3, Gaussian) from the edges of things (heavy
// tails)
typedef struct _band_stat_t
{
  float sc[3];    // how much of the band the fill lacks
  float cap[3];   // GRAIN_CAP of the ring's spread
  float kurtosis;
  gboolean any;
} _band_stat_t;

static void _band_stat(const float *rc,
                       const float *rf,
                       const float *wide,
                       const uint8_t *ring,
                       const size_t n,
                       _band_stat_t *st)
{
  double want[3] = { 0.0 }, want2[3] = { 0.0 }, have[3] = { 0.0 }, have2[3] = { 0.0 };
  double l2 = 0.0, l4 = 0.0, nring = 0.0, nhole = 0.0;
  for(size_t k = 0; k < n; k++)
  {
    if(wide[k] > 0.5f)
    {
      for(int c = 0; c < 3; c++)
      {
        const float v = rf[3 * k + c];
        have[c] += v;
        have2[c] += (double)v * v;
      }
      nhole += 1.0;
    }
    else if(ring[k])
    {
      for(int c = 0; c < 3; c++)
      {
        const float v = rc[3 * k + c];
        want[c] += v;
        want2[c] += (double)v * v;
      }
      const double l = _lum(rc + 3 * k);
      l2 += l * l;
      l4 += l * l * l * l;
      nring += 1.0;
    }
  }
  st->any = FALSE;
  st->kurtosis = 0.0f;
  for(int c = 0; c < 3; c++)
  {
    st->sc[c] = 0.0f;
    st->cap[c] = 0.0f;
  }
  if(nring < 1.0 || nhole < 1.0) return;
  for(int c = 0; c < 3; c++)
  {
    const double vw = want2[c] / nring - (want[c] / nring) * (want[c] / nring);
    const double vh = have2[c] / nhole - (have[c] / nhole) * (have[c] / nhole);
    st->sc[c] = vw > 1e-12 ? CLAMP((float)sqrt(MAX(vw - vh, 0.0) / vw), 0.0f, 1.0f) : 0.0f;
    st->cap[c] = GRAIN_CAP * (float)sqrt(MAX(vw, 0.0));
    st->any |= st->sc[c] >= 0.05f;
  }
  l2 /= nring;
  l4 /= nring;
  st->kurtosis = l2 > 1e-12 ? (float)(l4 / (l2 * l2)) : 0.0f;
}

static int _cmp_floatv(const void *a, const void *b)
{
  const float fa = *(const float *)a, fb = *(const float *)b;
  return (fa > fb) - (fa < fb);
}

// the mean orientation coherence of a band's luminance over the ring,
// the structure tensor smoothed over r, counting pixels whose gradient
// energy is above a tenth of the ring's median. near 0 for grain and
// pebbles, near 1 for lines and lattices
static float _coherence(const float *rc,
                        const uint8_t *ring,
                        const int width,
                        const int height,
                        const int r)
{
  const size_t n = (size_t)width * height;
  float *lum = dt_alloc_align_float(n);
  float *jxx = dt_alloc_align_float(n);
  float *jyy = dt_alloc_align_float(n);
  float *jxy = dt_alloc_align_float(n);
  float *buf = dt_alloc_align_float(n);
  float *energy = NULL;
  float coh = 1.0f;
  if(!lum || !jxx || !jyy || !jxy || !buf) goto cleanup;
  for(size_t k = 0; k < n; k++) lum[k] = _lum(rc + 3 * k);
  DT_OMP_FOR()
  for(int y = 0; y < height; y++)
    for(int x = 0; x < width; x++)
    {
      const size_t k = (size_t)y * width + x;
      const float gx = lum[(size_t)y * width + MIN(x + 1, width - 1)] - lum[(size_t)y * width + MAX(x - 1, 0)];
      const float gy = lum[(size_t)MIN(y + 1, height - 1) * width + x] - lum[(size_t)MAX(y - 1, 0) * width + x];
      jxx[k] = gx * gx;
      jyy[k] = gy * gy;
      jxy[k] = gx * gy;
    }
  for(int pass = 0; pass < 3; pass++)
  {
    dt_inpaint_box_mean(jxx, width, height, r, buf);
    dt_inpaint_box_mean(jyy, width, height, r, buf);
    dt_inpaint_box_mean(jxy, width, height, r, buf);
  }
  size_t nr = 0;
  for(size_t k = 0; k < n; k++) nr += ring[k];
  if(nr == 0) goto cleanup;
  energy = g_malloc(sizeof(float) * nr);
  size_t i = 0;
  for(size_t k = 0; k < n; k++)
    if(ring[k]) energy[i++] = jxx[k] + jyy[k];
  qsort(energy, nr, sizeof(float), _cmp_floatv);
  const float floor = 0.1f * energy[nr / 2];
  double sum = 0.0, cnt = 0.0;
  for(size_t k = 0; k < n; k++)
  {
    if(!ring[k]) continue;
    const float tr = jxx[k] + jyy[k];
    if(tr <= floor || tr <= 1e-12f) continue;
    const float d = jxx[k] - jyy[k];
    sum += (d * d + 4.0f * jxy[k] * jxy[k]) / (tr * tr);
    cnt += 1.0;
  }
  coh = cnt > 0.0 ? (float)(sum / cnt) : 0.0f;

cleanup:
  dt_free_align(lum);
  dt_free_align(jxx);
  dt_free_align(jyy);
  dt_free_align(jxy);
  dt_free_align(buf);
  g_free(energy);
  return coh;
}

// add one band into the fill: windows of P over the hole's box, half a
// window apart, each from a ring position drawn among the GRAIN_NEAR
// nearest of the GRAIN_RANK on either side of the window's brightness
// (the same surface is usually the nearest one of that brightness), the
// residual scaled by the square root of the brightness ratio as shot
// noise is, capped, Hann-weighted and renormalized for incoherent
// addition, faded over GRAIN_EDGE pixels at the hole's edge
static void _band_add(const float *rc,
                      const float *wide,
                      const float *edge,
                      const int width,
                      const int height,
                      const int hbox[4],
                      const int P,
                      const _src_t *src,
                      const int ns,
                      const float *lfill,
                      const _band_stat_t *st,
                      uint32_t *seed,
                      float *acc,
                      float *w2,
                      float *fill)
{
  const size_t n = (size_t)width * height;
  const int half = P / 2;
  float *win = g_malloc(sizeof(float) * P);
  _cand_t *cand = g_malloc(sizeof(_cand_t) * 2 * GRAIN_RANK);
  for(int i = 0; i < P; i++) win[i] = 0.5f - 0.5f * cosf(2.0f * M_PI_F * (i + 1) / (P + 1));
  memset(acc, 0, sizeof(float) * 3 * n);
  memset(w2, 0, sizeof(float) * n);
  const int ty0 = MAX(0, hbox[1] - half), ty1 = MIN(height - P, hbox[3] + 1);
  const int tx0 = MAX(0, hbox[0] - half), tx1 = MIN(width - P, hbox[2] + 1);
  for(int ty = ty0; ty < ty1; ty += half)
    for(int tx = tx0; tx < tx1; tx += half)
    {
      const float L = lfill[(size_t)(ty + half) * width + tx + half];
      int lo = 0, hi = ns;
      while(lo < hi)
      {
        const int mid = (lo + hi) / 2;
        if(src[mid].lum < L) lo = mid + 1; else hi = mid;
      }
      const int a = MAX(0, lo - GRAIN_RANK), b = MIN(ns, lo + GRAIN_RANK);
      int nc = 0;
      for(int i = a; i < b; i++)
      {
        const float dy = src[i].k / width - (ty + half), dx = src[i].k % width - (tx + half);
        cand[nc].dist = dy * dy + dx * dx;
        cand[nc++].i = i;
      }
      if(nc == 0) continue;
      qsort(cand, nc, sizeof(_cand_t), _cmp_cand);
      const int pick = cand[_rnd(seed) % (uint32_t)MIN(nc, GRAIN_NEAR)].i;
      const int sk = src[pick].k;
      const int sy = sk / width - half, sx = sk % width - half;
      if(sy < 0 || sx < 0 || sy + P > height || sx + P > width) continue;
      const float g = sqrtf(fmaxf(L, 1.0f / 255.0f) / fmaxf(src[pick].lum, 1.0f / 255.0f));
      for(int i = 0; i < P; i++)
        for(int j = 0; j < P; j++)
        {
          const float wt = win[i] * win[j];
          const size_t d = (size_t)(ty + i) * width + tx + j;
          const size_t s = (size_t)(sy + i) * width + sx + j;
          for(int c = 0; c < 3; c++)
            acc[3 * d + c] += wt * g * CLAMP(rc[3 * s + c], -st->cap[c], st->cap[c]);
          w2[d] += wt * wt;
        }
    }
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
  {
    if(edge[k] <= 0.0f || w2[k] <= 0.0f) continue;
    const float norm = edge[k] / sqrtf(w2[k]);
    for(int c = 0; c < 3; c++)
      fill[3 * k + c] = CLIP(fill[3 * k + c] + st->sc[c] * norm * acc[3 * k + c]);
  }
  g_free(win);
  g_free(cand);
}

gboolean dt_inpaint_grain(const float *rgb,
                          const float *wide,
                          const int width,
                          const int height,
                          const float scale,
                          float *fill)
{
  const int P = GRAIN_PATCH;
  if(width < 2 * P || height < 2 * P) return TRUE;
  const size_t n = (size_t)width * height;

  int hbox[4] = { width, height, -1, -1 };
  for(int y = 0; y < height; y++)
    for(int x = 0; x < width; x++)
      if(wide[(size_t)y * width + x] > 0.5f)
      {
        hbox[0] = MIN(hbox[0], x); hbox[2] = MAX(hbox[2], x);
        hbox[1] = MIN(hbox[1], y); hbox[3] = MAX(hbox[3], y);
      }
  if(hbox[2] < 0) return TRUE;
  const int side = MAX(hbox[2] - hbox[0], hbox[3] - hbox[1]) + 1;
  const int ring_r = MAX(GRAIN_RING_MIN, (int)(GRAIN_RING * side));

  // the mid band, between the fine band and GRAIN_MID of the model's
  // pixels, in windows four times that wide
  const float mid_px = fmaxf(GRAIN_MID / fmaxf(scale, 0.01f), GRAIN_MID_MIN_PX);
  const int r_fine = _box_radius(GRAIN_SIGMA);
  const int r_mid = _box_radius(mid_px);
  int P_mid = (int)(4.0f * mid_px);
  P_mid = CLAMP(P_mid - P_mid % 2, 2 * P, GRAIN_MID_WIN_MAX);

  float *b1 = dt_alloc_align_float(3 * n);
  float *b2 = dt_alloc_align_float(3 * n);
  float *f1 = dt_alloc_align_float(3 * n);
  float *f2 = dt_alloc_align_float(3 * n);
  float *lctx = dt_alloc_align_float(n);
  float *lfill = dt_alloc_align_float(n);
  float *clear = dt_alloc_align_float(n);
  float *near = dt_alloc_align_float(n);
  float *buf = dt_alloc_align_float(n);
  float *acc = dt_alloc_align_float(3 * n);
  float *w2 = dt_alloc_align_float(n);
  uint8_t *ring = g_malloc0(n);
  _src_t *src = g_malloc(sizeof(_src_t) * n);
  gboolean ok = FALSE;
  if(!b1 || !b2 || !f1 || !f2 || !lctx || !lfill || !clear || !near || !buf || !acc || !w2
     || !ring || !src)
    goto cleanup;

  if(!_blur3(rgb, width, height, r_fine, b1) || !_blur3(fill, width, height, r_fine, f1)
     || !_blur3(rgb, width, height, r_mid, b2) || !_blur3(fill, width, height, r_mid, f2)
     || !_lum_blur(rgb, width, height, GRAIN_LUM_SIGMA, lctx)
     || !_lum_blur(fill, width, height, GRAIN_LUM_SIGMA, lfill))
    goto cleanup;

  // the ring: clear of the hole by GRAIN_RING_GAP, within ring_r of it;
  // the sources also a whole window of the wider band away from the
  // crop's edge
  memcpy(clear, wide, sizeof(float) * n);
  dt_inpaint_box_mean(clear, width, height, GRAIN_RING_GAP, buf);
  memcpy(near, wide, sizeof(float) * n);
  dt_inpaint_box_mean(near, width, height, ring_r, buf);
  const int margin = P_mid / 2;
  int ns = 0;
  for(int y = 0; y < height; y++)
    for(int x = 0; x < width; x++)
    {
      const size_t k = (size_t)y * width + x;
      if(wide[k] > 0.5f || clear[k] >= 1e-6f || near[k] <= 1e-6f) continue;
      ring[k] = 1;
      if(y >= margin && y + margin <= height && x >= margin && x + margin <= width)
      {
        src[ns].lum = lctx[k];
        src[ns].k = (int)k;
        ns++;
      }
    }
  if(ns == 0)
  {
    ok = TRUE;
    goto cleanup;
  }
  qsort(src, ns, sizeof(_src_t), _cmp_src);

  // the fade at the hole's edge
  memcpy(clear, wide, sizeof(float) * n);
  dt_inpaint_box_mean(clear, width, height, GRAIN_EDGE, buf);

  // the residuals: b1 becomes the fine band of the crop, f1 the fill's,
  // b2 the mid band of the crop, f2 the fill's
  for(size_t k = 0; k < 3 * n; k++)
  {
    const float c1 = b1[k], g1 = f1[k];
    b1[k] = rgb[k] - c1;
    f1[k] = fill[k] - g1;
    b2[k] = c1 - b2[k];
    f2[k] = g1 - f2[k];
  }

  _band_stat_t fine, mid;
  _band_stat(b1, f1, wide, ring, n, &fine);
  _band_stat(b2, f2, wide, ring, n, &mid);
  // the fill's bands served their statistics; the crop is up to 5000 px
  // square for a large object and every plane of it is 300 MB
  dt_free_align(f1);
  dt_free_align(f2);
  f1 = f2 = NULL;
  // the mid band carries the edges of things as well as texture: it is
  // copied only where the ring's band is grain-like
  const float coh = mid.any && mid.kurtosis < GRAIN_MID_KURTOSIS
    ? _coherence(b2, ring, width, height, r_mid) : 1.0f;
  const gboolean mid_ok = mid.any && mid.kurtosis < GRAIN_MID_KURTOSIS && coh < GRAIN_MID_COHERENCE;
  dt_print(DT_DEBUG_AI,
           "[inpaint] grain from %d positions: fine %.2f %.2f %.2f, mid %.2f %.2f %.2f"
           " (kurtosis %.1f, coherence %.2f, radius %d, window %d) %s",
           ns, fine.sc[0], fine.sc[1], fine.sc[2], mid.sc[0], mid.sc[1], mid.sc[2],
           mid.kurtosis, coh, r_mid, P_mid, mid_ok ? "copied" : "not copied");

  uint32_t seed = 0x9E3779B9u ^ (uint32_t)(width * 7919 + height);
  if(mid_ok) _band_add(b2, wide, clear, width, height, hbox, P_mid, src, ns, lfill, &mid, &seed, acc, w2, fill);
  if(fine.any) _band_add(b1, wide, clear, width, height, hbox, P, src, ns, lfill, &fine, &seed, acc, w2, fill);
  ok = TRUE;

cleanup:
  dt_free_align(b1);
  dt_free_align(b2);
  dt_free_align(f1);
  dt_free_align(f2);
  dt_free_align(lctx);
  dt_free_align(lfill);
  dt_free_align(clear);
  dt_free_align(near);
  dt_free_align(buf);
  dt_free_align(acc);
  dt_free_align(w2);
  g_free(ring);
  g_free(src);
  return ok;
}

// --- the noise ---

// the grain copies the band above a pixel and a half, but sensor noise
// after demosaicing is coarser: most of it lies between one and four
// pixels, and a fill with no content of its own at that scale shows as
// too clean at 1:1. the ring's noise is measured as a cross-spectrum of
// the three channels, per frequency of a NOISE_BLOCK window, the same for
// the fill inside the hole, and what the fill lacks is synthesized from
// white noise: random phase cannot form shapes, and taking the quieter
// half of the windows keeps edges in the ring out of the measure. windows
// lose what lies above NOISE_SHADING, where random variation would be
// read as blotches rather than grain. only the real part of the
// cross-spectrum is kept: the imaginary part changed nothing measurable
#define NOISE_BLOCK 32
#define NOISE_STEP 16
#define NOISE_SHADING 8.0f
#define NOISE_RADIUS 8
#define NOISE_MAX_BLOCKS 1024
#define NOISE_MIN_RING 16
#define NOISE_MIN_FILL 4

// the eigenvalues and eigenvectors (columns of v) of a symmetric 3x3, by
// cyclic Jacobi rotations
static void _eig3(double a[3][3], double ev[3], double v[3][3])
{
  for(int i = 0; i < 3; i++)
    for(int j = 0; j < 3; j++) v[i][j] = i == j;
  for(int sweep = 0; sweep < 32; sweep++)
  {
    const double off = fabs(a[0][1]) + fabs(a[0][2]) + fabs(a[1][2]);
    if(off < 1e-30) break;
    for(int p = 0; p < 2; p++)
      for(int q = p + 1; q < 3; q++)
      {
        if(fabs(a[p][q]) < 1e-30) continue;
        const double theta = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
        const double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        const double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
        for(int k = 0; k < 3; k++)
        {
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for(int k = 0; k < 3; k++)
        {
          const double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for(int k = 0; k < 3; k++)
        {
          const double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
  }
  for(int i = 0; i < 3; i++) ev[i] = a[i][i];
}

// the windows of res lying wholly where mask is set, at most
// NOISE_MAX_BLOCKS spread evenly over them: their top-left corners
static int _noise_blocks(const uint8_t *mask, const int w, const int h, int **corners)
{
  const int B = NOISE_BLOCK;
  // an integral image of the mask, to test a window at once
  uint32_t *sat = g_malloc0(sizeof(uint32_t) * (size_t)(w + 1) * (h + 1));
  for(int y = 0; y < h; y++)
  {
    uint32_t row = 0;
    for(int x = 0; x < w; x++)
    {
      row += mask[(size_t)y * w + x];
      sat[(size_t)(y + 1) * (w + 1) + x + 1] = sat[(size_t)y * (w + 1) + x + 1] + row;
    }
  }
  int n = 0;
  int *all = g_malloc(sizeof(int) * 2 * (size_t)(w / NOISE_STEP + 1) * (h / NOISE_STEP + 1));
  for(int y = 0; y + B <= h; y += NOISE_STEP)
    for(int x = 0; x + B <= w; x += NOISE_STEP)
    {
      const uint32_t in = sat[(size_t)(y + B) * (w + 1) + x + B] - sat[(size_t)y * (w + 1) + x + B]
                          - sat[(size_t)(y + B) * (w + 1) + x] + sat[(size_t)y * (w + 1) + x];
      if(in < B * B) continue;
      all[2 * n] = x;
      all[2 * n + 1] = y;
      n++;
    }
  g_free(sat);
  const int keep = MIN(n, NOISE_MAX_BLOCKS);
  *corners = g_malloc(sizeof(int) * 2 * MAX(keep, 1));
  for(int i = 0; i < keep; i++)
  {
    const int j = (int)((int64_t)i * n / keep);
    (*corners)[2 * i] = all[2 * j];
    (*corners)[2 * i + 1] = all[2 * j + 1];
  }
  g_free(all);
  return keep;
}

static int _cmp_double(const void *a, const void *b)
{
  const double fa = *(const double *)a, fb = *(const double *)b;
  return (fa > fb) - (fa < fb);
}

// the real cross-spectrum of the residual res (3 channels) over the
// quieter half of the windows at corners: S[f][6] holds 00 11 22 01 02 12,
// normalized so that its mean over the frequencies is the covariance.
// returns the windows used
static int _noise_spectrum(const float *res,
                           const int w,
                           const int *corners,
                           const int n,
                           const float *win,
                           const float *cs,
                           const float *sn,
                           double *S)
{
  const int B = NOISE_BLOCK, F = B * B;
  double *energy = g_malloc(sizeof(double) * MAX(n, 1));
  double *sorted = g_malloc(sizeof(double) * MAX(n, 1));
  float *part = dt_alloc_align_float((size_t)MAX(n, 1) * 6 * F);
  int used = 0;
  if(!part) goto done;

  // Parseval: a window's energy without its transform
  DT_OMP_FOR()
  for(int b = 0; b < n; b++)
  {
    const int x0 = corners[2 * b], y0 = corners[2 * b + 1];
    double mean[3] = { 0.0 }, e = 0.0;
    for(int y = 0; y < B; y++)
      for(int x = 0; x < B; x++)
        for(int c = 0; c < 3; c++) mean[c] += res[3 * ((size_t)(y0 + y) * w + x0 + x) + c];
    for(int c = 0; c < 3; c++) mean[c] /= F;
    for(int y = 0; y < B; y++)
      for(int x = 0; x < B; x++)
        for(int c = 0; c < 3; c++)
        {
          const double v = win[y * B + x] * (res[3 * ((size_t)(y0 + y) * w + x0 + x) + c] - mean[c]);
          e += v * v;
        }
    energy[b] = e;
  }
  memcpy(sorted, energy, sizeof(double) * n);
  qsort(sorted, n, sizeof(double), _cmp_double);
  const double median = sorted[n / 2];

  DT_OMP_FOR()
  for(int b = 0; b < n; b++)
  {
    float *pb = part + (size_t)b * 6 * F;
    if(energy[b] > median)
    {
      memset(pb, 0, sizeof(float) * 6 * F);
      continue;
    }
    const int x0 = corners[2 * b], y0 = corners[2 * b + 1];
    float blk[3][NOISE_BLOCK * NOISE_BLOCK];
    float rre[3][NOISE_BLOCK * NOISE_BLOCK], rim[3][NOISE_BLOCK * NOISE_BLOCK];
    float re[3][NOISE_BLOCK * NOISE_BLOCK], im[3][NOISE_BLOCK * NOISE_BLOCK];
    for(int c = 0; c < 3; c++)
    {
      double mean = 0.0;
      for(int y = 0; y < B; y++)
        for(int x = 0; x < B; x++) mean += res[3 * ((size_t)(y0 + y) * w + x0 + x) + c];
      mean /= F;
      for(int y = 0; y < B; y++)
        for(int x = 0; x < B; x++)
          blk[c][y * B + x] = win[y * B + x] * (res[3 * ((size_t)(y0 + y) * w + x0 + x) + c] - mean);
      // separable DFT: rows, then columns
      for(int y = 0; y < B; y++)
        for(int u = 0; u < B; u++)
        {
          float sr = 0.0f, si = 0.0f;
          for(int x = 0; x < B; x++)
          {
            const int t = (u * x) & (B - 1);
            sr += blk[c][y * B + x] * cs[t];
            si -= blk[c][y * B + x] * sn[t];
          }
          rre[c][y * B + u] = sr;
          rim[c][y * B + u] = si;
        }
      for(int v = 0; v < B; v++)
        for(int u = 0; u < B; u++)
        {
          float sr = 0.0f, si = 0.0f;
          for(int y = 0; y < B; y++)
          {
            const int t = (v * y) & (B - 1);
            const float ar = rre[c][y * B + u], ai = rim[c][y * B + u];
            sr += ar * cs[t] + ai * sn[t];
            si += ai * cs[t] - ar * sn[t];
          }
          re[c][v * B + u] = sr;
          im[c][v * B + u] = si;
        }
    }
    static const int pi[6] = { 0, 1, 2, 0, 0, 1 }, pj[6] = { 0, 1, 2, 1, 2, 2 };
    for(int f = 0; f < F; f++)
      for(int e = 0; e < 6; e++)
        pb[6 * f + e] = re[pi[e]][f] * re[pj[e]][f] + im[pi[e]][f] * im[pj[e]][f];
  }

  double wn = 0.0;
  for(int k = 0; k < F; k++) wn += (double)win[k] * win[k];
  memset(S, 0, sizeof(double) * 6 * F);
  for(int b = 0; b < n; b++)
  {
    if(energy[b] > median) continue;
    const float *pb = part + (size_t)b * 6 * F;
    for(int k = 0; k < 6 * F; k++) S[k] += pb[k];
    used++;
  }
  for(int k = 0; k < 6 * F; k++) S[k] /= MAX(used, 1) * wn;

done:
  dt_free_align(part);
  g_free(energy);
  g_free(sorted);
  return used;
}

gboolean dt_inpaint_noise(const float *rgb,
                          const float *wide,
                          const float *blend,
                          const int width,
                          const int height,
                          float *out)
{
  const int B = NOISE_BLOCK, F = B * B, R = NOISE_RADIUS, KS = 2 * R + 1;
  const size_t n = (size_t)width * height;
  if(width < 2 * B || height < 2 * B) return TRUE;
  const double t0 = dt_get_wtime();

  int hbox[4] = { width, height, -1, -1 };
  for(int y = 0; y < height; y++)
    for(int x = 0; x < width; x++)
      if(blend[(size_t)y * width + x] > 0.0f)
      {
        hbox[0] = MIN(hbox[0], x); hbox[2] = MAX(hbox[2], x);
        hbox[1] = MIN(hbox[1], y); hbox[3] = MAX(hbox[3], y);
      }
  if(hbox[2] < 0) return TRUE;
  const int side = MAX(hbox[2] - hbox[0], hbox[3] - hbox[1]) + 1;
  const int ring_r = MAX(GRAIN_RING_MIN, (int)(GRAIN_RING * side));

  float *res = dt_alloc_align_float(3 * n);
  float *buf = dt_alloc_align_float(n);
  float *clear = dt_alloc_align_float(n);
  float *near = dt_alloc_align_float(n);
  uint8_t *ring = g_malloc0(n);
  uint8_t *inside = g_malloc0(n);
  int *rc = NULL, *fc = NULL;
  double *Sr = g_malloc(sizeof(double) * 6 * F);
  double *Sf = g_malloc(sizeof(double) * 6 * F);
  float *kern = NULL, *noise = NULL;
  gboolean ok = FALSE;
  if(!res || !buf || !clear || !near) goto cleanup;

  // the ring as the grain takes it
  memcpy(clear, wide, sizeof(float) * n);
  dt_inpaint_box_mean(clear, width, height, GRAIN_RING_GAP, buf);
  memcpy(near, wide, sizeof(float) * n);
  dt_inpaint_box_mean(near, width, height, ring_r, buf);
  for(size_t k = 0; k < n; k++)
  {
    ring[k] = wide[k] <= 0.5f && clear[k] < 1e-6f && near[k] > 1e-6f;
    inside[k] = wide[k] > 0.5f;
  }
  dt_free_align(clear);
  dt_free_align(near);
  dt_free_align(buf);
  clear = near = buf = NULL;
  const int nr = _noise_blocks(ring, width, height, &rc);
  const int nf = _noise_blocks(inside, width, height, &fc);
  if(nr < 2 * NOISE_MIN_RING || nf < 2 * NOISE_MIN_FILL)
  {
    dt_print(DT_DEBUG_AI, "[inpaint] noise: %d ring and %d fill windows, too few", nr, nf);
    ok = TRUE;
    goto cleanup;
  }

  float win[NOISE_BLOCK * NOISE_BLOCK], cs[NOISE_BLOCK], sn[NOISE_BLOCK];
  for(int k = 0; k < B; k++)
  {
    cs[k] = cosf(2.0f * M_PI_F * k / B);
    sn[k] = sinf(2.0f * M_PI_F * k / B);
  }
  for(int y = 0; y < B; y++)
    for(int x = 0; x < B; x++)
      win[y * B + x] = (0.5f - 0.5f * cosf(2.0f * M_PI_F * y / (B - 1)))
                       * (0.5f - 0.5f * cosf(2.0f * M_PI_F * x / (B - 1)));

  // the residuals below the shading, of the crop and of the fill
  const int r_shading = _box_radius(NOISE_SHADING);
  if(!_blur3(rgb, width, height, r_shading, res)) goto cleanup;
  DT_OMP_FOR()
  for(size_t k = 0; k < 3 * n; k++) res[k] = rgb[k] - res[k];
  const int ur = _noise_spectrum(res, width, rc, nr, win, cs, sn, Sr);
  if(!_blur3(out, width, height, r_shading, res)) goto cleanup;
  DT_OMP_FOR()
  for(size_t k = 0; k < 3 * n; k++) res[k] = out[k] - res[k];
  const int uf = _noise_spectrum(res, width, fc, nf, win, cs, sn, Sf);
  dt_free_align(res);
  res = NULL;

  // what the fill lacks, as the square root of a positive matrix per
  // frequency, then the kernels of the synthesis: 3x3 of KS x KS
  float *M = dt_alloc_align_float((size_t)9 * F);
  kern = dt_alloc_align_float((size_t)9 * KS * KS);
  if(!M || !kern)
  {
    dt_free_align(M);
    goto cleanup;
  }
  double added[3] = { 0.0 };
  for(int f = 0; f < F; f++)
  {
    double d[6], a[3][3], ev[3], v[3][3];
    for(int e = 0; e < 6; e++) d[e] = Sr[6 * f + e] - Sf[6 * f + e];
    a[0][0] = d[0]; a[1][1] = d[1]; a[2][2] = d[2];
    a[0][1] = a[1][0] = d[3];
    a[0][2] = a[2][0] = d[4];
    a[1][2] = a[2][1] = d[5];
    _eig3(a, ev, v);
    for(int i = 0; i < 3; i++)
      for(int j = 0; j < 3; j++)
      {
        double m = 0.0;
        for(int k = 0; k < 3; k++) m += v[i][k] * sqrt(fmax(ev[k], 0.0)) * v[j][k];
        M[9 * f + 3 * i + j] = (float)m;
      }
    for(int i = 0; i < 3; i++)
      for(int k = 0; k < 3; k++) added[i] += v[i][k] * v[i][k] * fmax(ev[k], 0.0) / F;
  }
  // the spectrum is even, so the kernel is a sum of cosines
  DT_OMP_FOR()
  for(int dy = -R; dy <= R; dy++)
    for(int dx = -R; dx <= R; dx++)
    {
      double k9[9] = { 0.0 };
      for(int v = 0; v < B; v++)
        for(int u = 0; u < B; u++)
        {
          const float c = cs[(u * (dx + B) + v * (dy + B)) & (B - 1)];
          for(int e = 0; e < 9; e++) k9[e] += M[9 * (v * B + u) + e] * c;
        }
      for(int e = 0; e < 9; e++) kern[e * KS * KS + (dy + R) * KS + dx + R] = (float)(k9[e] / F);
    }
  dt_free_align(M);

  // white noise over the blended box and the kernel's reach, filtered,
  // added where the fill is blended in: by sqrt(2b - b^2), which keeps
  // the sum with the crop's own noise, weighted 1 - b, at the ring's
  const int x0 = MAX(0, hbox[0] - R), y0 = MAX(0, hbox[1] - R);
  const int x1 = MIN(width, hbox[2] + 1 + R), y1 = MIN(height, hbox[3] + 1 + R);
  const int nw = x1 - x0, nh = y1 - y0;
  noise = dt_alloc_align_float((size_t)3 * nw * nh);
  if(!noise) goto cleanup;
  DT_OMP_FOR()
  for(int y = 0; y < nh; y++)
  {
    uint32_t seed = 0x9e3779b9u ^ (uint32_t)(y * 2654435761u);
    for(int i = 0; i < 4; i++) _rnd(&seed);
    for(size_t k = (size_t)3 * y * nw; k < (size_t)3 * (y + 1) * nw; k += 2)
    {
      // Box-Muller, two normals a draw
      const float u1 = ((_rnd(&seed) >> 8) + 1) * (1.0f / 16777217.0f);
      const float u2 = (_rnd(&seed) >> 8) * (1.0f / 16777216.0f);
      const float r = sqrtf(-2.0f * logf(u1));
      noise[k] = r * cosf(2.0f * M_PI_F * u2);
      if(k + 1 < (size_t)3 * (y + 1) * nw) noise[k + 1] = r * sinf(2.0f * M_PI_F * u2);
    }
  }
  DT_OMP_FOR()
  for(int y = hbox[1]; y <= hbox[3]; y++)
    for(int x = hbox[0]; x <= hbox[2]; x++)
    {
      const size_t k = (size_t)y * width + x;
      const float b = blend[k];
      if(b <= 0.0f) continue;
      float acc[3] = { 0.0f, 0.0f, 0.0f };
      for(int dy = -R; dy <= R; dy++)
      {
        const int sy = y - dy - y0;
        if(sy < 0 || sy >= nh) continue;
        for(int dx = -R; dx <= R; dx++)
        {
          const int sx = x - dx - x0;
          if(sx < 0 || sx >= nw) continue;
          const float *wv = noise + 3 * ((size_t)sy * nw + sx);
          const int t = (dy + R) * KS + dx + R;
          for(int i = 0; i < 3; i++)
            for(int j = 0; j < 3; j++) acc[i] += kern[(3 * i + j) * KS * KS + t] * wv[j];
        }
      }
      const float g = sqrtf(fmaxf(2.0f * b - b * b, 0.0f));
      for(int c = 0; c < 3; c++) out[3 * k + c] = CLIP(out[3 * k + c] + g * acc[c]);
    }
  dt_print(DT_DEBUG_AI, "[inpaint] noise from %d ring and %d fill windows, std %.4f %.4f %.4f added in %.2fs",
           ur, uf, sqrt(added[0]), sqrt(added[1]), sqrt(added[2]), dt_get_wtime() - t0);
  ok = TRUE;

cleanup:
  dt_free_align(res);
  dt_free_align(buf);
  dt_free_align(clear);
  dt_free_align(near);
  dt_free_align(kern);
  dt_free_align(noise);
  g_free(ring);
  g_free(inside);
  g_free(rc);
  g_free(fc);
  g_free(Sr);
  g_free(Sf);
  return ok;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
