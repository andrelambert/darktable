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
 * Camera Raw's ToneMap stage (Highlights / Shadows), for dcpprofile.c's "cr"
 * engine: the mask built from the image and the fused per-pixel function, at
 * Camera Raw's stage scale. Traced from a running Lightroom
 * (basictones-reference/codex notes 15 section 9 and 20, tools/tonemask_ref.py,
 * tonemap_ref.py, tonemap_params_ref.py); the Python twin is
 * basictones-reference/tools/tonemap_port.py.
 *
 * The mask, built once per photo on a proxy of PROXY_LONG_SIDE and
 * interpolated to the render (Lightroom's redraw tiles are its whole-frame
 * mask upsampled):
 *
 *   G0 = log2(0.30 R + 0.59 G + 0.11 B + flare)
 *   Gaussian pyramid of G0 (dng_resample_gaussian, ceil halves, to 1x1);
 *   A = statistics of the deepest level whose longer side is >= 128
 *   a fast local Laplacian filter of G0 with the clamp remap:
 *     levels g_i one stop apart from A's 0.0001 to its 0.9999 quantile,
 *     R_i = clamp(G0, g_i +- log2 2.5), tent interpolation, collapse -> B
 *   mask = min(8192, B + (A[2] - B[2]) - G0)
 *
 * The uniforms, all statistics of the same image in the stage's own domain
 * (Camera Raw's shift k = 0.02 - total cancels), as the UniformsToneMap
 * filler computes them (codex note 20 section 6, 0 ulps on 14 photos), with
 * mid = A[2], lo1 / hi1 = A's 0.0001 / 0.9999 quantiles, lo2 / hi2 = B's
 * shifted by A[2] - B[2]:
 *   the luminance weight runs from 0 at lo1 through 0.5 at mid to 1 at hi1,
 *     each side flat at 0.5 when its quantile is within the flare / 128 of mid
 *   uToneMapMaxAbsOffset = c ((hi1 - hi2) - (lo1 - lo2)) / 2,
 *     c = clamp(0.125 + 0.375 (|skewness of A| - 0.5), 0.125, 0.5)
 *   uHighlightPinAmount = clamp(5 - (max of A - mean of A), 0, 1)
 *   the tone lines through (mid, mid): the highlight one maps hi1 to hi2, the
 *     shadow one 2 lo1 - lo2 to lo2
 * Index 2 of a block is cr_image_stats' trimmed mean: the linear samples
 * between the 0.0001 and 0.9999 quantiles, averaged in sRGB-encoded 0..1 of
 * that range (codex M2c, exact).
 *
 * The filter is exact to float32 rounding (B within 1.2e-5 of the dumped
 * B, M2b-b): the border rule and the resampler's one-sided cut and carried
 * position, both below.
 * The flare is Camera Raw's image epsilon, 2^-20 of the raw's mean camera
 * level (codex note 16 section 4, M2c-b; dcpprofile.c's statistics image),
 * the mean luminance x 2^-20 without it. Positive Clarity is the same stage with one more amount;
 * negative Clarity is a separate Camera Raw stage (LocalContrast), not here.
 ***/

#define TM_PROXY_LONG_SIDE 512
#define TM_STATS_MIN_LONG_SIDE 128
#define TM_SIGMA_R 1.32192809f     // log2(2.5)
#define TM_RANGE_CLAMP 20.0f
#define TM_DELTA_CAP 8192.002f
#define TM_FLARE_STOPS 20.0f       // without the image epsilon: flare = mean luminance * 2^-20
#define TM_RESAMPLE_EXTENT 2.0
#define TM_RESAMPLE_SUBSAMPLES 128.0
#define TM_OMP_MIN_SAMPLES 65536

typedef struct dt_tm_stats_t
{
  float mid, lo1, hi1, flare;  // the stage's domain (log2, linear flare)
  float lw_shadow, lw_highlight;  // the luminance weight's slopes (0: flat at 0.5)
  float max_abs_offset;        // uToneMapMaxAbsOffset
  float pin;                   // uHighlightPinAmount
  float line_shadow, line_highlight;  // the tone lines' slopes (Clarity's detail)
} dt_tm_stats_t;

// one axis of dng_resample_gaussian (or, bicubic, of the DNG bicubic with
// A = -0.5): per destination index, taps source indices (clamped) and
// normalised weights. The Gaussian's cut is one-sided, exp(-2 x^2) for x < 2
// (no |x|: a tap at x < -2 keeps its weight), and the source position is one
// integer in 1/128 units, rounded once, so a fract that rounds up to 128/128
// carries into the integer part (codex note 15 section 9, M2b-b: the pyramid
// exact to 7.6e-6)
typedef struct _tm_kernel_t
{
  int taps;
  int *index;
  float *weight;
} _tm_kernel_t;

static inline double _tm_kernel_weight(const double x, const gboolean bicubic)
{
  if(!bicubic) return x < TM_RESAMPLE_EXTENT ? exp(-2.0 * x * x) : 0.0;
  const double a = fabs(x);
  if(a >= TM_RESAMPLE_EXTENT) return 0.0;
  return a >= 1.0 ? ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0 : (1.5 * a - 2.5) * a * a + 1.0;
}

// the kernel from src_n samples held with src_pad replicated ones each side
// to dst_n samples and dst_pad more each side; with clamp, the source
// position is clamped to 0 .. src_n - 1 (the local Laplacian's own
// resampler: past the edge, the filter evaluated at the edge sample)
static gboolean _tm_kernel_pad(const int src_n, const int dst_n, const gboolean bicubic, const gboolean clamp,
                               const int src_pad, const int dst_pad, _tm_kernel_t *k)
{
  const double ratio = (double)src_n / dst_n;
  const double scale = MIN((double)dst_n / src_n, 1.0);
  const int radius = (int)(TM_RESAMPLE_EXTENT / scale + 0.9999);
  const int n = dst_n + 2 * dst_pad;
  k->taps = 2 * radius;
  k->index = malloc(sizeof(int) * n * k->taps);
  k->weight = malloc(sizeof(float) * n * k->taps);
  if(!k->index || !k->weight)
  {
    free(k->index);
    free(k->weight);
    return FALSE;
  }
  for(int d = 0; d < n; d++)
  {
    double c = (d - dst_pad + 0.5) * ratio - 0.5;
    if(clamp) c = CLAMPS(c, 0.0, src_n - 1.0);
    const double coord = floor(c * TM_RESAMPLE_SUBSAMPLES + 0.5);
    const double base = floor(coord / TM_RESAMPLE_SUBSAMPLES);
    const double fract = (coord - base * TM_RESAMPLE_SUBSAMPLES) / TM_RESAMPLE_SUBSAMPLES;
    double sum = 0.0;
    for(int t = 0; t < k->taps; t++) sum += _tm_kernel_weight((t - radius + 1 - fract) * scale, bicubic);
    for(int t = 0; t < k->taps; t++)
    {
      k->weight[d * k->taps + t] = (float)(_tm_kernel_weight((t - radius + 1 - fract) * scale, bicubic) / sum);
      k->index[d * k->taps + t] = CLAMPS((int)base + t - radius + 1 + src_pad, 0, src_n + 2 * src_pad - 1);
    }
  }
  return TRUE;
}

static gboolean _tm_kernel(const int src_n, const int dst_n, const gboolean bicubic, _tm_kernel_t *k)
{
  return _tm_kernel_pad(src_n, dst_n, bicubic, FALSE, 0, 0, k);
}

static void _tm_kernel_free(_tm_kernel_t *k)
{
  free(k->index);
  free(k->weight);
}

// resample one plane (sw x sh, samples `step` floats apart) to dw x dh:
// columns first, then rows, as the traced stage does
static gboolean _tm_resample_k(const float *const src, const int sw, const int sh, const int step,
                               float *const dst, const int dw, const int dh, const gboolean bicubic)
{
  _tm_kernel_t kx, ky;
  if(!_tm_kernel(sw, dw, bicubic, &kx)) return FALSE;
  if(!_tm_kernel(sh, dh, bicubic, &ky))
  {
    _tm_kernel_free(&kx);
    return FALSE;
  }
  float *const tmp = dt_alloc_align_float((size_t)sh * dw);
  if(!tmp)
  {
    _tm_kernel_free(&kx);
    _tm_kernel_free(&ky);
    return FALSE;
  }
  // the pyramids' small levels run serially (see _tm_local_laplacian)
  DT_OMP_FOR(if((size_t)sh * dw > TM_OMP_MIN_SAMPLES))
  for(int y = 0; y < sh; y++)
    for(int x = 0; x < dw; x++)
    {
      float acc = 0.0f;
      for(int t = 0; t < kx.taps; t++)
        acc += kx.weight[x * kx.taps + t] * src[((size_t)y * sw + kx.index[x * kx.taps + t]) * step];
      tmp[(size_t)y * dw + x] = acc;
    }
  DT_OMP_FOR(if((size_t)dh * dw > TM_OMP_MIN_SAMPLES))
  for(int y = 0; y < dh; y++)
    for(int x = 0; x < dw; x++)
    {
      float acc = 0.0f;
      for(int t = 0; t < ky.taps; t++)
        acc += ky.weight[y * ky.taps + t] * tmp[(size_t)ky.index[y * ky.taps + t] * dw + x];
      dst[(size_t)y * dw + x] = acc;
    }
  dt_free_align(tmp);
  _tm_kernel_free(&kx);
  _tm_kernel_free(&ky);
  return TRUE;
}

static gboolean _tm_resample(const float *const src, const int sw, const int sh,
                             const int step, float *const dst, const int dw, const int dh)
{
  return _tm_resample_k(src, sw, sh, step, dst, dw, dh, FALSE);
}

// the local Laplacian's clamped resample (_tm_kernel_pad with clamp) of a
// plane of sw x sh samples with sp more each side to dw x dh with dp more each
// side; rows first, then columns, as the stage runs them. Serial: the local
// Laplacian runs it inside its parallel passes
static gboolean _tm_resample_clamped(const float *const src, const int sw, const int sh, const int sp,
                                     float *const dst, const int dw, const int dh, const int dp)
{
  const int sw2 = sw + 2 * sp, dw2 = dw + 2 * dp, dh2 = dh + 2 * dp;
  _tm_kernel_t kx, ky;
  if(!_tm_kernel_pad(sh, dh, FALSE, TRUE, sp, dp, &ky)) return FALSE;
  if(!_tm_kernel_pad(sw, dw, FALSE, TRUE, sp, dp, &kx))
  {
    _tm_kernel_free(&ky);
    return FALSE;
  }
  float *const tmp = dt_alloc_align_float((size_t)dh2 * sw2);
  if(!tmp)
  {
    _tm_kernel_free(&kx);
    _tm_kernel_free(&ky);
    return FALSE;
  }
  for(int y = 0; y < dh2; y++)
    for(int x = 0; x < sw2; x++)
    {
      float acc = 0.0f;
      for(int t = 0; t < ky.taps; t++)
        acc += ky.weight[y * ky.taps + t] * src[(size_t)ky.index[y * ky.taps + t] * sw2 + x];
      tmp[(size_t)y * sw2 + x] = acc;
    }
  for(int y = 0; y < dh2; y++)
    for(int x = 0; x < dw2; x++)
    {
      float acc = 0.0f;
      for(int t = 0; t < kx.taps; t++)
        acc += kx.weight[x * kx.taps + t] * tmp[(size_t)y * sw2 + kx.index[x * kx.taps + t]];
      dst[(size_t)y * dw2 + x] = acc;
    }
  dt_free_align(tmp);
  _tm_kernel_free(&kx);
  _tm_kernel_free(&ky);
  return TRUE;
}

// a w x h plane with p replicated samples each side, allocated here
static float *_tm_pad(const float *const in, const int w, const int h, const int p)
{
  const int w2 = w + 2 * p, h2 = h + 2 * p;
  float *const out = dt_alloc_align_float((size_t)w2 * h2);
  if(!out) return NULL;
  for(int y = 0; y < h2; y++)
  {
    const float *const row = in + (size_t)CLAMPS(y - p, 0, h - 1) * w;
    for(int x = 0; x < w2; x++) out[(size_t)y * w2 + x] = row[CLAMPS(x - p, 0, w - 1)];
  }
  return out;
}

typedef struct _tm_pyramid_t
{
  int levels;
  int w[32], h[32];
  float *p[32];
} _tm_pyramid_t;

static void _tm_pyramid_free(_tm_pyramid_t *py)
{
  for(int l = 0; l < py->levels; l++) dt_free_align(py->p[l]);
  py->levels = 0;
}

// Gaussian pyramid of a w x h plane, ceil halves down to 1x1 (or to `max_levels`).
// Level 0 is a copy.
static gboolean _tm_pyramid(const float *const in, const int w, const int h,
                            const int max_levels, _tm_pyramid_t *py)
{
  py->levels = 0;
  int cw = w, ch = h;
  gboolean ok = TRUE;
  while(ok && py->levels < MIN(max_levels, 32))
  {
    const int l = py->levels;
    py->w[l] = cw;
    py->h[l] = ch;
    py->p[l] = dt_alloc_align_float((size_t)cw * ch);
    if(!py->p[l])
    {
      ok = FALSE;
      break;
    }
    py->levels++;
    if(l == 0)
      memcpy(py->p[0], in, sizeof(float) * cw * ch);
    else
      ok = _tm_resample(py->p[l - 1], py->w[l - 1], py->h[l - 1], 1, py->p[l], cw, ch);
    if(cw == 1 && ch == 1) break;
    cw = (cw + 1) / 2;
    ch = (ch + 1) / 2;
  }
  if(ok) return TRUE;
  _tm_pyramid_free(py);
  return FALSE;
}

static int _tm_stats_level(const _tm_pyramid_t *py)
{
  int level = 0;
  for(int l = 1; l < py->levels; l++)
  {
    if(MAX(py->w[l], py->h[l]) < TM_STATS_MIN_LONG_SIDE) break;
    level = l;
  }
  return level;
}

static int _tm_cmp(const void *a, const void *b)
{
  const float x = *(const float *)a, y = *(const float *)b;
  return (x > y) - (x < y);
}

// cr_image_stats' fields the chain reads, of a log2 plane. Build keeps two
// sample sets (codex note 16 section 14d, T1d): the sorted plane, and a set C
// walked over it run by run that drops the samples below log2(eps) + 1 and,
// at or above max(p99 - 0.5, p01 + 0.5 (p99 - p01)) of the plane, every
// repeat of the previous value (the highlights count once per distinct
// value). The fields here are C's (block indices 13, 20, 21, 22, 23, 26),
// but mean0 (index 0) and index 2, which take all the samples.
typedef struct _tm_block_t
{
  float p0001, p9999;  // C[floor(m p)]
  float median;        // C's two middle samples' mean
  float index2;        // the trimmed mean (below)
  float max, mean, skewness;
  float mean0;         // all the samples' mean
} _tm_block_t;

// the plane's sorted samples s (n) to set C in place; returns its size m
static size_t _tm_second_set(float *const s, const size_t n, const float eps)
{
  const float p01 = s[MIN((size_t)floor(n * 1e-2), n - 1)];
  const float p99 = s[MIN((size_t)floor(n * 0.99), n - 1)];
  const float hi = fmaxf(p99 - 0.5f, p01 + 0.5f * (p99 - p01));
  const float lo = eps > 0.0f ? log2f(eps) + 1.0f : -INFINITY;
  size_t m = 0;
  float prev = -1000.0f;
  for(size_t k = 0; k < n; k++)
  {
    const float v = s[k];
    const gboolean repeat = v == prev;
    prev = v;
    if(v < lo || (repeat && v >= hi)) continue;
    s[m++] = v;
  }
  return m;
}

static inline double _tm_srgb(const double x)
{
  return x <= 0.0031308 ? 12.92 * x : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

static inline double _tm_srgb_inv(const double y)
{
  return y <= 0.040449936 ? y / 12.92 : pow((y + 0.055) / 1.055, 2.4);
}

// eps is the flare the plane's log2 was taken with. Index 2: the linear
// samples 2^s - eps from the 0.0001 to the 0.9999 quantile mapped to 0..1 of
// that range, averaged sRGB-encoded, mapped back
static gboolean _tm_block(const float *const p, const size_t n, const float eps, _tm_block_t *b)
{
  float *const s = dt_alloc_align_float(n);
  if(!s) return FALSE;
  memcpy(s, p, sizeof(float) * n);
  qsort(s, n, sizeof(float), _tm_cmp);
  const size_t lo = MIN((size_t)floor(n * 1e-4), n - 1), hi = MIN((size_t)floor(n * 0.9999), n - 1);

  const double v_lo = exp2(s[lo]) - eps, v_hi = exp2(s[hi]) - eps;
  if(v_hi > v_lo)
  {
    double acc = 0.0;
    for(size_t k = lo; k <= hi; k++)
      acc += _tm_srgb(CLAMPS((exp2(s[k]) - eps - v_lo) / (v_hi - v_lo), 0.0, 1.0));
    const double v = v_lo + (v_hi - v_lo) * _tm_srgb_inv(acc / (hi - lo + 1));
    b->index2 = (float)log2(CLAMPS(v, 0.0, 1.329227995784916e36) + eps);
  }
  else
    b->index2 = (float)log2(v_lo + eps);

  double sum0 = 0.0;
  for(size_t k = 0; k < n; k++) sum0 += s[k];
  b->mean0 = (float)(sum0 / n);

  size_t m = _tm_second_set(s, n, eps);
  if(m == 0)
  {
    s[0] = b->index2;
    m = 1;
  }
  b->p0001 = s[MIN((size_t)floor(m * 1e-4), m - 1)];
  b->p9999 = s[MIN((size_t)floor(m * 0.9999), m - 1)];
  b->median = 0.5f * (s[(m - 1) / 2] + s[m / 2]);
  b->max = s[m - 1];
  double sum = 0.0;
  for(size_t k = 0; k < m; k++) sum += s[k];
  const double mean = sum / m;
  double m2 = 0.0, m3 = 0.0;
  for(size_t k = 0; k < m; k++)
  {
    const double dv = s[k] - mean;
    m2 += dv * dv;
    m3 += dv * dv * dv;
  }
  m2 /= m;
  m3 /= m;
  b->mean = (float)mean;
  b->skewness = m2 > 0.0 ? (float)(m3 / (m2 * sqrt(m2))) : 0.0f;
  dt_free_align(s);
  return TRUE;
}

#define TM_STACK_APRON 4  // the down's taps reach 3 before / 4 after
#define TM_UP_APRON 2     // the next level's apron the upsample reads
#define TM_LL_BATCH_FLOATS ((size_t)64 << 20)  // the passes' coefficients held at once

// one intensity level g's pass of the local Laplacian: per pyramid level l <
// top, the stack minus its upsampled next level into d + off[l]
static gboolean _tm_ll_pass(const float *const g0, const int w, const int h, const _tm_pyramid_t *gp,
                            const float g, const size_t *const off, float *const d)
{
  const int top = gp->levels - 1;
  const int sp = TM_STACK_APRON, ua = TM_UP_APRON;
  float *stack = dt_alloc_align_float((size_t)w * h);
  float *const up = dt_alloc_align_float((size_t)w * h);
  gboolean ok = stack && up;
  if(ok)
    for(size_t k = 0; k < (size_t)w * h; k++) stack[k] = CLAMPS(g0[k], g - TM_SIGMA_R, g + TM_SIGMA_R);
  for(int l = 0; l < top && ok; l++)
  {
    const int lw = gp->w[l], lh = gp->h[l], nw = gp->w[l + 1], nh = gp->h[l + 1];
    const int nw2 = nw + 2 * ua;
    float *const padded = _tm_pad(stack, lw, lh, sp);
    float *const nxt = dt_alloc_align_float((size_t)nw2 * (nh + 2 * ua));
    float *const below = dt_alloc_align_float((size_t)nw * nh);
    ok = padded && nxt && below
         && _tm_resample_clamped(padded, lw, lh, sp, nxt, nw, nh, ua)
         && _tm_resample_clamped(nxt, nw, nh, ua, up, lw, lh, 0);
    dt_free_align(padded);
    if(ok)
    {
      for(int y = 0; y < nh; y++)
        memcpy(below + (size_t)y * nw, nxt + (size_t)(y + ua) * nw2 + ua, sizeof(float) * nw);
      float *const dl = d + off[l];
      for(size_t k = 0; k < (size_t)lw * lh; k++) dl[k] = stack[k] - up[k];
    }
    dt_free_align(nxt);
    dt_free_align(stack);
    stack = below;
  }
  dt_free_align(stack);
  dt_free_align(up);
  return ok;
}

// the local Laplacian of g0 (w x h), result in out. The border rule (codex
// note 15 section 9, M2b-b): per level the stack, with a replicated apron, is
// downsampled by the clamped resampler including a 2-sample apron of the next
// level (so R[l+1](-1) is the down filter at source position 0, not a copy of
// R[l+1](0)), and that is upsampled by the same resampler; the next level's
// stack keeps a replicated apron; the collapse upsamples clamped too
static gboolean _tm_local_laplacian(const float *const g0, const int w, const int h,
                                    const _tm_pyramid_t *gp, const float p0001,
                                    const float p9999, const float median, float *const out)
{
  const float lo = fmaxf(p0001, median - TM_RANGE_CLAMP);
  const float hi = fminf(p9999, median + TM_RANGE_CLAMP);
  const int count = MAX((int)ceilf(hi - lo) + 1, 2);
  const float step = (hi - lo) / (count - 1);
  const int top = gp->levels - 1;
  const int ua = TM_UP_APRON;
  gboolean ok = TRUE;

  // the Laplacian coefficients, summed over the levels' tents
  float *lap[32] = { NULL };
  size_t off[32] = { 0 }, total = 0;
  for(int l = 0; l < top && ok; l++)
  {
    lap[l] = dt_calloc_align_float((size_t)gp->w[l] * gp->h[l]);
    ok = lap[l] != NULL;
    off[l] = total;
    total += (size_t)gp->w[l] * gp->h[l];
  }

  // the levels' passes run in parallel, each one serially: the pyramid shrinks
  // to 1x1, and a parallel loop per pyramid level spent seconds at its
  // barriers whenever a thread was descheduled. Their coefficients are added
  // in level order, so the sum doesn't depend on the batch or thread count
  const int batch = (int)MIN((size_t)count, MAX(TM_LL_BATCH_FLOATS / MAX(total, 1), 1));
  float *const d = ok && top > 0 ? dt_alloc_align_float(total * batch) : NULL;
  ok = ok && (d || top == 0);
  for(int i0 = 0; i0 < count && ok && top > 0; i0 += batch)
  {
    const int n = MIN(batch, count - i0);
    int failed = 0;
    DT_OMP_FOR(reduction(| : failed))
    for(int j = 0; j < n; j++)
      failed |= !_tm_ll_pass(g0, w, h, gp, lo + (i0 + j) * step, off, d + total * j);
    ok = !failed;
    for(int l = 0; l < top && ok; l++)
    {
      const float *const gl = gp->p[l];
      float *const ll = lap[l];
      DT_OMP_FOR()
      for(size_t k = 0; k < (size_t)gp->w[l] * gp->h[l]; k++)
      {
        const float v = gl[k];
        for(int j = 0; j < n; j++)
        {
          const int i = i0 + j;
          const float g = lo + i * step;
          float t;
          if(i == 0 && v < g) t = 1.0f;
          else if(i == count - 1 && v >= g) t = 1.0f;
          else t = fmaxf(1.0f - fabsf(v - g) / step, 0.0f);
          if(t > 0.0f) ll[k] += t * d[total * j + off[l] + k];
        }
      }
    }
  }
  dt_free_align(d);

  // collapse
  if(ok)
  {
    float *cur = dt_alloc_align_float(1);
    ok = cur != NULL;
    if(ok) cur[0] = gp->p[top][0];
    int cw = gp->w[top], ch = gp->h[top];
    for(int l = top - 1; l >= 0 && ok; l--)
    {
      float *const padded = _tm_pad(cur, cw, ch, ua);
      float *const next = dt_alloc_align_float((size_t)gp->w[l] * gp->h[l]);
      ok = padded && next && _tm_resample_clamped(padded, cw, ch, ua, next, gp->w[l], gp->h[l], 0);
      dt_free_align(padded);
      dt_free_align(cur);
      cur = next;
      if(!ok) break;
      cw = gp->w[l];
      ch = gp->h[l];
      for(size_t k = 0; k < (size_t)cw * ch; k++) cur[k] += lap[l][k];
    }
    if(ok) memcpy(out, cur, sizeof(float) * w * h);
    dt_free_align(cur);
  }

  for(int l = 0; l < top; l++) dt_free_align(lap[l]);
  return ok;
}

// the vignetting the lens correction applied, at radius r (over the half
// diagonal): knots r[], brightness v[] relative to the centre
static inline float _tm_vignette(const float *const r, const float *const v, const int n, const float x)
{
  if(x <= r[0]) return v[0];
  for(int i = 1; i < n; i++)
    if(x <= r[i]) return v[i - 1] + (x - r[i - 1]) * (v[i] - v[i - 1]) / (r[i] - r[i - 1]);
  return v[n - 1];
}

// the mask (pw x ph, allocated here) and the uniforms' statistics from the
// stage's input (4 channels, iw x ih, the whole image at Camera Raw's stage
// scale); the proxy keeps the image's aspect with a longer side of long_side
// (0: the input's size). Camera Raw builds both from the image before the lens
// vignetting correction: with vig_n knots, the proxy is multiplied back by the
// vignetting (vig_r, vig_v as for _tm_vignette).
static void _tm_size(const size_t iw, const size_t ih, const int long_side, int *const w, int *const h)
{
  const float s = long_side > 0 ? MIN((float)long_side / MAX(iw, ih), 1.0f) : 1.0f;
  *w = MAX((int)roundf(iw * s), 1);
  *h = MAX((int)roundf(ih * s), 1);
}

// _tm_build from the proxy's planes rgb (3 x w x h, _tm_size's, the input
// resampled by _tm_resample), which it frees
static float *_tm_build_from(float *const rgb, const int w, const int h,
                             const float *const vig_r, const float *const vig_v, const int vig_n,
                             const float flare, int *const pw, int *const ph, dt_tm_stats_t *st)
{
  const size_t n = (size_t)w * h;
  float *const g0 = dt_alloc_align_float(n);
  float *const filt = dt_alloc_align_float(n);
  float *mask = NULL;
  _tm_pyramid_t gp = { 0 }, bp = { 0 };
  gboolean ok = rgb && g0 && filt;
  if(ok && vig_n > 0)
  {
    const float inv = 1.0f / hypotf(0.5f * w, 0.5f * h);
    DT_OMP_FOR()
    for(int y = 0; y < h; y++)
      for(int x = 0; x < w; x++)
      {
        const size_t k = (size_t)y * w + x;
        const float v = _tm_vignette(vig_r, vig_v, vig_n, hypotf(x + 0.5f - 0.5f * w, y + 0.5f - 0.5f * h) * inv);
        for(int c = 0; c < 3; c++) rgb[c * n + k] *= v;
      }
  }

  if(ok)
  {
    // the flare: Camera Raw's image epsilon when known, else 2^-20 of the
    // mean luminance
    double mean = 0.0;
    DT_OMP_FOR(reduction(+ : mean))
    for(size_t k = 0; k < n; k++)
      mean += 0.30f * rgb[k] + 0.59f * rgb[n + k] + 0.11f * rgb[2 * n + k];
    st->flare = flare > 0.0f ? flare : fmaxf((float)(mean / n), 1e-12f) * exp2f(-TM_FLARE_STOPS);
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++)
      g0[k] = log2f(fmaxf(0.30f * rgb[k] + 0.59f * rgb[n + k] + 0.11f * rgb[2 * n + k], 0.0f) + st->flare);
    ok = _tm_pyramid(g0, w, h, 32, &gp);
  }
  _tm_block_t a = { 0 }, b = { 0 };
  int lv = 0;
  if(ok)
  {
    lv = _tm_stats_level(&gp);
    ok = _tm_block(gp.p[lv], (size_t)gp.w[lv] * gp.h[lv], st->flare, &a)
         && _tm_local_laplacian(g0, w, h, &gp, a.p0001, a.p9999, a.median, filt)
         && _tm_pyramid(filt, w, h, lv + 1, &bp)
         && _tm_block(bp.p[lv], (size_t)bp.w[lv] * bp.h[lv], st->flare, &b);
  }
  if(ok) mask = dt_alloc_align_float(n);
  if(mask)
  {
    const float shift = a.index2 - b.index2;
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++) mask[k] = fminf(TM_DELTA_CAP, filt[k] + shift - g0[k]);
    const float mid = a.index2, lo1 = a.p0001, hi1 = a.p9999;
    const float lo2 = b.p0001 + shift, hi2 = b.p9999 + shift;
    const float eps = st->flare / 128.0f;
    st->mid = mid;
    st->lo1 = lo1;
    st->hi1 = hi1;
    st->lw_shadow = lo1 + eps >= mid ? 0.0f : 0.5f / (mid - lo1);
    st->lw_highlight = mid >= hi1 - eps ? 0.0f : 0.5f / (hi1 - mid);
    const float c = CLAMPS(0.125f + 0.375f * (fabsf(a.skewness) - 0.5f), 0.125f, 0.5f);
    st->max_abs_offset = c * 0.5f * ((hi1 - hi2) - (lo1 - lo2));
    st->pin = CLAMPS(5.0f - (a.max - a.mean), 0.0f, 1.0f);
    st->line_highlight = hi1 != mid ? (hi2 - mid) / (hi1 - mid) : 0.0f;
    const float shadow_x = 2.0f * lo1 - lo2;
    st->line_shadow = shadow_x != mid ? (lo2 - mid) / (shadow_x - mid) : 0.0f;
    *pw = w;
    *ph = h;
  }
  _tm_pyramid_free(&gp);
  _tm_pyramid_free(&bp);
  dt_free_align(rgb);
  dt_free_align(g0);
  dt_free_align(filt);
  return mask;
}

static float *_tm_build(const float *const in, const size_t iw, const size_t ih, const int long_side,
                        const float *const vig_r, const float *const vig_v, const int vig_n,
                        const float flare, int *const pw, int *const ph, dt_tm_stats_t *st)
{
  int w, h;
  _tm_size(iw, ih, long_side, &w, &h);
  const size_t n = (size_t)w * h;
  float *const rgb = dt_alloc_align_float(3 * n);
  gboolean ok = rgb != NULL;
  for(int c = 0; c < 3 && ok; c++) ok = _tm_resample(in + c, iw, ih, 4, rgb + c * n, w, h);
  if(!ok)
  {
    dt_free_align(rgb);
    return NULL;
  }
  return _tm_build_from(rgb, w, h, vig_r, vig_v, vig_n, flare, pw, ph, st);
}

static inline float _tm_e8(const float v)
{
  const float v2 = v * v;
  return 1.0f - v2 * v2 * v2 * v2;
}

// the shader's bound on the log2 offset near black and its pull on large
// lifts (codex tonemap_ref._bound_offset)
static inline float _tm_bound_offset(const float offset, const float logy, const float flare_log)
{
  float orig = offset;
  if(orig > 0.0f)
  {
    const float den = -2.0f * orig;
    if(den != 0.0f && den < logy)
    {
      const float frac = CLAMPS((-2.0f * orig - logy) / den, 0.0f, 1.0f);
      orig = orig * (1.0f - frac * frac);
    }
  }
  if(orig < 0.0f)
  {
    const float thr = flare_log - 2.0f * orig;
    const float den = flare_log - thr;
    if(den != 0.0f && logy < thr)
    {
      const float frac = CLAMPS((logy - thr) / den, 0.0f, 1.0f);
      orig = orig * (1.0f - frac * frac);
    }
  }
  return orig;
}

// one pixel of the fused ToneMap (global Highlights / Shadows / positive
// Clarity); hl, sh in -1..1, cl in 0..1 (Lightroom's / 100)
static inline void _tm_pixel(float rgb[3], const float mask, const dt_tm_stats_t *st,
                             const float hl, const float sh, const float cl)
{
  const float y = 0.30f * rgb[0] + 0.59f * rgb[1] + 0.11f * rgb[2];
  const float flare_log = log2f(st->flare);
  const float eps = st->flare / 128.0f;
  const float logy = log2f(fmaxf(y + st->flare, 0x1p-120f));
  const float w = CLAMPS(0.5f + (logy <= st->mid ? st->lw_shadow : st->lw_highlight) * (logy - st->mid),
                         0.0f, 1.0f);
  const float shw = _tm_e8(1.0f - w), hlw = _tm_e8(w);
  const float pos_gate = hl > 0.0f ? 0.5f + 0.5f * shw : 1.0f;
  const float neg_gate = hl < 0.0f && st->pin > 0.0f ? 1.0f + st->pin * (0.5f * hlw - 0.5f) : 1.0f;
  const float mx = fmaxf(fmaxf(fabsf(hl), fabsf(sh)), eps);
  const float cross = (hl + sh) / mx * st->max_abs_offset;
  const float hp = fminf(mask, 0.0f) * CLAMPS(-hl, -1.0f, 1.0f) + fabsf(hl) * w * cross;
  const float sp = fmaxf(mask, 0.0f) * CLAMPS(sh, -1.0f, 1.0f) + fabsf(sh) * (1.0f - w) * cross;
  // Clarity: the mask's detail around the tone line, more when highlights and
  // shadows compress
  const float slope = logy <= st->mid ? st->line_shadow : st->line_highlight;
  const float detail = mask + logy - (slope * logy + st->mid * (1.0f - slope));
  const float clar = cl * detail * CLAMPS(2.0f - 0.5f * (sh - hl), 1.0f, 2.0f);
  const float off = _tm_bound_offset(hp * neg_gate + sp * pos_gate
                                     + fminf(clar, 0.0f) * hlw + fmaxf(clar, 0.0f) * shw,
                                     logy, flare_log);
  const float yo = fmaxf(exp2f(CLAMPS(logy + off, -120.0f, 120.0f)) - st->flare, 0.0f);
  const float ratio = yo / fmaxf(y, eps);
  for(int c = 0; c < 3; c++) rgb[c] = fmaxf(rgb[c] * ratio, 0.0f);
}

// bilinear lookup of the proxy mask at the full image's coordinates (x, y in
// pixels of a full_w x full_h image, pixel centres)
static inline float _tm_mask_at(const float *const mask, const int pw, const int ph,
                                const float full_w, const float full_h, const float x, const float y)
{
  const float mx = CLAMPS((x + 0.5f) * pw / full_w - 0.5f, 0.0f, pw - 1.0f);
  const float my = CLAMPS((y + 0.5f) * ph / full_h - 0.5f, 0.0f, ph - 1.0f);
  const int x0 = MIN((int)mx, pw - 1), y0 = MIN((int)my, ph - 1);
  const int x1 = MIN(x0 + 1, pw - 1), y1 = MIN(y0 + 1, ph - 1);
  const float fx = mx - x0, fy = my - y0;
  const float top = mask[y0 * pw + x0] + fx * (mask[y0 * pw + x1] - mask[y0 * pw + x0]);
  const float bot = mask[y1 * pw + x0] + fx * (mask[y1 * pw + x1] - mask[y1 * pw + x0]);
  return top + fy * (bot - top);
}
