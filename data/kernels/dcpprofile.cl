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

// lightroom develop (src/iop/dcpprofile.c): the per-pixel stages and
// Texture's filter, transcribed from dcpprofile.c and dcpprofile_*.h. The
// whole-image analyses (Dehaze's map, the ToneMap's mask, the statistics,
// LocalContrast's mask) run on the host. The structs mirror the host's,
// field for field (all 4-byte members).

#include "common.h"

/* ---------------------------------------------------------------------- */
/* the host's structs                                                      */

typedef struct cr_block_t
{
  float slope1, linear1, linear2_inv, slope1_linear2, slope2_linear2;
} cr_block_t;

// dt_cr_exposure_t
typedef struct cr_exposure_t
{
  float gain;
  int fixed;
  int rolloff;
  cr_block_t full, rest;
  int plus_whites;
  float rolloff_gain, rolloff_gain_inv, plus_clip_sqr_inv;
  int minus_whites;
  float white_reduce;
  int minus_blacks;
  float hard, black_sum;
  int plus_blacks;
  float c1, c2;
} cr_exposure_t;

// _auto_black_t
typedef struct auto_black_t
{
  float hard, hard_inv, soft, soft_inv, clip, knee, a4, b, bb;
} auto_black_t;

// dt_tm_stats_t
typedef struct tm_stats_t
{
  float mid, lo1, hi1, flare;
  float lw_shadow, lw_highlight;
  float max_abs_offset;
  float pin;
  float line_shadow, line_highlight;
} tm_stats_t;

// dt_cg_t
typedef struct cg_t
{
  float balance;
  float blending;
  float shadow[3];
  float delta[3];
  float midtone[3];
  float global_[3];  // dt_cg_t's global
  float global_nop;
  float lum_shadow, lum_delta;
  float midtone_lum, global_lum;
} cg_t;

// dcp_film_t up to its name
typedef struct film_t
{
  int stock;
  int bw, reversal, has_dir;
  int n_logE, g_n, g_c, t_n;
  float gamma, sat, logE0, logE_step;
  float black[3], scale[3], table_offset[3], exp_offset[3], dmax[3], dmax_curves[3];
  float M[9];
  float y_row[3];
  int lm_donor, lm_recv;
  float lm_K[3], lm_Dref[3], lm_Kr[3], lm_cref[3];
  int toe;
} film_t;

#define DCP_CURVE_SIZE 1025
#define CON_TABLE_SIZE 4097

static inline float4 _rgb(const float *c, const float a)
{
  return (float4)(c[0], c[1], c[2], a);
}

/* ---------------------------------------------------------------------- */
/* hue / saturation / value tables                                         */

static inline float _srgb_encode(const float x)
{
  return x <= 0.0031308f ? x * 12.92f : 1.055f * pow(fmax(x, 0.0f), 1.0f / 2.4f) - 0.055f;
}

static inline float _srgb_decode(const float x)
{
  return x <= 0.04045f ? x / 12.92f : pow((x + 0.055f) / 1.055f, 2.4f);
}

// _apply_table; dims = (hue, sat, val, srgb)
static inline void _apply_table(const int4 dims, global const float *data, float *rgb)
{
  const int t_hue = dims.x, t_sat = dims.y, t_val = dims.z, t_srgb = dims.w;
  float c[3];
  for(int k = 0; k < 3; k++) c[k] = fmax(rgb[k], 0.0f);

  const float v = fmax(c[0], fmax(c[1], c[2]));
  const float gap = v - fmin(c[0], fmin(c[1], c[2]));
  float s = v > 0.0f ? gap / v : 0.0f;
  float h = 0.0f;
  if(gap > 0.0f)
  {
    if(c[0] >= v) h = (c[1] - c[2]) / gap;
    else if(c[1] >= v) h = 2.0f + (c[2] - c[0]) / gap;
    else h = 4.0f + (c[0] - c[1]) / gap;
    h = fmod(h + 6.0f, 6.0f);
  }

  const float hs = t_hue < 2 ? 0.0f : h * t_hue / 6.0f;
  int h0 = (int)floor(hs);
  const float hf = hs - h0;
  h0 = ((h0 % t_hue) + t_hue) % t_hue;
  const int h1 = (h0 + 1) % t_hue;

  const float s_scale = t_sat - 1;
  const float ss = clamp(s * s_scale, 0.0f, s_scale);
  const int s0 = clamp((int)floor(ss), 0, max(t_sat - 2, 0));
  const float sf = ss - s0;
  const int s1 = min(s0 + 1, t_sat - 1);

  int v0 = 0, v1 = 0;
  float vf = 0.0f;
  if(t_val >= 2)
  {
    const float v_scale = t_val - 1;
    const float vi = t_srgb ? _srgb_encode(v) : v;
    const float vs = clamp(vi * v_scale, 0.0f, v_scale);
    v0 = clamp((int)floor(vs), 0, t_val - 2);
    vf = vs - v0;
    v1 = v0 + 1;
  }

  float delta[3] = { 0.0f, 0.0f, 0.0f };
  for(int dv = 0; dv < (t_val >= 2 ? 2 : 1); dv++)
    for(int dh = 0; dh < 2; dh++)
      for(int ds = 0; ds < 2; ds++)
      {
        const float w = (dv ? vf : 1.0f - vf) * (dh ? hf : 1.0f - hf) * (ds ? sf : 1.0f - sf);
        global const float *e = data + 3 * (((size_t)(dv ? v1 : v0) * t_hue + (dh ? h1 : h0)) * t_sat
                                            + (ds ? s1 : s0));
        for(int k = 0; k < 3; k++) delta[k] += w * e[k];
      }

  h = fmod(h + delta[0] / 60.0f, 6.0f);
  if(h < 0.0f) h += 6.0f;
  s = clamp(s * delta[1], 0.0f, 1.0f);
  const float vv = t_srgb ? _srgb_decode(fmax(_srgb_encode(v) * delta[2], 0.0f)) : fmax(v * delta[2], 0.0f);

  const int sector = ((int)floor(h)) % 6;
  const float f = h - floor(h);
  const float pp = vv * (1.0f - s), q = vv * (1.0f - s * f), tt = vv * (1.0f - s * (1.0f - f));
  switch(sector)
  {
    case 0: rgb[0] = vv; rgb[1] = tt; rgb[2] = pp; break;
    case 1: rgb[0] = q; rgb[1] = vv; rgb[2] = pp; break;
    case 2: rgb[0] = pp; rgb[1] = vv; rgb[2] = tt; break;
    case 3: rgb[0] = pp; rgb[1] = q; rgb[2] = vv; break;
    case 4: rgb[0] = tt; rgb[1] = pp; rgb[2] = vv; break;
    default: rgb[0] = vv; rgb[1] = pp; rgb[2] = q; break;
  }
}

/* ---------------------------------------------------------------------- */
/* tone curve, hue preserving                                              */

static inline float _curve(global const float *lut, const float x)
{
  const float f = clamp(x, 0.0f, 1.0f) * (DCP_CURVE_SIZE - 1);
  const int i = min((int)f, DCP_CURVE_SIZE - 2);
  const float t = f - i;
  return lut[i] + t * (lut[i + 1] - lut[i]);
}

static inline void _rgb_tone(float *rgb, global const float *lut)
{
  const float hi = fmax(rgb[0], fmax(rgb[1], rgb[2]));
  const float lo = fmin(rgb[0], fmin(rgb[1], rgb[2]));
  const float thi = _curve(lut, hi), tlo = _curve(lut, lo);
  const float span = hi > lo ? hi - lo : 1.0f;
  for(int k = 0; k < 3; k++)
  {
    const float c = rgb[k];
    rgb[k] = c >= hi ? thi : c <= lo ? tlo : tlo + (thi - tlo) * (c - lo) / span;
  }
}

/* ---------------------------------------------------------------------- */
/* Dehaze, the ToneMap, LocalContrast                                      */

#define DH_STRENGTH_INV 1.25f
#define DH_MAX_BLACK_EPS 7.973634055815637e-4f
#define DH_FLARE 3.1894536789423e-8f
#define DH_MAX_SAT_FRAC 0.6f
#define DH_LOG_BIG 1.329228e36f

static inline float _tm_vignette(global const float *r, global const float *v, const int n, const float x)
{
  if(x <= r[0]) return v[0];
  for(int i = 1; i < n; i++)
    if(x <= r[i]) return v[i - 1] + (x - r[i - 1]) * (v[i] - v[i - 1]) / (r[i] - r[i - 1]);
  return v[n - 1];
}

static inline float _tm_mask_at(global const float *mask, const int pw, const int ph,
                                const float full_w, const float full_h, const float x, const float y)
{
  const float mx = clamp((x + 0.5f) * pw / full_w - 0.5f, 0.0f, pw - 1.0f);
  const float my = clamp((y + 0.5f) * ph / full_h - 0.5f, 0.0f, ph - 1.0f);
  const int x0 = min((int)mx, pw - 1), y0 = min((int)my, ph - 1);
  const int x1 = min(x0 + 1, pw - 1), y1 = min(y0 + 1, ph - 1);
  const float fx = mx - x0, fy = my - y0;
  const float top = mask[y0 * pw + x0] + fx * (mask[y0 * pw + x1] - mask[y0 * pw + x0]);
  const float bot = mask[y1 * pw + x0] + fx * (mask[y1 * pw + x1] - mask[y1 * pw + x0]);
  return top + fy * (bot - top);
}

static inline void _dh_pixel(float *rgb, const float t, const float4 a4, const float s, const float flare)
{
  const float a[3] = { a4.x, a4.y, a4.z };
  float x[3];
  for(int c = 0; c < 3; c++) x[c] = fmax(rgb[c], 0.0f);
  if(s < 0.0f)
  {
    const float k = fmax(s * DH_STRENGTH_INV, -1.0f);
    const float w = pow(t - DH_MAX_BLACK_EPS, 5.0f) / t;
    for(int c = 0; c < 3; c++)
    {
      const float hz = a[c] + w * (x[c] - a[c]);
      const float li = log2(fmin(x[c], DH_LOG_BIG) + flare);
      const float lh = log2(fmin(fmax(hz, 0.0f), DH_LOG_BIG) + flare);
      rgb[c] = fmax(exp2(clamp(li - k * (lh - li), -120.0f, 120.0f)) - flare, 0.0f);
    }
    return;
  }
  if(s <= 0.0f)
  {
    for(int c = 0; c < 3; c++) rgb[c] = x[c];
    return;
  }
  const float mx = fmax(fmax(x[0], x[1]), x[2]), mn = fmin(fmin(x[0], x[1]), x[2]);
  const float sat_in = mx > 0.0f ? (mx - mn) / mx : 0.0f;
  const float k = 1.0f + s * (1.0f / t - 1.0f);
  float j[3];
  for(int c = 0; c < 3; c++) j[c] = a[c] + k * (x[c] - a[c]);
  const float jmx = fmax(fmax(j[0], j[1]), j[2]), jmn = fmin(fmin(j[0], j[1]), j[2]);
  const float delta = jmx - jmn, v = fmax(jmx, 0.0f);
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
  const float sat = fmin(sat_in + DH_MAX_SAT_FRAC * (1.0f - sat_in), delta / v);
  const int i = (int)floor(hue);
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

static inline float _tm_e8(const float v)
{
  const float v2 = v * v;
  return 1.0f - v2 * v2 * v2 * v2;
}

static inline float _tm_bound_offset(const float offset, const float logy, const float flare_log)
{
  float orig = offset;
  if(orig > 0.0f)
  {
    const float den = -2.0f * orig;
    if(den != 0.0f && den < logy)
    {
      const float frac = clamp((-2.0f * orig - logy) / den, 0.0f, 1.0f);
      orig = orig * (1.0f - frac * frac);
    }
  }
  if(orig < 0.0f)
  {
    const float thr = flare_log - 2.0f * orig;
    const float den = flare_log - thr;
    if(den != 0.0f && logy < thr)
    {
      const float frac = clamp((logy - thr) / den, 0.0f, 1.0f);
      orig = orig * (1.0f - frac * frac);
    }
  }
  return orig;
}

static inline void _tm_pixel(float *rgb, const float mask, global const tm_stats_t *st,
                             const float hl, const float sh, const float cl)
{
  const float y = 0.30f * rgb[0] + 0.59f * rgb[1] + 0.11f * rgb[2];
  const float flare_log = log2(st->flare);
  const float eps = st->flare / 128.0f;
  const float logy = log2(fmax(y + st->flare, 0x1p-120f));
  const float w = clamp(0.5f + (logy <= st->mid ? st->lw_shadow : st->lw_highlight) * (logy - st->mid),
                        0.0f, 1.0f);
  const float shw = _tm_e8(1.0f - w), hlw = _tm_e8(w);
  const float pos_gate = hl > 0.0f ? 0.5f + 0.5f * shw : 1.0f;
  const float neg_gate = hl < 0.0f && st->pin > 0.0f ? 1.0f + st->pin * (0.5f * hlw - 0.5f) : 1.0f;
  const float mx = fmax(fmax(fabs(hl), fabs(sh)), eps);
  const float cross = (hl + sh) / mx * st->max_abs_offset;
  const float hp = fmin(mask, 0.0f) * clamp(-hl, -1.0f, 1.0f) + fabs(hl) * w * cross;
  const float sp = fmax(mask, 0.0f) * clamp(sh, -1.0f, 1.0f) + fabs(sh) * (1.0f - w) * cross;
  const float slope = logy <= st->mid ? st->line_shadow : st->line_highlight;
  const float detail = mask + logy - (slope * logy + st->mid * (1.0f - slope));
  const float clar = cl * detail * clamp(2.0f - 0.5f * (sh - hl), 1.0f, 2.0f);
  const float off = _tm_bound_offset(hp * neg_gate + sp * pos_gate
                                     + fmin(clar, 0.0f) * hlw + fmax(clar, 0.0f) * shw,
                                     logy, flare_log);
  const float yo = fmax(exp2(clamp(logy + off, -120.0f, 120.0f)) - st->flare, 0.0f);
  const float ratio = yo / fmax(y, eps);
  for(int c = 0; c < 3; c++) rgb[c] = fmax(rgb[c] * ratio, 0.0f);
}

#define LC_E0 (1.0f / 256.0f)
#define LC_E1 (1.0f / 16.0f)
#define LC_ENC 0.939451f

static inline float _lc_enc(const float v)
{
  return (sqrt(fmax(v, 0.0f) + LC_E0) - LC_E1) / LC_ENC;
}

static inline float _lc_dec(const float n)
{
  const float t = n * LC_ENC + LC_E1;
  return t * t - LC_E0;
}

static inline float _lc_mask_at(global const float *mask, const int pw, const int ph,
                                const float full_w, const float full_h, const float x, const float y)
{
  const float mx = clamp(x / full_w, 0.0f, 1.0f) * (pw - 1), my = clamp(y / full_h, 0.0f, 1.0f) * (ph - 1);
  const int x0 = min((int)mx, pw - 1), y0 = min((int)my, ph - 1);
  const int x1 = min(x0 + 1, pw - 1), y1 = min(y0 + 1, ph - 1);
  const float fx = mx - x0, fy = my - y0;
  const float top = mask[y0 * pw + x0] + fx * (mask[y0 * pw + x1] - mask[y0 * pw + x0]);
  const float bot = mask[y1 * pw + x0] + fx * (mask[y1 * pw + x1] - mask[y1 * pw + x0]);
  return top + fy * (bot - top);
}

static inline void _lc_pixel(float *rgb, const float m, const float clarity)
{
  const float a = fmin(1.0f + clarity, 1.0f);
  if(a >= 1.0f) return;
  float x[3];
  for(int c = 0; c < 3; c++) x[c] = clamp(rgb[c], 0.0f, 1.0f);
  const float y = 0.25f * x[0] + 0.5f * x[1] + 0.25f * x[2];
  const float k = a * (0.5f * a + 0.5f) * (0.5f * a + 0.5f) - 1.0f;
  const float ny = _lc_enc(y), nm = _lc_enc(m);
  const float t = 2.0f * ny - 1.0f, t2 = t * t;
  const float w1 = 1.0f - t2 * t2, w2 = w1 * w1;
  const float out = fmax(ny + w2 * w2 * k * (ny - nm), 0.0f);
  const float ratio = fmin(_lc_dec(fmin(out, 1.0f)) / fmax(y, 1.5e-5f), 2.0f);
  for(int c = 0; c < 3; c++) rgb[c] = fmin(x[c] * ratio, 1.0f);
}

/* ---------------------------------------------------------------------- */
/* the exposure stage, Saturation, Vibrance                                */

static inline float _cr_block_apply(const float v, const cr_block_t b)
{
  if(v < b.linear1) return v * b.slope1;
  const float t = (v - b.linear1) * b.linear2_inv, om = 1.0f - t;
  return t * t * (3.0f - 2.0f * t - b.slope2_linear2 * om) + (t + 0.5f + t * b.slope1_linear2) * om * om;
}

static inline float _cr_rolloff_endpoint(const float v, global const cr_exposure_t *k)
{
  float e = pow(fmax(v, 0.0f), 1.0f / 2.2f);
  for(int i = 0; i < k->fixed; i++) e = _cr_block_apply(e, k->full);
  e = _cr_block_apply(e, k->rest);
  return pow(fmax(e, 0.0f), 2.2f);
}

static inline float _cr_plus_whites_endpoint(const float v, global const cr_exposure_t *k)
{
  const float s = v * k->rolloff_gain;
  return s / (1.0f + s) * (1.0f + s * k->plus_clip_sqr_inv) * k->rolloff_gain_inv;
}

static inline void _cr_plus_whites_rgb(float *rgb, global const cr_exposure_t *k)
{
  const float hi = fmax(rgb[0], fmax(rgb[1], rgb[2]));
  const float lo = fmin(rgb[0], fmin(rgb[1], rgb[2]));
  const float span = fmax(hi - lo, 1e-10f);
  const float mlo = _cr_plus_whites_endpoint(lo, k), mhi = _cr_plus_whites_endpoint(hi, k);
  for(int c = 0; c < 3; c++) rgb[c] = mlo + (rgb[c] - lo) / span * (mhi - mlo);
}

static inline void _cr_rolloff_rgb(float *rgb, global const cr_exposure_t *k)
{
  float hi = fmax(rgb[0], fmax(rgb[1], rgb[2]));
  float lo = fmin(rgb[0], fmin(rgb[1], rgb[2]));
  const float span = fmax(hi - lo, 1e-10f);
  float frac[3];
  for(int c = 0; c < 3; c++) frac[c] = (rgb[c] - lo) / span;
  if(hi > 1.0f)
  {
    hi = 1.0f;
    lo = clamp(lo, 0.0f, 1.0f);
  }
  const float mlo = _cr_rolloff_endpoint(lo, k), mhi = _cr_rolloff_endpoint(hi, k);
  for(int c = 0; c < 3; c++) rgb[c] = mlo + frac[c] * (mhi - mlo);
}

static inline float _auto_black_channel(const float v, global const auto_black_t *k)
{
  const float t = clamp((v - k->hard) * k->hard_inv, 0.0f, 1.0f);
  if(k->soft <= 0.0f) return t;
  if(t <= k->clip) return 0.0f;
  if(t >= k->knee) return (t - k->soft) * k->soft_inv;
  const float q = t - k->clip;
  const float hv = 0.5f * (sqrt(k->a4 * q + k->bb) + k->b);
  const float r = hv > 0.0f ? clamp(q / hv, 0.0f, 1.0f) : 0.0f;
  return 0.5f * r * r;
}

static inline void _cr_exposure_rgb(float *rgb, global const cr_exposure_t *k, global const auto_black_t *black)
{
  for(int c = 0; c < 3; c++) rgb[c] *= k->gain;
  if(k->plus_whites) _cr_plus_whites_rgb(rgb, k);
  if(k->rolloff) _cr_rolloff_rgb(rgb, k);
  if(k->minus_whites)
  {
    const float y = 0.25f * rgb[0] + 0.5f * rgb[1] + 0.25f * rgb[2];
    if(y > 0.0f)
    {
      const float g = (y + pow(y, k->white_reduce + 1.0f) - y * y) / fmax(y, 1e-10f);
      for(int c = 0; c < 3; c++) rgb[c] *= g;
    }
  }
  if(k->minus_blacks)
    for(int c = 0; c < 3; c++) rgb[c] = _auto_black_channel(rgb[c], black);
  if(k->plus_blacks)
  {
    const float y = 0.25f * rgb[0] + 0.5f * rgb[1] + 0.25f * rgb[2];
    const float f = (k->c1 + 1.0f) / (y + k->c1) * (y + k->c2) / (k->c2 + 1.0f);
    const float g = (y * (y + f * (1.0f - y))) / fmax(y, 1e-10f);
    for(int c = 0; c < 3; c++) rgb[c] = fmin(rgb[c] * g, 1.0f);
  }
}

#define VIB_KR (295.0f / 1024.0f)
#define VIB_KG (729.0f / 1024.0f)
#define VIB_CR_TO_R (1458.0f / 1024.0f)
#define VIB_CR_TO_G (-590.0f / 1024.0f)
#define VIB_CB_TO_B 4.0f

static inline void _sat_apply(float *rgb, const float f)
{
  const float s1 = f / VIB_CR_TO_R, s2 = f / VIB_CB_TO_B;
  const float y = clamp(VIB_KR * rgb[0] + VIB_KG * rgb[1], 0.0f, 1.0f);
  const float cr = clamp((rgb[0] - y) * s1 + 0.5f, 0.0f, 1.0f) - 0.5f;
  const float cb = clamp((rgb[2] - y) * s2 + 0.5f, 0.0f, 1.0f) - 0.5f;
  rgb[0] = clamp(y + VIB_CR_TO_R * cr, 0.0f, 1.0f);
  rgb[1] = clamp(y + VIB_CR_TO_G * cr, 0.0f, 1.0f);
  rgb[2] = clamp(y + VIB_CB_TO_B * cb, 0.0f, 1.0f);
}

static inline void _vib_apply(float *rgb, const float v)
{
  const float r = fmax(rgb[0], 0.0f), g = fmax(rgb[1], 0.0f), b = fmax(rgb[2], 0.0f);
  const int g_lt_b = g < b;
  const float hi_gb = g_lt_b ? b : g, lo_gb = g_lt_b ? g : b;
  const int r_lowest = r < lo_gb;
  const float mn = r_lowest ? r : lo_gb, other = r_lowest ? lo_gb : r;
  const int gb_max = other < hi_gb;
  const float mx = gb_max ? hi_gb : other, md = gb_max ? other : hi_gb;
  const float span = mx - mn;
  if(span == 0.0f) return;
  const float f = (md - mn) / span;
  const float smax = 0.5f * f * f * (md - mx) + mx;
  const float smin = 0.5f * (1.0f - f) * (1.0f - f) * (md - mn) + mn;
  float h = gb_max ? 2.0f - f : f;
  if(r_lowest) h = 4.0f - h;
  if(g_lt_b) h = 6.0f - h;

  const float top = fmax(smax, 0.0f), bottom = fmax(smin, 0.0f);
  const float chroma = top - bottom;
  if(chroma == 0.0f) return;
  const float s = top > 0.0f ? chroma / top : 0.0f;
  const float ramp_t = fmin(top * 16.0f, 1.0f);
  const float ramp = (2.0f - ramp_t) * ramp_t;
  const float soft = s * (1.0f - s) * (2.0f - s * (1.0f - s));
  const float headroom = 1.0f - fmin(top, 1.0f);
  float s_new, top_new;
  if(v > 0.0f)
  {
    const float hh = h + 1.0f >= 6.0f ? h - 5.0f : h + 1.0f;
    const float skin = fmin(clamp(1.0f - 4.0f * (hh - 1.5f), 0.0f, 1.0f), clamp(hh, 0.0f, 1.0f));
    const float k = skin * (1.0f - s * s);
    const float amount = v * (1.0f + (v - 1.0f) * k);
    const float gain = amount * (5.0f / 6.0f - 17.0f / 42.0f * k);
    s_new = s / (1.0f - (1.0f - bottom) * gain * ramp * (1.0f - s));
    top_new = top * (amount * ramp * soft * 0.25f * headroom + 1.0f);
  }
  else
  {
    s_new = s * ((1.0f + v) - v * ramp * s * (0.5f * s + 0.5f)) * (1.0f + 0.25f * v);
    top_new = top * (1.0f + v * ramp * soft * headroom);
  }
  const float vmax = top_new, vmin = top_new - s_new * top_new;

  const int gt3 = h > 3.0f;
  float t = gt3 ? 6.0f - h : h;
  const int gt2 = t > 2.0f;
  t = gt2 ? 4.0f - t : t;
  const int gt1 = t > 1.0f;
  const float fr = gt1 ? 2.0f - t : t;
  const float inv = 1.0f / (fr * fr - fr + 2.0f);
  const float true_max = clamp(inv * (vmin * fr * fr * (fr - 1.0f)
                                      - vmax * (fr * fr * fr - 2.0f * fr * fr + fr - 2.0f)), 0.0f, 1.0f);
  const float true_min = clamp(inv * (vmin * (fr * fr * fr - fr * fr + 2.0f)
                                      - vmax * fr * (fr - 1.0f) * (fr - 1.0f)), 0.0f, 1.0f);
  const float mid = true_min + (true_max - true_min) * fr;
  const float a = gt1 ? mid : true_max, bb = gt1 ? true_max : mid;
  const float x = gt2 ? true_min : a, y = gt2 ? a : true_min;
  rgb[0] = x;
  rgb[1] = gt3 ? y : bb;
  rgb[2] = gt3 ? bb : y;
}

/* ---------------------------------------------------------------------- */
/* Contrast, Color Grading                                                 */

static inline float _con_srgb_encode(const float v)
{
  return v <= 0.0031308f ? 12.92f * v : 1.055f * pow(fmax(v, 0.0f), 1.0f / 2.4f) - 0.055f;
}

static inline float _con_srgb_decode(const float v)
{
  return v <= 0.04045f ? v / 12.92f : pow((fmax(v, 0.0f) + 0.055f) / 1.055f, 2.4f);
}

static inline float _con_lookup(global const float *table, const float x)
{
  const float f = clamp(x, 0.0f, 1.0f) * (CON_TABLE_SIZE - 1);
  const int i = min((int)f, CON_TABLE_SIZE - 2);
  return table[i] + (f - i) * (table[i + 1] - table[i]);
}

static inline void _con_apply(float *rgb, global const float *table)
{
  float e[3];
  for(int c = 0; c < 3; c++) e[c] = _con_srgb_encode(clamp(rgb[c], 0.0f, 1.0f));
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
  const float nhi = clamp((flo * t * t * (t - 1.0f) - (t * t * t - 2.0f * t * t + t - 2.0f) * fhi) / den, 0.0f, 1.0f);
  const float nlo = clamp((flo * (t * t * t - t * t + 2.0f) - t * (t - 1.0f) * (t - 1.0f) * fhi) / den, 0.0f, 1.0f);
  e[hi] = nhi;
  e[md] = nlo + t * (nhi - nlo);
  e[lo] = nlo;
  for(int c = 0; c < 3; c++) rgb[c] = _con_srgb_decode(e[c]);
}

static inline float _cg_srgb_decode(const float e)
{
  return e < 0.04045f ? e / 12.92f : pow((e + 0.055f) / 1.055f, 2.4f);
}

static inline float _cg_srgb_encode(const float y)
{
  return y <= 0.003131f ? 12.92f * y : 1.055f * pow(fmax(y, 0.0f), 1.0f / 2.4f) - 0.055f;
}

static inline float _cg_shaper(const float x, const float s, const float d, const float w2,
                               const int low, const float blending)
{
  const float ux = 1.0f - x, x2 = x * x;
  const float a = ux * (d * x + s) + x2;
  const float b = low ? ux * ((2.0f - s) * x + s) + x2 : ux * ((s + d - 1.0f) * x + 1.0f) + x2;
  const float sel = w2 * (x - x * b) + x * b;
  return sel + blending * (x * a - sel);
}

static inline float _cg_remap(const float x, const float a)
{
  return a * x / (a * x + 1.0f - x);
}

static inline float _cg_unremap(const float x, const float a)
{
  const float xa = x / a;
  return xa / (xa + 1.0f - x);
}

static inline void _cg_apply(float *rgb, global const cg_t *u)
{
  const int lum = u->lum_shadow != 1.0f || u->lum_shadow + u->lum_delta != 2.0f;
  for(int ch = 0; ch < 3; ch++)
  {
    const float x = _cg_remap(clamp(rgb[ch], 0.0f, 1.0f), u->balance);
    const float w = 1.0f - (2.0f * x - 1.0f) * (2.0f * x - 1.0f);
    const float w2 = w * w;
    const int low = x <= 0.5f;
    float x2 = x;
    if(lum)
    {
      float e = _cg_srgb_encode(_cg_unremap(_cg_shaper(x, u->lum_shadow, u->lum_delta, w2, low, u->blending),
                                            u->balance));
      const float l0 = u->lum_shadow, l2 = u->lum_shadow + u->lum_delta;
      if(l0 > 1.0f && e <= 0.48f) e += (l0 - 1.0f) * ((((e * 0.72338f) * e + 0.5f) * e + 0.16f) - e);
      if(l2 < 2.0f && e > 0.52f)
        e += fabs(l2 - 2.0f) * ((((e * 0.72338f - 2.17014f) * e + 2.67014f) * e - 0.38338f) - e);
      x2 = _cg_remap(_cg_srgb_decode(e), u->balance);
    }
    float y = _cg_shaper(x2, u->shadow[ch], u->delta[ch], w2, low, u->blending);
    const float k = w2 + u->blending * (w - w2);
    y += k * (_cg_remap(y, u->midtone[ch]) - y);
    y += k * (_cg_remap(y, u->midtone_lum) - y);
    y = _cg_unremap(y, u->balance);
    y = _cg_unremap(_cg_remap(_cg_remap(_cg_remap(y, u->global_nop), u->global_[ch]), u->global_lum),
                    u->global_nop);
    rgb[ch] = y;
  }
}

/* ---------------------------------------------------------------------- */
/* film colour                                                             */

#define FILM_GREY 0.184f
#define FILM_FLARE 1e-4f
#define FILM_LOG2_10 3.321928094887362f
#define FILM_LOG10_2 0.301029995663981f

static inline float _film_exp10(const float x)
{
  return exp2(x * FILM_LOG2_10);
}

// CIE L* of a luminance, white 1
static inline float _film_lstar(const float y)
{
  const float v = fmax(y, 0.0f);
  return v > 216.0f / 24389.0f ? 116.0f * cbrt(v) - 16.0f : v * (24389.0f / 27.0f);
}

static inline void _film_g(global const film_t *f, global const float *G, const float *rgb, float *g)
{
  const float s = rgb[0] + rgb[1] + rgb[2];
  const float r = s > 1e-9f ? rgb[0] / s : 1.0f / 3.0f;
  const float gg = s > 1e-9f ? rgb[1] / s : 1.0f / 3.0f;
  const int n1 = f->g_n - 1;
  const float fr = clamp(r, 0.0f, 1.0f) * n1, fg = clamp(gg, 0.0f, 1.0f) * n1;
  const int i = min((int)fr, n1 - 1), j = min((int)fg, n1 - 1);
  const float tr = fr - i, tg = fg - j;
  const int C = f->g_c;
  global const float *p00 = G + ((size_t)i * f->g_n + j) * C, *p01 = p00 + C;
  global const float *p10 = p00 + (size_t)f->g_n * C, *p11 = p10 + C;
  for(int c = 0; c < C; c++)
    g[c] = (1.0f - tr) * ((1.0f - tg) * p00[c] + tg * p01[c]) + tr * ((1.0f - tg) * p10[c] + tg * p11[c]);
}

static inline float _film_curve(global const film_t *f, global const float *curve, const int c, const float x)
{
  const float fx = (x - f->logE0) / f->logE_step;
  if(fx <= 0.0f) return curve[c];
  const int last = f->n_logE - 1;
  if(fx >= last) return curve[3 * last + c];
  const int i = (int)fx;
  const float t = fx - i;
  return curve[3 * i + c] + t * (curve[3 * (i + 1) + c] - curve[3 * i + c]);
}

static inline void _film_positive(global const film_t *f, global const float *table, const float *d, float *p)
{
  const int n = f->t_n, n1 = n - 1;
  int i[3];
  float t[3];
  for(int c = 0; c < 3; c++)
  {
    const float x = clamp(d[c], 0.0f, f->dmax[c]) / f->dmax[c] * n1;
    i[c] = min((int)x, n1 - 1);
    t[c] = x - i[c];
  }
  float v[3] = { 0.0f, 0.0f, 0.0f };
  for(int k = 0; k < 8; k++)
  {
    const int a = k >> 2, b = (k >> 1) & 1, e = k & 1;
    const float w = (a ? t[0] : 1.0f - t[0]) * (b ? t[1] : 1.0f - t[1]) * (e ? t[2] : 1.0f - t[2]);
    global const float *q = table + ((((size_t)(i[0] + a) * n + i[1] + b) * n + i[2] + e) * 3);
    for(int c = 0; c < 3; c++) v[c] += w * q[c];
  }
  for(int c = 0; c < 3; c++)
    p[c] = (_film_exp10(v[c]) - f->table_offset[c] - f->black[c]) * f->scale[c];
}

static inline void _film_apply(global const film_t *f, global const float *curves, global const float *curves0,
                               global const float *G, global const float *table,
                               float *rgb, const float ev, const float amount)
{
  const float in[3] = { fmax(rgb[0], 0.0f), fmax(rgb[1], 0.0f), fmax(rgb[2], 0.0f) };
  const float y_in = f->y_row[0] * rgb[0] + f->y_row[1] * rgb[1] + f->y_row[2] * rgb[2];
  const float y0 = f->y_row[0] * in[0] + f->y_row[1] * in[1] + f->y_row[2] * in[2];
  float g[3];
  _film_g(f, G, in, g);
  float out[3];
  if(f->bw)
  {
    const float y = y0 * _film_exp10(g[0]) * exp2(ev);
    for(int c = 0; c < 3; c++) out[c] = y;
  }
  else
  {
    float e[3], d[3];
    for(int c = 0; c < 3; c++)
    {
      e[c] = log10(fmax(y0, 1e-7f)) + g[c] + ev * FILM_LOG10_2 + f->exp_offset[c];
      d[c] = _film_curve(f, curves, c, e[c]);
    }
    if(f->has_dir)
    {
      float s[3];
      for(int k = 0; k < 3; k++) s[k] = f->reversal ? f->dmax_curves[k] - d[k] : d[k];
      if(f->lm_donor)
        for(int k = 0; k < 3; k++) s[k] = s[k] * (f->lm_K[k] + f->lm_Dref[k]) / (f->lm_K[k] + s[k]);
      for(int m = 0; m < 3; m++)
      {
        float c = s[0] * f->M[m] + s[1] * f->M[3 + m] + s[2] * f->M[6 + m];
        if(f->lm_recv) c = c * (f->lm_Kr[m] + f->lm_cref[m]) / (f->lm_Kr[m] + c);
        d[m] = _film_curve(f, curves0, m, e[m] - c);
      }
    }
    float p[3];
    _film_positive(f, table, d, p);
    const float inv = 1.0f / f->gamma;
    for(int c = 0; c < 3; c++) p[c] = FILM_GREY * pow((fmax(p[c], 0.0f) + FILM_FLARE) / FILM_GREY, inv);
    const float y_p = fmax(f->y_row[0] * p[0] + f->y_row[1] * p[1] + f->y_row[2] * p[2], 1e-9f);
    const float w = f->toe ? clamp(_film_lstar(y_p) / fmax(_film_lstar(y_in), 1e-6f), 0.0f, 1.0f) : 1.0f;
    for(int c = 0; c < 3; c++)
    {
      const float o = p[c] * (y_in / y_p);
      out[c] = y_in + f->sat * w * (o - y_in);
    }
  }
  for(int c = 0; c < 3; c++) rgb[c] = clamp(rgb[c] + amount * (out[c] - rgb[c]), 0.0f, 1.0f);
}

/* ---------------------------------------------------------------------- */
/* the kernels, in the pipe's order                                        */

// working RGB -> ProPhoto (rows m0..m2), then the HueSatMap and the stage's
// scale (buf - b_scene) x base unless Dehaze comes first
kernel void
dcpprofile_forward(read_only image2d_t in, write_only image2d_t out, const int w, const int h,
                   const float4 m0, const float4 m1, const float4 m2,
                   const int4 hsm_dims, global const float *hsm, const int finish,
                   const float b_scene, const float base)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  float c[3] = { m0.x * px.x + m0.y * px.y + m0.z * px.z,
                 m1.x * px.x + m1.y * px.y + m1.z * px.z,
                 m2.x * px.x + m2.y * px.y + m2.z * px.z };
  if(finish)
  {
    if(hsm_dims.x > 0) _apply_table(hsm_dims, hsm, c);
    for(int k = 0; k < 3; k++) c[k] = (c[k] - b_scene) * base;
  }
  write_imagef(out, (int2)(i, j), _rgb(c, px.w));
}

// Dehaze from its map (pw x ph; use: there is one), the vignetting undone
// around it (vig_n knots of vig, radii then values), then the HueSatMap and
// the scale
kernel void
dcpprofile_dehaze(read_only image2d_t in, write_only image2d_t out, const int w, const int h,
                  global const float *map, const int pw, const int ph, const float4 airlight,
                  const float amount, const float flare, const int use, global const float *vig, const int vig_n,
                  const int rx, const int ry, const float full_w, const float full_h, const float in_scale,
                  const int4 hsm_dims, global const float *hsm, const float b_scene, const float base)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  const float x = rx + i, y = ry + j;
  const float inv_diag = 1.0f / hypot(0.5f * full_w, 0.5f * full_h);
  const float v = vig_n > 0 ? _tm_vignette(vig, vig + 12, vig_n,
                                           hypot(x + 0.5f - 0.5f * full_w, y + 0.5f - 0.5f * full_h) * inv_diag)
                            : 1.0f;
  float c[3] = { px.x, px.y, px.z };
  if(use)
  {
    for(int k = 0; k < 3; k++) c[k] = c[k] * in_scale * v;
    _dh_pixel(c, _tm_mask_at(map, pw, ph, full_w, full_h, x, y), airlight, amount, flare);
    const float out_scale = 1.0f / (in_scale * v);
    for(int k = 0; k < 3; k++) c[k] = c[k] * out_scale;
  }
  if(hsm_dims.x > 0) _apply_table(hsm_dims, hsm, c);
  for(int k = 0; k < 3; k++) c[k] = (c[k] - b_scene) * base;
  write_imagef(out, (int2)(i, j), _rgb(c, px.w));
}

// highlights / shadows / positive Clarity from the mask (pw x ph)
kernel void
dcpprofile_tonemap(read_only image2d_t in, write_only image2d_t out, const int w, const int h,
                   global const float *mask, const int pw, const int ph, global const tm_stats_t *st,
                   const float hl, const float sh, const float clarity, const int rx, const int ry,
                   const float full_w, const float full_h, const float in_scale, const float out_scale)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  float c[3] = { px.x * in_scale, px.y * in_scale, px.z * in_scale };
  const float m = _tm_mask_at(mask, pw, ph, full_w, full_h, rx + i, ry + j);
  _tm_pixel(c, m, st, hl, sh, clarity);
  for(int k = 0; k < 3; k++) c[k] = c[k] * out_scale;
  write_imagef(out, (int2)(i, j), _rgb(c, px.w));
}

// the exposure stage and Saturation
kernel void
dcpprofile_exposure(read_only image2d_t in, write_only image2d_t out, const int w, const int h,
                    global const cr_exposure_t *k, global const auto_black_t *black, const float in_scale,
                    const float saturation)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  float c[3] = { px.x * in_scale, px.y * in_scale, px.z * in_scale };
  _cr_exposure_rgb(c, k, black);
  if(saturation != 1.0f) _sat_apply(c, saturation);
  write_imagef(out, (int2)(i, j), _rgb(c, px.w));
}

// negative Clarity from the mask (pw x ph)
kernel void
dcpprofile_localcontrast(read_only image2d_t in, write_only image2d_t out, const int w, const int h,
                         global const float *mask, const int pw, const int ph, const float amount,
                         const int rx, const int ry, const float full_w, const float full_h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  float c[3] = { px.x, px.y, px.z };
  _lc_pixel(c, _lc_mask_at(mask, pw, ph, full_w, full_h, rx + i, ry + j), amount);
  write_imagef(out, (int2)(i, j), _rgb(c, px.w));
}

// clip -> LookTable (or the film) -> Vibrance -> tone curve -> Contrast ->
// Color Grading -> working RGB (rows b0..b2), to roi_out (w x h at ox, oy)
kernel void
dcpprofile_final(read_only image2d_t in, write_only image2d_t out, const int w, const int h,
                 const int ox, const int oy, const int film, global const film_t *film_data,
                 global const float *curves, global const float *curves0, global const float *G,
                 global const float *table, const float film_ev, const float film_amount,
                 const int4 look_dims, global const float *look, const float vibrance,
                 const int use_curve, global const float *curve, const int use_con, global const float *con,
                 const int grade, global const cg_t *cg, const float4 b0, const float4 b1, const float4 b2)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i + ox, j + oy));
  float c[3] = { clamp(px.x, 0.0f, 1.0f), clamp(px.y, 0.0f, 1.0f), clamp(px.z, 0.0f, 1.0f) };
  if(film)
    _film_apply(film_data, curves, curves0, G, table, c, film_ev, film_amount);
  else if(look_dims.x > 0)
  {
    _apply_table(look_dims, look, c);
    for(int k = 0; k < 3; k++) c[k] = clamp(c[k], 0.0f, 1.0f);
  }
  if(vibrance != 0.0f) _vib_apply(c, vibrance);
  if(use_curve) _rgb_tone(c, curve);
  if(use_con) _con_apply(c, con);
  if(grade) _cg_apply(c, cg);
  const float4 o = (float4)(b0.x * c[0] + b0.y * c[1] + b0.z * c[2],
                            b1.x * c[0] + b1.y * c[1] + b1.z * c[2],
                            b2.x * c[0] + b2.y * c[1] + b2.z * c[2], px.w);
  write_imagef(out, (int2)(i, j), o);
}

/* ---------------------------------------------------------------------- */
/* Texture (dcpprofile_texture.h's _tex_apply)                             */

static inline float _tex_encode(const float x)
{
  const float v = fmax(x, 0.0f);
  if(v > 1.0f) return 0.212745f * v + 0.787255f;
  const float num = (((((-254.649307f * v + 1163.065186f) * v + 5989.896973f) * v + 1033.529297f) * v
                      + 21.488216f) * v + 0.000002f);
  const float den = ((5938.120117f * v + 1917.611084f) * v + 97.229477f) * v + 1.0f;
  return num / den;
}

static inline float _tex_decode(const float y)
{
  const float v = fmax(y, 0.0f);
  const float p = (((((((0.388861f * v - 0.582884f) * v + 0.724054f) * v - 0.094304f) * v + 0.253228f) * v
                     + 0.157056f) * v + 0.107446f) * v + 0.046513f) * v;
  return clamp(p, 0.0f, 1.0f);
}

// the encoded YCC in place of the RGB
kernel void
dcpprofile_tex_encode(read_only image2d_t in, write_only image2d_t out, const int w, const int h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  const float er = _tex_encode(clamp(px.x, 0.0f, 1.0f));
  const float eg = _tex_encode(clamp(px.y, 0.0f, 1.0f));
  const float eb = _tex_encode(clamp(px.z, 0.0f, 1.0f));
  const float y = 0.25f * er + 0.75f * eg;
  write_imagef(out, (int2)(i, j), (float4)(y, 0.5f * (y - er) + 0.5f, 0.5f * (y - eb) + 0.5f, px.w));
}

// a resample (dcpprofile_tonemap.h's _tm_resample_k): along x through the
// taps (index, weight; taps per output) to tmp (dw x sh), then along y to out
// (dw x dh). Each sample is scale x the pixel, or with lc LocalContrast's
// encoding of it.
kernel void
dcpprofile_resample_x(read_only image2d_t in, global float4 *tmp, const int sh, const int dw,
                      global const int *index, global const float *weight, const int taps,
                      const int lc, const float scale)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= dw || y >= sh) return;
  float4 acc = 0.0f;
  for(int t = 0; t < taps; t++)
  {
    const float4 px = read_imagef(in, sampleri, (int2)(index[x * taps + t], y));
    const float4 v = lc ? (float4)(_lc_enc(clamp(px.x, 0.0f, 1.0f)), _lc_enc(clamp(px.y, 0.0f, 1.0f)),
                                   _lc_enc(clamp(px.z, 0.0f, 1.0f)), 0.0f)
                        : px * scale;
    acc += weight[x * taps + t] * v;
  }
  tmp[(size_t)y * dw + x] = acc;
}

kernel void
dcpprofile_resample_y(global const float4 *tmp, global float4 *out, const int dw, const int dh,
                      global const int *index, global const float *weight, const int taps)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= dw || y >= dh) return;
  float4 acc = 0.0f;
  for(int t = 0; t < taps; t++)
    acc += weight[y * taps + t] * tmp[(size_t)index[y * taps + t] * dw + x];
  out[(size_t)y * dw + x] = acc;
}

// the statistics' blocks (dcpprofile.c's _blocks): ds x ds sums of R, G, B
// and of the luminance (row y)
kernel void
dcpprofile_blocks(read_only image2d_t in, global float4 *out, const int ds, const int ds_w, const int ds_h,
                  const float4 y)
{
  const int x = get_global_id(0);
  const int k = get_global_id(1);
  if(x >= ds_w || k >= ds_h) return;
  float acc[3] = { 0.0f, 0.0f, 0.0f }, lum = 0.0f;
  for(int j = k * ds; j < (k + 1) * ds; j++)
    for(int i = x * ds; i < (x + 1) * ds; i++)
    {
      const float4 px = read_imagef(in, sampleri, (int2)(i, j));
      acc[0] += px.x;
      acc[1] += px.y;
      acc[2] += px.z;
      lum += y.x * px.x + y.y * px.y + y.z * px.z;
    }
  out[(size_t)k * ds_w + x] = (float4)(acc[0], acc[1], acc[2], lum);
}

// the statistics image's camera proxy (dcpprofile.c's _cam_blocks): ds x ds
// means of the raw camera RGB (rows r0..r2 from the module's input), times
// the block's vignetting, clipped to the raw white per pixel
kernel void
dcpprofile_camblocks(read_only image2d_t in, global float4 *out, const int ds, const int bw, const int bh,
                     const float4 r0, const float4 r1, const float4 r2, global const float *vig)
{
  const int x = get_global_id(0);
  const int k = get_global_id(1);
  if(x >= bw || k >= bh) return;
  const float v = vig[(size_t)k * bw + x];
  float4 acc = (float4)0.0f;
  for(int j = k * ds; j < (k + 1) * ds; j++)
    for(int i = x * ds; i < (x + 1) * ds; i++)
    {
      const float4 px = read_imagef(in, sampleri, (int2)(i, j));
      const float4 c = (float4)(dot(r0.xyz, px.xyz), dot(r1.xyz, px.xyz), dot(r2.xyz, px.xyz), 0.0f);
      acc += clamp(v * c, 0.0f, 1.0f);
    }
  out[(size_t)k * bw + x] = acc / (float)(ds * ds);
}

kernel void
dcpprofile_tex_load(read_only image2d_t in, global float4 *out, const int w, const int h)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  out[(size_t)y * w + x] = read_imagef(in, sampleri, (int2)(x, y));
}

// the products for the guided filter: Y x (Y, C1, C2)
kernel void
dcpprofile_tex_products(global float4 *s0, global float4 *s1, const int w, const int h)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  const size_t k = (size_t)y * w + x;
  const float4 s = s0[k];
  s1[k] = (float4)(s.x * s.x, s.x * s.y, s.x * s.z, 0.0f);
}

// box means of radius r, edges replicated: along x, then along y
kernel void
dcpprofile_tex_box_h(global const float4 *in, global float4 *out, const int w, const int h, const int r)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  global const float4 *row = in + (size_t)y * w;
  float4 acc = 0.0f;
  for(int d = -r; d <= r; d++) acc += row[clamp(x + d, 0, w - 1)];
  out[(size_t)y * w + x] = acc * (1.0f / (2 * r + 1));
}

kernel void
dcpprofile_tex_box_v(global const float4 *in, global float4 *out, const int w, const int h, const int r)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  float4 acc = 0.0f;
  for(int d = -r; d <= r; d++) acc += in[(size_t)clamp(y + d, 0, h - 1) * w + x];
  out[(size_t)y * w + x] = acc * (1.0f / (2 * r + 1));
}

// a_c, b_c in place of the means
kernel void
dcpprofile_tex_ab(global float4 *s0, global float4 *s1, const int w, const int h, const float eps)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  const size_t k = (size_t)y * w + x;
  const float s[6] = { s0[k].x, s0[k].y, s0[k].z, s1[k].x, s1[k].y, s1[k].z };
  const float my = s[0], var = s[3] - my * my;
  float a[3], b[3];
  for(int c = 0; c < 3; c++)
  {
    a[c] = (s[3 + c] - my * s[c]) / (var + eps);
    b[c] = s[c] - a[c] * my;
  }
  s0[k] = (float4)(a[0], a[1], a[2], 0.0f);
  s1[k] = (float4)(b[0], b[1], b[2], 0.0f);
}

// back to the render (through the taps when the proxy is smaller), the
// composite with gain g, decoded
kernel void
dcpprofile_tex_composite(read_only image2d_t ycc, write_only image2d_t out, const int w, const int h,
                         global const float4 *sa, global const float4 *sb, const int pw, const int up,
                         global const int *xi, global const float *xw, const int xtaps,
                         global const int *yi, global const float *yw, const int ytaps, const float g)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  float ab[6] = { 0.0f };
  if(up)
  {
    for(int ty = 0; ty < ytaps; ty++)
    {
      const float wy = yw[j * ytaps + ty];
      const size_t row = (size_t)yi[j * ytaps + ty] * pw;
      for(int tx = 0; tx < xtaps; tx++)
      {
        const float wt = wy * xw[i * xtaps + tx];
        const size_t q = row + xi[i * xtaps + tx];
        const float4 a = sa[q], b = sb[q];
        ab[0] += wt * a.x;
        ab[1] += wt * a.y;
        ab[2] += wt * a.z;
        ab[3] += wt * b.x;
        ab[4] += wt * b.y;
        ab[5] += wt * b.z;
      }
    }
  }
  else
  {
    const size_t q = (size_t)j * w + i;
    const float4 a = sa[q], b = sb[q];
    ab[0] = a.x;
    ab[1] = a.y;
    ab[2] = a.z;
    ab[3] = b.x;
    ab[4] = b.y;
    ab[5] = b.z;
  }
  const float4 px = read_imagef(ycc, sampleri, (int2)(i, j));
  const float y = px.x;
  float q[3];
  for(int c = 0; c < 3; c++) q[c] = clamp(ab[c] * y + ab[3 + c], 0.0f, 1.0f);
  const float o_r = y - (2.0f * px.y - 1.0f), o_b = y - (2.0f * px.z - 1.0f);
  const float o_g = (y - 0.25f * o_r) * 1.33333f;
  const float br = q[0] - (2.0f * q[1] - 1.0f), bb = q[0] - (2.0f * q[2] - 1.0f);
  const float bg = (q[0] - 0.25f * br) * 1.33333f;
  write_imagef(out, (int2)(i, j), (float4)(_tex_decode(br + g * (o_r - br)), _tex_decode(bg + g * (o_g - bg)),
                                           _tex_decode(bb + g * (o_b - bb)), px.w));
}
