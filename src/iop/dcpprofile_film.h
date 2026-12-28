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
 * Film colour for dcpprofile.c, in the LookTable's slot (basictones-reference
 * FILM_COLOUR_DESIGN_2026-10-21 §9; the twin is tools/filmcolour_proto.py's
 * Film, the tables are tools/filmcolour_bake.py's, written by tools/emit_film.py
 * to data/film/<stock>.film). Per pixel, on linear ProPhoto in [0, 1]:
 *
 *  1. the layers' log exposures: log10 Y + G(r, g) + the film's exposure, G a
 *     65 x 65 table over the chromaticity (r, g) = (R, G) / (R + G + B): a smooth
 *     spectrum per chromaticity through the stock's spectral sensitivities,
 *     18.4 % grey at log E 0 on every layer;
 *  2. the characteristic curves with spektrafilm's DIR couplers, pointwise:
 *     d = D(log E), log E_m - sum_k M_km silver_k, d = D0(that), the silver being
 *     d on a negative and D-max - d on a slide; data version 2 adds spektrafilm's
 *     Langmuir saturation, on the donor's silver for a negative and on the
 *     inhibitor that arrives for a slide (spektra_sim.c's model), version 3 is
 *     linear again;
 *  3. the positive: the print on the stock's paper (or the slide itself, or the
 *     print film for a cinema negative), a 33^3 table over the densities holding
 *     log10 of it, the positive's black (that of a clear negative) at 0;
 *  4. the tone rule: a flare floor of 1e-4, each channel through
 *     0.184 (P / 0.184)^(1 / gamma), gamma the positive's neutral slope at grey
 *     (the midtones back at the scene's contrast, the film's toe and shoulder
 *     kept);
 *  5. luminance from the input: P Y(in) / Y(P), then chroma x sat at constant
 *     luminance (sat: the photos' mean chroma kept, per stock), then the strength.
 *     From data version 4 the chroma is also x min(1, L*(Y(P)) / L*(Y(in))): where
 *     the film is darker than the input, a colour it renders nearly black is not
 *     lifted to the input's lightness with its whole tint.
 *
 * A black-and-white stock is one layer: Y 10^G(r, g) 2^EV as a neutral, the film's
 * own channel mixer; the tone stays the profile's.
 *
 * The data is derived from spektrafilm's profiles (CC BY-SA 4.0, Andrea Volpato,
 * data/film/SPEKTRAFILM_LICENSE.txt) and, for Tri-X 400, Kodak's datasheet F-4017.
 * Each bake is a data version (emit_film.py's DATA): the newest in data/film/,
 * older ones in data/film/v<N>/, so an edit keeps the version it was made with.
 ***/

#define FILM_GREY 0.184f
#define FILM_FLARE 1e-4f
#define FILM_NAME_LEN 64
#define FILM_LOG2_10 3.321928094887362f
#define FILM_LOG10_2 0.301029995663981f

static inline float _film_exp10(const float x)
{
  return exp2f(x * FILM_LOG2_10);
}

// CIE L* of a luminance, white 1
static inline float _film_lstar(const float y)
{
  const float v = MAX(y, 0.0f);
  return v > 216.0f / 24389.0f ? 116.0f * cbrtf(v) - 16.0f : v * (24389.0f / 27.0f);
}

typedef struct dcp_film_t
{
  int stock;              // the dt_iop_dcpprofile_film_t loaded, -1 none
  int bw, reversal, has_dir;
  int n_logE, g_n, g_c, t_n;
  float gamma, sat, logE0, logE_step;
  float black[3], scale[3], table_offset[3], exp_offset[3], dmax[3], dmax_curves[3];
  float M[9];             // [donor layer][receiver layer]
  float y_row[3];         // ProPhoto's luminance
  int lm_donor, lm_recv;  // the couplers' Langmuir saturation: on the donor, on the receiver
  float lm_K[3], lm_Dref[3], lm_Kr[3], lm_cref[3];
  int toe;                // the toe's colour muted (data version 4 on); before the name, so the GPU sees it
  char name[FILM_NAME_LEN];
  float *curves, *curves0;  // [n_logE][3]
  float *G;               // [g_n][g_n][g_c]
  float *table;           // [t_n][t_n][t_n][3], log10 of the positive + table_offset
  int version;            // the data version loaded
} dcp_film_t;

static void _film_free(dcp_film_t *f)
{
  dt_free_align(f->curves);
  dt_free_align(f->curves0);
  dt_free_align(f->G);
  dt_free_align(f->table);
  f->curves = f->curves0 = f->G = f->table = NULL;
  f->stock = -1;
}

static gboolean _film_read(FILE *fp, void *dst, const size_t size)
{
  return fread(dst, 1, size, fp) == size;
}

// uint16 q -> lo + q scale
static float *_film_read_q16(FILE *fp, const size_t n, const float lo, const float scale)
{
  uint16_t *q = g_try_malloc(n * sizeof(uint16_t));
  float *out = dt_alloc_align_float(n);
  const gboolean ok = q && out && _film_read(fp, q, n * sizeof(uint16_t));
  if(ok)
    for(size_t i = 0; i < n; i++) out[i] = lo + (float)GUINT16_FROM_LE(q[i]) * scale;
  g_free(q);
  if(!ok)
  {
    dt_free_align(out);
    return NULL;
  }
  return out;
}

// the stock's file (tools/emit_film.py's layout) of data version `version`;
// FALSE and nothing loaded on any error
static gboolean _film_load(dcp_film_t *f, const char *path, const int stock, const int version)
{
  _film_free(f);
  FILE *fp = g_fopen(path, "rb");
  if(!fp) return FALSE;
  char magic[8];
  int32_t file_version, ints[7], lm[2];
  float consts[8], arrays[18], lm_arrays[12];
  gboolean ok = _film_read(fp, magic, 8) && !memcmp(magic, "DTFILM2", 8)
                && _film_read(fp, &file_version, sizeof(file_version)) && file_version == version
                && _film_read(fp, ints, sizeof(ints)) && _film_read(fp, consts, sizeof(consts))
                && _film_read(fp, arrays, sizeof(arrays)) && _film_read(fp, f->M, sizeof(f->M))
                && _film_read(fp, f->y_row, sizeof(f->y_row)) && _film_read(fp, lm, sizeof(lm))
                && _film_read(fp, lm_arrays, sizeof(lm_arrays)) && _film_read(fp, f->name, FILM_NAME_LEN);
  if(ok)
  {
    f->lm_donor = lm[0];
    f->lm_recv = lm[1];
    for(int c = 0; c < 3; c++)
    {
      f->lm_K[c] = lm_arrays[c];
      f->lm_Dref[c] = lm_arrays[3 + c];
      f->lm_Kr[c] = lm_arrays[6 + c];
      f->lm_cref[c] = lm_arrays[9 + c];
    }
    f->bw = ints[0];
    f->reversal = ints[1];
    f->has_dir = ints[2];
    f->n_logE = ints[3];
    f->g_n = ints[4];
    f->g_c = ints[5];
    f->t_n = ints[6];
    f->gamma = consts[0];
    f->sat = consts[1];
    f->logE0 = consts[2];
    f->logE_step = consts[3];
    for(int c = 0; c < 3; c++)
    {
      f->black[c] = arrays[c];
      f->scale[c] = arrays[3 + c];
      f->table_offset[c] = arrays[6 + c];
      f->exp_offset[c] = arrays[9 + c];
      f->dmax[c] = arrays[12 + c];
      f->dmax_curves[c] = arrays[15 + c];
    }
    f->name[FILM_NAME_LEN - 1] = '\0';
    ok = f->g_n > 1 && (f->g_c == 1 || f->g_c == 3)
         && (f->bw || (f->n_logE > 1 && f->t_n > 1 && f->gamma > 0.0f && f->logE_step > 0.0f));
  }
  if(ok && !f->bw)
  {
    const size_t n = 3 * (size_t)f->n_logE;
    f->curves = dt_alloc_align_float(n);
    f->curves0 = dt_alloc_align_float(n);
    ok = f->curves && f->curves0 && _film_read(fp, f->curves, n * sizeof(float))
         && _film_read(fp, f->curves0, n * sizeof(float));
  }
  if(ok) ok = (f->G = _film_read_q16(fp, (size_t)f->g_n * f->g_n * f->g_c, consts[4], consts[5])) != NULL;
  if(ok && !f->bw)
    ok = (f->table = _film_read_q16(fp, (size_t)f->t_n * f->t_n * f->t_n * 3, consts[6], consts[7])) != NULL;
  fclose(fp);
  if(!ok)
  {
    _film_free(f);
    return FALSE;
  }
  f->stock = stock;
  f->version = version;
  f->toe = version >= 4;
  return TRUE;
}

// G at the pixel's chromaticity, bilinear (scipy's RegularGridInterpolator over linspace(0, 1, g_n))
static inline void _film_g(const dcp_film_t *f, const float rgb[3], float g[3])
{
  const float s = rgb[0] + rgb[1] + rgb[2];
  const float r = s > 1e-9f ? rgb[0] / s : 1.0f / 3.0f;
  const float gg = s > 1e-9f ? rgb[1] / s : 1.0f / 3.0f;
  const int n1 = f->g_n - 1;
  const float fr = CLAMPS(r, 0.0f, 1.0f) * n1, fg = CLAMPS(gg, 0.0f, 1.0f) * n1;
  const int i = MIN((int)fr, n1 - 1), j = MIN((int)fg, n1 - 1);
  const float tr = fr - i, tg = fg - j;
  const int C = f->g_c;
  const float *p00 = f->G + ((size_t)i * f->g_n + j) * C, *p01 = p00 + C;
  const float *p10 = p00 + (size_t)f->g_n * C, *p11 = p10 + C;
  for(int c = 0; c < C; c++)
    g[c] = (1.0f - tr) * ((1.0f - tg) * p00[c] + tg * p01[c]) + tr * ((1.0f - tg) * p10[c] + tg * p11[c]);
}

// one channel of a characteristic curve at log exposure x (np.interp: clamped at the ends)
static inline float _film_curve(const dcp_film_t *f, const float *curve, const int c, const float x)
{
  const float fx = (x - f->logE0) / f->logE_step;
  if(fx <= 0.0f) return curve[c];
  const int last = f->n_logE - 1;
  if(fx >= last) return curve[3 * last + c];
  const int i = (int)fx;
  const float t = fx - i;
  return curve[3 * i + c] + t * (curve[3 * (i + 1) + c] - curve[3 * i + c]);
}

// the positive at negative densities d, trilinear in log10
static inline void _film_positive(const dcp_film_t *f, const float d[3], float p[3])
{
  const int n = f->t_n, n1 = n - 1;
  int i[3];
  float t[3];
  for(int c = 0; c < 3; c++)
  {
    const float x = CLAMPS(d[c], 0.0f, f->dmax[c]) / f->dmax[c] * n1;
    i[c] = MIN((int)x, n1 - 1);
    t[c] = x - i[c];
  }
  float v[3] = { 0.0f, 0.0f, 0.0f };
  for(int k = 0; k < 8; k++)
  {
    const int a = k >> 2, b = (k >> 1) & 1, e = k & 1;
    const float w = (a ? t[0] : 1.0f - t[0]) * (b ? t[1] : 1.0f - t[1]) * (e ? t[2] : 1.0f - t[2]);
    const float *q = f->table + ((((size_t)(i[0] + a) * n + i[1] + b) * n + i[2] + e) * 3);
    for(int c = 0; c < 3; c++) v[c] += w * q[c];
  }
  for(int c = 0; c < 3; c++)
    p[c] = (_film_exp10(v[c]) - f->table_offset[c] - f->black[c]) * f->scale[c];
}

// the stage on one pixel of linear ProPhoto in [0, 1], in place; ev the film's
// exposure, amount the strength (0 .. 1)
static inline void _film_apply(const dcp_film_t *f, float rgb[3], const float ev, const float amount)
{
  const float in[3] = { MAX(rgb[0], 0.0f), MAX(rgb[1], 0.0f), MAX(rgb[2], 0.0f) };
  const float y_in = f->y_row[0] * rgb[0] + f->y_row[1] * rgb[1] + f->y_row[2] * rgb[2];
  const float y0 = f->y_row[0] * in[0] + f->y_row[1] * in[1] + f->y_row[2] * in[2];
  float g[3];
  _film_g(f, in, g);
  float out[3];
  if(f->bw)
  {
    const float y = y0 * _film_exp10(g[0]) * exp2f(ev);
    for(int c = 0; c < 3; c++) out[c] = y;
  }
  else
  {
    float e[3], d[3];
    for(int c = 0; c < 3; c++)
    {
      e[c] = log10f(MAX(y0, 1e-7f)) + g[c] + ev * FILM_LOG10_2 + f->exp_offset[c];
      d[c] = _film_curve(f, f->curves, c, e[c]);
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
        d[m] = _film_curve(f, f->curves0, m, e[m] - c);
      }
    }
    float p[3];
    _film_positive(f, d, p);
    const float inv = 1.0f / f->gamma;
    for(int c = 0; c < 3; c++) p[c] = FILM_GREY * powf((MAX(p[c], 0.0f) + FILM_FLARE) / FILM_GREY, inv);
    const float y_p = MAX(f->y_row[0] * p[0] + f->y_row[1] * p[1] + f->y_row[2] * p[2], 1e-9f);
    const float w = f->toe ? CLAMPS(_film_lstar(y_p) / MAX(_film_lstar(y_in), 1e-6f), 0.0f, 1.0f) : 1.0f;
    for(int c = 0; c < 3; c++)
    {
      const float o = p[c] * (y_in / y_p);
      out[c] = y_in + f->sat * w * (o - y_in);
    }
  }
  for(int c = 0; c < 3; c++) rgb[c] = CLAMPS(rgb[c] + amount * (out[c] - rgb[c]), 0.0f, 1.0f);
}
