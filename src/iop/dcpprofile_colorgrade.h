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
 * Lightroom's Color Grading, for dcpprofile.c: Camera Raw's SplitTone stage
 * and its uniforms from the sliders. Transcribed from a running Lightroom
 * (basictones-reference/codex note 22, tools/splittone_ref.py: the pixel
 * function within 9.2e-6 of the GPU dump); the slider rule and its Python
 * twin are basictones-reference/tools/colorgrade.py (FINDINGS 2.35).
 *
 * Camera Raw runs it as its own dispatch after the profile's LookTable and
 * tone curve, on display-referred linear ProPhoto pinned to [0, 1]. Per
 * channel, with M(x, a) = a x / (1 + (a - 1) x) and M(., 1/a) its inverse:
 *   x = M(c, balance)                      balance moves the split point
 *   w = 1 - (2x - 1)^2                     the midtone band
 *   y = shaper(x; S, D)                    shadow / highlight tints
 *   y += k (M(y, midtone) - y),  k = w^2 + blending (w - w^2)
 *   y = M(y, 1 / balance), then the global remap
 * The shaper is a cubic per half (band-limited by w^2) crossfaded by
 * blending with one cubic over the whole range; its slope at 0 is S, at 1
 * it is 3 - (S + D), and S = 1, S + D = 2 is the identity.
 *
 * The uniforms are a function of the sliders alone (bit-identical on two
 * photos), captured at: balance 0 / +50, blending 50 / 100, shadows and
 * highlights saturation 25 / 50, midtones and global 25:
 *   balance alpha = (1 - p) / p, p = srgb_decode(0.5 - 0.004 balance)
 *   shadow tint t = 2.205 sat/100 (v - Y(v)), v = hsv(hue, 1, 1), Y ProPhoto
 *     luminance (a luminance-neutral tint): S = 1 + t
 *   highlight tint t' = 2.07 sat/100 (v - Y(v)): S + D = 2 + t'
 *   both tints scale with blending: x1 at 0 and 50, x1/0.9 at 100
 *   blending uniform 0 at 0, 0.3 at 50, 1 at 100: 0.3 + 0.7 x (2x - 1) above
 *     50 (x = blending / 100; 0.5625 at 75, S2b), 0.4 x (1 + x) below (0.125
 *     at 25, S2b's corners; the quadratic through 0, 25 and 50)
 *   midtone / global alpha = (1 + k v) / (1 - k v), v = 2 hsv(hue) - 1,
 *     k = 0.28 sat/100
 * The tint at blending 0 (CG_TINT0) comes from the exports, not a capture: the
 * twin reaches the base render's own score there and nowhere else on a grid.
 * S2b's 25 captures (balance +-100, saturation to 100, blending above 50,
 * the Lum sliders; codex splittone_ref.uniforms_from_ui, exact to 5.3e-8)
 * confirmed the rules above and added:
 *   the shadow tint's largest S is capped at 2.5 (all of S shifted down)
 *   the luminance pass, before the colour pass: the same shaper with the
 *     scalars S = 1 + k shadows lum, S + D = 2 + k highlights lum, k = 0.007
 *     towards the middle (shadows up, highlights down) and 0.01 away from it
 *     (S2b's corners: shadows -100 -> S = 0, highlights +100 -> S + D = 3),
 *     then in sRGB-encoded values a cubic lift of the shadows (e <= 0.48)
 *     by (S - 1) and of the highlights (e > 0.52) by (2 - (S + D)); the
 *     colour pass then shapes the result, with the first x's band weights
 *   midtones / global lum: one more remap after the per-channel one,
 *     alpha = (1 + 0.0024 lum) / (1 - 0.0024 lum)
 * The luma is ProPhoto's with blue 0, as 295/1024, 729/1024 (S2b).
 ***/

#define CG_K_SHADOW 2.205f
#define CG_K_HIGHLIGHT 2.07f
#define CG_K_REMAP 0.28f
#define CG_BALANCE_STEP 0.004f
#define CG_TINT0 1.0f
#define CG_SHADOW_CAP 2.5f
#define CG_K_LUM 0.007f      // a lum knot towards the middle
#define CG_K_LUM_OUT 0.01f   // and away from it
#define CG_K_LUM_REMAP 0.0024f

typedef struct dt_cg_t
{
  float balance;        // balance remap alpha
  float blending;       // the shaper's crossfade
  float shadow[3];      // S per channel
  float delta[3];       // D per channel
  float midtone[3];     // midtone remap alpha per channel
  float global[3];      // global remap alpha per channel
  float global_nop;     // the global remap's frame: balance alpha at 0
  float lum_shadow, lum_delta;  // the luminance pass's S and D
  float midtone_lum, global_lum;  // the lum sliders' remap alphas
} dt_cg_t;

static inline float _cg_srgb_decode(const float e)
{
  return e < 0.04045f ? e / 12.92f : powf((e + 0.055f) / 1.055f, 2.4f);
}

static inline float _cg_srgb_encode(const float y)
{
  return y <= 0.003131f ? 12.92f * y : 1.055f * powf(fmaxf(y, 0.0f), 1.0f / 2.4f) - 0.055f;
}

static inline float _cg_balance_alpha(const float balance)
{
  const float p = _cg_srgb_decode(0.5f - CG_BALANCE_STEP * balance);
  return (1.0f - p) / p;
}

// fully saturated RGB of a hue in degrees
static inline void _cg_hsv(const float hue, float v[3])
{
  const float h = (hue - 360.0f * floorf(hue / 360.0f)) / 60.0f;
  v[0] = CLAMPS(fabsf(h - 3.0f) - 1.0f, 0.0f, 1.0f);
  v[1] = CLAMPS(2.0f - fabsf(h - 2.0f), 0.0f, 1.0f);
  v[2] = CLAMPS(2.0f - fabsf(h - 4.0f), 0.0f, 1.0f);
}

// a luminance-neutral tint of strength k towards hue
static inline void _cg_tint(const float hue, const float k, const float lum[3], float t[3])
{
  float v[3];
  _cg_hsv(hue, v);
  const float y = lum[0] * v[0] + lum[1] * v[1] + lum[2] * v[2];
  for(int c = 0; c < 3; c++) t[c] = k * (v[c] - y);
}

static inline void _cg_remap_alpha(const float hue, const float sat, float a[3])
{
  float v[3];
  _cg_hsv(hue, v);
  for(int c = 0; c < 3; c++)
  {
    const float kv = CG_K_REMAP * sat / 100.0f * (2.0f * v[c] - 1.0f);
    a[c] = (1.0f + kv) / (1.0f - kv);
  }
}

static inline float _cg_lum_alpha(const float lum)
{
  const float k = CG_K_LUM_REMAP * lum;
  return (1.0f + k) / (1.0f - k);
}

// the uniforms for the sliders: hues in degrees, saturations, lums, balance and
// blending as in Lightroom; lum = the luma row
static void _cg_uniforms(dt_cg_t *const u,
                         const float shadow_hue, const float shadow_sat, const float shadow_lum,
                         const float highlight_hue, const float highlight_sat, const float highlight_lum,
                         const float midtone_hue, const float midtone_sat, const float midtone_lum,
                         const float global_hue, const float global_sat, const float global_lum,
                         const float blending, const float balance,
                         const float lum[3])
{
  const float b = 2.0f * CLAMPS(blending, 0.0f, 100.0f) / 100.0f;  // 1 at blending 50
  u->blending = b <= 1.0f ? 0.2f * b * (1.0f + 0.5f * b) : 0.3f + 0.35f * b * (b - 1.0f);
  const float scale = b <= 1.0f ? CG_TINT0 + (1.0f - CG_TINT0) * b : 1.0f + (1.0f / 0.9f - 1.0f) * (b - 1.0f);
  u->balance = _cg_balance_alpha(balance);
  u->global_nop = _cg_balance_alpha(0.0f);
  float ts[3], th[3];
  _cg_tint(shadow_hue, CG_K_SHADOW * shadow_sat / 100.0f * scale, lum, ts);
  _cg_tint(highlight_hue, CG_K_HIGHLIGHT * highlight_sat / 100.0f * scale, lum, th);
  const float top = fmaxf(fmaxf(ts[0], ts[1]), ts[2]) + 1.0f;
  const float cap = fmaxf(top - CG_SHADOW_CAP, 0.0f);
  for(int c = 0; c < 3; c++)
  {
    u->shadow[c] = 1.0f + ts[c] - cap;
    u->delta[c] = 2.0f + th[c] - u->shadow[c];
  }
  _cg_remap_alpha(midtone_hue, midtone_sat, u->midtone);
  _cg_remap_alpha(global_hue, global_sat, u->global);
  u->lum_shadow = 1.0f + (shadow_lum > 0.0f ? CG_K_LUM : CG_K_LUM_OUT) * shadow_lum;
  u->lum_delta = 2.0f + (highlight_lum > 0.0f ? CG_K_LUM_OUT : CG_K_LUM) * highlight_lum - u->lum_shadow;
  u->midtone_lum = _cg_lum_alpha(midtone_lum);
  u->global_lum = _cg_lum_alpha(global_lum);
}

// the shaper of both passes: S = s, D = d, w2 and the half from the first x
static inline float _cg_shaper(const float x, const float s, const float d, const float w2,
                               const gboolean low, const float blending)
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

// Camera Raw's SplitTone on display-referred linear ProPhoto, in place
static inline void _cg_apply(float rgb[3], const dt_cg_t *const u)
{
  const gboolean lum = u->lum_shadow != 1.0f || u->lum_shadow + u->lum_delta != 2.0f;
  for(int ch = 0; ch < 3; ch++)
  {
    const float x = _cg_remap(CLAMPS(rgb[ch], 0.0f, 1.0f), u->balance);
    const float w = 1.0f - (2.0f * x - 1.0f) * (2.0f * x - 1.0f);
    const float w2 = w * w;
    const gboolean low = x <= 0.5f;
    float x2 = x;
    if(lum)
    {
      float e = _cg_srgb_encode(_cg_unremap(_cg_shaper(x, u->lum_shadow, u->lum_delta, w2, low, u->blending),
                                            u->balance));
      const float l0 = u->lum_shadow, l2 = u->lum_shadow + u->lum_delta;
      if(l0 > 1.0f && e <= 0.48f) e += (l0 - 1.0f) * ((((e * 0.72338f) * e + 0.5f) * e + 0.16f) - e);
      if(l2 < 2.0f && e > 0.52f)
        e += fabsf(l2 - 2.0f) * ((((e * 0.72338f - 2.17014f) * e + 2.67014f) * e - 0.38338f) - e);
      x2 = _cg_remap(_cg_srgb_decode(e), u->balance);
    }
    float y = _cg_shaper(x2, u->shadow[ch], u->delta[ch], w2, low, u->blending);
    const float k = w2 + u->blending * (w - w2);
    y += k * (_cg_remap(y, u->midtone[ch]) - y);
    y += k * (_cg_remap(y, u->midtone_lum) - y);
    y = _cg_unremap(y, u->balance);
    y = _cg_unremap(_cg_remap(_cg_remap(_cg_remap(y, u->global_nop), u->global[ch]), u->global_lum),
                    u->global_nop);
    rgb[ch] = y;
  }
}
