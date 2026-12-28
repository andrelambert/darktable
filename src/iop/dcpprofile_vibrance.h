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
 * Lightroom's Saturation and Vibrance, for dcpprofile.c: two blocks of Camera
 * Raw's fused develop shader, transcribed from its disassembly
 * (basictones-reference/codex note 23 section 2, tools/vibrance_ref.py:
 * Saturation bit-exact, Vibrance within 6e-8 of the shader debugger's
 * samples; the uniforms are the slider alone, no image statistic).
 *
 * Saturation runs in the Exposure dispatch right after Exposure (the cr
 * engine's exposure loop): chroma about a ProPhoto luma with blue weight 0,
 *   Y = 295/1024 R + 729/1024 G, R' = Y + f (R - Y), B' = Y + f (B - Y),
 *   G' from Y (so Y is kept), f = 1 + Saturation / 100,
 * with the shader's clamps (Y and both chroma terms to their [0, 1] storage,
 * the result to [0, 1]).
 *
 * Vibrance runs between the profile's LookTable and its tone curve, on values
 * pinned to [0, 1]: the PV6 smoothed HSV of the pixel (the smooth max / min of
 * the sorted channels, as the hue-preserving tone curve has them), its
 * saturation s remapped with a ramp that protects the near-black, then the
 * smoothing undone in closed form at the same hue.
 *   v > 0: a skin window (full at 0-30 degrees, 0 at 45 and at 300) gives
 *     skin tones v^2 instead of v and less gain; s' = s / (1 - g ramp (1 - s)),
 *     the value lifted by v ramp soft / 4 x headroom
 *   v < 0: s' = s ((1 + v) - v ramp s (s + 1) / 2) (1 + v / 4), the value
 *     lowered by v ramp soft x headroom
 ***/

#define VIB_KR (295.0f / 1024.0f)
#define VIB_KG (729.0f / 1024.0f)
#define VIB_CR_TO_R (1458.0f / 1024.0f)
#define VIB_CR_TO_G (-590.0f / 1024.0f)
#define VIB_CB_TO_B 4.0f

// Saturation: f = 1 + Saturation / 100, in place on one pixel
static inline void _sat_apply(float rgb[3], const float f)
{
  const float s1 = f / VIB_CR_TO_R, s2 = f / VIB_CB_TO_B;
  const float y = CLAMPS(VIB_KR * rgb[0] + VIB_KG * rgb[1], 0.0f, 1.0f);
  const float cr = CLAMPS((rgb[0] - y) * s1 + 0.5f, 0.0f, 1.0f) - 0.5f;
  const float cb = CLAMPS((rgb[2] - y) * s2 + 0.5f, 0.0f, 1.0f) - 0.5f;
  rgb[0] = CLAMPS(y + VIB_CR_TO_R * cr, 0.0f, 1.0f);
  rgb[1] = CLAMPS(y + VIB_CR_TO_G * cr, 0.0f, 1.0f);
  rgb[2] = CLAMPS(y + VIB_CB_TO_B * cb, 0.0f, 1.0f);
}

// Vibrance: v = Vibrance / 100, in place on one pixel in [0, 1]
static inline void _vib_apply(float rgb[3], const float v)
{
  // sort, the hue in [0, 6) and PV6's smoothed max and min
  const float r = fmaxf(rgb[0], 0.0f), g = fmaxf(rgb[1], 0.0f), b = fmaxf(rgb[2], 0.0f);
  const gboolean g_lt_b = g < b;
  const float hi_gb = g_lt_b ? b : g, lo_gb = g_lt_b ? g : b;
  const gboolean r_lowest = r < lo_gb;
  const float mn = r_lowest ? r : lo_gb, other = r_lowest ? lo_gb : r;
  const gboolean gb_max = other < hi_gb;
  const float mx = gb_max ? hi_gb : other, md = gb_max ? other : hi_gb;
  const float span = mx - mn;
  if(span == 0.0f) return;
  const float f = (md - mn) / span;
  const float smax = 0.5f * f * f * (md - mx) + mx;
  const float smin = 0.5f * (1.0f - f) * (1.0f - f) * (md - mn) + mn;
  float h = gb_max ? 2.0f - f : f;
  if(r_lowest) h = 4.0f - h;
  if(g_lt_b) h = 6.0f - h;

  const float top = fmaxf(smax, 0.0f), bottom = fmaxf(smin, 0.0f);
  const float chroma = top - bottom;
  if(chroma == 0.0f) return;
  const float s = top > 0.0f ? chroma / top : 0.0f;
  const float ramp_t = fminf(top * 16.0f, 1.0f);
  const float ramp = (2.0f - ramp_t) * ramp_t;
  const float soft = s * (1.0f - s) * (2.0f - s * (1.0f - s));
  const float headroom = 1.0f - fminf(top, 1.0f);
  float s_new, top_new;
  if(v > 0.0f)
  {
    const float hh = h + 1.0f >= 6.0f ? h - 5.0f : h + 1.0f;  // red = 1
    const float skin = fminf(CLAMPS(1.0f - 4.0f * (hh - 1.5f), 0.0f, 1.0f), CLAMPS(hh, 0.0f, 1.0f));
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

  // back to R, G, B through the smoothing's closed-form inverse
  const gboolean gt3 = h > 3.0f;
  float t = gt3 ? 6.0f - h : h;
  const gboolean gt2 = t > 2.0f;
  t = gt2 ? 4.0f - t : t;
  const gboolean gt1 = t > 1.0f;
  const float fr = gt1 ? 2.0f - t : t;
  const float inv = 1.0f / (fr * fr - fr + 2.0f);
  const float true_max = CLAMPS(inv * (vmin * fr * fr * (fr - 1.0f)
                                       - vmax * (fr * fr * fr - 2.0f * fr * fr + fr - 2.0f)), 0.0f, 1.0f);
  const float true_min = CLAMPS(inv * (vmin * (fr * fr * fr - fr * fr + 2.0f)
                                       - vmax * fr * (fr - 1.0f) * (fr - 1.0f)), 0.0f, 1.0f);
  const float mid = true_min + (true_max - true_min) * fr;
  const float a = gt1 ? mid : true_max, bb = gt1 ? true_max : mid;
  const float x = gt2 ? true_min : a, y = gt2 ? a : true_min;
  rgb[0] = x;
  rgb[1] = gt3 ? y : bb;
  rgb[2] = gt3 ? bb : y;
}
