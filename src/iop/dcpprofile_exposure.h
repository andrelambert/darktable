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
 * Camera Raw's exposure stage (Exposure, rolloff shoulder, Whites, default
 * black, Blacks), for dcpprofile.c's "cr" engine. Linear RGB at Camera Raw's
 * stage scale; the output has 1.0 = white. Transcribed from the shader and
 * host code read in CameraRaw.dll 15.4.1 (basictones-reference/codex notes 14
 * and 16, tools/exposure_ref.py and host_params_ref.py) and checked against
 * its captured uniforms:
 *
 *   total stops = baseline + Exposure; global = clamp(candidate, 0, total),
 *   rolloff = total - global, then Whites moves W * 0.02 stops between them.
 *   Below zero stops: gain 2^total, no rolloff. (The captured stage keeps one
 *   stop of a negative total back, global = min(total + 1, 0), but Lightroom's
 *   E -2 exports are two stops darker with the default black scaled by the
 *   full 2^total, so the held stop reaches the render after this stage and
 *   the module applies it here.)
 *   gain 2^global -> plus whites -> rolloff shoulder (tableStops) ->
 *   minus whites -> minus blacks (the default black, or Blacks < 0) ->
 *   plus blacks.
 *
 * Positive Whites is a hue-preserving curve x (1 + x c) / (1 + x) over the
 * rolloff gain, with c = 1 / clip^2 and clip = y^((W/100)^sqrt 2): y is the
 * exposure curve (gain, then the shoulder) at a level between the post-tone-map
 * 1st and 99th luminance percentiles, capped at 0.5 (codex note 14 section 7).
 *
 * The rolloff is four two-stop blocks, hue preserving, in a 1/2.2 power
 * domain: a block of r stops is a line of slope 2^(r/2.2) up to 0.5, then a
 * cubic to 1 with terminal slope max(0.1, 1 / (1 + 12 (slope1 - 1))).
 ***/

#define CR_ROLLOFF_MAX 8.0f   // stops the shoulder table covers (four blocks)

typedef struct dt_cr_block_t
{
  float slope1, linear1, linear2_inv, slope1_linear2, slope2_linear2;
} dt_cr_block_t;

typedef struct dt_cr_exposure_t
{
  float gain;                   // 2^global
  int fixed;                    // whole two-stop rolloff blocks
  gboolean rolloff;             // any rolloff
  dt_cr_block_t full, rest;     // a full block, and the remainder
  gboolean plus_whites;
  float rolloff_gain, rolloff_gain_inv, plus_clip_sqr_inv;
  gboolean minus_whites;
  float white_reduce;           // kWhiteReduceAmount: 3^(-W/100)
  gboolean minus_blacks;
  float hard, black_sum;        // per channel: hard part, hard + soft (_auto_black_params)
  gboolean plus_blacks;
  float c1, c2;
} dt_cr_exposure_t;

static inline dt_cr_block_t _cr_block(const float r)
{
  const float slope1 = exp2f(r / 2.2f);
  const float slope2 = fmaxf(0.1f, 1.0f / (1.0f + 12.0f * (slope1 - 1.0f)));
  const float linear1 = 0.5f / slope1, linear2 = 1.0f - linear1;
  return (dt_cr_block_t){ slope1, linear1, 1.0f / linear2, slope1 * linear2, slope2 * linear2 };
}

static inline float _cr_block_apply(const float v, const dt_cr_block_t *const b)
{
  if(v < b->linear1) return v * b->slope1;
  const float t = (v - b->linear1) * b->linear2_inv, om = 1.0f - t;
  return t * t * (3.0f - 2.0f * t - b->slope2_linear2 * om) + (t + 0.5f + t * b->slope1_linear2) * om * om;
}

// the global / rolloff split and the Whites transfer (stops); whites is the
// slider (-100..100). Below zero stops the stage only darkens (global < 0).
static inline void _cr_split(const float candidate,
                             const float total,
                             const float whites,
                             float *const global,
                             float *const rolloff)
{
  float g = total, r = 0.0f;
  if(total > 0.0f)
  {
    g = CLAMPS(candidate, 0.0f, total);
    r = fmaxf(total - g, 0.0f);
  }
  const float w = 0.02f * whites;
  if(w < 0.0f)
  {
    const float moved = fmaxf(fminf(g, -w), 0.0f);
    g -= moved;
    r += moved;
  }
  else if(w > 0.0f)
  {
    const float moved = fminf(r, w);
    r -= moved;
    g += moved;
  }
  *global = g;
  *rolloff = r;
}

// one endpoint through the table-stop shoulder: whole blocks, then the rest
static inline float _cr_rolloff_endpoint(const float v, const dt_cr_exposure_t *const k)
{
  float e = powf(fmaxf(v, 0.0f), 1.0f / 2.2f);
  for(int i = 0; i < k->fixed; i++) e = _cr_block_apply(e, &k->full);
  e = _cr_block_apply(e, &k->rest);
  return powf(fmaxf(e, 0.0f), 2.2f);
}

// the stage's exposure curve on one level: the global gain, then the shoulder
static inline float _cr_exposure_curve(const float v, const dt_cr_exposure_t *const k)
{
  const float g = v * k->gain;
  return k->rolloff ? _cr_rolloff_endpoint(fminf(g, 1.0f), k) : g;
}

// p01 / p99: the post-tone-map luminance's 1st and 99th percentiles, as
// log2(level + 2^-12) at the stage's scale (the clip of positive Whites)
static dt_cr_exposure_t _cr_exposure_params(const float global,
                                            const float rolloff,
                                            const float whites,
                                            const float p01,
                                            const float p99,
                                            const float black_hard,
                                            const float black_sum,
                                            const float c1,
                                            const float c2)
{
  dt_cr_exposure_t k = { 0 };
  k.gain = exp2f(global);
  const float stops = CLAMPS(rolloff, 0.0f, CR_ROLLOFF_MAX);
  k.rolloff = stops > 0.0f;
  k.fixed = MIN((int)(stops / 2.0f), 3);
  k.full = _cr_block(2.0f);
  k.rest = _cr_block(CLAMPS(stops - 2.0f * k.fixed, 0.0f, 2.0f));
  k.rolloff_gain = fmaxf(exp2f(rolloff), 1.0f);
  k.rolloff_gain_inv = 1.0f / k.rolloff_gain;
  // positive Whites: a level between the percentiles (a (0,0)-(5,1) line of
  // their spread picks it), through the exposure curve, capped at 0.5
  k.plus_whites = FALSE;
  k.plus_clip_sqr_inv = 1.0f;
  if(whites > 0.0f)
  {
    const float spread = p99 - p01;
    const float t = CLAMPS(spread / 5.0f, 0.0f, 1.0f);
    const float level = fmaxf(p99 - t, p01 + 0.75f * spread);
    const float y = fminf(CLAMPS(_cr_exposure_curve(exp2f(level), &k), 0.0f, 1.0f), 0.5f);
    const float clip = powf(y, powf(whites / 100.0f, sqrtf(2.0f)));
    k.plus_whites = clip * clip < 1.0f;
    k.plus_clip_sqr_inv = 1.0f / fmaxf(clip * clip, 1e-12f);
  }
  k.minus_whites = whites < 0.0f;
  k.white_reduce = powf(3.0f, -fminf(whites, 0.0f) / 100.0f);
  k.minus_blacks = black_sum > 0.0f;
  k.hard = fminf(black_hard, black_sum);
  k.black_sum = black_sum;
  k.plus_blacks = c1 > 0.0f;
  k.c1 = c1;
  k.c2 = c2;
  return k;
}

// positive Whites on one endpoint: over the rolloff gain, x (1 + x c) / (1 + x)
static inline float _cr_plus_whites_endpoint(const float v, const dt_cr_exposure_t *const k)
{
  const float s = v * k->rolloff_gain;
  return s / (1.0f + s) * (1.0f + s * k->plus_clip_sqr_inv) * k->rolloff_gain_inv;
}

// hue preserving: map the largest and smallest channel, keep the middle one's
// relative position (the shader's min / mid / max form)
static inline void _cr_plus_whites_rgb(float rgb[3], const dt_cr_exposure_t *const k)
{
  const float hi = fmaxf(rgb[0], fmaxf(rgb[1], rgb[2]));
  const float lo = fminf(rgb[0], fminf(rgb[1], rgb[2]));
  const float span = fmaxf(hi - lo, 1e-10f);
  const float mlo = _cr_plus_whites_endpoint(lo, k), mhi = _cr_plus_whites_endpoint(hi, k);
  for(int c = 0; c < 3; c++) rgb[c] = mlo + (rgb[c] - lo) / span * (mhi - mlo);
}

// the rolloff shoulder likewise
static inline void _cr_rolloff_rgb(float rgb[3], const dt_cr_exposure_t *const k)
{
  float hi = fmaxf(rgb[0], fmaxf(rgb[1], rgb[2]));
  float lo = fminf(rgb[0], fminf(rgb[1], rgb[2]));
  const float span = fmaxf(hi - lo, 1e-10f);
  float frac[3];
  for(int c = 0; c < 3; c++) frac[c] = (rgb[c] - lo) / span;
  // above white the ordered channels are pinned to [0, 1] first
  if(hi > 1.0f)
  {
    hi = 1.0f;
    lo = CLAMPS(lo, 0.0f, 1.0f);
  }
  const float mlo = _cr_rolloff_endpoint(lo, k), mhi = _cr_rolloff_endpoint(hi, k);
  for(int c = 0; c < 3; c++) rgb[c] = mlo + frac[c] * (mhi - mlo);
}
