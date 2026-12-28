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

#include "common/ai/inpaint.h"
#include "common/ai/inpaint_refine.h"
#include "ai/backend.h"
#include "common/ai_models.h"
#include "common/darktable.h"
#include "common/math.h"

#include <math.h>
#include <string.h>

// used when no model is set active for the task: the package a user
// installs by hand is found without a trip to the preferences
#define FALLBACK_MODEL "remove-lama"

// the graph takes multiples of 8, but a ConvTranspose node failed at 2000
// and 984, 1216, 1536, 2048 ran: pad to 64
#define SIZE_ALIGN 64

// the smooth fill's solve ends at a sweep changing no value by more
// than this, or after this many sweeps
#define LAPLACE_TOL 1e-5f
#define LAPLACE_SWEEPS 4000

struct dt_inpaint_t
{
  dt_ai_context_t *ctx;
  char producer[64];
};

static char *_model_id(dt_ai_environment_t *env)
{
  char *model_id = dt_ai_models_get_active_for_task(DT_INPAINT_TASK);
  if(!model_id && dt_ai_get_model_info_by_id(env, FALLBACK_MODEL))
    model_id = g_strdup(FALLBACK_MODEL);
  return model_id;
}

gboolean dt_inpaint_available(void)
{
  dt_ai_environment_t *env = dt_ai_registry_get_env();
  char *model_id = env ? _model_id(env) : NULL;
  const gboolean found = model_id && dt_ai_get_model_info_by_id(env, model_id);
  g_free(model_id);
  return found;
}

dt_inpaint_t *dt_inpaint_load(void)
{
  dt_ai_environment_t *env = dt_ai_registry_get_env();
  if(!env) return NULL;

  char *model_id = _model_id(env);
  if(!model_id) return NULL;

  dt_ai_context_t *ctx = dt_ai_load_model(env, model_id, NULL, DT_AI_PROVIDER_CONFIGURED);
  if(!ctx)
  {
    dt_print(DT_DEBUG_AI, "[inpaint] cannot load model '%s'", model_id);
    g_free(model_id);
    return NULL;
  }

  dt_inpaint_t *ip = g_new0(dt_inpaint_t, 1);
  ip->ctx = ctx;
  snprintf(ip->producer, sizeof(ip->producer), "%s %s",
           model_id, dt_ai_model_get_version(model_id));
  dt_print(DT_DEBUG_AI, "[inpaint] loaded '%s'", ip->producer);
  g_free(model_id);
  return ip;
}

void dt_inpaint_free(dt_inpaint_t *ip)
{
  if(!ip) return;
  dt_ai_unload_model(ip->ctx);
  g_free(ip);
}

const char *dt_inpaint_producer(const dt_inpaint_t *ip)
{
  return ip ? ip->producer : "";
}

static inline int _align_up(const int v)
{
  return (v + SIZE_ALIGN - 1) / SIZE_ALIGN * SIZE_ALIGN;
}

// the shrink that fits the crop and the hole into the model, and in crop
// pixels how far the hole is widened and the fill faded out beyond it
static void _plan(const int width,
                  const int height,
                  const int hole_side,
                  const int max_side,
                  const int max_hole,
                  float *scale,
                  int *grow,
                  int *fade)
{
  *scale = fminf(1.0f, fminf((float)max_side / MAX(width, height),
                             (float)max_hole / MAX(hole_side, 1)));
  // widen the hole: the models were trained on generous masks, and a
  // tight one makes them continue the object's own edge. a few pixels of
  // the model's input, at least 1% of the crop
  *grow = (int)ceilf(fmaxf(4.0f / *scale, 0.01f * MAX(width, height)));
  // a couple of the model's pixels
  *fade = MAX(2, (int)ceilf(1.5f / *scale));
}

// Laplace's equation over the hole of g, 3 channels interleaved, every
// other pixel a fixed value, a neighbor outside the grid the pixel
// itself. red-black SOR with the optimal factor for a square of the
// hole's side: a few hundred sweeps where a fixed 1.8 needs thousands.
// FALSE when the hole has no boundary
static gboolean _laplace(float *g, const float *hole, const int w, const int h)
{
  int x0 = w, y0 = h, x1 = -1, y1 = -1;
  double sum[3] = { 0.0 };
  size_t nb = 0;
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const size_t k = (size_t)y * w + x;
      if(hole[k] > 0.5f)
      {
        x0 = MIN(x0, x);
        x1 = MAX(x1, x);
        y0 = MIN(y0, y);
        y1 = MAX(y1, y);
        continue;
      }
      const gboolean edge = (x > 0 && hole[k - 1] > 0.5f) || (x < w - 1 && hole[k + 1] > 0.5f)
                            || (y > 0 && hole[k - w] > 0.5f) || (y < h - 1 && hole[k + w] > 0.5f);
      if(!edge) continue;
      for(int c = 0; c < 3; c++) sum[c] += g[3 * k + c];
      nb++;
    }
  if(x1 < 0) return TRUE;
  if(!nb) return FALSE;

  // the boundary's mean to start from
  for(int y = y0; y <= y1; y++)
    for(int x = x0; x <= x1; x++)
    {
      const size_t k = (size_t)y * w + x;
      if(hole[k] > 0.5f)
        for(int c = 0; c < 3; c++) g[3 * k + c] = (float)(sum[c] / nb);
    }

  const int side = MAX(x1 - x0, y1 - y0) + 2;
  const float omega = 2.0f / (1.0f + sinf(M_PI_F / side));
  const double t0 = dt_get_wtime();
  int sweep = 0;
  float change = 1.0f;
  for(; sweep < LAPLACE_SWEEPS && change > LAPLACE_TOL; sweep++)
  {
    change = 0.0f;
    for(int color = 0; color < 2; color++)
    {
      DT_OMP_FOR(reduction(max : change))
      for(int y = y0; y <= y1; y++)
        for(int x = x0 + ((x0 + y + color) & 1); x <= x1; x += 2)
        {
          const size_t k = (size_t)y * w + x;
          if(hole[k] <= 0.5f) continue;
          const float *up = g + 3 * ((size_t)MAX(y - 1, 0) * w + x);
          const float *down = g + 3 * ((size_t)MIN(y + 1, h - 1) * w + x);
          const float *left = g + 3 * ((size_t)y * w + MAX(x - 1, 0));
          const float *right = g + 3 * ((size_t)y * w + MIN(x + 1, w - 1));
          float *gp = g + 3 * k;
          for(int c = 0; c < 3; c++)
          {
            const float d = omega * (0.25f * (up[c] + down[c] + left[c] + right[c]) - gp[c]);
            gp[c] += d;
            change = fmaxf(change, fabsf(d));
          }
        }
    }
  }
  dt_print(DT_DEBUG_AI, "[inpaint] %dx%d hole diffused in %d sweeps, %.2fs",
           x1 - x0 + 1, y1 - y0 + 1, sweep, dt_get_wtime() - t0);
  return TRUE;
}

int dt_inpaint_margin(const int width,
                      const int height,
                      const int hole_side,
                      const int max_side,
                      const int max_hole)
{
  float scale;
  int grow, fade;
  _plan(width, height, hole_side, max_side, max_hole, &scale, &grow, &fade);
  return grow + fade;
}

// the longer side of the hole's bounding box, 0 when there is no hole
static int _hole_side(const float *hole, const int width, const int height)
{
  int hx0 = width, hy0 = height, hx1 = -1, hy1 = -1;
  for(int y = 0; y < height; y++)
    for(int x = 0; x < width; x++)
      if(hole[(size_t)y * width + x] > 0.5f)
      {
        hx0 = MIN(hx0, x);
        hx1 = MAX(hx1, x);
        hy0 = MIN(hy0, y);
        hy1 = MAX(hy1, y);
      }
  return hx1 < 0 ? 0 : MAX(hx1 - hx0, hy1 - hy0) + 1;
}

// the hole widened by grow into wide, then crop and widened hole at the
// fill's size tw x th
static void _widen_shrink(const float *rgb,
                          const float *hole,
                          const int width,
                          const int height,
                          const int grow,
                          const int tw,
                          const int th,
                          float *wide,
                          float *tmp,
                          float *small,
                          float *small_hole)
{
  const size_t npix = (size_t)width * height;
  for(size_t k = 0; k < npix; k++) wide[k] = hole[k] > 0.5f ? 1.0f : 0.0f;
  dt_inpaint_box_mean(wide, width, height, grow, tmp);
  for(size_t k = 0; k < npix; k++) wide[k] = wide[k] > 1e-4f ? 1.0f : 0.0f;

  if(tw == width && th == height)
  {
    memcpy(small, rgb, sizeof(float) * 3 * npix);
    memcpy(small_hole, wide, sizeof(float) * npix);
  }
  else
  {
    dt_inpaint_shrink(rgb, width, height, 3, small, tw, th);
    dt_inpaint_shrink(wide, width, height, 1, small_hole, tw, th);
  }
  for(size_t k = 0; k < (size_t)tw * th; k++) small_hole[k] = small_hole[k] > 0.01f ? 1.0f : 0.0f;
}

// the fill at its size tw x th taken to the crop's, given the crop's
// grain and, with noise, its coarser sensor noise, and blended into out
// over the widened hole
static gboolean _finish(const float *rgb,
                        const float *wide,
                        float *tmp,
                        const float *small_out,
                        const int width,
                        const int height,
                        const int tw,
                        const int th,
                        const float scale,
                        const int fade,
                        const gboolean grain,
                        const gboolean noise,
                        float *fill,
                        float *out,
                        float *weight)
{
  const size_t npix = (size_t)width * height;
  float *blend = dt_alloc_align_float(npix);
  if(!blend) return FALSE;
  const double t1 = dt_get_wtime();
  if(tw == width && th == height)
    memcpy(fill, small_out, sizeof(float) * 3 * npix);
  else
    dt_inpaint_enlarge(small_out, tw, th, fill, width, height, FALSE);
  if(grain) dt_inpaint_grain(rgb, wide, width, height, scale, fill);
  dt_print(DT_DEBUG_AI, "[inpaint] grain in %.2fs", dt_get_wtime() - t1);

  // only the widened hole comes from the fill, faded out over fade
  // pixels: outside it the fill is the crop resampled twice
  memcpy(blend, wide, sizeof(float) * npix);
  dt_inpaint_box_mean(blend, width, height, fade, tmp);
  DT_OMP_FOR()
  for(size_t k = 0; k < npix; k++)
  {
    const float b = blend[k] = CLIP(2.0f * blend[k]);
    for(int c = 0; c < 3; c++)
      out[3 * k + c] = rgb[3 * k + c] * (1.0f - b) + fill[3 * k + c] * b;
    if(weight) weight[k] = b;
  }
  if(noise) dt_inpaint_noise(rgb, wide, blend, width, height, out);
  dt_free_align(blend);
  return TRUE;
}

int dt_inpaint_fill(dt_inpaint_t *ip,
                    const float *rgb,
                    const float *hole,
                    const int width,
                    const int height,
                    const int max_side,
                    const int max_hole,
                    const gboolean mirror,
                    float *out,
                    float *weight)
{
  if(!ip || !rgb || !hole || !out || width < 8 || height < 8) return 0;
  const size_t npix = (size_t)width * height;

  const int hole_side = _hole_side(hole, width, height);
  if(!hole_side)
  {
    memcpy(out, rgb, sizeof(float) * 3 * npix);
    if(weight) memset(weight, 0, sizeof(float) * npix);
    return 0;
  }

  float scale;
  int grow, fade;
  _plan(width, height, hole_side, max_side, max_hole, &scale, &grow, &fade);
  const int tw = MAX(8, (int)lroundf(width * scale));
  const int th = MAX(8, (int)lroundf(height * scale));
  const int pw = _align_up(tw), ph = _align_up(th);

  float *wide = dt_alloc_align_float(npix);
  float *tmp = dt_alloc_align_float(npix);
  float *small = dt_alloc_align_float((size_t)tw * th * 3);
  float *small_out = dt_alloc_align_float((size_t)tw * th * 3);
  float *small_hole = dt_alloc_align_float((size_t)tw * th);
  float *in_t = dt_alloc_align_float((size_t)pw * ph * 3);
  float *mask_t = dt_alloc_align_float((size_t)pw * ph);
  float *out_t = dt_alloc_align_float((size_t)pw * ph * 3);
  float *fill = dt_alloc_align_float(npix * 3);
  int result = 0;
  if(!wide || !tmp || !small || !small_out || !small_hole || !in_t || !mask_t || !out_t || !fill)
    goto cleanup;

  _widen_shrink(rgb, hole, width, height, grow, tw, th, wide, tmp, small, small_hole);

  // planar NCHW, padded by repeating the border, the padding never a hole
  const size_t plane = (size_t)pw * ph;
  DT_OMP_FOR()
  for(int y = 0; y < ph; y++)
    for(int x = 0; x < pw; x++)
    {
      const int sy = MIN(y, th - 1);
      const int sx0 = MIN(x, tw - 1);
      const int sx = mirror ? tw - 1 - sx0 : sx0;
      const size_t s = (size_t)sy * tw + sx;
      const size_t d = (size_t)y * pw + x;
      for(int c = 0; c < 3; c++) in_t[c * plane + d] = CLIP(small[3 * s + c]);
      mask_t[d] = (y < th && x < tw && small_hole[s] > 0.5f) ? 1.0f : 0.0f;
    }

  int64_t in_shape[4] = { 1, 3, ph, pw };
  int64_t mask_shape[4] = { 1, 1, ph, pw };
  int64_t out_shape[4] = { 1, 3, ph, pw };
  dt_ai_tensor_t inputs[2] = {
    { .data = in_t, .type = DT_AI_FLOAT, .shape = in_shape, .ndim = 4 },
    { .data = mask_t, .type = DT_AI_FLOAT, .shape = mask_shape, .ndim = 4 },
  };
  dt_ai_tensor_t outputs[1] = {
    { .data = out_t, .type = DT_AI_FLOAT, .shape = out_shape, .ndim = 4 },
  };

  const double t0 = dt_get_wtime();
  if(dt_ai_run(ip->ctx, inputs, 2, outputs, 1) != 0
     || out_shape[2] != ph || out_shape[3] != pw)
  {
    dt_print(DT_DEBUG_ALWAYS, "[inpaint] model run failed at %dx%d", pw, ph);
    goto cleanup;
  }
  dt_print(DT_DEBUG_AI, "[inpaint] %dx%d crop filled at %dx%d%s in %.2fs",
           width, height, pw, ph, mirror ? ", mirrored" : "", dt_get_wtime() - t0);

  DT_OMP_FOR()
  for(int y = 0; y < th; y++)
    for(int x = 0; x < tw; x++)
    {
      const int sx = mirror ? tw - 1 - x : x;
      const size_t s = (size_t)y * pw + sx;
      for(int c = 0; c < 3; c++)
        small_out[3 * ((size_t)y * tw + x) + c] = CLIP(out_t[c * plane + s]);
    }

  // when the hole was filled below the crop's scale, the grain that
  // scale could not carry comes from the crop around the hole. nothing
  // else is done to the model's output: a membrane meeting the image at
  // the hole's edge and a texture match on structure both put pieces of
  // the context into smooth areas
  if(_finish(rgb, wide, tmp, small_out, width, height, tw, th, scale, fade,
             tw != width || th != height, FALSE, fill, out, weight))
    result = MAX(pw, ph);

cleanup:
  dt_free_align(wide);
  dt_free_align(tmp);
  dt_free_align(small);
  dt_free_align(small_out);
  dt_free_align(small_hole);
  dt_free_align(in_t);
  dt_free_align(mask_t);
  dt_free_align(out_t);
  dt_free_align(fill);
  return result;
}

int dt_inpaint_fill_smooth(const float *rgb,
                           const float *hole,
                           const int width,
                           const int height,
                           const int max_side,
                           const int max_hole,
                           float *out,
                           float *weight)
{
  if(!rgb || !hole || !out || width < 8 || height < 8) return 0;
  const size_t npix = (size_t)width * height;

  const int hole_side = _hole_side(hole, width, height);
  if(!hole_side)
  {
    memcpy(out, rgb, sizeof(float) * 3 * npix);
    if(weight) memset(weight, 0, sizeof(float) * npix);
    return 0;
  }

  float scale;
  int grow, fade;
  _plan(width, height, hole_side, max_side, max_hole, &scale, &grow, &fade);
  const int tw = MAX(8, (int)lroundf(width * scale));
  const int th = MAX(8, (int)lroundf(height * scale));

  float *wide = dt_alloc_align_float(npix);
  float *tmp = dt_alloc_align_float(npix);
  float *small = dt_alloc_align_float((size_t)tw * th * 3);
  float *small_hole = dt_alloc_align_float((size_t)tw * th);
  float *fill = dt_alloc_align_float(npix * 3);
  int result = 0;
  if(!wide || !tmp || !small || !small_hole || !fill) goto cleanup;

  _widen_shrink(rgb, hole, width, height, grow, tw, th, wide, tmp, small, small_hole);
  if(!_laplace(small, small_hole, tw, th)) goto cleanup;

  // the grain even at the crop's scale, and the coarser sensor noise:
  // a diffused fill has none of either
  if(_finish(rgb, wide, tmp, small, width, height, tw, th, scale, fade, TRUE, TRUE,
             fill, out, weight))
    result = MAX(tw, th);

cleanup:
  dt_free_align(wide);
  dt_free_align(tmp);
  dt_free_align(small);
  dt_free_align(small_hole);
  dt_free_align(fill);
  return result;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
