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

/*
  automatic source for clone and heal shapes

  The search compares the band of pixels just outside the shape with the band
  around each candidate source, on a grid of offsets around the shape. Only the
  band is compared because the heal takes the inside from the source anyway,
  and only what is left of the difference once a plane is taken out: the
  heal's membrane absorbs a smooth difference at the boundary, but steps and
  texture there show. The candidate's inside must also carry the fine detail of
  the target's surroundings, so a flat patch is not chosen for a textured one
  (Newson et al. 2017, IPOL), and of two equal candidates the nearer one wins.

  The weights were chosen on synthetic dust over preview renders, scored by a
  harmonic heal against the clean image.

  The result is stored as the shape's ordinary source, so the pipe stays
  deterministic and nothing new goes into the history.
*/

#include "common/darktable.h"
#include "control/conf.h"
#include "develop/develop.h"
#include "develop/frame.h"
#include "develop/masks.h"
#include "develop/pixelpipe_hb.h"

// how far the search reaches, in multiples of the shape's thickness plus band
#define SOURCE_SEARCH_REACH 6.0f
// how much farther candidates are penalized, per thickness plus band
#define SOURCE_SEARCH_DISTANCE_PENALTY 0.05f
// weight of the detail mismatch against the band's
#define SOURCE_SEARCH_DETAIL_WEIGHT 3.0f
// how many pixels of the shape and of its band the cost is measured on at most
#define SOURCE_SEARCH_SAMPLES 4096

typedef struct _search_t
{
  const float *img;     // 3 floats per pixel
  const float *detail;  // the luminance's high-pass
  const uint8_t *hole;
  int w, h;
  const int *inner;     // x, y of the shape's pixels
  size_t n_inner;
  const int *band;      // x, y of the band's pixels
  size_t n_band;
  const int *sinner;    // the samples of both that the cost is measured on
  size_t n_sinner;
  const int *sband;
  size_t n_sband;
  float *tband;         // the target's sampled band pixels
  float xmean, ymean;   // the band's centroid
  double sxx, sxy, syy; // its second moments about it
  float tdetail;        // the rms detail in the target band
} _search_t;

// how badly the source at offset (dx, dy) matches, FLT_MAX if it is unusable
static float _source_cost(const _search_t *s, const int dx, const int dy)
{
  // the source and its band must be inside the image and clear of the shape
  for(size_t i = 0; i < s->n_inner; i++)
  {
    const int x = s->inner[2 * i] + dx;
    const int y = s->inner[2 * i + 1] + dy;
    if(x < 0 || y < 0 || x >= s->w || y >= s->h || s->hole[(size_t)y * s->w + x])
      return FLT_MAX;
  }
  for(size_t i = 0; i < s->n_band; i++)
  {
    const int x = s->band[2 * i] + dx;
    const int y = s->band[2 * i + 1] + dy;
    if(x < 0 || y < 0 || x >= s->w || y >= s->h || s->hole[(size_t)y * s->w + x])
      return FLT_MAX;
  }

  // the band's difference, less its least-squares plane per channel
  double sum[3] = { 0.0 }, sumx[3] = { 0.0 }, sumy[3] = { 0.0 }, sq = 0.0;
  for(size_t i = 0; i < s->n_sband; i++)
  {
    const float xc = s->sband[2 * i] - s->xmean;
    const float yc = s->sband[2 * i + 1] - s->ymean;
    const float *p = s->img + 3 * ((size_t)(s->sband[2 * i + 1] + dy) * s->w
                                   + s->sband[2 * i] + dx);
    for(int c = 0; c < 3; c++)
    {
      const float d = s->tband[3 * i + c] - p[c];
      sum[c] += d;
      sumx[c] += d * xc;
      sumy[c] += d * yc;
      sq += d * d;
    }
  }
  const double det = s->sxx * s->syy - s->sxy * s->sxy;
  double residual = sq;
  for(int c = 0; c < 3; c++)
  {
    residual -= sum[c] * sum[c] / s->n_sband;
    if(det > 0.0)
    {
      const double gx = (s->syy * sumx[c] - s->sxy * sumy[c]) / det;
      const double gy = (s->sxx * sumy[c] - s->sxy * sumx[c]) / det;
      residual -= gx * sumx[c] + gy * sumy[c];
    }
  }
  const float e_band = fmax(0.0, residual) / s->n_sband;

  // the detail brought in, against the detail around the target
  double dsq = 0.0;
  for(size_t i = 0; i < s->n_sinner; i++)
    dsq += sqf(s->detail[(size_t)(s->sinner[2 * i + 1] + dy) * s->w + s->sinner[2 * i] + dx]);
  const float e_detail = sqf(sqrtf(dsq / s->n_sinner) - s->tdetail);

  return e_band + SOURCE_SEARCH_DETAIL_WEIGHT * e_detail;
}

// the best offset for the shape in s, whose band and inside are already listed
static gboolean _search_offsets(_search_t *s,
                                const float reach,
                                const int dmax,
                                const int step,
                                int *const ox,
                                int *const oy)
{
  float tmean[3] = { 0.0f, 0.0f, 0.0f };
  double dsq = 0.0;
  for(size_t i = 0; i < s->n_sband; i++)
  {
    const int x = s->sband[2 * i], y = s->sband[2 * i + 1];
    const float *p = s->img + 3 * ((size_t)y * s->w + x);
    for(int c = 0; c < 3; c++)
    {
      s->tband[3 * i + c] = p[c];
      tmean[c] += p[c];
    }
    s->xmean += x;
    s->ymean += y;
    dsq += sqf(s->detail[(size_t)y * s->w + x]);
  }
  for(int c = 0; c < 3; c++) tmean[c] /= s->n_sband;
  s->xmean /= s->n_sband;
  s->ymean /= s->n_sband;
  s->tdetail = sqrtf(dsq / s->n_sband);

  float tvar = 0.0f;
  for(size_t i = 0; i < s->n_sband; i++)
  {
    const float xc = s->sband[2 * i] - s->xmean;
    const float yc = s->sband[2 * i + 1] - s->ymean;
    s->sxx += xc * xc;
    s->sxy += xc * yc;
    s->syy += yc * yc;
    for(int c = 0; c < 3; c++) tvar += sqf(s->tband[3 * i + c] - tmean[c]);
  }
  tvar /= s->n_sband;

  // a floor under the cost, so that in a flat area the nearest source wins
  const float cost_floor = 1e-5f + 0.05f * tvar;

  // a coarse grid over the whole reach, then every pixel around its best
  const int side = 2 * dmax / step + 1;
  const size_t max_cand = MAX((size_t)side * side, (size_t)(2 * step - 1) * (2 * step - 1));
  int *cand = malloc(sizeof(int) * 2 * max_cand);
  float *cost = malloc(sizeof(float) * max_cand);
  if(!cand || !cost)
  {
    free(cand);
    free(cost);
    return FALSE;
  }

  float best = FLT_MAX;
  int bdx = 0, bdy = 0;

  for(int pass = 0; pass < 2; pass++)
  {
    const int cx = pass ? bdx : 0, cy = pass ? bdy : 0;
    const int r = pass ? step - 1 : dmax;
    const int st = pass ? 1 : step;
    if(pass && (r < 1 || best == FLT_MAX)) break;

    size_t n = 0;
    for(int dy = cy - r; dy <= cy + r; dy += st)
      for(int dx = cx - r; dx <= cx + r; dx += st)
      {
        const int d2 = dx * dx + dy * dy;
        if(d2 == 0 || d2 > dmax * dmax) continue;
        cand[2 * n] = dx;
        cand[2 * n + 1] = dy;
        n++;
      }

    DT_OMP_FOR()
    for(size_t i = 0; i < n; i++)
    {
      const float e = _source_cost(s, cand[2 * i], cand[2 * i + 1]);
      const float d = sqrtf((float)(sqf(cand[2 * i]) + sqf(cand[2 * i + 1])));
      cost[i] = e == FLT_MAX
        ? FLT_MAX
        : (e + cost_floor) * (1.0f + SOURCE_SEARCH_DISTANCE_PENALTY * d / reach);
    }

    // in candidate order, so that ties resolve the same way every time
    for(size_t i = 0; i < n; i++)
      if(cost[i] < best)
      {
        best = cost[i];
        bdx = cand[2 * i];
        bdy = cand[2 * i + 1];
      }
  }

  free(cand);
  free(cost);

  if(best == FLT_MAX) return FALSE;

  *ox = bdx;
  *oy = bdy;
  return TRUE;
}

// the luminance less its 3x3 mean, the borders replicated
static void _detail(const float *const img, const int w, const int h, float *const out)
{
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      float box = 0.0f;
      for(int j = -1; j <= 1; j++)
        for(int i = -1; i <= 1; i++)
        {
          const float *p = img + 3 * ((size_t)CLAMP(y + j, 0, h - 1) * w + CLAMP(x + i, 0, w - 1));
          box += p[0] + p[1] + p[2];
        }
      const float *p = img + 3 * ((size_t)y * w + x);
      out[(size_t)y * w + x] = (p[0] + p[1] + p[2] - box / 9.0f) / 3.0f;
    }
}

gboolean dt_masks_source_search(const float *const img,
                                const int w,
                                const int h,
                                const uint8_t *const hole,
                                int *const ox,
                                int *const oy)
{
  // the shape's box, area and perimeter
  int x0 = w, y0 = h, x1 = -1, y1 = -1;
  size_t area = 0, perimeter = 0;
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const size_t k = (size_t)y * w + x;
      if(!hole[k]) continue;
      area++;
      x0 = MIN(x0, x);
      x1 = MAX(x1, x);
      y0 = MIN(y0, y);
      y1 = MAX(y1, y);
      if(x == 0 || y == 0 || x == w - 1 || y == h - 1
         || !hole[k - 1] || !hole[k + 1] || !hole[k - w] || !hole[k + w])
        perimeter++;
    }
  if(area == 0) return FALSE;

  // the radius of a spot, about the width of a stroke
  const float thickness = fmaxf(1.0f, 2.0f * area / perimeter);
  const int band = CLAMP((int)roundf(0.5f * thickness), 2, 8);
  const float reach = thickness + band;
  const int dmax = MAX(12, (int)ceilf(SOURCE_SEARCH_REACH * reach));
  const int step = MAX(1, (int)roundf(reach / 6.0f));

  // the band: pixels within `band` of the shape, by chessboard distance
  const int bx0 = MAX(0, x0 - band), bx1 = MIN(w - 1, x1 + band);
  const int by0 = MAX(0, y0 - band), by1 = MIN(h - 1, y1 + band);
  const int bw = bx1 - bx0 + 1, bh = by1 - by0 + 1;
  const size_t nbox = (size_t)bw * bh;

  uint8_t *rows = calloc(nbox, sizeof(uint8_t));
  uint8_t *grown = calloc(nbox, sizeof(uint8_t));
  int *inner = malloc(sizeof(int) * 2 * area);
  int *bandpx = malloc(sizeof(int) * 2 * nbox);
  int *sinner = malloc(sizeof(int) * 2 * MIN(area, SOURCE_SEARCH_SAMPLES));
  int *sband = malloc(sizeof(int) * 2 * MIN(nbox, SOURCE_SEARCH_SAMPLES));
  float *tband = calloc(3 * MIN(nbox, SOURCE_SEARCH_SAMPLES), sizeof(float));
  float *detail = malloc(sizeof(float) * (size_t)w * h);
  gboolean found = FALSE;

  if(rows && grown && inner && bandpx && sinner && sband && tband && detail)
  {
    _detail(img, w, h, detail);

    for(int y = 0; y < bh; y++)
    {
      const uint8_t *row = hole + (size_t)(by0 + y) * w;
      for(int x = 0; x < bw; x++)
      {
        const int xa = MAX(bx0, bx0 + x - band), xb = MIN(bx1, bx0 + x + band);
        for(int i = xa; i <= xb; i++)
          if(row[i])
          {
            rows[(size_t)y * bw + x] = 1;
            break;
          }
      }
    }
    for(int y = 0; y < bh; y++)
      for(int x = 0; x < bw; x++)
        for(int j = MAX(0, y - band); j <= MIN(bh - 1, y + band); j++)
          if(rows[(size_t)j * bw + x])
          {
            grown[(size_t)y * bw + x] = 1;
            break;
          }

    size_t n_inner = 0, n_band = 0;
    for(int y = 0; y < bh; y++)
      for(int x = 0; x < bw; x++)
      {
        const int xi = bx0 + x, yi = by0 + y;
        if(hole[(size_t)yi * w + xi])
        {
          inner[2 * n_inner] = xi;
          inner[2 * n_inner + 1] = yi;
          n_inner++;
        }
        else if(grown[(size_t)y * bw + x])
        {
          bandpx[2 * n_band] = xi;
          bandpx[2 * n_band + 1] = yi;
          n_band++;
        }
      }

    // a large shape is measured on evenly spread samples, its validity on all
    const size_t inner_step = (n_inner + SOURCE_SEARCH_SAMPLES - 1) / SOURCE_SEARCH_SAMPLES;
    const size_t band_step = (n_band + SOURCE_SEARCH_SAMPLES - 1) / SOURCE_SEARCH_SAMPLES;
    size_t n_sinner = 0, n_sband = 0;
    for(size_t i = 0; i < n_inner; i += inner_step, n_sinner++)
    {
      sinner[2 * n_sinner] = inner[2 * i];
      sinner[2 * n_sinner + 1] = inner[2 * i + 1];
    }
    for(size_t i = 0; i < n_band; i += band_step, n_sband++)
    {
      sband[2 * n_sband] = bandpx[2 * i];
      sband[2 * n_sband + 1] = bandpx[2 * i + 1];
    }

    _search_t s = { .img = img, .detail = detail, .hole = hole, .w = w, .h = h,
                    .inner = inner, .n_inner = n_inner,
                    .band = bandpx, .n_band = n_band,
                    .sinner = sinner, .n_sinner = n_sinner,
                    .sband = sband, .n_sband = n_sband, .tband = tband };
    if(n_band > 0)
      found = _search_offsets(&s, reach, dmax, step, ox, oy);
  }

  free(rows);
  free(grown);
  free(inner);
  free(bandpx);
  free(sinner);
  free(sband);
  free(tband);
  free(detail);
  return found;
}

// the point the source offset is measured from, as retouch reads it
static gboolean _form_anchor(const dt_masks_form_t *form, float *pt)
{
  if(!form->points) return FALSE;

  if(form->type & DT_MASKS_CIRCLE)
  {
    const dt_masks_point_circle_t *circle = form->points->data;
    pt[0] = circle->center[0];
    pt[1] = circle->center[1];
  }
  else if(form->type & DT_MASKS_ELLIPSE)
  {
    const dt_masks_point_ellipse_t *ellipse = form->points->data;
    pt[0] = ellipse->center[0];
    pt[1] = ellipse->center[1];
  }
  else if(form->type & DT_MASKS_PATH)
  {
    const dt_masks_point_path_t *path = form->points->data;
    pt[0] = path->corner[0];
    pt[1] = path->corner[1];
  }
  else if(form->type & DT_MASKS_BRUSH)
  {
    const dt_masks_point_brush_t *brush = form->points->data;
    pt[0] = brush->corner[0];
    pt[1] = brush->corner[1];
  }
  else
    return FALSE;

  return TRUE;
}

// where the outline starts in a shape's border points, after its control
// points, as each type's get_distance() reads it
static int _outline_start(const dt_masks_form_t *form)
{
  if(form->type & DT_MASKS_CIRCLE) return 1;
  if(form->type & DT_MASKS_ELLIPSE) return 6;
  if(form->type & (DT_MASKS_PATH | DT_MASKS_BRUSH)) return 3 * g_list_length(form->points);
  return -1;
}

static int _cmp_float(const void *a, const void *b)
{
  const float fa = *(const float *)a, fb = *(const float *)b;
  return (fa > fb) - (fa < fb);
}

// marks the pixels whose center is inside the outline, by even-odd scanlines.
// The outline is followed as dt_masks_point_in_form_exact() follows it,
// jumping over the markers a self-intersecting path leaves. A per-pixel hit
// test is too slow here: a long brush stroke has thousands of outline points
static size_t _fill_outline(const float *const pts,
                            const int start0,
                            const int count,
                            const float sx,
                            const float sy,
                            const int wx0,
                            const int wy0,
                            const int ww,
                            const int wh,
                            uint8_t *const hole)
{
  if(count <= 2 + start0) return 0;

  float *edges = malloc(sizeof(float) * 4 * count);
  float *cross = malloc(sizeof(float) * count);
  if(!edges || !cross)
  {
    free(edges);
    free(cross);
    return 0;
  }

  const int start = (pts[start0 * 2] == DT_INVALID_COORDINATE
                     && pts[start0 * 2 + 1] != DT_INVALID_COORDINATE)
    ? (int)pts[start0 * 2 + 1]
    : start0;

  int n = 0;
  for(int i = start, next = start + 1, guard = 0; i < count && guard < 4 * count; guard++)
  {
    if(pts[next * 2] == DT_INVALID_COORDINATE)
    {
      next = (pts[next * 2 + 1] == DT_INVALID_COORDINATE) ? start : (int)pts[next * 2 + 1];
      continue;
    }
    if(n < count)
    {
      edges[4 * n] = pts[i * 2] * sx - wx0;
      edges[4 * n + 1] = pts[i * 2 + 1] * sy - wy0;
      edges[4 * n + 2] = pts[next * 2] * sx - wx0;
      edges[4 * n + 3] = pts[next * 2 + 1] * sy - wy0;
      n++;
    }
    if(next == start) break;
    i = next++;
    if(next >= count) next = start;
  }

  size_t area = 0;
  for(int y = 0; y < wh; y++)
  {
    const float yc = y + 0.5f;
    int nc = 0;
    for(int e = 0; e < n; e++)
    {
      const float *ed = edges + 4 * e;
      if((yc >= ed[1] && yc < ed[3]) || (yc >= ed[3] && yc < ed[1]))
        cross[nc++] = ed[0] + (yc - ed[1]) * (ed[2] - ed[0]) / (ed[3] - ed[1]);
    }
    if(nc < 2) continue;
    qsort(cross, nc, sizeof(float), _cmp_float);
    for(int c = 0; c + 1 < nc; c += 2)
    {
      const int xa = MAX(0, (int)ceilf(cross[c] - 0.5f));
      const int xb = MIN(ww, (int)ceilf(cross[c + 1] - 0.5f));
      for(int x = xa; x < xb; x++)
      {
        hole[(size_t)y * ww + x] = 1;
        area++;
      }
    }
  }

  free(edges);
  free(cross);
  return area;
}

void dt_masks_auto_source(dt_masks_form_t *form, dt_masks_form_gui_t *gui)
{
  if(!gui || !gui->source_auto) return;
  gui->source_auto = FALSE;

  float anchor[2];
  const int outline_start = _outline_start(form);
  if(!(form->type & DT_MASKS_CLONE) || outline_start < 0 || !_form_anchor(form, anchor))
    return;

  const double start_time = dt_get_wtime();

  dt_develop_t *dev = darktable.develop;
  dt_dev_pixelpipe_t *pipe = dev->preview_pipe;

  float wd, ht, iwidth, iheight;
  dt_masks_get_image_size(&wd, &ht, &iwidth, &iheight);

  // the shape's outline on the preview, in the masks GUI coordinates
  dt_masks_form_gui_points_t gpt = { 0 };
  if(!dt_masks_get_points_border(dev, form, &gpt.points, &gpt.points_count,
                                 &gpt.border, &gpt.border_count, 0, NULL))
  {
    dt_free_align(gpt.points);
    dt_free_align(gpt.border);
    return;
  }

  const float *outline = gpt.border_count ? gpt.border : gpt.points;
  const int outline_count = gpt.border_count ? gpt.border_count : gpt.points_count;
  if(outline_count <= 2 + outline_start)
  {
    dt_free_align(gpt.points);
    dt_free_align(gpt.border);
    return;
  }
  float fx0 = FLT_MAX, fy0 = FLT_MAX, fx1 = -FLT_MAX, fy1 = -FLT_MAX;
  for(int i = outline_start; i < outline_count; i++)
  {
    if(outline[2 * i] == DT_INVALID_COORDINATE) continue;
    fx0 = fminf(fx0, outline[2 * i]);
    fx1 = fmaxf(fx1, outline[2 * i]);
    fy0 = fminf(fy0, outline[2 * i + 1]);
    fy1 = fmaxf(fy1, outline[2 * i + 1]);
  }

  float *img = NULL;
  uint8_t *hole = NULL;
  int wx0 = 0, wy0 = 0, ww = 0, wh = 0, bx0 = 0, by0 = 0, bx1 = -1, by1 = -1;
  float sx = 1.0f, sy = 1.0f;
  int bbw = 0, bbh = 0;

  // the preview pipe's output: the whole image as displayed, so a source is
  // never taken from outside the crop
  dt_pthread_mutex_lock(&pipe->backbuf_mutex);
  dt_frame_t *frame = pipe->output_imgid == dev->image_storage.id
    ? dt_frame_ref(pipe->frame) : NULL;
  dt_pthread_mutex_unlock(&pipe->backbuf_mutex);

  const float *rgba = frame ? dt_frame_float(frame, NULL) : NULL;
  if(rgba)
  {
    bbw = dt_frame_geometry(frame)->width;
    bbh = dt_frame_geometry(frame)->height;
  }
  if(rgba && bbw > 0 && bbh > 0
     && wd > 0.0f && ht > 0.0f && fx0 <= fx1 && fy0 <= fy1)
  {
    sx = bbw / wd;
    sy = bbh / ht;
    bx0 = MAX(0, (int)floorf(fx0 * sx));
    by0 = MAX(0, (int)floorf(fy0 * sy));
    bx1 = MIN(bbw - 1, (int)ceilf(fx1 * sx));
    by1 = MIN(bbh - 1, (int)ceilf(fy1 * sy));

    // enough room for the search's reach around the shape
    const int margin = 6 * MAX(bx1 - bx0, by1 - by0) + 24;
    wx0 = MAX(0, bx0 - margin);
    wy0 = MAX(0, by0 - margin);
    ww = MIN(bbw, bx1 + margin + 1) - wx0;
    wh = MIN(bbh, by1 + margin + 1) - wy0;

    if(bx0 <= bx1 && by0 <= by1 && ww > 0 && wh > 0)
      img = dt_alloc_align_float((size_t)3 * ww * wh);
    if(img)
    {
      // display-encoded RGBA, clamped as the 8-bit display buffer the
      // search was tuned on was
      for(int y = 0; y < wh; y++)
      {
        const float *in = rgba + 4 * ((size_t)(wy0 + y) * bbw + wx0);
        float *out = img + (size_t)3 * y * ww;
        for(int x = 0; x < ww; x++)
          for(int c = 0; c < 3; c++)
            out[3 * x + c] = CLAMPF(in[4 * x + c], 0.0f, 1.0f);
      }
    }
  }
  dt_frame_unref(frame);

  if(img) hole = calloc((size_t)ww * wh, sizeof(uint8_t));
  if(!hole)
  {
    dt_free_align(img);
    dt_free_align(gpt.points);
    dt_free_align(gpt.border);
    return;
  }

  const size_t area = _fill_outline(outline, outline_start, outline_count,
                                    sx, sy, wx0, wy0, ww, wh, hole);

  // a spot smaller than a preview pixel still needs a hole to search around
  if(area == 0)
    hole[(size_t)((by0 + by1) / 2 - wy0) * ww + (bx0 + bx1) / 2 - wx0] = 1;

  int ox = 0, oy = 0;
  if(dt_masks_source_search(img, ww, wh, hole, &ox, &oy))
  {
    float pts[2] = { anchor[0] * iwidth, anchor[1] * iheight };
    dt_dev_distort_transform(dev, pts, 1);
    pts[0] += ox / sx;
    pts[1] += oy / sy;
    dt_dev_distort_backtransform(dev, pts, 1);
    form->source[0] = pts[0] / iwidth;
    form->source[1] = pts[1] / iheight;

    dt_print(DT_DEBUG_MASKS, "[dt_masks_auto_source] form %d: source offset %d, %d px"
             " on the %d x %d preview, shape area %zu px, %.0f ms",
             form->formid, ox, oy, bbw, bbh, area,
             1000.0 * (dt_get_wtime() - start_time));
  }

  free(hole);
  dt_free_align(img);
  dt_free_align(gpt.points);
  dt_free_align(gpt.border);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
