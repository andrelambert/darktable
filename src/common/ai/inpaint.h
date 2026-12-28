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

#include <glib.h>

G_BEGIN_DECLS

/* object removal with an inpainting model (LaMa): a crop and a hole in,
   the crop with the hole filled out. the model takes no prompt and no
   noise, so different fills come from different inputs: the caller's
   choice of context, and mirroring */

#define DT_INPAINT_TASK "remove"

typedef struct dt_inpaint_t dt_inpaint_t;

/** the active model of the remove task, or a locally installed
    "remove-lama" when none is set. NULL when AI is disabled or no model
    is installed. one fill at a time per context */
dt_inpaint_t *dt_inpaint_load(void);

/** whether dt_inpaint_load() would find a model, without loading it */
gboolean dt_inpaint_available(void);
void dt_inpaint_free(dt_inpaint_t *ip);

/** "<model id> <version>", to record with the fills it made */
const char *dt_inpaint_producer(const dt_inpaint_t *ip);

/** fill the hole of a crop. rgb is interleaved display-referred sRGB in
    [0,1], hole is 1 where the object is. the hole is widened a little and
    the crop shrunk until it fits max_side and the hole's longer side fits
    max_hole: LaMa fills a hole much larger than 400 px of its input with
    a featureless haze, so a large object is filled smaller and softer.
    the fill is scaled back and blended into the untouched crop over a
    few pixels. mirror runs the model on the crop flipped left-right,
    which gives a different fill. out is interleaved like rgb; weight, if
    given, receives the fill's share of each pixel of out: 1 over the
    widened hole, 0 where out is the crop untouched. returns the longer
    side of the model's input, 0 on failure */
int dt_inpaint_fill(dt_inpaint_t *ip,
                    const float *rgb,
                    const float *hole,
                    const int width,
                    const int height,
                    const int max_side,
                    const int max_hole,
                    const gboolean mirror,
                    float *out,
                    float *weight);

/** fill the hole of a crop by diffusion from its boundary, with no
    model: the plan, widening, grain and blend of dt_inpaint_fill(), the
    model's output replaced by the solution of Laplace's equation over
    the widened hole at the same reduced size, the crop around it the
    boundary. right by construction for featureless water or sky, a blur
    across anything with structure. returns the longer side of the grid
    it was solved on, 0 on failure */
int dt_inpaint_fill_smooth(const float *rgb,
                           const float *hole,
                           const int width,
                           const int height,
                           const int max_side,
                           const int max_hole,
                           float *out,
                           float *weight);

/** how far outside the hole a fill of that crop reaches, in its pixels:
    the widening plus the blend. hole_side is the hole's longer side */
int dt_inpaint_margin(const int width,
                      const int height,
                      const int hole_side,
                      const int max_side,
                      const int max_hole);

G_END_DECLS

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
