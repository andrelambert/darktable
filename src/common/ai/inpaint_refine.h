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

/* what the inpainting model leaves to fix, in plain pixel work with no
   model: the grain it cannot render when the hole is filled at a
   fraction of the image's scale, and the coarser sensor noise a smooth
   fill has none of. the resamplers inpaint.c shares with it live here
   too */

/** box-average resampling to a smaller size, ch interleaved channels */
void dt_inpaint_shrink(const float *in,
                       const int w,
                       const int h,
                       const int ch,
                       float *out,
                       const int tw,
                       const int th);

/** Catmull-Rom resampling of 3-channel interleaved pixels to a larger
    size. the result is clipped to [0,1] unless signed, for a correction
    that goes both ways */
void dt_inpaint_enlarge(const float *in,
                        const int w,
                        const int h,
                        float *out,
                        const int tw,
                        const int th,
                        const gboolean signed_values);

/** mean over a (2r+1) square clamped at the borders, in place; buf is w*h
    scratch. the cost does not depend on r */
void dt_inpaint_box_mean(float *m, const int w, const int h, const int r, float *buf);

/** give fill, the model's output enlarged to the crop's size, the grain
    the model could not render at its scale: the crop's detail above a
    pixel and a half, copied in windows from positions drawn at random
    from the ring around the hole and matched by brightness alone, as far
    as the fill lacks that band against the ring. rgb is the crop, wide
    its hole (1 inside), scale the model's size over the crop's. fill is
    changed in place over the hole */
gboolean dt_inpaint_grain(const float *rgb,
                          const float *wide,
                          const int width,
                          const int height,
                          const float scale,
                          float *fill);

/** give out, the crop with a fill blended in by blend, the sensor noise
    the fill lacks against the ring around the hole at scales up to a few
    pixels: synthesized from white noise with what the ring's
    cross-spectrum of the three channels has over the fill's, so it copies
    nothing. rgb is the crop, wide its hole (1 inside). out is changed in
    place where blend is above 0 */
gboolean dt_inpaint_noise(const float *rgb,
                          const float *wide,
                          const float *blend,
                          const int width,
                          const int height,
                          float *out);

G_END_DECLS

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
