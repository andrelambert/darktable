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
 * For a module whose zoomed-in canvas views borrow what the preview pipe
 * computed on the whole image (lightroom develop's analyses, film optics' glow
 * and veil proxy): the image and its history up to and including the module,
 * as dt_dev_hash_plus, without demosaicscale. demosaicscale runs in the full
 * pipe (unless high quality processing is on) and never in the preview, so
 * dt_dev_hash_plus never matches between the two pipes; and
 * dt_dev_sync_pixelpipe_hash does not wait at all under the "very fast GPU"
 * OpenCL profile (timeout 0). The preview stores this hash with its results,
 * computed when it starts processing; a canvas view that finds another one
 * renders with the last results and asks for a redraw once the preview is done.
 ***/

#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/pixelpipe_hb.h"

static dt_hash_t _preview_sync_hash(dt_develop_t *dev, dt_dev_pixelpipe_t *pipe, const int iop_order)
{
  dt_hash_t hash = dt_hash(DT_INITHASH, &pipe->image.id, sizeof(pipe->image.id));
  dt_pthread_mutex_lock(&dev->history_mutex);
  GList *pieces = pipe->nodes;
  for(GList *modules = pipe->iop; modules && pieces; modules = g_list_next(modules), pieces = g_list_next(pieces))
  {
    const dt_iop_module_t *module = modules->data;
    const dt_dev_pixelpipe_iop_t *piece = pieces->data;
    if(module->iop_order > iop_order) break;
    if(piece->enabled && !dt_iop_module_is(module, "demosaicscale"))
      hash = dt_hash(hash, &piece->hash, sizeof(piece->hash));
  }
  dt_pthread_mutex_unlock(&dev->history_mutex);
  return hash;
}
