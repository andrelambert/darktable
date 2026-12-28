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
 * Stage timings inside a module's process() / process_cl(), printed under
 * -d perf as one line per run:
 *   stages ... [export] dcpprofile ... forward 0.003 dehaze map 0.281 ... = 0.402 s
 * Off, nothing is timed. On, every mark waits for the OpenCL queue, so each
 * stage is charged its own device time; that serializes the module, so its
 * total under -d perf can be a little longer than without.
 ***/

#include "common/darktable.h"
#include "common/opencl.h"
#include "develop/pixelpipe_hb.h"

typedef struct _stage_timer_t
{
  double start, last;
  int devid; // -1 on the CPU
  int len;   // -1: -d perf is off
  char buf[480];
} _stage_timer_t;

static inline void _stage_start(_stage_timer_t *st, const int devid)
{
  st->len = -1;
  if(!(darktable.unmuted & DT_DEBUG_PERF)) return;
  st->devid = devid;
  st->len = 0;
  st->buf[0] = '\0';
  st->start = st->last = dt_get_wtime();
}

static inline void _stage_mark(_stage_timer_t *st, const char *stage)
{
  if(st->len < 0) return;
  if(st->devid >= 0) dt_opencl_finish(st->devid);
  const double now = dt_get_wtime();
  const int room = (int)sizeof(st->buf) - st->len;
  if(room > 1)
  {
    const int n = snprintf(st->buf + st->len, room, " %s %.3f", stage, now - st->last);
    st->len += MIN(n, room - 1);
  }
  st->last = now;
}

static inline void _stage_end(_stage_timer_t *st, const dt_dev_pixelpipe_iop_t *piece)
{
  if(st->len < 0) return;
  if(st->devid >= 0) dt_opencl_finish(st->devid);
  dt_print_pipe(DT_DEBUG_PERF, "stages", piece->pipe, piece->module, st->devid, NULL, NULL,
                "%s = %.3f s", st->buf, dt_get_wtime() - st->start);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
