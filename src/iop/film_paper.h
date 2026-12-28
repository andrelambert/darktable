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
 * A print from a negative: the negative's net density over the scene's
 * exposure, and the paper's print density over the negative's. Shared by
 * film grain (which places its grain on this print) and lightroom develop's
 * print section (which renders through it); Python twin
 * basictones-reference/tools/paper_print.py.
 *
 * - paper: a logistic of the negative's net density fitted to the
 *   datasheets, D_p - D_min = range / (1 + exp(k (net density - centre))):
 *   Kodak Endura Premier (e4070: D-min 0.1, D-max 2.5, gradient ~3.6, toe
 *   below D 0.2, shoulder from 2.4) for colour, Ilford Multigrade RC grade 2
 *   (base 0.06, D-max 2.15, gradient 3.1) for black and white. Centred so
 *   that a grey card's negative (net 0.6 on Portra, e4050; 0.68 on a normally
 *   developed black and white negative) prints at 18 %; the scene's black
 *   then lands on the paper's D-max and a white card (net 0.95) prints at
 *   L* 89, as the datasheets have it.
 * - negative: net density = gamma log10(1 + t E / E_grey), a straight line of
 *   slope gamma (Portra 400 0.55-0.63) with a toe into base + fog, t set so
 *   that the grey card lands on the paper's grey net density. At gamma 0.6
 *   net 0.15 sits 3.5 stops under grey, about where a negative's speed
 *   point sits under a metered grey (S = 0.8 / H against H = 10 / S).
 */

#pragma once

#include <math.h>

#define DT_FILM_LN10 2.30258509f
#define DT_FILM_GREY_DP 0.7447f  // print density of 18 % above paper white

typedef struct dt_film_paper_t
{
  float range, k, grey_net;
} dt_film_paper_t;

static const dt_film_paper_t dt_film_paper_endura = { 2.40f, 6.0f, 0.60f };    // Kodak Endura Premier
static const dt_film_paper_t dt_film_paper_multigrade = { 2.09f, 5.9f, 0.68f }; // Ilford Multigrade RC grade 2

// the net density the paper centres on: grey prints at 18 %
static inline float dt_film_paper_centre(const dt_film_paper_t *const paper)
{
  return paper->grey_net - logf(paper->range / DT_FILM_GREY_DP - 1.0f) / paper->k;
}

// print density above paper white of a negative's net density
static inline float dt_film_print_density(const dt_film_paper_t *const paper, const float centre,
                                          const float dnet)
{
  return paper->range / (1.0f + expf(paper->k * (dnet - centre)));
}

// the negative's toe: t of net density = gamma log10(1 + t E / E_grey)
static inline float dt_film_negative_toe(const dt_film_paper_t *const paper, const float gamma)
{
  return expf(DT_FILM_LN10 * paper->grey_net / gamma) - 1.0f;
}

// the print's reflectance, relative to paper white, of scene exposure e
// (in units of the grey card's); centre shifted by the print exposure
static inline float dt_film_print(const dt_film_paper_t *const paper, const float centre,
                                  const float gamma, const float toe, const float e)
{
  const float dnet = gamma * log10f(1.0f + toe * fmaxf(e, 0.0f));
  return expf(-DT_FILM_LN10 * dt_film_print_density(paper, centre, dnet));
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
