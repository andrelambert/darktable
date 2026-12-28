/*
    This file is part of darktable,
    Copyright (C) 2017-2026 darktable developers.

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
#include "common/gdk_event_utils.h"

#include "bauhaus/bauhaus.h"
#include "common/bilateral.h"
#include "common/bilateralcl.h"
#include "common/colorspaces_inline_conversions.h"
#include "common/dtdata.h"
#include "common/dwt.h"
#include "common/gaussian.h"
#include "common/heal.h"
#include "common/imagebuf.h"
#include "common/iop_profile.h"
#include "common/mipmap_cache.h"
#include "common/opencl.h"
#include "common/utility.h"
#include "control/jobs.h"
#include "develop/blend.h"
#include "develop/imageop_math.h"
#include "develop/imageop_gui.h"
#include "develop/masks.h"
#include "develop/tiling.h"
#include "iop/iop_api.h"
#include "dtgtk/drawingarea.h"
#include "gui/accelerators.h"
#include "gui/color_picker_proxy.h"
#include <stdlib.h>

#ifdef HAVE_AI
#include "common/ai/inpaint.h"
#endif

// this is the version of the modules parameters,
// and includes version information about compile-time dt
DT_MODULE_INTROSPECTION(5, dt_iop_retouch_params_t)

#define RETOUCH_NO_FORMS 300
#define RETOUCH_MAX_SCALES 15
#define RETOUCH_NO_SCALES (RETOUCH_MAX_SCALES + 2)

// remove shapes per image, and the fills offered for each
#define RETOUCH_NO_PATCHES 16
#define RETOUCH_PATCH_OPTIONS 4

#define RETOUCH_PREVIEW_LVL_MIN -3.0f
#define RETOUCH_PREVIEW_LVL_MAX 3.0f

typedef enum dt_iop_retouch_drag_types_t {
  DT_IOP_RETOUCH_WDBAR_DRAG_TOP = 1,
  DT_IOP_RETOUCH_WDBAR_DRAG_BOTTOM = 2,
} dt_iop_retouch_drag_types_t;

typedef enum dt_iop_retouch_fill_modes_t {
  DT_IOP_RETOUCH_FILL_ERASE = 0, // $DESCRIPTION: "erase"
  DT_IOP_RETOUCH_FILL_COLOR = 1  // $DESCRIPTION: "color"
} dt_iop_retouch_fill_modes_t;

typedef enum dt_iop_retouch_blur_types_t {
  DT_IOP_RETOUCH_BLUR_GAUSSIAN = 0, // $DESCRIPTION: "gaussian"
  DT_IOP_RETOUCH_BLUR_BILATERAL = 1 // $DESCRIPTION: "bilateral"
} dt_iop_retouch_blur_types_t;

typedef enum dt_iop_retouch_algo_type_t {
  DT_IOP_RETOUCH_NONE = 0,  // $DESCRIPTION: "unused"
  DT_IOP_RETOUCH_CLONE = 1, // $DESCRIPTION: "clone"
  DT_IOP_RETOUCH_HEAL = 2,  // $DESCRIPTION: "heal"
  DT_IOP_RETOUCH_BLUR = 3,  // $DESCRIPTION: "blur"
  DT_IOP_RETOUCH_FILL = 4,  // $DESCRIPTION: "fill"
  DT_IOP_RETOUCH_REMOVE = 5 // $DESCRIPTION: "remove"
} dt_iop_retouch_algo_type_t;

typedef struct dt_iop_retouch_form_data_t
{
  dt_mask_id_t formid; // from masks, form->formid
  int scale;  // 0==original image; 1..RETOUCH_MAX_SCALES==scale; RETOUCH_MAX_SCALES+1==residual
  dt_iop_retouch_algo_type_t algorithm;  // clone, heal, blur, fill

  dt_iop_retouch_blur_types_t blur_type; // gaussian, bilateral
  float blur_radius;                     // radius for blur algorithm

  dt_iop_retouch_fill_modes_t fill_mode; // mode for fill algorithm, erase or fill with color
  float fill_color[3];                   // color for fill algorithm
  float fill_brightness;                 // value to be added to the color
  int distort_mode; // module v1 => 1, otherwise 2. mode 1 as issues if there's distortion before this module
} dt_iop_retouch_form_data_t;

typedef struct dt_iop_retouch_patch_option_t
{
  char entry[DT_DTDATA_ENTRY_LEN]; // "patch-<sha1>.png" in the image's .dtdata
} dt_iop_retouch_patch_option_t;

// the fills of one remove shape. they are made once by a model and stored
// in the .dtdata sidecar, 8-bit in retouch's input RGB with the sRGB
// curve, so every pipe renders them and none needs the model
typedef struct dt_iop_retouch_patch_t
{
  dt_mask_id_t formid;   // the remove shape, NO_MASKID for a free slot
  int chosen;            // the option rendered
  int n_options;         // valid entries in option[]
  int box[4];            // x, y, width, height in retouch's input at full resolution
  float gain;            // exposure applied for the model, undone when rendering
  int model_size;        // longer side of the model's input
  uint32_t image;        // the image the pixels were made from, rt_image_signature()
  uint32_t distort_hash; // the distorting modules then, to tell a fill made before a geometry change
  char producer[DT_DTDATA_PRODUCER_LEN];
  int smooth;            // the option made with no model, -1 for none
  dt_iop_retouch_patch_option_t option[RETOUCH_PATCH_OPTIONS];
} dt_iop_retouch_patch_t;

typedef struct retouch_user_data_t
{
  dt_iop_module_t *self;
  dt_dev_pixelpipe_iop_t *piece;
  dt_iop_roi_t roi;
  int display_scale;
  gboolean mask_display;
  gboolean suppress_mask;
} retouch_user_data_t;

typedef struct dt_iop_retouch_params_t
{
  dt_iop_retouch_form_data_t rt_forms[RETOUCH_NO_FORMS]; // array of masks index and additional data

  dt_iop_retouch_algo_type_t algorithm; // $DEFAULT: DT_IOP_RETOUCH_HEAL clone, heal, blur, fill

  int num_scales;       // $DEFAULT: 0 number of wavelets scales
  int curr_scale;       // $DEFAULT: 0 current wavelet scale
  int merge_from_scale; // $DEFAULT: 0

  float preview_levels[3];

  dt_iop_retouch_blur_types_t blur_type; // $DEFAULT: DT_IOP_RETOUCH_BLUR_GAUSSIAN $DESCRIPTION: "blur type" gaussian, bilateral
  float blur_radius; // $MIN: 0.1 $MAX: 200.0 $DEFAULT: 10.0 $DESCRIPTION: "blur radius" radius for blur algorithm

  dt_iop_retouch_fill_modes_t fill_mode; // $DEFAULT: DT_IOP_RETOUCH_FILL_ERASE $DESCRIPTION: "fill mode" mode for fill algorithm, erase or fill with color
  float fill_color[3];   // $DEFAULT: 0.0 color for fill algorithm
  float fill_brightness; // $MIN: -1.0 $MAX: 1.0 $DESCRIPTION: "brightness" value to be added to the color
  int max_heal_iter;     // $DEFAULT: 2000 $DESCRIPTION: "max_iter" number of iterations for heal algorithm
  dt_iop_retouch_patch_t rt_patches[RETOUCH_NO_PATCHES]; // the fills of the remove shapes
} dt_iop_retouch_params_t;

typedef struct dt_iop_retouch_gui_data_t
{
  int copied_scale; // scale to be copied to another scale
  gboolean mask_display; // should we expose masks?
  gboolean suppress_mask;    // do not process masks
  gboolean display_wavelet_scale; // display current wavelet scale
  int displayed_wavelet_scale; // was display wavelet scale already used?
  int preview_auto_levels;   // should we calculate levels automatically?
  float preview_levels[3];   // values for the levels
  int first_scale_visible;   // 1st scale visible at current zoom level

  GtkLabel *label_form;                                                   // display number of forms
  GtkLabel *label_form_selected;                                          // display number of forms selected
  GtkWidget *bt_edit_masks, *bt_path, *bt_circle, *bt_ellipse, *bt_brush; // shapes
  GtkWidget *bt_clone, *bt_heal, *bt_blur, *bt_fill, *bt_remove;          // algorithms
  GtkWidget *bt_showmask, *bt_suppress;                                   // suppress & show masks

  GtkWidget *wd_bar; // wavelet decompose bar
  GtkLabel *lbl_num_scales;
  GtkLabel *lbl_curr_scale;
  GtkLabel *lbl_merge_from_scale;
  float wdbar_mouse_x, wdbar_mouse_y;
  int curr_scale; // scale box under mouse
  gboolean is_dragging;
  gboolean upper_cursor; // mouse on merge from scale cursor
  gboolean lower_cursor; // mouse on num scales cursor
  gboolean upper_margin; // mouse on the upper band
  gboolean lower_margin; // mouse on the lower band

  GtkWidget *bt_display_wavelet_scale; // show decomposed scale

  GtkWidget *bt_copy_scale; // copy all shapes from one scale to another
  GtkWidget *bt_paste_scale;

  GtkWidget *vbox_preview_scale;

  GtkDarktableGradientSlider *preview_levels_gslider;

  GtkWidget *bt_auto_levels;

  GtkWidget *vbox_blur;
  GtkWidget *cmb_blur_type;
  GtkWidget *sl_blur_radius;

  GtkWidget *vbox_fill;
  GtkWidget *hbox_color_pick;
  GtkWidget *colorpick;   // select a specific color
  GtkWidget *colorpicker; // pick a color from the picture

  GtkWidget *cmb_fill_mode;
  GtkWidget *sl_fill_brightness;

  GtkWidget *sl_mask_opacity; // draw mask opacity

  GtkWidget *vbox_remove;
  GtkWidget *area_option[RETOUCH_PATCH_OPTIONS]; // the fills of a remove shape
  GtkWidget *bt_regenerate, *bt_next_option;
  GtkLabel *lbl_remove;
  dt_mask_id_t strip_formid; // the remove shape the strip shows
  cairo_surface_t *thumb[RETOUCH_PATCH_OPTIONS];
  char thumb_entry[RETOUCH_PATCH_OPTIONS][DT_DTDATA_ENTRY_LEN + 1];
} dt_iop_retouch_gui_data_t;

typedef struct dt_iop_retouch_params_t dt_iop_retouch_data_t;

typedef struct dt_iop_retouch_global_data_t
{
  int kernel_retouch_clear_alpha;
  int kernel_retouch_copy_alpha;
  int kernel_retouch_copy_buffer_to_buffer;
  int kernel_retouch_copy_buffer_to_image;
  int kernel_retouch_fill;
  int kernel_retouch_copy_image_to_buffer_masked;
  int kernel_retouch_copy_buffer_to_buffer_masked;
  int kernel_retouch_image_rgb2lab;
  int kernel_retouch_image_lab2rgb;
  int kernel_retouch_copy_mask_to_alpha;
} dt_iop_retouch_global_data_t;


// this returns a translatable name
const char *name()
{
  return _("retouch");
}

const char *aliases()
{
  return _("split-frequency|healing|cloning|stamp|blur|fill|wavelets|spot removal");
}


const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self, _("remove and clone spots,\n"
                                        "perform split-frequency skin editing"),
                                      _("corrective"),
                                      _("linear, RGB, scene-referred"),
                                      _("geometric and frequential, RGB"),
                                      _("linear, RGB, scene-referred"));
}

int default_group()
{
  return IOP_GROUP_CORRECT | IOP_GROUP_EFFECTS;
}

int flags()
{
  return IOP_FLAGS_SUPPORTS_BLENDING | IOP_FLAGS_NO_MASKS;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

int operation_tags_filter()
{
  // switch off cropping and decoration, we want to see the full image.
  return IOP_TAG_DECORATION | IOP_TAG_CROPPING;
}

// v4 offered three fills a shape, with no smooth one. the fields before
// rt_patches are those of v5
typedef struct dt_iop_retouch_patch_v4_t
{
  dt_mask_id_t formid;
  int chosen;
  int n_options;
  int box[4];
  float gain;
  int model_size;
  uint32_t image;
  uint32_t distort_hash;
  char producer[DT_DTDATA_PRODUCER_LEN];
  dt_iop_retouch_patch_option_t option[3];
} dt_iop_retouch_patch_v4_t;

typedef struct dt_iop_retouch_params_v4_t
{
  dt_iop_retouch_form_data_t rt_forms[RETOUCH_NO_FORMS];
  dt_iop_retouch_algo_type_t algorithm;
  int num_scales;
  int curr_scale;
  int merge_from_scale;
  float preview_levels[3];
  dt_iop_retouch_blur_types_t blur_type;
  float blur_radius;
  dt_iop_retouch_fill_modes_t fill_mode;
  float fill_color[3];
  float fill_brightness;
  int max_heal_iter;
  dt_iop_retouch_patch_v4_t rt_patches[RETOUCH_NO_PATCHES];
} dt_iop_retouch_params_v4_t;

int legacy_params(dt_iop_module_t *self,
                  const void *const old_params,
                  const int old_version,
                  void **new_params,
                  int32_t *new_params_size,
                  int *new_version)
{
  typedef struct dt_iop_retouch_params_v3_t
  {
    dt_iop_retouch_form_data_t rt_forms[RETOUCH_NO_FORMS]; // array of masks index and additional data

    dt_iop_retouch_algo_type_t algorithm; // $DEFAULT: DT_IOP_RETOUCH_HEAL clone, heal, blur, fill

    int num_scales;       // $DEFAULT: 0 number of wavelets scales
    int curr_scale;       // $DEFAULT: 0 current wavelet scale
    int merge_from_scale; // $DEFAULT: 0

    float preview_levels[3];

    dt_iop_retouch_blur_types_t blur_type; // $DEFAULT: DT_IOP_RETOUCH_BLUR_GAUSSIAN $DESCRIPTION: "blur type" gaussian, bilateral
    float blur_radius; // $MIN: 0.1 $MAX: 200.0 $DEFAULT: 10.0 $DESCRIPTION: "blur radius" radius for blur algorithm

    dt_iop_retouch_fill_modes_t fill_mode; // $DEFAULT: DT_IOP_RETOUCH_FILL_ERASE $DESCRIPTION: "fill mode" mode for fill algorithm, erase or fill with color
    float fill_color[3];   // $DEFAULT: 0.0 color for fill algorithm
    float fill_brightness; // $MIN: -1.0 $MAX: 1.0 $DESCRIPTION: "brightness" value to be added to the color
    int max_heal_iter;     // $DEFAULT: 2000 $DESCRIPTION: "max_iter" number of iterations for heal algorithm
  } dt_iop_retouch_params_v3_t;

  if(old_version == 1)
  {
    typedef struct dt_iop_retouch_form_data_v1_t
    {
      dt_mask_id_t formid; // from masks, form->formid
      int scale;  // 0==original image; 1..RETOUCH_MAX_SCALES==scale; RETOUCH_MAX_SCALES+1==residual
      dt_iop_retouch_algo_type_t algorithm; // clone, heal, blur, fill

      dt_iop_retouch_blur_types_t blur_type; // gaussian, bilateral
      float blur_radius;                     // radius for blur algorithm

      dt_iop_retouch_fill_modes_t fill_mode; // mode for fill algorithm, erase or fill with color
      float fill_color[3];                   // color for fill algorithm
      float fill_brightness;                 // value to be added to the color
    } dt_iop_retouch_form_data_v1_t;
    typedef struct dt_iop_retouch_params_v1_t
    {
      dt_iop_retouch_form_data_v1_t rt_forms[RETOUCH_NO_FORMS]; // array of masks index and additional data

      dt_iop_retouch_algo_type_t algorithm; // $DEFAULT: DT_IOP_RETOUCH_HEAL clone, heal, blur, fill

      int num_scales;       // $DEFAULT: 0 number of wavelets scales
      int curr_scale;       // $DEFAULT: 0 current wavelet scale
      int merge_from_scale; // $DEFAULT: 0

      float preview_levels[3];

      dt_iop_retouch_blur_types_t blur_type; // $DEFAULT: DT_IOP_RETOUCH_BLUR_GAUSSIAN $DESCRIPTION: "blur type"
                                             // gaussian, bilateral
      float blur_radius; // $MIN: 0.1 $MAX: 200.0 $DEFAULT: 10.0 $DESCRIPTION: "blur radius" radius for blur
                         // algorithm

      dt_iop_retouch_fill_modes_t fill_mode; // $DEFAULT: DT_IOP_RETOUCH_FILL_ERASE $DESCRIPTION: "fill mode" mode
                                             // for fill algorithm, erase or fill with color
      float fill_color[3];                   // $DEFAULT: 0.0 color for fill algorithm
      float fill_brightness; // $MIN: -1.0 $MAX: 1.0 $DESCRIPTION: "brightness" value to be added to the color
    } dt_iop_retouch_params_v1_t;

    const dt_iop_retouch_params_v1_t *o = (dt_iop_retouch_params_v1_t *)old_params;
    dt_iop_retouch_params_v3_t *n = malloc(sizeof(dt_iop_retouch_params_v3_t));

    for(int i = 0; i < RETOUCH_NO_FORMS; i++)
    {
      dt_iop_retouch_form_data_v1_t of = o->rt_forms[i];
      n->rt_forms[i].algorithm = of.algorithm;
      n->rt_forms[i].blur_radius = of.blur_radius;
      n->rt_forms[i].blur_type = of.blur_type;
      n->rt_forms[i].distort_mode = 1;
      n->rt_forms[i].fill_brightness = of.fill_brightness;
      n->rt_forms[i].fill_color[0] = of.fill_color[0];
      n->rt_forms[i].fill_color[1] = of.fill_color[1];
      n->rt_forms[i].fill_color[2] = of.fill_color[2];
      n->rt_forms[i].fill_mode = of.fill_mode;
      n->rt_forms[i].formid = of.formid;
      n->rt_forms[i].scale = of.scale;
    }
    n->algorithm = o->algorithm;
    n->blur_radius = o->blur_radius;
    n->blur_type = o->blur_type;
    n->curr_scale = o->curr_scale;
    n->fill_brightness = o->fill_brightness;
    n->fill_color[0] = o->fill_color[0];
    n->fill_color[1] = o->fill_color[1];
    n->fill_color[2] = o->fill_color[2];
    n->fill_mode = o->fill_mode;
    n->merge_from_scale = o->merge_from_scale;
    n->num_scales = o->num_scales;
    n->preview_levels[0] = o->preview_levels[0];
    n->preview_levels[1] = o->preview_levels[1];
    n->preview_levels[2] = o->preview_levels[2];

    n->max_heal_iter = 1000;

    *new_params = n;
    *new_params_size = sizeof(dt_iop_retouch_params_v3_t);
    *new_version = 3;
    return 0;
  }

  if(old_version == 2)
  {
    typedef struct dt_iop_retouch_params_v2_t
    {
      dt_iop_retouch_form_data_t rt_forms[RETOUCH_NO_FORMS]; // array of masks index and additional data

      dt_iop_retouch_algo_type_t algorithm; // $DEFAULT: DT_IOP_RETOUCH_HEAL clone, heal, blur, fill

      int num_scales;       // $DEFAULT: 0 number of wavelets scales
      int curr_scale;       // $DEFAULT: 0 current wavelet scale
      int merge_from_scale; // $DEFAULT: 0

      float preview_levels[3];

      dt_iop_retouch_blur_types_t blur_type; // $DEFAULT: DT_IOP_RETOUCH_BLUR_GAUSSIAN $DESCRIPTION: "blur type" gaussian, bilateral
      float blur_radius; // $MIN: 0.1 $MAX: 200.0 $DEFAULT: 10.0 $DESCRIPTION: "blur radius" radius for blur algorithm

      dt_iop_retouch_fill_modes_t fill_mode; // $DEFAULT: DT_IOP_RETOUCH_FILL_ERASE $DESCRIPTION: "fill mode" mode for fill algorithm, erase or fill with color
      float fill_color[3];   // $DEFAULT: 0.0 color for fill algorithm
      float fill_brightness; // $MIN: -1.0 $MAX: 1.0 $DESCRIPTION: "brightness" value to be added to the color
    } dt_iop_retouch_params_v2_t;

    const dt_iop_retouch_params_v2_t *o = (dt_iop_retouch_params_v2_t *)old_params;
    dt_iop_retouch_params_v3_t *n = malloc(sizeof(dt_iop_retouch_params_v3_t));

    memcpy(n, o, sizeof(dt_iop_retouch_params_v2_t));

    n->max_heal_iter = 1000;

    *new_params = n;
    *new_params_size = sizeof(dt_iop_retouch_params_v3_t);
    *new_version = 3;
    return 0;
  }

  if(old_version == 3)
  {
    // v4 appended the remove shapes' fills; v3 had none
    dt_iop_retouch_params_t *n = calloc(1, sizeof(dt_iop_retouch_params_t));
    memcpy(n, old_params, sizeof(dt_iop_retouch_params_v3_t));

    *new_params = n;
    *new_params_size = sizeof(dt_iop_retouch_params_t);
    *new_version = 5;
    return 0;
  }

  if(old_version == 4)
  {
    // v5 has room for a fourth fill and marks the smooth one
    const dt_iop_retouch_params_v4_t *o = old_params;
    dt_iop_retouch_params_t *n = calloc(1, sizeof(dt_iop_retouch_params_t));
    memcpy(n, o, offsetof(dt_iop_retouch_params_v4_t, rt_patches));
    for(int i = 0; i < RETOUCH_NO_PATCHES; i++)
    {
      const dt_iop_retouch_patch_v4_t *op = &o->rt_patches[i];
      dt_iop_retouch_patch_t *np = &n->rt_patches[i];
      np->formid = op->formid;
      np->chosen = op->chosen;
      np->n_options = op->n_options;
      memcpy(np->box, op->box, sizeof(np->box));
      np->gain = op->gain;
      np->model_size = op->model_size;
      np->image = op->image;
      np->distort_hash = op->distort_hash;
      memcpy(np->producer, op->producer, sizeof(np->producer));
      np->smooth = -1;
      memcpy(np->option, op->option, sizeof(op->option));
    }

    *new_params = n;
    *new_params_size = sizeof(dt_iop_retouch_params_t);
    *new_version = 5;
    return 0;
  }
  return 1;
}

static int rt_get_index_from_formid(const dt_iop_retouch_params_t *p, const dt_mask_id_t formid)
{
  int index = -1;
  if(dt_is_valid_maskid(formid))
  {
    int i = 0;

    while(index == -1 && i < RETOUCH_NO_FORMS)
    {
      if(p->rt_forms[i].formid == formid) index = i;
      i++;
    }
  }
  return index;
}

//---------------------------------------------------------------------------------
// remove: the stored fills
//---------------------------------------------------------------------------------

// a decoded fill, linearized, shared by the pipes and the options strip.
// an entry is named by its checksum, so the name alone is the key
typedef struct rt_patch_pixels_t
{
  char entry[DT_DTDATA_ENTRY_LEN + 1];
  int width, height;
  float *rgba; // interleaved, alpha the fill's weight over the image
  gint refs;
} rt_patch_pixels_t;

#define RETOUCH_PATCH_CACHE_BYTES ((size_t)256 << 20)

static GList *_patch_cache = NULL;        // most recently used first
static GHashTable *_patch_missing = NULL; // "<imgid>:<entry>" -> sidecar generation of the failed read
G_LOCK_DEFINE_STATIC(patch_cache);

static inline float rt_srgb_to_linear(const float v)
{
  return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
}

static inline float rt_linear_to_srgb(const float v)
{
  return v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

static void rt_patch_unref(rt_patch_pixels_t *px)
{
  if(px && g_atomic_int_dec_and_test(&px->refs))
  {
    dt_free_align(px->rgba);
    g_free(px);
  }
}

static rt_patch_pixels_t *rt_patch_lookup(const char *entry)
{
  for(GList *l = _patch_cache; l; l = g_list_next(l))
  {
    rt_patch_pixels_t *px = l->data;
    if(!strcmp(px->entry, entry))
    {
      _patch_cache = g_list_remove_link(_patch_cache, l);
      _patch_cache = g_list_concat(l, _patch_cache);
      g_atomic_int_inc(&px->refs);
      return px;
    }
  }
  return NULL;
}

// the decoded fill of an entry, NULL when the image's sidecar cannot give
// it; *first is then TRUE the first time that entry failed for the image.
// release with rt_patch_unref()
static rt_patch_pixels_t *rt_patch_get(const dt_imgid_t imgid,
                                       const char *entry_field,
                                       gboolean *first)
{
  if(first) *first = FALSE;
  // stored params need not terminate the name
  char entry[DT_DTDATA_ENTRY_LEN + 1] = { 0 };
  memcpy(entry, entry_field, DT_DTDATA_ENTRY_LEN);
  if(!entry[0]) return NULL;

  gchar *key = g_strdup_printf("%d:%s", imgid, entry);
  const guint generation = dt_dtdata_generation();

  G_LOCK(patch_cache);
  rt_patch_pixels_t *px = rt_patch_lookup(entry);
  // a failed read is tried again only once some sidecar changed
  const gboolean failed = !px && _patch_missing
    && g_hash_table_contains(_patch_missing, key)
    && GPOINTER_TO_UINT(g_hash_table_lookup(_patch_missing, key)) == generation;
  G_UNLOCK(patch_cache);
  if(px || failed)
  {
    g_free(key);
    return px;
  }

  dt_dtdata_ref_t ref = { 0 };
  memcpy(ref.entry, entry, DT_DTDATA_ENTRY_LEN);
  ref.kind = DT_DTDATA_KIND_PATCH;
  int w = 0, h = 0;
  float *rgba = dt_dtdata_read_rgba(imgid, &ref, &w, &h);
  if(!rgba)
  {
    G_LOCK(patch_cache);
    if(!_patch_missing)
      _patch_missing = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
    if(first) *first = !g_hash_table_contains(_patch_missing, key);
    g_hash_table_replace(_patch_missing, key, GUINT_TO_POINTER(generation));
    G_UNLOCK(patch_cache);
    return NULL;
  }

  const size_t n = (size_t)w * h;
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
    for(int c = 0; c < 3; c++)
      rgba[4 * k + c] = rt_srgb_to_linear(rgba[4 * k + c]);

  px = g_new0(rt_patch_pixels_t, 1);
  g_strlcpy(px->entry, entry, sizeof(px->entry));
  px->width = w;
  px->height = h;
  px->rgba = rgba;
  px->refs = 2; // the cache's and the caller's

  G_LOCK(patch_cache);
  if(_patch_missing) g_hash_table_remove(_patch_missing, key);
  // another pipe may have decoded it meanwhile
  rt_patch_pixels_t *other = rt_patch_lookup(entry);
  if(other)
  {
    G_UNLOCK(patch_cache);
    px->refs = 1;
    rt_patch_unref(px);
    g_free(key);
    return other;
  }
  _patch_cache = g_list_prepend(_patch_cache, px);
  size_t bytes = 0;
  for(GList *l = _patch_cache; l;)
  {
    GList *next = g_list_next(l);
    rt_patch_pixels_t *c = l->data;
    bytes += (size_t)c->width * c->height * 4 * sizeof(float);
    if(bytes > RETOUCH_PATCH_CACHE_BYTES && c != px)
    {
      _patch_cache = g_list_delete_link(_patch_cache, l);
      rt_patch_unref(c);
    }
    l = next;
  }
  G_UNLOCK(patch_cache);
  g_free(key);
  return px;
}

static void rt_patch_cache_cleanup(void)
{
  G_LOCK(patch_cache);
  g_list_free_full(_patch_cache, (GDestroyNotify)rt_patch_unref);
  _patch_cache = NULL;
  if(_patch_missing) g_hash_table_destroy(_patch_missing);
  _patch_missing = NULL;
  G_UNLOCK(patch_cache);
}

static int rt_get_patch_index(const dt_iop_retouch_params_t *p, const dt_mask_id_t formid)
{
  if(!dt_is_valid_maskid(formid)) return -1;
  for(int i = 0; i < RETOUCH_NO_PATCHES; i++)
    if(p->rt_patches[i].formid == formid) return i;
  return -1;
}

// the image a fill was made from: its capture time and size, the same for
// its duplicates and in every library, which an image id is not. history
// pasted onto another photo carries fills that do not fit it
static uint32_t rt_image_signature(const dt_image_t *img)
{
  dt_hash_t hash = DT_INITHASH;
  if(img->exif_datetime_taken)
    hash = dt_hash(hash, &img->exif_datetime_taken, sizeof(img->exif_datetime_taken));
  else
    hash = dt_hash(hash, img->filename, strlen(img->filename));
  hash = dt_hash(hash, &img->width, sizeof(img->width));
  hash = dt_hash(hash, &img->height, sizeof(img->height));
  return (uint32_t)(hash ^ (hash >> 32));
}

// a stored fill, linearized, back to retouch's input: the model's
// exposure gain undone, row major
static void rt_patch_matrix(const float gain, float M[3][3])
{
  const float g = gain > 0.0f ? 1.0f / gain : 1.0f;
  for(int i = 0; i < 3; i++)
    for(int j = 0; j < 3; j++) M[i][j] = i == j ? g : 0.0f;
}

static void rt_report_missing_patch(const dt_dev_pixelpipe_iop_t *piece, const char *entry)
{
  dt_print(DT_DEBUG_ALWAYS,
           "[retouch] fill '%.*s' of a remove shape is missing from image %d's sidecar,"
           " the shape is left out",
           DT_DTDATA_ENTRY_LEN, entry, piece->pipe->image.id);
  if(piece->pipe->type & DT_DEV_PIXELPIPE_EXPORT)
    dt_control_log(_("retouch: the stored fill of a removal is missing, the object stays"));
}

// the pipe's pixels a remove shape's stored fill covers, within roi_in.
// FALSE when the shape has no fill or it lies outside
static gboolean rt_remove_roi(const dt_dev_pixelpipe_iop_t *piece,
                              const dt_iop_retouch_params_t *p,
                              const dt_mask_id_t formid,
                              const dt_iop_roi_t *const roi_in,
                              dt_iop_roi_t *roi)
{
  const int index = rt_get_patch_index(p, formid);
  if(index < 0) return FALSE;
  const dt_iop_retouch_patch_t *pt = &p->rt_patches[index];
  if(pt->n_options <= 0 || pt->box[2] <= 0 || pt->box[3] <= 0) return FALSE;
  const float s = roi_in->scale / piece->iscale;
  const int x0 = MAX(roi_in->x, (int)floorf(pt->box[0] * s));
  const int y0 = MAX(roi_in->y, (int)floorf(pt->box[1] * s));
  const int x1 = MIN(roi_in->x + roi_in->width, (int)ceilf((pt->box[0] + pt->box[2]) * s));
  const int y1 = MIN(roi_in->y + roi_in->height, (int)ceilf((pt->box[1] + pt->box[3]) * s));
  if(x1 - x0 < 1 || y1 - y0 < 1) return FALSE;
  roi->x = x0;
  roi->y = y0;
  roi->width = x1 - x0;
  roi->height = y1 - y0;
  roi->scale = roi_in->scale;
  return TRUE;
}

// the chosen fill of a remove shape over roi, 4 channels in the pipe's
// working RGB, alpha the fill's weight over the image. NULL when there is
// nothing to show: no fill made yet, one made from another image, or its
// entry unreadable
static float *rt_remove_source(const dt_dev_pixelpipe_iop_t *piece,
                               const dt_iop_retouch_params_t *p,
                               const dt_mask_id_t formid,
                               const dt_iop_roi_t *const roi_in,
                               const dt_iop_roi_t *const roi)
{
  const int index = rt_get_patch_index(p, formid);
  if(index < 0) return NULL;
  const dt_iop_retouch_patch_t *pt = &p->rt_patches[index];
  const int n = MIN(pt->n_options, RETOUCH_PATCH_OPTIONS);
  if(n <= 0 || pt->box[2] <= 0 || pt->box[3] <= 0) return NULL;
  const dt_imgid_t imgid = piece->pipe->image.id;
  if(pt->image != rt_image_signature(&piece->pipe->image)) return NULL;

  const char *entry = pt->option[CLAMP(pt->chosen, 0, n - 1)].entry;
  gboolean first = FALSE;
  rt_patch_pixels_t *px = rt_patch_get(imgid, entry, &first);
  if(!px)
  {
    if(first) rt_report_missing_patch(piece, entry);
    return NULL;
  }
  if(px->width != pt->box[2] || px->height != pt->box[3])
  {
    rt_patch_unref(px);
    return NULL;
  }

  const int w = roi->width, h = roi->height;
  float *src = dt_alloc_align_float((size_t)4 * w * h);
  if(!src)
  {
    rt_patch_unref(px);
    return NULL;
  }

  float M[3][3];
  rt_patch_matrix(pt->gain, M);

  // the fill is stored at full resolution: this pipe's pixel covers 1 / s
  // of them, averaged over a few samples when shrinking
  const float s = roi_in->scale / piece->iscale;
  const int taps = CLAMP((int)ceilf(1.0f / s), 1, 6);
  const float step = 1.0f / (s * taps);
  const int pw = px->width, ph = px->height;
  const float *const rgba = px->rgba;
  const float x0 = pt->box[0], y0 = pt->box[1];

  DT_OMP_FOR()
  for(int j = 0; j < h; j++)
  {
    for(int i = 0; i < w; i++)
    {
      dt_aligned_pixel_t acc = { 0.0f };
      for(int ty = 0; ty < taps; ty++)
      {
        // pixel centers: stored pixel c covers [c, c + 1) of the box
        const float fy = (roi->y + j) / s + (ty + 0.5f) * step - y0 - 0.5f;
        const float cy = CLAMP(fy, 0.0f, ph - 1.0f);
        const int iy = MIN((int)cy, ph - 2 < 0 ? 0 : ph - 2);
        const float wy = ph > 1 ? cy - iy : 0.0f;
        const int iy1 = MIN(iy + 1, ph - 1);
        for(int tx = 0; tx < taps; tx++)
        {
          const float fx = (roi->x + i) / s + (tx + 0.5f) * step - x0 - 0.5f;
          const float cx = CLAMP(fx, 0.0f, pw - 1.0f);
          const int ix = MIN((int)cx, pw - 2 < 0 ? 0 : pw - 2);
          const float wx = pw > 1 ? cx - ix : 0.0f;
          const int ix1 = MIN(ix + 1, pw - 1);
          const float *p00 = rgba + 4 * ((size_t)iy * pw + ix);
          const float *p01 = rgba + 4 * ((size_t)iy * pw + ix1);
          const float *p10 = rgba + 4 * ((size_t)iy1 * pw + ix);
          const float *p11 = rgba + 4 * ((size_t)iy1 * pw + ix1);
          for_four_channels(c)
            acc[c] += (p00[c] * (1.0f - wx) + p01[c] * wx) * (1.0f - wy)
                    + (p10[c] * (1.0f - wx) + p11[c] * wx) * wy;
        }
      }
      const float norm = 1.0f / (taps * taps);
      float *out = src + 4 * ((size_t)j * w + i);
      for(int c = 0; c < 3; c++)
        out[c] = norm * (M[c][0] * acc[0] + M[c][1] * acc[1] + M[c][2] * acc[2]);
      out[3] = norm * acc[3];
    }
  }
  rt_patch_unref(px);
  return src;
}

static void rt_update_remove_strip(dt_iop_module_t *self);
#ifdef HAVE_AI
static void rt_gen_request(dt_iop_module_t *self,
                           const dt_mask_id_t formid,
                           const gboolean regenerate);
#endif

static dt_mask_id_t rt_get_selected_shape_id()
{
  return darktable.develop->mask_form_selected_id;
}

static dt_masks_point_group_t *rt_get_mask_point_group(dt_iop_module_t *self,
                                                       const dt_mask_id_t formid)
{
  dt_masks_point_group_t *form_point_group = NULL;

  const dt_develop_blend_params_t *bp = self->blend_params;
  if(!bp) return form_point_group;

  const dt_masks_form_t *grp = dt_masks_get_from_id(self->dev, bp->mask_id);
  if(grp && (grp->type & DT_MASKS_GROUP))
  {
    for(const GList *forms = grp->points; forms; forms = g_list_next(forms))
    {
      dt_masks_point_group_t *grpt = forms->data;
      if(grpt->formid == formid)
      {
        form_point_group = grpt;
        break;
      }
    }
  }

  return form_point_group;
}

static float rt_get_shape_opacity(dt_iop_module_t *self,
                                  const dt_mask_id_t formid)
{
  dt_masks_point_group_t *grpt = rt_get_mask_point_group(self, formid);
  return (grpt) ? grpt->opacity : 0.0f;
}

// the fill color is stored in the RGB of the pipe at the module's position
// (camera RGB for raws, as retouch comes before colorin), while the color
// button shows and returns device values of the display. without profiles
// usable with matrices the values are passed through unconverted, as before
static gboolean _fill_color_profiles(const dt_iop_module_t *self,
                                     const dt_iop_order_iccprofile_info_t **pipe_profile,
                                     const dt_iop_order_iccprofile_info_t **gui_profile)
{
  if(!self->dev || !self->dev->full.pipe) return FALSE;

  *pipe_profile = dt_ioppr_get_pipe_current_profile_info(self, self->dev->full.pipe);
  *gui_profile = dt_ioppr_get_gui_profile_info(self->dev);

  return *pipe_profile && *gui_profile
    && dt_is_valid_colormatrix((*pipe_profile)->matrix_in[0][0])
    && dt_is_valid_colormatrix((*pipe_profile)->matrix_out[0][0]);
}

static void _fill_color_to_gui(const dt_iop_module_t *self,
                               const float fill_color[3],
                               GdkRGBA *c)
{
  dt_aligned_pixel_t RGB = { fill_color[0], fill_color[1], fill_color[2], 0.0f };

  const dt_iop_order_iccprofile_info_t *pipe_profile = NULL;
  const dt_iop_order_iccprofile_info_t *gui_profile = NULL;
  if(_fill_color_profiles(self, &pipe_profile, &gui_profile))
  {
    dt_aligned_pixel_t XYZ;
    dt_ioppr_rgb_matrix_to_xyz(RGB, XYZ, pipe_profile->matrix_in_transposed,
                               pipe_profile->lut_in, pipe_profile->unbounded_coeffs_in,
                               pipe_profile->lutsize, pipe_profile->nonlinearlut);
    dt_ioppr_xyz_to_rgb_matrix(XYZ, RGB, gui_profile->matrix_out_transposed,
                               gui_profile->lut_out, gui_profile->unbounded_coeffs_out,
                               gui_profile->lutsize, gui_profile->nonlinearlut);
  }

  c->red = CLIP(RGB[0]);
  c->green = CLIP(RGB[1]);
  c->blue = CLIP(RGB[2]);
  c->alpha = 1.0;
}

static void _fill_color_from_gui(const dt_iop_module_t *self,
                                 const GdkRGBA *c,
                                 float fill_color[3])
{
  dt_aligned_pixel_t RGB = { c->red, c->green, c->blue, 0.0f };

  const dt_iop_order_iccprofile_info_t *pipe_profile = NULL;
  const dt_iop_order_iccprofile_info_t *gui_profile = NULL;
  if(_fill_color_profiles(self, &pipe_profile, &gui_profile))
  {
    dt_aligned_pixel_t XYZ;
    dt_ioppr_rgb_matrix_to_xyz(RGB, XYZ, gui_profile->matrix_in_transposed,
                               gui_profile->lut_in, gui_profile->unbounded_coeffs_in,
                               gui_profile->lutsize, gui_profile->nonlinearlut);
    dt_ioppr_xyz_to_rgb_matrix(XYZ, RGB, pipe_profile->matrix_out_transposed,
                               pipe_profile->lut_out, pipe_profile->unbounded_coeffs_out,
                               pipe_profile->lutsize, pipe_profile->nonlinearlut);
  }

  for_three_channels(k) fill_color[k] = RGB[k];
}

static void rt_display_selected_fill_color(const dt_iop_module_t *self)
{
  const dt_iop_retouch_gui_data_t *g = self->gui_data;
  const dt_iop_retouch_params_t *p = self->params;

  GdkRGBA c;
  _fill_color_to_gui(self, p->fill_color, &c);
  gtk_color_chooser_set_rgba(GTK_COLOR_CHOOSER(g->colorpick), &c);
}

static gboolean rt_shape_is_remove(const dt_iop_retouch_params_t *p,
                                   const dt_mask_id_t formid)
{
  const int index = rt_get_index_from_formid(p, formid);
  return index >= 0 && p->rt_forms[index].algorithm == DT_IOP_RETOUCH_REMOVE;
}

// the brush's size and hardness are conf keys that masks/brush.c reads for
// the cursor and at the start of every stroke, one set for all of
// retouch's algorithms. a heal or clone wants a soft brush and remove a
// hard one, so the live keys hold either the heal brush or the remove
// brush: the other is parked in keys of its own, and brush_is_remove says
// which is live, so a crash leaves nothing to undo. the remove brush is
// always hard; a shift-scroll softens the live key during a stroke, and
// the next sync hardens it back (the fill takes the brush's whole extent
// either way)
static void rt_brush_conf_sync(const gboolean remove)
{
  if(dt_conf_get_bool("plugins/darkroom/spots/brush_is_remove") == remove)
  {
    if(remove) dt_conf_set_float("plugins/darkroom/spots/brush_hardness", 1.0f);
    return;
  }
  const float border = dt_conf_get_float("plugins/darkroom/spots/brush_border");
  if(remove)
  {
    dt_conf_set_float("plugins/darkroom/spots/heal_brush_border", border);
    dt_conf_set_float("plugins/darkroom/spots/heal_brush_hardness",
                      dt_conf_get_float("plugins/darkroom/spots/brush_hardness"));
    dt_conf_set_float("plugins/darkroom/spots/brush_border",
                      dt_conf_get_float("plugins/darkroom/spots/remove_brush_border"));
    dt_conf_set_float("plugins/darkroom/spots/brush_hardness", 1.0f);
  }
  else
  {
    dt_conf_set_float("plugins/darkroom/spots/remove_brush_border", border);
    dt_conf_set_float("plugins/darkroom/spots/brush_border",
                      dt_conf_get_float("plugins/darkroom/spots/heal_brush_border"));
    dt_conf_set_float("plugins/darkroom/spots/brush_hardness",
                      dt_conf_get_float("plugins/darkroom/spots/heal_brush_hardness"));
  }
  dt_conf_set_bool("plugins/darkroom/spots/brush_is_remove", remove);
}

static void rt_show_hide_controls(const dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  dt_iop_retouch_params_t *p = self->params;

  const int creation_continuous =
    (darktable.develop->form_gui
     && darktable.develop->form_gui->creation_continuous
     && darktable.develop->form_gui->creation_continuous_module == self);

  gtk_widget_set_visible(g->vbox_remove, p->algorithm == DT_IOP_RETOUCH_REMOVE);

  switch(p->algorithm)
  {
    case DT_IOP_RETOUCH_HEAL:
    case DT_IOP_RETOUCH_REMOVE:
      gtk_widget_hide(GTK_WIDGET(g->vbox_blur));
      gtk_widget_hide(GTK_WIDGET(g->vbox_fill));
      break;
    case DT_IOP_RETOUCH_BLUR:
      gtk_widget_show(GTK_WIDGET(g->vbox_blur));
      gtk_widget_hide(GTK_WIDGET(g->vbox_fill));
      break;
    case DT_IOP_RETOUCH_FILL:
      gtk_widget_hide(GTK_WIDGET(g->vbox_blur));
      gtk_widget_show(GTK_WIDGET(g->vbox_fill));
      if(p->fill_mode == DT_IOP_RETOUCH_FILL_COLOR)
        gtk_widget_show(GTK_WIDGET(g->hbox_color_pick));
      else
        gtk_widget_hide(GTK_WIDGET(g->hbox_color_pick));
      break;
    case DT_IOP_RETOUCH_CLONE:
    default:
      gtk_widget_hide(GTK_WIDGET(g->vbox_blur));
      gtk_widget_hide(GTK_WIDGET(g->vbox_fill));
      break;
  }

  if(g->display_wavelet_scale)
    gtk_widget_show(GTK_WIDGET(g->vbox_preview_scale));
  else
    gtk_widget_hide(GTK_WIDGET(g->vbox_preview_scale));

  // a remove shape is pasted opaque: no opacity to set
  const dt_masks_form_t *form =
    dt_masks_get_from_id(darktable.develop, rt_get_selected_shape_id());
  if(form && !creation_continuous && !rt_shape_is_remove(p, form->formid))
    gtk_widget_show(GTK_WIDGET(g->sl_mask_opacity));
  else
    gtk_widget_hide(GTK_WIDGET(g->sl_mask_opacity));
}

static void rt_display_selected_shapes_lbl(dt_iop_retouch_gui_data_t *g)
{
  const dt_masks_form_t *form =
    dt_masks_get_from_id(darktable.develop, rt_get_selected_shape_id());
  if(form)
    gtk_label_set_text(g->label_form_selected, form->name);
  else
    gtk_label_set_text(g->label_form_selected, _("none"));
}

static int rt_get_selected_shape_index(dt_iop_retouch_params_t *p)
{
  return rt_get_index_from_formid(p, rt_get_selected_shape_id());
}

static void rt_shape_selection_changed(dt_iop_module_t *self)
{
  dt_iop_retouch_params_t *p = self->params;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  DT_ENTER_GUI_UPDATE();

  gboolean selection_changed = FALSE;

  const int index = rt_get_selected_shape_index(p);
  if(index >= 0)
  {
    const float opacity = rt_get_shape_opacity(self, p->rt_forms[index].formid);
    if(opacity >= 0.0f)
      dt_bauhaus_slider_set(g->sl_mask_opacity, opacity);

    if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_BLUR)
    {
      p->blur_type = p->rt_forms[index].blur_type;
      p->blur_radius = p->rt_forms[index].blur_radius;

      dt_bauhaus_combobox_set(g->cmb_blur_type, p->blur_type);
      dt_bauhaus_slider_set(g->sl_blur_radius, p->blur_radius);

      selection_changed = TRUE;
    }
    else if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_FILL)
    {
      p->fill_mode = p->rt_forms[index].fill_mode;
      p->fill_brightness = p->rt_forms[index].fill_brightness;
      p->fill_color[0] = p->rt_forms[index].fill_color[0];
      p->fill_color[1] = p->rt_forms[index].fill_color[1];
      p->fill_color[2] = p->rt_forms[index].fill_color[2];

      dt_bauhaus_slider_set(g->sl_fill_brightness, p->fill_brightness);
      dt_bauhaus_combobox_set(g->cmb_fill_mode, p->fill_mode);
      rt_display_selected_fill_color(self);

      selection_changed = TRUE;
    }

    if(p->algorithm != p->rt_forms[index].algorithm)
    {
      p->algorithm = p->rt_forms[index].algorithm;

      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_clone),
                                   (p->algorithm == DT_IOP_RETOUCH_CLONE));
      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_heal),
                                   (p->algorithm == DT_IOP_RETOUCH_HEAL));
      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_blur),
                                   (p->algorithm == DT_IOP_RETOUCH_BLUR));
      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_fill),
                                   (p->algorithm == DT_IOP_RETOUCH_FILL));
      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_remove),
                                   (p->algorithm == DT_IOP_RETOUCH_REMOVE));

      selection_changed = TRUE;
    }

    if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_REMOVE)
    {
      g->strip_formid = p->rt_forms[index].formid;
      rt_update_remove_strip(self);
    }

    if(selection_changed) rt_show_hide_controls(self);
  }

  rt_display_selected_shapes_lbl(g);

  const gboolean creation_continuous =
    (darktable.develop->form_gui
     && darktable.develop->form_gui->creation_continuous
     && darktable.develop->form_gui->creation_continuous_module == self);

  if(index >= 0 && !creation_continuous
     && p->rt_forms[index].algorithm != DT_IOP_RETOUCH_REMOVE)
    gtk_widget_show(GTK_WIDGET(g->sl_mask_opacity));
  else
    gtk_widget_hide(GTK_WIDGET(g->sl_mask_opacity));

  DT_LEAVE_GUI_UPDATE();

  if(selection_changed)
    dt_dev_add_history_item(darktable.develop, self, TRUE);
}

//---------------------------------------------------------------------------------
// helpers
//---------------------------------------------------------------------------------

static void rt_masks_form_change_opacity(dt_iop_module_t *self,
                                         const dt_mask_id_t formid,
                                         const float opacity)
{
  dt_masks_point_group_t *grpt = rt_get_mask_point_group(self, formid);
  if(grpt)
  {
    const float new_opacity = CLAMP(opacity, 0.05f, 1.0f);
    if(!feqf(grpt->opacity, new_opacity, 1e-6))
    {
      grpt->opacity = new_opacity;
      dt_conf_set_float("plugins/darkroom/masks/opacity", grpt->opacity);
      dt_dev_add_masks_history_item(darktable.develop, self, TRUE);
    }
  }
}

static void rt_paste_forms_from_scale(dt_iop_retouch_params_t *p,
                                      const int source_scale,
                                      const int dest_scale)
{
  if(source_scale != dest_scale && source_scale >= 0 && dest_scale >= 0)
  {
    for(int i = 0; i < RETOUCH_NO_FORMS; i++)
    {
      if(p->rt_forms[i].scale == source_scale)
        p->rt_forms[i].scale = dest_scale;
    }
  }
}

static gboolean rt_allow_create_form(const dt_iop_module_t *self)
{
  gboolean allow = TRUE;

  const dt_iop_retouch_params_t *p = self->params;
  if(p)
  {
    allow = (p->rt_forms[RETOUCH_NO_FORMS - 1].formid == NO_MASKID);
  }
  return allow;
}

static void rt_reset_form_creation(GtkWidget *widget,
                                   const dt_iop_module_t *self)
{
  const dt_iop_retouch_gui_data_t *g = self->gui_data;

  if(gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(g->bt_path))
     || gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(g->bt_circle))
     || gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(g->bt_ellipse))
     || gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(g->bt_brush)))
  {
    // we unset the creation mode
    dt_masks_change_form_gui(NULL);
    darktable.develop->form_gui->creation_continuous = FALSE;
    darktable.develop->form_gui->creation_continuous_module = NULL;
  }

  if(widget != g->bt_path)
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_path), FALSE);
  if(widget != g->bt_circle)
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_circle), FALSE);
  if(widget != g->bt_ellipse)
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_ellipse), FALSE);
  if(widget != g->bt_brush)
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_brush), FALSE);

  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_edit_masks), FALSE);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_showmask), FALSE);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_suppress), FALSE);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->colorpicker), FALSE);
}

static void rt_show_forms_for_current_scale(dt_iop_module_t *self)
{
  if(!self->enabled
     || darktable.develop->gui_module != self
     || darktable.develop->form_gui->creation
     || darktable.develop->form_gui->creation_continuous)
    return;

  dt_iop_retouch_params_t *p = self->params;
  dt_iop_gui_blend_data_t *bd = self->blend_data;
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  if(bd == NULL) return;

  const int scale = p->curr_scale;
  int count = 0;

  // check if there is a shape on this scale
  for(int i = 0; i < RETOUCH_NO_FORMS && count == 0; i++)
  {
    if(dt_is_valid_maskid(p->rt_forms[i].formid)
       && p->rt_forms[i].scale == scale)
      count++;
  }

  // if there are shapes on this scale, make the cut shapes button sensitive
  gtk_widget_set_sensitive(g->bt_copy_scale, count > 0);

  // if no shapes on this scale, we hide all
  if(bd->masks_shown == DT_MASKS_EDIT_OFF || count == 0)
  {
    dt_masks_change_form_gui(NULL);

    if(g)
      gtk_toggle_button_set_active
        (GTK_TOGGLE_BUTTON(g->bt_edit_masks),
         (bd->masks_shown != DT_MASKS_EDIT_OFF)
         && (darktable.develop->gui_module == self));

    dt_control_queue_redraw_center();
    return;
  }

  // else, we create a new from group with the shapes and display it
  dt_masks_form_t *grp = dt_masks_create_ext(DT_MASKS_GROUP);
  for(int i = 0; i < RETOUCH_NO_FORMS; i++)
  {
    if(p->rt_forms[i].scale == scale)
    {
      const dt_mask_id_t grid = self->blend_params->mask_id;
      const dt_mask_id_t formid = p->rt_forms[i].formid;
      dt_masks_form_t *form = dt_masks_get_from_id(darktable.develop, formid);
      if(form)
      {
        dt_masks_point_group_t *fpt = calloc(1, sizeof(dt_masks_point_group_t));
        fpt->formid = formid;
        fpt->parentid = grid;
        fpt->state = DT_MASKS_STATE_USE;
        fpt->opacity = 1.0f;
        fpt->group_opacity = 1.0f;
        grp->points = g_list_append(grp->points, fpt);
      }
    }
  }

  dt_masks_form_t *grp2 = dt_masks_create_ext(DT_MASKS_GROUP);
  grp2->formid = NO_MASKID;
  dt_masks_group_ungroup(grp2, grp);
  dt_masks_change_form_gui(grp2);
  darktable.develop->form_gui->edit_mode = bd->masks_shown;

  if(g)
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_edit_masks),
                                 (bd->masks_shown != DT_MASKS_EDIT_OFF)
                                 && (darktable.develop->gui_module == self));

  dt_control_queue_redraw_center();
}

// called if a shape is added or deleted
static void rt_resynch_params(dt_iop_module_t *self)
{
  dt_iop_retouch_params_t *p = self->params;
  dt_develop_blend_params_t *bp = self->blend_params;

  dt_iop_retouch_form_data_t forms_d[RETOUCH_NO_FORMS];
  memset(forms_d, 0, sizeof(dt_iop_retouch_form_data_t) * RETOUCH_NO_FORMS);

  // we go through all forms in blend params
  dt_masks_form_t *grp = dt_masks_get_from_id(darktable.develop, bp->mask_id);
  if(grp && (grp->type & DT_MASKS_GROUP))
  {
    int new_form_index = 0;
    for(GList *forms = grp->points;
        (new_form_index < RETOUCH_NO_FORMS) && forms;
        forms = g_list_next(forms))
    {
      dt_masks_point_group_t *grpt = forms->data;
      if(grpt)
      {
        const dt_mask_id_t formid = grpt->formid;

        // search for the form on the shapes array
        const int form_index = rt_get_index_from_formid(p, formid);

        // if it exists copy it to the new array
        if(form_index >= 0)
        {
          forms_d[new_form_index] = p->rt_forms[form_index];

          new_form_index++;
        }
        else
        {
          // if it does not exists add it to the new array
          const dt_masks_form_t *parent_form =
            dt_masks_get_from_id(darktable.develop, formid);

          if(parent_form)
          {
            forms_d[new_form_index].formid = formid;
            forms_d[new_form_index].scale = p->curr_scale;
            forms_d[new_form_index].algorithm = p->algorithm;
            forms_d[new_form_index].distort_mode = 2;

            switch(forms_d[new_form_index].algorithm)
            {
              case DT_IOP_RETOUCH_BLUR:
                forms_d[new_form_index].blur_type = p->blur_type;
                forms_d[new_form_index].blur_radius = p->blur_radius;
                break;
              case DT_IOP_RETOUCH_FILL:
                forms_d[new_form_index].fill_mode = p->fill_mode;
                forms_d[new_form_index].fill_color[0] = p->fill_color[0];
                forms_d[new_form_index].fill_color[1] = p->fill_color[1];
                forms_d[new_form_index].fill_color[2] = p->fill_color[2];
                forms_d[new_form_index].fill_brightness = p->fill_brightness;
                break;
              case DT_IOP_RETOUCH_REMOVE:
                // the fill replaces the image itself, not a wavelet scale
                forms_d[new_form_index].scale = 0;
#ifdef HAVE_AI
                // a new shape: an undo or redo brings its record back with it
                if(rt_get_patch_index(p, formid) < 0)
                  rt_gen_request(self, formid, FALSE);
#endif
                break;
              default:
                break;
            }

            new_form_index++;
          }
        }
      }
    }
  }

  memcpy(p->rt_forms, forms_d, sizeof(p->rt_forms));

  // a deleted shape's fills go with it, freeing the slot
  for(int i = 0; i < RETOUCH_NO_PATCHES; i++)
    if(p->rt_patches[i].formid != NO_MASKID
       && rt_get_index_from_formid(p, p->rt_patches[i].formid) < 0)
      memset(&p->rt_patches[i], 0, sizeof(p->rt_patches[i]));
}

static gboolean rt_masks_form_is_in_roi(dt_iop_module_t *self,
                                        dt_dev_pixelpipe_iop_t *piece,
                                        dt_masks_form_t *form,
                                        const dt_iop_roi_t *roi_in,
                                        const dt_iop_roi_t *roi_out)
{
  // we get the area for the form
  int fl, ft, fw, fh;

  if(!dt_masks_get_area(self, piece, form, &fw, &fh, &fl, &ft)) return FALSE;

  // is the form outside of the roi?
  fw *= roi_in->scale, fh *= roi_in->scale, fl *= roi_in->scale, ft *= roi_in->scale;

  if(ft >= roi_out->y + roi_out->height
     || ft + fh <= roi_out->y
     || fl >= roi_out->x + roi_out->width
     || fl + fw <= roi_out->x)
    return FALSE;

  return TRUE;
}

static void rt_masks_point_denormalize(dt_dev_pixelpipe_iop_t *piece,
                                       const dt_iop_roi_t *roi,
                                       const float *points,
                                       size_t points_count,
                                       float *new)
{
  const float scalex = piece->pipe->iwidth * roi->scale;
  const float  scaley = piece->pipe->iheight * roi->scale;

  for(size_t i = 0; i < points_count * 2; i += 2)
  {
    new[i] = points[i] * scalex;
    new[i + 1] = points[i + 1] * scaley;
  }
}

static int rt_masks_point_calc_delta(dt_iop_module_t *self,
                                     dt_dev_pixelpipe_iop_t *piece,
                                     const dt_iop_roi_t *roi,
                                     const float *target,
                                     const float *source,
                                     float *dx,
                                     float *dy,
                                     const int distort_mode)
{
  // if distort_mode==1 we don't scale at the right place, hence false
  // positions if there's distortion before this module. we keep it
  // for backward compatibility only. all new forms have
  // distort_mode==2
  dt_boundingbox_t points;
  if(distort_mode == 1)
  {
    rt_masks_point_denormalize(piece, roi, target, 1, points);
    rt_masks_point_denormalize(piece, roi, source, 1, points + 2);
  }
  else
  {
    points[0] = target[0] * piece->pipe->iwidth;
    points[1] = target[1] * piece->pipe->iheight;
    points[2] = source[0] * piece->pipe->iwidth;
    points[3] = source[1] * piece->pipe->iheight;
  }

  const int res = dt_dev_distort_transform_plus(self->dev, piece->pipe,
                                                self->iop_order,
                                                DT_DEV_TRANSFORM_DIR_BACK_INCL,
                                                points, 2);
  if(!res) return res;

  if(distort_mode == 1)
  {
    *dx = points[0] - points[2];
    *dy = points[1] - points[3];
  }
  else
  {
    *dx = (points[0] - points[2]) * roi->scale;
    *dy = (points[1] - points[3]) * roi->scale;
  }

  return res;
}

/* returns (dx dy) to get from the source to the destination */
static int rt_masks_get_transform_to_destination(dt_iop_module_t *self,
                                             dt_dev_pixelpipe_iop_t *piece,
                                             const dt_iop_roi_t *roi,
                                             dt_masks_form_t *form,
                                             float *dx,
                                             float *dy,
                                             float *angle,
                                             const int distort_mode)
{
  int res = 0;

  if(form->type & DT_MASKS_PATH)
  {
    const dt_masks_point_path_t *pt = form->points->data;

    res = rt_masks_point_calc_delta(self, piece, roi, pt->corner,
                                    form->source, dx, dy, distort_mode);
  }
  else if(form->type & DT_MASKS_BRUSH)
  {
    const dt_masks_point_brush_t *pt = form->points->data;

    res = rt_masks_point_calc_delta(self, piece, roi, pt->corner,
                                    form->source, dx, dy, distort_mode);
  }
  else if(form->type & DT_MASKS_CIRCLE)
  {
    const dt_masks_point_circle_t *pt = form->points->data;

    res = rt_masks_point_calc_delta(self, piece, roi, pt->center,
                                    form->source, dx, dy, distort_mode);
  }
  else if(form->type & DT_MASKS_ELLIPSE)
  {
    const dt_masks_point_ellipse_t *pt = form->points->data;

    res = rt_masks_point_calc_delta(self, piece, roi, pt->center,
                                    form->source, dx, dy, distort_mode);
  }

  if(angle)
    *angle = form->source[2];

  return res;
}

static void rt_clamp_minmax(float levels_old[3], float levels_new[3])
{
  // left or right has changed
  if((levels_old[0] != levels_new[0]
      || levels_old[2] != levels_new[2])
     && levels_old[1] == levels_new[1])
  {
    // if old left and right are the same just use the new values
    if(levels_old[2] != levels_old[0])
    {
      // set the new value but keep the middle proportional
      const float left = MAX(levels_new[0], RETOUCH_PREVIEW_LVL_MIN);
      const float right = MIN(levels_new[2], RETOUCH_PREVIEW_LVL_MAX);

      const float percentage =
        (levels_old[1] - levels_old[0]) / (levels_old[2] - levels_old[0]);
      levels_new[1] = left + (right - left) * percentage;
      levels_new[0] = left;
      levels_new[2] = right;
    }
  }

  // if all zero make it gray
  if(levels_new[0] == 0.f && levels_new[1] == 0.f && levels_new[2] == 0.f)
  {
    levels_new[0] = -1.5f;
    levels_new[1] = 0.f;
    levels_new[2] = 1.5f;
  }

  // check the range
  if(levels_new[2] < levels_new[0] + 0.05f * 2.f)
    levels_new[2] = levels_new[0] + 0.05f * 2.f;
  if(levels_new[1] < levels_new[0] + 0.05f)
    levels_new[1] = levels_new[0] + 0.05f;
  if(levels_new[1] > levels_new[2] - 0.05f)
    levels_new[1] = levels_new[2] - 0.05f;

  {
    // set the new value but keep the middle proportional
    const float left = MAX(levels_new[0], RETOUCH_PREVIEW_LVL_MIN);
    const float right = MIN(levels_new[2], RETOUCH_PREVIEW_LVL_MAX);

    const float percentage =
      (levels_new[1] - levels_new[0]) / (levels_new[2] - levels_new[0]);
    levels_new[1] = left + (right - left) * percentage;
    levels_new[0] = left;
    levels_new[2] = right;
  }
}

static gboolean rt_shape_is_being_added(dt_iop_module_t *self,
                                        const dt_masks_type_t shape_type)
{
  gboolean being_added = FALSE;

  if(self->dev->form_gui && self->dev->form_visible
     && ((self->dev->form_gui->creation
          && self->dev->form_gui->creation_module == self)
         || (self->dev->form_gui->creation_continuous
             && self->dev->form_gui->creation_continuous_module == self)))
  {
    if(self->dev->form_visible->type & DT_MASKS_GROUP)
    {
      GList *forms = self->dev->form_visible->points;
      if(forms)
      {
        dt_masks_point_group_t *grpt = forms->data;
        if(grpt)
        {
          const dt_masks_form_t *form =
            dt_masks_get_from_id(darktable.develop, grpt->formid);
          if(form)
            being_added = (form->type & shape_type);
        }
      }
    }
    else
      being_added = (self->dev->form_visible->type & shape_type);
  }
  return being_added;
}

static gboolean rt_add_shape(GtkWidget *widget,
                             const int creation_continuous,
                             dt_iop_module_t *self)
{
  //turn module on (else shape creation won't work)
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(self->off), TRUE);

  //switch mask edit mode off
  dt_iop_gui_blend_data_t *bd = self->blend_data;
  if(bd) bd->masks_shown = DT_MASKS_EDIT_OFF;

  const gboolean allow = rt_allow_create_form(self);
  if(allow)
  {
    rt_reset_form_creation(widget, self);

    if(gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(widget)))
    {
      rt_show_forms_for_current_scale(self);

      return FALSE;
    }

    dt_iop_retouch_params_t *p = self->params;
    dt_iop_retouch_gui_data_t *g = self->gui_data;

    // we want to be sure that the iop has focus
    dt_iop_request_focus(self);

    dt_masks_type_t type = DT_MASKS_CIRCLE;
    if(widget == g->bt_path)
      type = DT_MASKS_PATH;
    else if(widget == g->bt_circle)
      type = DT_MASKS_CIRCLE;
    else if(widget == g->bt_ellipse)
      type = DT_MASKS_ELLIPSE;
    else if(widget == g->bt_brush)
      type = DT_MASKS_BRUSH;

    // we create the new form
    dt_masks_form_t *spot = NULL;
    if(p->algorithm == DT_IOP_RETOUCH_CLONE
       || p->algorithm == DT_IOP_RETOUCH_HEAL)
      spot = dt_masks_create(type | DT_MASKS_CLONE);
    else
      spot = dt_masks_create(type | DT_MASKS_NON_CLONE);

    dt_masks_change_form_gui(spot);
    darktable.develop->form_gui->creation_module = self;

    if(creation_continuous)
    {
      darktable.develop->form_gui->creation_continuous = TRUE;
      darktable.develop->form_gui->creation_continuous_module = self;
    }
    else
    {
      darktable.develop->form_gui->creation_continuous = FALSE;
      darktable.develop->form_gui->creation_continuous_module = NULL;
    }

    dt_control_queue_redraw_center();
  }
  else
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(widget), FALSE);

  return !allow;
}

//---------------------------------------------------------------------------------
// remove: the options strip, and making the fills
//---------------------------------------------------------------------------------

// the longest side the model is given; a larger crop is shrunk. the job
// retries down to the smaller side when the GPU is short of memory
#define RETOUCH_REMOVE_MODEL_SIDE 2048
#define RETOUCH_REMOVE_MODEL_SIDE_MIN 1024

#ifdef HAVE_AI

// a request for the fills of one remove shape. the GUI thread owns it
// except while the job runs
typedef struct rt_gen_t
{
  dt_iop_module_t *self; // only compared, it may be gone when the job ends
  int multi_priority;
  dt_imgid_t imgid;
  dt_mask_id_t formid;
  gboolean regenerate;
  uint32_t distort_hash;
  dt_iop_retouch_patch_t patch; // the job's result
  gchar *error;
} rt_gen_t;

// one generation at a time: a model context is not synchronized, and two
// would fight over the GPU's memory. the queue and the running request are
// touched on the GUI thread only
static GList *_gen_queue = NULL;
static rt_gen_t *_gen_running = NULL;
static gint _gen_cancel = 0;
// the model stays loaded between strokes and is released when idle
static dt_inpaint_t *_inpaint = NULL;
static GMutex _inpaint_lock;
static guint _inpaint_release = 0;

static gboolean rt_gen_running_for(const dt_mask_id_t formid)
{
  if(_gen_running && _gen_running->formid == formid) return TRUE;
  for(const GList *l = _gen_queue; l; l = g_list_next(l))
    if(((rt_gen_t *)l->data)->formid == formid) return TRUE;
  return FALSE;
}

static gboolean rt_gen_release_model(gpointer data)
{
  _inpaint_release = 0;
  // a running job holds the lock and schedules this again when done
  if(g_mutex_trylock(&_inpaint_lock))
  {
    if(_inpaint) dt_print(DT_DEBUG_AI, "[retouch] releasing the remove model");
    dt_inpaint_free(_inpaint);
    _inpaint = NULL;
    g_mutex_unlock(&_inpaint_lock);
  }
  return G_SOURCE_REMOVE;
}

static inline float rt_percentile(float *v, const size_t n, const float q)
{
  if(n == 0) return 0.0f;
  // a partial quickselect: n is a few hundred thousand at most
  size_t lo = 0, hi = n - 1;
  const size_t k = MIN(n - 1, (size_t)(q * n));
  while(lo < hi)
  {
    const float pivot = v[(lo + hi) / 2];
    size_t i = lo, j = hi;
    while(i <= j)
    {
      while(v[i] < pivot) i++;
      while(v[j] > pivot) j--;
      if(i <= j)
      {
        const float t = v[i];
        v[i] = v[j];
        v[j] = t;
        i++;
        if(j == 0) break;
        j--;
      }
    }
    if(k <= j) hi = j;
    else if(k >= i) lo = i;
    else break;
  }
  return v[k];
}

static inline float rt_median(float *v, const size_t n)
{
  return rt_percentile(v, n, 0.5f);
}

// the inputs a request is filled from: crops in retouch's input frame,
// mirroring, the largest the hole may be for the model, and whether the
// fill is the smooth one, with no model. the model is deterministic, so
// other inputs are what gives other fills
static void rt_gen_crops(const gboolean regenerate,
                         const int hole[4],
                         const int box[4],
                         const int W,
                         const int H,
                         int crops[RETOUCH_PATCH_OPTIONS][4],
                         gboolean mirror[RETOUCH_PATCH_OPTIONS],
                         int max_hole[RETOUCH_PATCH_OPTIONS],
                         gboolean smooth[RETOUCH_PATCH_OPTIONS])
{
  // measured on a fence behind two pedestrians: the native crop, the same
  // mirrored and another context gave three plausible, distinct fills.
  // on a cone in foliage a hole of 800 px came out as haze, 512 slightly
  // hazy and 384 and less continued the foliage and the wall's edge. a
  // third option with the cap at 512 was the worst of the three more
  // often than not (Lucas, 2026-10-26), so no option goes above 384: the
  // third differs by a tight context instead.
  // the fourth of both sets is a diffusion from the hole's boundary: in
  // smooth water around a fish the model painted broad lighter smudges,
  // which no other context fixes. it is not gated on the ring, whose
  // neighboring fish looks like structure to every measure; on texture it
  // is plainly wrong and simply not picked. its context only sets the
  // scale, so it is tight
  static const float first[RETOUCH_PATCH_OPTIONS] = { 0.6f, 0.6f, 0.3f, 0.3f };
  static const float again[RETOUCH_PATCH_OPTIONS] = { 0.3f, 0.9f, 1.5f, 0.3f };
  static const int first_hole[RETOUCH_PATCH_OPTIONS] = { 384, 384, 384, 352 };
  static const int again_hole[RETOUCH_PATCH_OPTIONS] = { 320, 384, 352, 352 };
  const int flip = regenerate ? g_random_int_range(0, 2) : 0;
  const int side = MAX(hole[2], hole[3]);
  const int cx = hole[0] + hole[2] / 2, cy = hole[1] + hole[3] / 2;
  for(int k = 0; k < RETOUCH_PATCH_OPTIONS; k++)
  {
    const float margin = regenerate ? again[k] + g_random_double_range(-0.1, 0.1) : first[k];
    mirror[k] = regenerate ? (k + flip) & 1 : k == 1;
    max_hole[k] = regenerate ? again_hole[k] : first_hole[k];
    smooth[k] = k == 3;
    const int s = side + 2 * MAX(128, (int)(margin * side));
    int x0 = cx - s / 2, y0 = cy - s / 2, x1 = x0 + s, y1 = y0 + s;
    // the whole of the shape's feather, with a little context around it
    x0 = MIN(x0, box[0] - 16);
    y0 = MIN(y0, box[1] - 16);
    x1 = MAX(x1, box[0] + box[2] + 16);
    y1 = MAX(y1, box[1] + box[3] + 16);
    // keep the size near an edge by sliding inwards
    if(x0 < 0) { x1 = MIN(W, x1 - x0); x0 = 0; }
    if(y0 < 0) { y1 = MIN(H, y1 - y0); y0 = 0; }
    if(x1 > W) { x0 = MAX(0, x0 - (x1 - W)); x1 = W; }
    if(y1 > H) { y0 = MAX(0, y0 - (y1 - H)); y1 = H; }
    crops[k][0] = x0;
    crops[k][1] = y0;
    crops[k][2] = x1 - x0;
    crops[k][3] = y1 - y0;
  }
}

// renders retouch's input around the shape at full resolution and fills it
// four times. runs on a worker thread with the model lock held
static void rt_gen_fill(rt_gen_t *gen, dt_job_t *job)
{
  dt_develop_t dev;
  dt_dev_init(&dev, FALSE);
  dt_dev_load_image(&dev, gen->imgid);

  dt_mipmap_buffer_t buf;
  dt_mipmap_cache_get(&buf, gen->imgid, DT_MIPMAP_FULL, DT_MIPMAP_BLOCKING, 'r');

  dt_dev_pixelpipe_t pipe;
  gboolean have_pipe = FALSE;
  float *mask = NULL, *srgb = NULL, *crop = NULL, *hole = NULL, *filled = NULL, *weight = NULL,
        *patch = NULL, *lum = NULL;
  int written = 0;

  if(!buf.buf || !buf.width || !buf.height)
  {
    gen->error = g_strdup(_("retouch: cannot load the image to remove from"));
    goto cleanup;
  }
  if(!dt_dev_pixelpipe_init_export(&pipe, buf.width, buf.height, IMAGEIO_FLOAT, FALSE))
  {
    gen->error = g_strdup(_("retouch: cannot render the image to remove from"));
    goto cleanup;
  }
  have_pipe = TRUE;

  // the export sequence: without the resync the nodes come out empty
  dt_ioppr_resync_modules_order(&dev);
  dt_dev_pixelpipe_set_input(&pipe, &dev, (float *)buf.buf, buf.width, buf.height, buf.iscale);
  dt_dev_pixelpipe_create_nodes(&pipe, &dev);
  dt_dev_pixelpipe_synch_all(&pipe, &dev);

  // the pipe up to and including this retouch instance: its output is
  // its input with the shapes before this one applied, as Lightroom lets
  // a removal see the spots made before it
  dt_dev_pixelpipe_iop_t *piece = NULL;
  for(GList *n = pipe.nodes; n; n = g_list_next(n))
  {
    dt_dev_pixelpipe_iop_t *pc = n->data;
    if(piece)
      pc->enabled = FALSE;
    else if(dt_iop_module_is(pc->module, "retouch")
            && pc->module->multi_priority == gen->multi_priority)
      piece = pc;
  }
  if(!piece || !piece->enabled)
  {
    gen->error = g_strdup(_("retouch: the module is not active in the image's history"));
    goto cleanup;
  }

  dt_dev_pixelpipe_get_dimensions(&pipe, &dev, pipe.iwidth, pipe.iheight,
                                  &pipe.processed_width, &pipe.processed_height);
  const int W = pipe.processed_width, H = pipe.processed_height;

  // the pipe copies the forms only when it processes
  dt_masks_form_t *form = dt_masks_get_from_id_ext(dev.forms, gen->formid);
  int mw = 0, mh = 0, mx = 0, my = 0;
  if(form) dt_masks_get_mask(piece->module, piece, form, &mask, &mw, &mh, &mx, &my);
  if(!mask)
  {
    gen->error = g_strdup(_("retouch: the shape to remove was not found"));
    goto cleanup;
  }

  // mute this shape and the ones after it in this private copy
  dt_iop_retouch_params_t *d = piece->data;
  const dt_develop_blend_params_t *bp = piece->blendop_data;
  const dt_masks_form_t *grp = dt_masks_get_from_id_ext(dev.forms, bp->mask_id);
  gboolean later = FALSE;
  for(const GList *l = grp ? grp->points : NULL; l; l = g_list_next(l))
  {
    const dt_masks_point_group_t *grpt = l->data;
    later = later || grpt->formid == gen->formid;
    const int index = rt_get_index_from_formid(d, grpt->formid);
    if(later && index >= 0) d->rt_forms[index].scale = -1;
  }

  // the hole the model fills is everything the shape touches: the brush
  // is hard, and a soft edge would only feed the object's own edge back
  int hb[4] = { W, H, -1, -1 };
  for(int y = 0; y < mh; y++)
    for(int x = 0; x < mw; x++)
    {
      const float v = mask[(size_t)y * mw + x];
      const int X = mx + x, Y = my + y;
      if(v <= 1.0f / 255.0f || X < 0 || Y < 0 || X >= W || Y >= H) continue;
      hb[0] = MIN(hb[0], X); hb[1] = MIN(hb[1], Y);
      hb[2] = MAX(hb[2], X); hb[3] = MAX(hb[3], Y);
    }
  if(hb[2] < 0)
  {
    gen->error = g_strdup(_("retouch: the shape to remove is outside the image"));
    goto cleanup;
  }
  hb[2] = hb[2] - hb[0] + 1;
  hb[3] = hb[3] - hb[1] + 1;

  // the stored patch is the hole plus the margin a fill reaches past it,
  // which depends on the crops, which in turn cover the patch: a few
  // rounds settle both. the margin is widest at the smallest model input
  int box[4], crops[RETOUCH_PATCH_OPTIONS][4], max_hole[RETOUCH_PATCH_OPTIONS];
  gboolean mirror[RETOUCH_PATCH_OPTIONS], smooth[RETOUCH_PATCH_OPTIONS];
  int margin = 0;
  for(int pass = 0; pass < 4; pass++)
  {
    box[0] = MAX(0, hb[0] - margin);
    box[1] = MAX(0, hb[1] - margin);
    box[2] = MIN(W, hb[0] + hb[2] + margin) - box[0];
    box[3] = MIN(H, hb[1] + hb[3] + margin) - box[1];
    rt_gen_crops(gen->regenerate, hb, box, W, H, crops, mirror, max_hole, smooth);
    int need = 0;
    for(int k = 0; k < RETOUCH_PATCH_OPTIONS; k++)
      need = MAX(need, dt_inpaint_margin(crops[k][2], crops[k][3], MAX(hb[2], hb[3]),
                                         RETOUCH_REMOVE_MODEL_SIDE_MIN, max_hole[k]));
    if(need <= margin) break;
    margin = need;
  }
  int U[4] = { W, H, 0, 0 };
  for(int k = 0; k < RETOUCH_PATCH_OPTIONS; k++)
  {
    U[0] = MIN(U[0], crops[k][0]);
    U[1] = MIN(U[1], crops[k][1]);
    U[2] = MAX(U[2], crops[k][0] + crops[k][2]);
    U[3] = MAX(U[3], crops[k][1] + crops[k][3]);
  }
  U[2] -= U[0];
  U[3] -= U[1];

  // one render covers all the crops
  dt_control_job_set_progress_message(job, _("remove: rendering"));
  dt_dev_pixelpipe_process_no_gamma(&pipe, &dev, U[0], U[1], U[2], U[3], 1.0f);
  if(!pipe.backbuf || pipe.backbuf_width != U[2] || pipe.backbuf_height != U[3])
  {
    gen->error = g_strdup(_("retouch: rendering the image to remove from failed"));
    goto cleanup;
  }
  const float *const rendered = (const float *)pipe.backbuf;
  const size_t un = (size_t)U[2] * U[3];

  // the model gets the pipe's own RGB (camera RGB in the default order)
  // with the sRGB curve, exposed to put the context's median at middle
  // gray. no matrix to sRGB: saturated colors fall outside it and clip,
  // and the fill pasted back through the inverse comes out lighter and
  // blotchy. the gain keeps the ring around the hole below 1, so the fill
  // can reach its brightest values
  srgb = dt_alloc_align_float(un * 3);
  lum = dt_alloc_align_float(un);
  float *peak = dt_alloc_align_float(un);
  if(!srgb || !lum || !peak)
  {
    dt_free_align(peak);
    gen->error = g_strdup(_("retouch: out of memory"));
    goto cleanup;
  }
  size_t nlum = 0, npeak = 0;
  for(int y = 0; y < U[3]; y++)
    for(int x = 0; x < U[2]; x++)
    {
      const size_t k = (size_t)y * U[2] + x;
      const float *in = rendered + 4 * k;
      float *o = srgb + 3 * k;
      for(int c = 0; c < 3; c++) o[c] = in[c];
      const int X = U[0] + x - mx, Y = U[1] + y - my;
      const gboolean in_shape = X >= 0 && Y >= 0 && X < mw && Y < mh
                                && mask[(size_t)Y * mw + X] > 1.0f / 255.0f;
      if(in_shape) continue;
      const float Y709 = 0.2126f * o[0] + 0.7152f * o[1] + 0.0722f * o[2];
      if(Y709 > 0.0f) lum[nlum++] = Y709;
      const int bx = U[0] + x - box[0], by = U[1] + y - box[1];
      if(bx >= 0 && by >= 0 && bx < box[2] && by < box[3])
        peak[npeak++] = fmaxf(o[0], fmaxf(o[1], o[2]));
    }
  const float median = rt_median(lum, nlum);
  const float ring_peak = rt_percentile(peak, npeak, 0.99f);
  dt_free_align(peak);
  float gain = median > 0.0f ? 0.18f / median : 1.0f;
  if(ring_peak > 0.0f) gain = fminf(gain, 0.95f / ring_peak);
  gain = CLAMP(gain, 0.25f, 16.0f);
  DT_OMP_FOR()
  for(size_t k = 0; k < un * 3; k++)
    srgb[k] = rt_linear_to_srgb(CLIP(srgb[k] * gain));

  const size_t max_crop = (size_t)U[2] * U[3];
  crop = dt_alloc_align_float(max_crop * 3);
  filled = dt_alloc_align_float(max_crop * 3);
  hole = dt_alloc_align_float(max_crop);
  weight = dt_alloc_align_float(max_crop);
  patch = dt_alloc_align_float((size_t)box[2] * box[3] * 4);
  if(!crop || !filled || !hole || !weight || !patch)
  {
    gen->error = g_strdup(_("retouch: out of memory"));
    goto cleanup;
  }

  int model_size = 0;
  gen->patch.smooth = -1;
  for(int k = 0; k < RETOUCH_PATCH_OPTIONS; k++)
  {
    if(g_atomic_int_get(&_gen_cancel)
       || dt_control_job_get_state(job) == DT_JOB_STATE_CANCELLED)
      break;
    dt_control_job_set_progress_message(job, _("remove: option %d of %d"),
                                        k + 1, RETOUCH_PATCH_OPTIONS);
    dt_control_job_set_progress(job, (double)k / RETOUCH_PATCH_OPTIONS);

    const int cw = crops[k][2], ch = crops[k][3];
    const int ox = crops[k][0] - U[0], oy = crops[k][1] - U[1];
    for(int y = 0; y < ch; y++)
    {
      memcpy(crop + 3 * (size_t)y * cw, srgb + 3 * ((size_t)(y + oy) * U[2] + ox),
             sizeof(float) * 3 * cw);
      for(int x = 0; x < cw; x++)
      {
        const int X = crops[k][0] + x - mx, Y = crops[k][1] + y - my;
        const float v = (X >= 0 && Y >= 0 && X < mw && Y < mh) ? mask[(size_t)Y * mw + X] : 0.0f;
        hole[(size_t)y * cw + x] = v > 1.0f / 255.0f ? 1.0f : 0.0f;
      }
    }

    // the GPU may be short of memory next to darktable's own pipes: then a
    // smaller input
    int side = 0;
    if(smooth[k])
      side = dt_inpaint_fill_smooth(crop, hole, cw, ch, RETOUCH_REMOVE_MODEL_SIDE,
                                    max_hole[k], filled, weight);
    for(int max_side = RETOUCH_REMOVE_MODEL_SIDE;
        !smooth[k] && !side && max_side >= RETOUCH_REMOVE_MODEL_SIDE_MIN;
        max_side -= 512)
      side = dt_inpaint_fill(_inpaint, crop, hole, cw, ch, max_side, max_hole[k],
                             mirror[k], filled, weight);
    if(!side) continue;
    if(!smooth[k]) model_size = MAX(model_size, side);

    // the fill's weight goes with it as alpha: the pipes paste by it
    const int bx = box[0] - crops[k][0], by = box[1] - crops[k][1];
    for(int y = 0; y < box[3]; y++)
      for(int x = 0; x < box[2]; x++)
      {
        const size_t f = (size_t)(y + by) * cw + bx + x;
        float *o = patch + 4 * ((size_t)y * box[2] + x);
        for(int c = 0; c < 3; c++) o[c] = filled[3 * f + c];
        o[3] = weight[f];
      }

    dt_dtdata_ref_t ref;
    if(dt_dtdata_write_rgba(gen->imgid, DT_DTDATA_KIND_PATCH, DT_DTDATA_ORIGIN_AUTHORITATIVE,
                            smooth[k] ? "smooth diffusion" : dt_inpaint_producer(_inpaint),
                            patch, box[2], box[3], 8, &ref))
    {
      memcpy(gen->patch.option[written].entry, ref.entry, sizeof(ref.entry));
      if(smooth[k]) gen->patch.smooth = written;
      written++;
    }
  }

  if(!written && !gen->error)
    gen->error = g_strdup(dt_dtdata_enabled()
                          ? _("retouch: the remove model failed, see the log with -d ai")
                          : _("retouch: removing needs sidecar files, which are set to never"));

  gen->patch.formid = gen->formid;
  gen->patch.chosen = 0;
  gen->patch.n_options = written;
  memcpy(gen->patch.box, box, sizeof(box));
  gen->patch.gain = gain;
  gen->patch.model_size = model_size;
  gen->patch.image = rt_image_signature(&dev.image_storage);
  gen->patch.distort_hash = gen->distort_hash;
  g_strlcpy(gen->patch.producer, dt_inpaint_producer(_inpaint), sizeof(gen->patch.producer));

cleanup:
  dt_free_align(mask);
  dt_free_align(srgb);
  dt_free_align(lum);
  dt_free_align(crop);
  dt_free_align(hole);
  dt_free_align(filled);
  dt_free_align(weight);
  dt_free_align(patch);
  if(have_pipe) dt_dev_pixelpipe_cleanup(&pipe);
  dt_mipmap_cache_release(&buf);
  dt_dev_cleanup(&dev);
}

static gboolean rt_gen_done(gpointer data);

static int32_t rt_gen_job_run(dt_job_t *job)
{
  rt_gen_t *gen = dt_control_job_get_params(job);
  g_mutex_lock(&_inpaint_lock);
  if(!_inpaint) _inpaint = dt_inpaint_load();
  if(_inpaint)
    rt_gen_fill(gen, job);
  else
    gen->error = g_strdup(_("retouch: no remove model is installed, or AI is disabled in preferences"));
  g_mutex_unlock(&_inpaint_lock);
  g_idle_add(rt_gen_done, gen);
  return 0;
}

static void rt_gen_start_next(void)
{
  while(!_gen_running && _gen_queue)
  {
    rt_gen_t *gen = _gen_queue->data;
    _gen_queue = g_list_delete_link(_gen_queue, _gen_queue);
    dt_develop_t *dev = darktable.develop;
    if(!dev || dev->image_storage.id != gen->imgid)
    {
      g_free(gen);
      continue;
    }
    // the job loads the history from the database
    dt_dev_write_history(dev);
    gen->distort_hash = (uint32_t)dt_masks_pixel_distort_hash(dev);
    g_atomic_int_set(&_gen_cancel, 0);
    if(_inpaint_release)
    {
      g_source_remove(_inpaint_release);
      _inpaint_release = 0;
    }
    _gen_running = gen;
    dt_job_t *job = dt_control_job_create(rt_gen_job_run, "retouch remove");
    dt_control_job_set_params(job, gen, NULL);
    dt_control_job_add_progress(job, _("remove"), TRUE);
    dt_control_add_job(DT_JOB_QUEUE_USER_FG, job);
  }
}

static gboolean rt_gen_start_idle(gpointer data)
{
  rt_gen_start_next();
  return G_SOURCE_REMOVE;
}

static void rt_gen_request(dt_iop_module_t *self,
                           const dt_mask_id_t formid,
                           const gboolean regenerate)
{
  if(!darktable.develop || rt_gen_running_for(formid)) return;
  rt_gen_t *gen = g_new0(rt_gen_t, 1);
  gen->self = self;
  gen->multi_priority = self->multi_priority;
  gen->imgid = darktable.develop->image_storage.id;
  gen->formid = formid;
  gen->regenerate = regenerate;
  _gen_queue = g_list_append(_gen_queue, gen);
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  if(g) g->strip_formid = formid;
  dt_control_log(_("generating remove options..."));
  // the history item of the stroke is still being made
  g_idle_add(rt_gen_start_idle, NULL);
}

// the module a request came from, if it still shows the same image
static dt_iop_module_t *rt_gen_module(const rt_gen_t *gen)
{
  const dt_develop_t *dev = darktable.develop;
  if(!dev || dev->image_storage.id != gen->imgid) return NULL;
  for(const GList *l = dev->iop; l; l = g_list_next(l))
    if(l->data == gen->self && gen->self->gui_data
       && dt_iop_module_is(gen->self, "retouch")
       && gen->self->multi_priority == gen->multi_priority)
      return gen->self;
  return NULL;
}

static gboolean rt_gen_done(gpointer data)
{
  rt_gen_t *gen = data;
  if(_gen_running == gen) _gen_running = NULL;
  dt_iop_module_t *self = rt_gen_module(gen);

  if(gen->error)
  {
    dt_control_log("%s", gen->error);
    dt_print(DT_DEBUG_ALWAYS, "[retouch] remove shape %d of image %d: %s",
             gen->formid, gen->imgid, gen->error);
  }
  if(self && gen->patch.n_options > 0)
  {
    dt_iop_retouch_params_t *p = self->params;
    dt_iop_retouch_gui_data_t *g = self->gui_data;
    const int index = rt_get_index_from_formid(p, gen->formid);
    int slot = rt_get_patch_index(p, gen->formid);
    for(int i = 0; slot < 0 && i < RETOUCH_NO_PATCHES; i++)
      if(p->rt_patches[i].formid == NO_MASKID) slot = i;
    // a shape deleted meanwhile leaves its entries to the sidecar sweep
    if(index >= 0 && p->rt_forms[index].algorithm == DT_IOP_RETOUCH_REMOVE)
    {
      if(slot < 0)
        dt_control_log(_("retouch: at most %d removals per image"), RETOUCH_NO_PATCHES);
      else
      {
        p->rt_patches[slot] = gen->patch;
        g->strip_formid = gen->formid;
        dt_dev_add_history_item(darktable.develop, self, TRUE);
      }
    }
  }
  if(self) rt_update_remove_strip(self);

  g_free(gen->error);
  g_free(gen);

  if(_inpaint_release) g_source_remove(_inpaint_release);
  _inpaint_release = g_timeout_add_seconds(120, rt_gen_release_model, NULL);
  rt_gen_start_next();
  return G_SOURCE_REMOVE;
}

static void rt_regenerate_callback(GtkButton *button, dt_iop_module_t *self)
{
  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  const dt_iop_retouch_params_t *p = self->params;
  const int index = rt_get_index_from_formid(p, g->strip_formid);
  if(index < 0 || p->rt_forms[index].algorithm != DT_IOP_RETOUCH_REMOVE)
  {
    dt_control_log(_("select a remove shape to regenerate"));
    return;
  }
  rt_gen_request(self, g->strip_formid, rt_get_patch_index(p, g->strip_formid) >= 0);
  rt_update_remove_strip(self);
}

#endif // HAVE_AI

// the strip's thumbnail of an option, made once per entry
static cairo_surface_t *rt_option_thumb(dt_iop_module_t *self, const int k, const char *entry)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  if(g->thumb[k] && !strncmp(g->thumb_entry[k], entry, DT_DTDATA_ENTRY_LEN))
    return g->thumb[k];

  if(g->thumb[k]) cairo_surface_destroy(g->thumb[k]);
  g->thumb[k] = NULL;
  g->thumb_entry[k][0] = 0;

  rt_patch_pixels_t *px = rt_patch_get(self->dev->image_storage.id, entry, NULL);
  if(!px) return NULL;
  const int step = MAX(1, MAX(px->width, px->height) / 256);
  const int tw = MAX(1, px->width / step), th = MAX(1, px->height / step);
  cairo_surface_t *surf = cairo_image_surface_create(CAIRO_FORMAT_RGB24, tw, th);
  const int stride = cairo_image_surface_get_stride(surf);
  uint8_t *data = cairo_image_surface_get_data(surf);
  cairo_surface_flush(surf);
  for(int y = 0; y < th; y++)
  {
    uint32_t *row = (uint32_t *)(data + (size_t)y * stride);
    for(int x = 0; x < tw; x++)
    {
      const float *c = px->rgba + 4 * ((size_t)y * step * px->width + (size_t)x * step);
      uint32_t v = 0;
      for(int i = 0; i < 3; i++)
        v = (v << 8) | (uint8_t)(CLIP(rt_linear_to_srgb(c[i])) * 255.0f + 0.5f);
      row[x] = v;
    }
  }
  cairo_surface_mark_dirty(surf);
  rt_patch_unref(px);
  g->thumb[k] = surf;
  g_strlcpy(g->thumb_entry[k], entry, sizeof(g->thumb_entry[k]));
  return surf;
}

static gboolean rt_option_draw(GtkWidget *widget, cairo_t *cr, dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  const dt_iop_retouch_params_t *p = self->params;
  int k = 0;
  while(k < RETOUCH_PATCH_OPTIONS && g->area_option[k] != widget) k++;
  if(k == RETOUCH_PATCH_OPTIONS) return FALSE;

  GtkAllocation a;
  gtk_widget_get_allocation(widget, &a);
  const double inset = DT_PIXEL_APPLY_DPI(3);

  const int slot = rt_get_patch_index(p, g->strip_formid);
  const dt_iop_retouch_patch_t *pt = slot >= 0 ? &p->rt_patches[slot] : NULL;
  cairo_surface_t *surf = pt && k < pt->n_options
    ? rt_option_thumb(self, k, pt->option[k].entry) : NULL;

  cairo_set_source_rgba(cr, 0.5, 0.5, 0.5, 0.15);
  cairo_rectangle(cr, inset, inset, a.width - 2 * inset, a.height - 2 * inset);
  cairo_fill(cr);

  if(surf)
  {
    const int sw = cairo_image_surface_get_width(surf), sh = cairo_image_surface_get_height(surf);
    const double fit = fmin((a.width - 2 * inset) / sw, (a.height - 2 * inset) / sh);
    cairo_save(cr);
    cairo_translate(cr, (a.width - sw * fit) / 2.0, (a.height - sh * fit) / 2.0);
    cairo_scale(cr, fit, fit);
    cairo_set_source_surface(cr, surf, 0, 0);
    cairo_pattern_set_filter(cairo_get_source(cr), CAIRO_FILTER_GOOD);
    cairo_paint(cr);
    cairo_restore(cr);
  }

  if(pt && k == CLAMP(pt->chosen, 0, MAX(pt->n_options, 1) - 1) && surf)
  {
    GdkRGBA fg;
    gtk_style_context_get_color(gtk_widget_get_style_context(widget),
                                gtk_widget_get_state_flags(widget), &fg);
    gdk_cairo_set_source_rgba(cr, &fg);
    cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(2));
    cairo_rectangle(cr, inset / 2, inset / 2, a.width - inset, a.height - inset);
    cairo_stroke(cr);
  }
  return TRUE;
}

static void rt_set_option(dt_iop_module_t *self, const int option)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  dt_iop_retouch_params_t *p = self->params;
  const int slot = rt_get_patch_index(p, g->strip_formid);
  if(slot < 0) return;
  dt_iop_retouch_patch_t *pt = &p->rt_patches[slot];
  if(option < 0 || option >= pt->n_options || option == pt->chosen) return;
  pt->chosen = option;
  dt_dev_add_history_item(darktable.develop, self, TRUE);
  rt_update_remove_strip(self);
}

static void rt_option_click(GtkGestureSingle *gesture,
                            int n_press,
                            double x,
                            double y,
                            dt_iop_module_t *self)
{
  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  GtkWidget *widget = dt_gui_get_widget(gesture);
  for(int k = 0; k < RETOUCH_PATCH_OPTIONS; k++)
    if(g->area_option[k] == widget) rt_set_option(self, k);
}

static void rt_next_option_callback(GtkButton *button, dt_iop_module_t *self)
{
  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  const dt_iop_retouch_params_t *p = self->params;
  const int slot = rt_get_patch_index(p, g->strip_formid);
  if(slot < 0 || p->rt_patches[slot].n_options < 2) return;
  rt_set_option(self, (p->rt_patches[slot].chosen + 1) % p->rt_patches[slot].n_options);
}

static void rt_update_remove_strip(dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  if(!g || !g->vbox_remove) return;
  const dt_iop_retouch_params_t *p = self->params;

  // a strip for a shape that is gone shows nothing
  if(rt_get_index_from_formid(p, g->strip_formid) < 0) g->strip_formid = NO_MASKID;
  const int slot = rt_get_patch_index(p, g->strip_formid);
  const dt_iop_retouch_patch_t *pt = slot >= 0 ? &p->rt_patches[slot] : NULL;

  const char *status = NULL;
  gchar *tooltip = NULL;
#ifdef HAVE_AI
  const gboolean busy = dt_is_valid_maskid(g->strip_formid) && rt_gen_running_for(g->strip_formid);
  gtk_widget_set_sensitive(g->bt_regenerate, dt_is_valid_maskid(g->strip_formid) && !busy);
  if(busy)
    status = _("generating options...");
  else if(pt && pt->distort_hash != (uint32_t)dt_masks_pixel_distort_hash(self->dev))
    status = _("made before a geometry change, regenerate");
  else
#endif
  if(pt && pt->image != rt_image_signature(&self->dev->image_storage))
    status = _("made for another image, regenerate");
  else if(dt_is_valid_maskid(g->strip_formid) && (!pt || pt->n_options == 0))
    status = _("no fill yet, regenerate");
  else if(!dt_is_valid_maskid(g->strip_formid))
    status = _("paint over what to remove");

  if(pt && pt->n_options > 0)
    tooltip = g_strdup_printf(_("click to use this fill\nmade by %s at %d px"),
                              pt->producer, pt->model_size);
  for(int k = 0; k < RETOUCH_PATCH_OPTIONS; k++)
  {
    const gboolean smooth = pt && k == pt->smooth && k < pt->n_options;
    gtk_widget_set_tooltip_text(g->area_option[k],
                                smooth ? _("click to use this fill\n"
                                           "smooth, from the colors around the hole, no model")
                                       : tooltip);
    gtk_widget_queue_draw(g->area_option[k]);
  }
  g_free(tooltip);

  gtk_widget_set_sensitive(g->bt_next_option, pt && pt->n_options > 1);
  gtk_label_set_text(g->lbl_remove, status ? status : "");
  gtk_widget_set_visible(GTK_WIDGET(g->lbl_remove), status != NULL);
}

//---------------------------------------------------------------------------------
// GUI callbacks
//---------------------------------------------------------------------------------

static void rt_colorpick_color_set_callback(GtkColorButton *widget,
                                            dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  dt_iop_retouch_params_t *p = self->params;

  // turn off the other color picker
  dt_iop_color_picker_reset(self, TRUE);

  GdkRGBA c;
  gtk_color_chooser_get_rgba(GTK_COLOR_CHOOSER(widget), &c);
  _fill_color_from_gui(self, &c, p->fill_color);

  const int index = rt_get_selected_shape_index(p);
  if(index >= 0)
  {
    if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_FILL)
    {
      p->rt_forms[index].fill_color[0] = p->fill_color[0];
      p->rt_forms[index].fill_color[1] = p->fill_color[1];
      p->rt_forms[index].fill_color[2] = p->fill_color[2];
    }
  }

  dt_dev_add_history_item(darktable.develop, self, TRUE);
}

// wavelet decompose bar
#define RT_WDBAR_INSET 0.2f
#define lw DT_PIXEL_APPLY_DPI(1.0f)

static void rt_update_wd_bar_labels(const dt_iop_retouch_params_t *p,
                                    dt_iop_retouch_gui_data_t *g)
{
  char text[256];

  snprintf(text, sizeof(text), "%i", p->curr_scale);
  gtk_label_set_text(g->lbl_curr_scale, text);

  snprintf(text, sizeof(text), "%i", p->num_scales);
  gtk_label_set_text(g->lbl_num_scales, text);

  snprintf(text, sizeof(text), "%i", p->merge_from_scale);
  gtk_label_set_text(g->lbl_merge_from_scale, text);
}

static void rt_num_scales_update(const int _num_scales,
                                 dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();

  dt_iop_retouch_params_t *p = self->params;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  const int num_scales = CLAMP(_num_scales, 0, RETOUCH_MAX_SCALES);
  if(p->num_scales == num_scales)
    return;

  p->num_scales = num_scales;

  if(p->num_scales < p->merge_from_scale)
    p->merge_from_scale = p->num_scales;

  rt_update_wd_bar_labels(p, g);

  dt_dev_add_history_item(darktable.develop, self, TRUE);
}

static void rt_curr_scale_update(const int _curr_scale, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();

  dt_iop_retouch_params_t *p = self->params;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  const int curr_scale = CLAMP(_curr_scale, 0, RETOUCH_MAX_SCALES + 1);

  if(p->curr_scale == curr_scale)
    return;

  p->curr_scale = curr_scale;

  rt_show_forms_for_current_scale(self);

  // compute auto levels only the first time display wavelet scale is used,
  // only if levels values are the default
  // and a detail scale is displayed
  dt_iop_gui_enter_critical_section(self);
  if(g->displayed_wavelet_scale == 0
     && p->preview_levels[0] == RETOUCH_PREVIEW_LVL_MIN
     && p->preview_levels[1] == 0.f
     && p->preview_levels[2] == RETOUCH_PREVIEW_LVL_MAX
     && g->preview_auto_levels == 0
     && p->curr_scale > 0 && p->curr_scale <= p->num_scales)
  {
    g->preview_auto_levels = 1;
    g->displayed_wavelet_scale = 1;
  }
  dt_iop_gui_leave_critical_section(self);

  rt_update_wd_bar_labels(p, g);

  dt_dev_add_history_item(darktable.develop, self, TRUE);
}

static void rt_merge_from_scale_update(const int _merge_from_scale,
                                       dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();

  dt_iop_retouch_params_t *p = self->params;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  const int merge_from_scale = CLAMP(_merge_from_scale, 0, p->num_scales);
  if(p->merge_from_scale == merge_from_scale) return;

  p->merge_from_scale = merge_from_scale;

  rt_update_wd_bar_labels(p, g);

  dt_dev_add_history_item(darktable.develop, self, TRUE);
}

static void rt_wdbar_leave_notify(GtkEventControllerMotion *controller, dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  g->wdbar_mouse_x = g->wdbar_mouse_y = -1;
  g->curr_scale = -1;
  g->lower_cursor = g->upper_cursor = FALSE;
  g->lower_margin = g->upper_margin = FALSE;

  gtk_widget_queue_draw(g->wd_bar);
}

static void rt_wdbar_button_press(GtkGestureSingle *gesture, gint n_press, gdouble x, gdouble y, dt_iop_module_t *self)
{
  if(DT_IN_GUI_UPDATE())
    return;

  dt_iop_request_focus(self);

  dt_iop_retouch_gui_data_t *g = self->gui_data;
  GtkWidget *widget = dt_gui_get_widget(gesture);
  GtkAllocation allocation;
  gtk_widget_get_allocation(widget, &allocation);
  const int inset = round(RT_WDBAR_INSET * allocation.height);
  const float box_w = (allocation.width - 2.0f * inset) / (float)RETOUCH_NO_SCALES;

  if(gtk_gesture_single_get_current_button(gesture) == GDK_BUTTON_PRIMARY)
  {
    if(g->lower_margin) // bottom slider
    {
      if(g->lower_cursor) // is over the arrow?
        g->is_dragging = DT_IOP_RETOUCH_WDBAR_DRAG_BOTTOM;
      else
        rt_num_scales_update(g->wdbar_mouse_x / box_w, self);
    }
    else if(g->upper_margin) // top slider
    {
      if(g->upper_cursor) // is over the arrow?
        g->is_dragging = DT_IOP_RETOUCH_WDBAR_DRAG_TOP;
      else
        rt_merge_from_scale_update(g->wdbar_mouse_x / box_w, self);
    }
    else if(g->curr_scale >= 0)
      rt_curr_scale_update(g->curr_scale, self);
  }

  gtk_widget_queue_draw(g->wd_bar);
}

static void rt_wdbar_button_release(GtkGestureSingle *gesture, gint n_press, gdouble x, gdouble y, dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  if(gtk_gesture_single_get_current_button(gesture) == GDK_BUTTON_PRIMARY)
    g->is_dragging = 0;

  gtk_widget_queue_draw(g->wd_bar);
}

static void rt_wdbar_scrolled(GtkEventControllerScroll *controller, gdouble dx, gdouble dy, dt_iop_module_t *self)
{
  if(DT_IN_GUI_UPDATE())
    return;

  dt_iop_retouch_params_t *p = self->params;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  dt_iop_request_focus(self);

  if(dy != 0.0)
  {
    if(g->lower_margin) // bottom slider
      rt_num_scales_update(p->num_scales - dy, self);
    else if(g->upper_margin) // top slider
      rt_merge_from_scale_update(p->merge_from_scale - dy, self);
    else if(g->curr_scale >= 0)
      rt_curr_scale_update(p->curr_scale - dy, self);
  }

  gtk_widget_queue_draw(g->wd_bar);
}

static void rt_wdbar_motion_notify(GtkEventControllerMotion *controller,
                                    gdouble x,
                                    gdouble y,
                                    dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  dt_iop_retouch_params_t *p = self->params;
  GtkWidget *widget = dt_gui_get_widget(controller);

  GtkAllocation allocation;
  gtk_widget_get_allocation(widget, &allocation);
  const int inset = round(RT_WDBAR_INSET * allocation.height);
  const float box_w = (allocation.width - 2.0f * inset) / (float)RETOUCH_NO_SCALES;
  const float sh = 3.0f * lw + inset;


  /* record mouse position within control */
  g->wdbar_mouse_x = CLAMP(x - inset, 0, allocation.width - 2.0f * inset - 1.0f);
  g->wdbar_mouse_y = y;

  g->curr_scale = g->wdbar_mouse_x / box_w;
  g->lower_cursor = g->upper_cursor = FALSE;
  g->lower_margin = g->upper_margin = FALSE;

  if(g->wdbar_mouse_y <= sh)
  {
    g->upper_margin = TRUE;
    const float middle = box_w * (0.5f + (float)p->merge_from_scale);
    g->upper_cursor = (g->wdbar_mouse_x >= (middle - inset))
      && (g->wdbar_mouse_x <= (middle + inset));
    if(!(g->is_dragging))
      g->curr_scale = -1;
  }
  else if(g->wdbar_mouse_y >= allocation.height - sh)
  {
    g->lower_margin = TRUE;
    const float middle = box_w * (0.5f + (float)p->num_scales);
    g->lower_cursor = (g->wdbar_mouse_x >= (middle - inset))
      && (g->wdbar_mouse_x <= (middle + inset));
    if(!(g->is_dragging))
      g->curr_scale = -1;
  }

  if(g->is_dragging == DT_IOP_RETOUCH_WDBAR_DRAG_BOTTOM)
    rt_num_scales_update(g->curr_scale, self);

  if(g->is_dragging == DT_IOP_RETOUCH_WDBAR_DRAG_TOP)
    rt_merge_from_scale_update(g->curr_scale, self);

  gtk_widget_queue_draw(g->wd_bar);
}

static int rt_scale_has_shapes(dt_iop_retouch_params_t *p,
                               const int scale)
{
  int has_shapes = 0;

  for(int i = 0; i < RETOUCH_NO_FORMS && has_shapes == 0; i++)
    has_shapes = (dt_is_valid_maskid(p->rt_forms[i].formid)
                  && p->rt_forms[i].scale == scale);

  return has_shapes;
}

static gboolean rt_wdbar_draw(GtkWidget *widget,
                              cairo_t *crf,
                              const dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  dt_iop_retouch_params_t *p = self->params;


  GdkRGBA border      = {0.066, 0.066, 0.066, 1};
  GdkRGBA original    = {.1, .1, .1, 1};
  GdkRGBA inactive    = {.15, .15, .15, 1};
  GdkRGBA active      = {.35, .35, .35, 1};
  GdkRGBA merge_from  = {.5, .5, .5, 1};
  GdkRGBA residual    = {.8, .8, .8, 1};
  GdkRGBA shapes      = {.75, .5, .0, 1};
  GdkRGBA color;

  float middle;
  const int first_scale_visible = (g->first_scale_visible > 0)
    ? g->first_scale_visible
    : RETOUCH_MAX_SCALES;

  GtkAllocation allocation;
  gtk_widget_get_allocation(widget, &allocation);

  cairo_surface_t *cst =
    dt_cairo_image_surface_create(CAIRO_FORMAT_ARGB32, allocation.width, allocation.height);
  cairo_t *cr = cairo_create(cst);

  // clear background
  gdk_cairo_set_source_rgba(cr, &inactive);
  cairo_paint(cr);
  cairo_save(cr);

  // geometry
  const int inset = round(RT_WDBAR_INSET * allocation.height);
  const int mk = 2 * inset;
  const float sh = 3.0f * lw + inset;
  const float box_w = (allocation.width - 2.0f * inset) / (float)RETOUCH_NO_SCALES;
  const float box_h = allocation.height - 2.0f * sh;

  // render the boxes
  cairo_set_antialias(cr, CAIRO_ANTIALIAS_NONE);
  for(int i = 0; i < RETOUCH_NO_SCALES; i++)
  {
    // draw box background
    if(i == 0)
      color = original;
    else if(i == p->num_scales + 1)
      color = residual;
    else if(i >= p->merge_from_scale && i <= p->num_scales && p->merge_from_scale > 0)
      color = merge_from;
    else if(i <= p->num_scales)
      color = active;
    else
      color = inactive;

    gdk_cairo_set_source_rgba(cr, &color);
    cairo_rectangle(cr, box_w * i + inset, sh, box_w, box_h);
    cairo_fill(cr);

    // if detail scale is visible at current zoom level inform it
    if(i >= first_scale_visible && i <= p->num_scales)
    {
      gdk_cairo_set_source_rgba(cr, &merge_from);
      cairo_rectangle(cr, box_w * i + inset, lw, box_w, 2.0f * lw);
      cairo_fill(cr);
    }

    // if the scale has shapes inform it
    if(rt_scale_has_shapes(p, i))
    {
      cairo_set_line_width(cr, lw);
      gdk_cairo_set_source_rgba(cr, &shapes);
      cairo_rectangle(cr, box_w * i + inset + lw / 2.0f,
                      allocation.height - sh, box_w - lw, 2.0f * lw);
      cairo_fill(cr);
    }

    // draw the border
    cairo_set_line_width(cr, lw);
    gdk_cairo_set_source_rgba(cr, &border);
    cairo_rectangle(cr, box_w * i + inset, sh, box_w, box_h);
    cairo_stroke(cr);
  }

  cairo_set_antialias(cr, CAIRO_ANTIALIAS_DEFAULT);
  cairo_restore(cr);

  // dot for the current scale
  if(p->curr_scale >= p->merge_from_scale
     && p->curr_scale <= p->num_scales
     && p->merge_from_scale > 0)
    color = active;
  else
    color = merge_from;

  if(p->curr_scale >= 0 && p->curr_scale < RETOUCH_NO_SCALES)
  {
    cairo_set_line_width(cr, lw);
    gdk_cairo_set_source_rgba(cr, &color);
    middle = box_w * (0.5f + (float)p->curr_scale);
    cairo_arc(cr, middle + inset, 0.5f * box_h + sh, 0.5f * inset, 0, 2.0f * M_PI);
    cairo_fill(cr);
    cairo_stroke(cr);
  }

  // mouse hover on a scale
  if(g->curr_scale >= 0)
  {
    cairo_set_line_width(cr, lw);
    if(g->curr_scale == p->num_scales + 1) color = inactive;
    else color = residual;
    gdk_cairo_set_source_rgba(cr, &color);
    cairo_rectangle(cr, box_w * g->curr_scale + inset + lw,
                    sh + lw, box_w - 2.0f * lw, box_h - 2.0f * lw);
    cairo_stroke(cr);
  }

  /* render control points handles */

  // draw number of scales arrow (bottom arrow)
  middle = box_w * (0.5f + (float)p->num_scales);
  if(g->lower_cursor || g->is_dragging == DT_IOP_RETOUCH_WDBAR_DRAG_BOTTOM)
  {
    cairo_set_source_rgb(cr, 0.67, 0.67, 0.67);
    dtgtk_cairo_paint_solid_triangle(cr, middle, box_h + 5.0f * lw,
                                     mk, mk, CPF_DIRECTION_UP, NULL);
  }
  else
  {
    cairo_set_source_rgb(cr, 0.54, 0.54, 0.54);
    dtgtk_cairo_paint_triangle(cr, middle, box_h + 5.0f * lw, mk, mk,
                               CPF_DIRECTION_UP, NULL);
  }

  // draw merge scales arrow (top arrow)
  middle = box_w * (0.5f + (float)p->merge_from_scale);
  if(g->upper_cursor || g->is_dragging == DT_IOP_RETOUCH_WDBAR_DRAG_TOP)
  {
    cairo_set_source_rgb(cr, 0.67, 0.67, 0.67);
    dtgtk_cairo_paint_solid_triangle(cr, middle, 3.0f * lw, mk, mk,
                                     CPF_DIRECTION_DOWN, NULL);
  }
  else
  {
    cairo_set_source_rgb(cr, 0.54, 0.54, 0.54);
    dtgtk_cairo_paint_triangle(cr, middle, 3.0f * lw, mk, mk,
                               CPF_DIRECTION_DOWN, NULL);
  }

  /* push mem surface into widget */
  cairo_destroy(cr);
  cairo_set_source_surface(crf, cst, 0, 0);
  cairo_paint(crf);
  cairo_surface_destroy(cst);

  return TRUE;
}

static float rt_gslider_scale_callback(GtkWidget *self,
                                       const float inval,
                                       const int dir)
{
  float outval;
  switch(dir)
  {
    case GRADIENT_SLIDER_SET:
      outval = (inval - RETOUCH_PREVIEW_LVL_MIN)
        / (RETOUCH_PREVIEW_LVL_MAX - RETOUCH_PREVIEW_LVL_MIN);
      break;
    case GRADIENT_SLIDER_GET:
      outval = (RETOUCH_PREVIEW_LVL_MAX - RETOUCH_PREVIEW_LVL_MIN)
        * inval + RETOUCH_PREVIEW_LVL_MIN;
      break;
    default:
      outval = inval;
  }
  return outval;
}


static void rt_gslider_changed(GtkDarktableGradientSlider *gslider,
                               dt_iop_module_t *self)
{
  dt_iop_retouch_params_t *p = self->params;

  double dlevels[3];

  if(DT_IN_GUI_UPDATE())
    return;

  dtgtk_gradient_slider_multivalue_get_values(gslider, dlevels);

  for(int i = 0; i < 3; i++)
    p->preview_levels[i] = dlevels[i];

  dt_dev_add_history_item(darktable.develop, self, TRUE);

}


void color_picker_apply(dt_iop_module_t *self,
                        GtkWidget *picker,
                        dt_dev_pixelpipe_t *pipe)
{
  dt_iop_retouch_params_t *p = self->params;

  if(fabsf(p->fill_color[0] - self->picked_output_color[0]) < 0.0001f
     && fabsf(p->fill_color[1] - self->picked_output_color[1]) < 0.0001f
     && fabsf(p->fill_color[2] - self->picked_output_color[2]) < 0.0001f)
  {
    // interrupt infinite loops
    return;
  }

  p->fill_color[0] = self->picked_output_color[0];
  p->fill_color[1] = self->picked_output_color[1];
  p->fill_color[2] = self->picked_output_color[2];

  const int index = rt_get_selected_shape_index(p);
  if(index >= 0)
  {
    if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_FILL)
    {
      p->rt_forms[index].fill_color[0] = p->fill_color[0];
      p->rt_forms[index].fill_color[1] = p->fill_color[1];
      p->rt_forms[index].fill_color[2] = p->fill_color[2];
    }
  }

  rt_display_selected_fill_color(self);

  dt_dev_add_history_item(darktable.develop, self, TRUE);
}

static void rt_copypaste_scale_callback(GtkGestureSingle *gesture,
                                        int n_press,
                                        double x,
                                        double y,
                                        dt_iop_module_t *self)
{
  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;

  GtkWidget *widget = dt_gui_get_widget(gesture);

  int scale_copied = 0;
  const int active = !gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(widget));
  dt_iop_retouch_params_t *p = self->params;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  if(widget == g->bt_copy_scale)
  {
    g->copied_scale = (active) ? p->curr_scale : -1;
  }
  else if(widget == g->bt_paste_scale)
  {
    rt_paste_forms_from_scale(p, g->copied_scale, p->curr_scale);
    rt_show_forms_for_current_scale(self);

    scale_copied = 1;
    g->copied_scale = -1;
  }

  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_copy_scale),
                               g->copied_scale >= 0);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_paste_scale),
                               g->copied_scale >= 0);
  gtk_widget_set_sensitive(g->bt_paste_scale,
                           g->copied_scale >= 0);

  if(scale_copied) dt_dev_add_history_item(darktable.develop, self, TRUE);
}

static void rt_display_wavelet_scale_callback(GtkGestureSingle *gesture,
                                              int n_press,
                                              double x,
                                              double y,
                                              dt_iop_module_t *self)
{
  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;

  GtkWidget *widget = dt_gui_get_widget(gesture);

  dt_iop_retouch_params_t *p = self->params;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  // if blend module is displaying mask do not display wavelet scales
  if((self->request_mask_display != DT_DEV_PIXELPIPE_DISPLAY_NONE)
     && !g->mask_display)
  {
    dt_control_log(_("cannot display scales when the blending mask is displayed"));

    DT_ENTER_GUI_UPDATE();
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(widget), FALSE);
    DT_LEAVE_GUI_UPDATE();
    return;
  }

  if(self->off)
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(self->off), 1);
  dt_iop_request_focus(self);

  g->display_wavelet_scale = !gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(widget));

  rt_show_hide_controls(self);

  // compute auto levels only the first time display wavelet scale is used,
  // only if levels values are the default
  // and a detail scale is displayed
  dt_iop_gui_enter_critical_section(self);
  if(g->displayed_wavelet_scale == 0
     && p->preview_levels[0] == RETOUCH_PREVIEW_LVL_MIN
     && p->preview_levels[1] == 0.f
     && p->preview_levels[2] == RETOUCH_PREVIEW_LVL_MAX
     && g->preview_auto_levels == 0
     && p->curr_scale > 0 && p->curr_scale <= p->num_scales)
  {
    g->preview_auto_levels = 1;
    g->displayed_wavelet_scale = 1;
  }
  dt_iop_gui_leave_critical_section(self);

  dt_dev_reprocess_center(self->dev, self->iop_order);

  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(widget), g->display_wavelet_scale);
}

static void rt_develop_ui_pipe_finished_callback(gpointer instance,
                                                 dt_iop_module_t *self)
{
  dt_iop_retouch_params_t *p = self->params;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  // FIXME: this doesn't seems the right place to update params and GUI ...
  // update auto levels
  dt_iop_gui_enter_critical_section(self);
  if(g->preview_auto_levels == 2)
  {
    g->preview_auto_levels = -1;

    dt_iop_gui_leave_critical_section(self);

    for(int i = 0; i < 3; i++)
      p->preview_levels[i] = g->preview_levels[i];

    dt_dev_add_history_item(darktable.develop, self, TRUE);

    dt_iop_gui_enter_critical_section(self);

    // update the gradient slider
    double dlevels[3];
    for(int i = 0; i < 3; i++)
      dlevels[i] = p->preview_levels[i];

    DT_ENTER_GUI_UPDATE();
    dtgtk_gradient_slider_multivalue_set_values(g->preview_levels_gslider, dlevels);
    DT_LEAVE_GUI_UPDATE();

    g->preview_auto_levels = 0;
  }
  dt_iop_gui_leave_critical_section(self);

  // just in case zoom level has changed
  gtk_widget_queue_draw(GTK_WIDGET(g->wd_bar));

  // the pipe's profile at this module may only now be known, or may have changed
  rt_display_selected_fill_color(self);
}

static void rt_auto_levels_callback(GtkGestureSingle *gesture,
                                    int n_press,
                                    double x,
                                    double y,
                                    dt_iop_module_t *self)
{
  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;

  dt_iop_retouch_gui_data_t *g = self->gui_data;

  if(self->off) gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(self->off), 1);
  dt_iop_request_focus(self);

  dt_iop_gui_enter_critical_section(self);
  if(g->preview_auto_levels == 0)
  {
    g->preview_auto_levels = 1;
  }
  dt_iop_gui_leave_critical_section(self);

  dt_iop_refresh_center(self);
}

static void rt_mask_opacity_callback(GtkWidget *slider,
                                     dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();

  const dt_mask_id_t shape_id = rt_get_selected_shape_id();

  if(dt_is_valid_maskid(shape_id))
  {
    const float opacity = dt_bauhaus_slider_get(slider);
    rt_masks_form_change_opacity(self, shape_id, opacity);
  }
}

void gui_post_expose(dt_iop_module_t *self,
                     cairo_t *cr,
                     const float width,
                     const float height,
                     const float pointerx,
                     const float pointery,
                     const float zoom_scale)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  const dt_mask_id_t shape_id = rt_get_selected_shape_id();

  if(dt_is_valid_maskid(shape_id))
  {
    DT_ENTER_GUI_UPDATE();
    dt_masks_point_group_t *grpt = rt_get_mask_point_group(self, shape_id);
    if(grpt)
      dt_bauhaus_slider_set(g->sl_mask_opacity, grpt->opacity);
    DT_LEAVE_GUI_UPDATE();
  }
}

static void rt_edit_masks_callback(GtkGestureSingle *gesture,
                                     int n_press,
                                     double x,
                                     double y,
                                     dt_iop_module_t *self)
{
  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;

  // if we don't have the focus, request for it and quit, gui_focus() do the rest
  if(darktable.develop->gui_module != self)
  {
    dt_iop_request_focus(self);
    return;
  }

  /* for a shortcut-activated press dt_gui_current_button/state return the
   * action effect's button/state, for a real click the event's */
  const guint button = dt_gui_current_button(gesture);
  const GdkModifierType state = dt_gui_current_state(gesture);

  dt_iop_gui_blend_data_t *bd = self->blend_data;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  //hide all shapes and free if some are in creation
  if(darktable.develop->form_gui->creation
     && darktable.develop->form_gui->creation_module == self)
    dt_masks_change_form_gui(NULL);

  if(darktable.develop->form_gui->creation_continuous_module == self)
  {
    darktable.develop->form_gui->creation_continuous = FALSE;
    darktable.develop->form_gui->creation_continuous_module = NULL;
  }

  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_path), FALSE);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_circle), FALSE);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_ellipse), FALSE);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_brush), FALSE);

  if(button == GDK_BUTTON_PRIMARY)
  {
    DT_ENTER_GUI_UPDATE();

    dt_iop_color_picker_reset(self, TRUE);

    dt_masks_form_t *grp =
      dt_masks_get_from_id(darktable.develop, self->blend_params->mask_id);
    if(grp && (grp->type & DT_MASKS_GROUP) && grp->points)
    {
      const gboolean control_button_pressed =
        dt_modifier_is(state, GDK_CONTROL_MASK);

      switch(bd->masks_shown)
      {
        case DT_MASKS_EDIT_FULL:
          bd->masks_shown = control_button_pressed
            ? DT_MASKS_EDIT_RESTRICTED
            : DT_MASKS_EDIT_OFF;
          break;

        case DT_MASKS_EDIT_RESTRICTED:
          bd->masks_shown = !control_button_pressed
            ? DT_MASKS_EDIT_FULL
            : DT_MASKS_EDIT_OFF;
          break;

        default:
        case DT_MASKS_EDIT_OFF:
          bd->masks_shown = control_button_pressed
            ? DT_MASKS_EDIT_RESTRICTED
            : DT_MASKS_EDIT_FULL;
          break;
      }
    }
    else
      bd->masks_shown = DT_MASKS_EDIT_OFF;

    rt_show_forms_for_current_scale(self);

    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_edit_masks),
                                 (bd->masks_shown != DT_MASKS_EDIT_OFF)
                                 && (darktable.develop->gui_module == self));

    DT_LEAVE_GUI_UPDATE();
  }
}

static void rt_add_shape_callback(GtkGestureSingle *gesture,
                                    int n_press,
                                    double x,
                                    double y,
                                    dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;

  GtkWidget *widget = dt_gui_get_widget(gesture);

  dt_iop_color_picker_reset(self, TRUE);

  // the lightroom workflow keeps the tool active as Lightroom's healing tool
  // does, until a right click; ctrl+click there adds a single shape
  const gboolean ctrl = dt_modifier_is(dt_gui_current_state(gesture), GDK_CONTROL_MASK);
  const gboolean creation_continuous = dt_is_camera_profile_workflow() ? !ctrl : ctrl;

  rt_add_shape(widget, creation_continuous, self);

  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_circle),
                               rt_shape_is_being_added(self, DT_MASKS_CIRCLE));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_path),
                               rt_shape_is_being_added(self, DT_MASKS_PATH));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_ellipse),
                               rt_shape_is_being_added(self, DT_MASKS_ELLIPSE));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_brush),
                               rt_shape_is_being_added(self, DT_MASKS_BRUSH));
}

static void rt_select_algorithm_callback(GtkGestureSingle *gesture,
                                         int n_press,
                                         double x,
                                         double y,
                                         dt_iop_module_t *self)
{
  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;

  GtkWidget *widget = dt_gui_get_widget(gesture);

  dt_iop_retouch_params_t *p = self->params;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  dt_iop_retouch_algo_type_t new_algo = DT_IOP_RETOUCH_HEAL;

  if(widget == g->bt_blur)
    new_algo = DT_IOP_RETOUCH_BLUR;
  else if(widget == g->bt_clone)
    new_algo = DT_IOP_RETOUCH_CLONE;
  else if(widget == g->bt_heal)
    new_algo = DT_IOP_RETOUCH_HEAL;
  else if(widget == g->bt_fill)
    new_algo = DT_IOP_RETOUCH_FILL;
  else if(widget == g->bt_remove)
    new_algo = DT_IOP_RETOUCH_REMOVE;

  // check if we have to do something
  gboolean accept = TRUE;

  const GdkModifierType state = dt_gui_current_state(gesture);

  const int index = rt_get_selected_shape_index(p);
  if(index >= 0 && dt_modifier_is(state, GDK_CONTROL_MASK))
  {
    if(new_algo != p->rt_forms[index].algorithm)
    {
      // we restrict changes to clone<->heal and blur<->fill. a remove shape
      // has stored fills and no source, so it changes only by redrawing it
      if(new_algo == DT_IOP_RETOUCH_REMOVE
         || p->rt_forms[index].algorithm == DT_IOP_RETOUCH_REMOVE
         || (new_algo == DT_IOP_RETOUCH_CLONE
          && p->rt_forms[index].algorithm != DT_IOP_RETOUCH_HEAL)
         || (new_algo == DT_IOP_RETOUCH_HEAL
             && p->rt_forms[index].algorithm != DT_IOP_RETOUCH_CLONE)
         || (new_algo == DT_IOP_RETOUCH_BLUR
             && p->rt_forms[index].algorithm != DT_IOP_RETOUCH_FILL)
         || (new_algo == DT_IOP_RETOUCH_FILL
             && p->rt_forms[index].algorithm != DT_IOP_RETOUCH_BLUR))
      {
        accept = FALSE;
      }
    }
  }

  if(accept)
    p->algorithm = new_algo;
  rt_brush_conf_sync(p->algorithm == DT_IOP_RETOUCH_REMOVE);

  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_clone),
                               (p->algorithm == DT_IOP_RETOUCH_CLONE));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_heal),
                               (p->algorithm == DT_IOP_RETOUCH_HEAL));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_blur),
                               (p->algorithm == DT_IOP_RETOUCH_BLUR));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_fill),
                               (p->algorithm == DT_IOP_RETOUCH_FILL));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_remove),
                               (p->algorithm == DT_IOP_RETOUCH_REMOVE));

  rt_show_hide_controls(self);
  rt_update_remove_strip(self);

  if(!accept)
    return;

#ifdef HAVE_AI
  if(p->algorithm == DT_IOP_RETOUCH_REMOVE && !dt_inpaint_available())
    dt_control_log(_("no remove model is installed, or AI is disabled in preferences"));
#endif

  if(index >= 0 && dt_modifier_is(state, GDK_CONTROL_MASK))
  {
    if(p->algorithm != p->rt_forms[index].algorithm)
    {
      p->rt_forms[index].algorithm = p->algorithm;
      dt_control_queue_redraw_center();
    }
  }
  else if(darktable.develop->form_gui->creation
          && (darktable.develop->form_gui->creation_module == self))
  {
    dt_iop_request_focus(self);

    dt_masks_type_t type = DT_MASKS_CIRCLE;
    if(gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(g->bt_path)))
      type = DT_MASKS_PATH;
    else if(gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(g->bt_circle)))
      type = DT_MASKS_CIRCLE;
    else if(gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(g->bt_ellipse)))
      type = DT_MASKS_ELLIPSE;
    else if(gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(g->bt_brush)))
      type = DT_MASKS_BRUSH;

    dt_masks_form_t *spot = NULL;
    if(p->algorithm == DT_IOP_RETOUCH_CLONE || p->algorithm == DT_IOP_RETOUCH_HEAL)
      spot = dt_masks_create(type | DT_MASKS_CLONE);
    else
      spot = dt_masks_create(type | DT_MASKS_NON_CLONE);
    dt_masks_change_form_gui(spot);
    darktable.develop->form_gui->creation_module = self;
    dt_control_queue_redraw_center();
  }

  dt_dev_add_history_item(darktable.develop, self, TRUE);

  // if we have the shift key pressed, we set it as default
  if(dt_modifier_is(state, GDK_SHIFT_MASK))
  {
    dt_conf_set_int("plugins/darkroom/retouch/default_algo", p->algorithm);
    // and we show a toat msg to confirm
    if(p->algorithm == DT_IOP_RETOUCH_CLONE)
      dt_control_log(_("default tool changed to %s"), _("cloning"));
    else if(p->algorithm == DT_IOP_RETOUCH_HEAL)
      dt_control_log(_("default tool changed to %s"), _("healing"));
    else if(p->algorithm == DT_IOP_RETOUCH_FILL)
      dt_control_log(_("default tool changed to %s"), _("fill"));
    else if(p->algorithm == DT_IOP_RETOUCH_BLUR)
      dt_control_log(_("default tool changed to %s"), _("blur"));
    else if(p->algorithm == DT_IOP_RETOUCH_REMOVE)
      dt_control_log(_("default tool changed to %s"), _("remove"));
  }
}

static void rt_showmask_callback(GtkGestureSingle *gesture,
                                 int n_press,
                                 double x,
                                 double y,
                                 dt_iop_module_t *self)
{
  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;

  GtkWidget *widget = dt_gui_get_widget(gesture);

  dt_iop_retouch_gui_data_t *g = self->gui_data;

  // if blend module is displaying mask do not display it here
  if((self->request_mask_display != DT_DEV_PIXELPIPE_DISPLAY_NONE)
     && !g->mask_display)
  {
    dt_control_log(_("cannot display masks when the blending mask is displayed"));

    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(widget), FALSE);
    return;
  }

  g->mask_display = !gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(widget));

  if(self->off)
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(self->off), 1);
  dt_iop_request_focus(self);

  dt_iop_refresh_center(self);

  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(widget), g->mask_display);
}

static void rt_suppress_callback(GtkGestureSingle *gesture,
                                 int n_press,
                                 double x,
                                 double y,
                                 dt_iop_module_t *self)
{
  if(dt_atomic_get_int(&darktable.gui->reset) != 0) return;

  GtkWidget *widget = dt_gui_get_widget(gesture);

  dt_iop_retouch_gui_data_t *g = self->gui_data;
  g->suppress_mask = !gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(widget));

  if(self->off) gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(self->off), 1);
  dt_iop_request_focus(self);

  dt_iop_refresh_center(self);

  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(widget), g->suppress_mask);
}

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  dt_iop_retouch_params_t *p = self->params;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  if(w == g->cmb_fill_mode)
  {
    DT_ENTER_GUI_UPDATE();
    rt_show_hide_controls(self);
    DT_LEAVE_GUI_UPDATE();
  }
  else
  {
    const int index = rt_get_selected_shape_index(p);
    if(index >= 0)
    {
      if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_BLUR)
      {
        p->rt_forms[index].blur_type = p->blur_type;
        p->rt_forms[index].blur_radius = p->blur_radius;
      }
      else if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_FILL)
      {
        p->rt_forms[index].fill_mode = p->fill_mode;
        p->rt_forms[index].fill_brightness = p->fill_brightness;
      }
    }
  }
}

//---------------------------------------------------------------------------------------
// GUI
//---------------------------------------------------------------------------------------

void masks_selection_changed(dt_iop_module_t *self, const int form_selected_id)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  if(!g) return;

  dt_iop_gui_enter_critical_section(self);
  rt_shape_selection_changed(self);
  dt_iop_gui_leave_critical_section(self);
}

static dt_iop_retouch_algo_type_t rt_default_algorithm(void)
{
  const dt_iop_retouch_algo_type_t algo = dt_conf_get_int("plugins/darkroom/retouch/default_algo");
#ifndef HAVE_AI
  // made the default by a build that can make fills
  if(algo == DT_IOP_RETOUCH_REMOVE) return DT_IOP_RETOUCH_HEAL;
#endif
  return algo;
}

void init(dt_iop_module_t *self)
{
  dt_iop_default_init(self);

  dt_iop_retouch_params_t *d = self->default_params;

  d->preview_levels[0] = RETOUCH_PREVIEW_LVL_MIN;
  d->preview_levels[1] = 0.f;
  d->preview_levels[2] = RETOUCH_PREVIEW_LVL_MAX;
  d->algorithm = rt_default_algorithm();
}

// the patch entries a history item references, for the sidecar sweep
static int rt_scan_patches(const void *params,
                           const size_t size,
                           const int version,
                           GList **entries)
{
  if(version < 4) return 0;
  // the blob is sqlite's and carries no alignment: copy rather than cast
  dt_iop_retouch_patch_t patches[RETOUCH_NO_PATCHES];
  if(version == 4 && size == sizeof(dt_iop_retouch_params_v4_t))
  {
    dt_iop_retouch_patch_v4_t old[RETOUCH_NO_PATCHES];
    memcpy(old, (const char *)params + offsetof(dt_iop_retouch_params_v4_t, rt_patches),
           sizeof(old));
    memset(patches, 0, sizeof(patches));
    for(int i = 0; i < RETOUCH_NO_PATCHES; i++)
    {
      patches[i].formid = old[i].formid;
      patches[i].n_options = MIN(old[i].n_options, 3);
      memcpy(patches[i].option, old[i].option, sizeof(old[i].option));
    }
  }
  else if(version == 5 && size == sizeof(dt_iop_retouch_params_t))
    memcpy(patches, (const char *)params + offsetof(dt_iop_retouch_params_t, rt_patches),
           sizeof(patches));
  else
    return -1;
  int n = 0;
  for(int i = 0; i < RETOUCH_NO_PATCHES; i++)
  {
    if(patches[i].formid == NO_MASKID) continue;
    for(int k = 0; k < MIN(patches[i].n_options, RETOUCH_PATCH_OPTIONS); k++)
      if(patches[i].option[k].entry[0])
      {
        *entries = g_list_prepend(*entries, g_strndup(patches[i].option[k].entry,
                                                      DT_DTDATA_ENTRY_LEN));
        n++;
      }
  }
  return n;
}

void init_global(dt_iop_module_so_t *self)
{
  dt_dtdata_register_scanner_list(self->op, 1u << DT_DTDATA_KIND_PATCH, rt_scan_patches);

  const int program = 21; // retouch.cl, from programs.conf
  dt_iop_retouch_global_data_t *gd = malloc(sizeof(dt_iop_retouch_global_data_t));
  self->data = gd;
  gd->kernel_retouch_clear_alpha =
    dt_opencl_create_kernel(program, "retouch_clear_alpha");
  gd->kernel_retouch_copy_alpha =
    dt_opencl_create_kernel(program, "retouch_copy_alpha");
  gd->kernel_retouch_copy_buffer_to_buffer =
    dt_opencl_create_kernel(program, "retouch_copy_buffer_to_buffer");
  gd->kernel_retouch_copy_buffer_to_image =
    dt_opencl_create_kernel(program, "retouch_copy_buffer_to_image");
  gd->kernel_retouch_fill =
    dt_opencl_create_kernel(program, "retouch_fill");
  gd->kernel_retouch_copy_image_to_buffer_masked =
    dt_opencl_create_kernel(program, "retouch_copy_image_to_buffer_masked");
  gd->kernel_retouch_copy_buffer_to_buffer_masked =
    dt_opencl_create_kernel(program, "retouch_copy_buffer_to_buffer_masked");
  gd->kernel_retouch_image_rgb2lab =
    dt_opencl_create_kernel(program, "retouch_image_rgb2lab");
  gd->kernel_retouch_image_lab2rgb =
    dt_opencl_create_kernel(program, "retouch_image_lab2rgb");
  gd->kernel_retouch_copy_mask_to_alpha =
    dt_opencl_create_kernel(program, "retouch_copy_mask_to_alpha");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_retouch_global_data_t *gd = self->data;

  dt_opencl_free_kernel(gd->kernel_retouch_clear_alpha);
  dt_opencl_free_kernel(gd->kernel_retouch_copy_alpha);
  dt_opencl_free_kernel(gd->kernel_retouch_copy_buffer_to_buffer);
  dt_opencl_free_kernel(gd->kernel_retouch_copy_buffer_to_image);
  dt_opencl_free_kernel(gd->kernel_retouch_fill);
  dt_opencl_free_kernel(gd->kernel_retouch_copy_image_to_buffer_masked);
  dt_opencl_free_kernel(gd->kernel_retouch_copy_buffer_to_buffer_masked);
  dt_opencl_free_kernel(gd->kernel_retouch_image_rgb2lab);
  dt_opencl_free_kernel(gd->kernel_retouch_image_lab2rgb);
  dt_opencl_free_kernel(gd->kernel_retouch_copy_mask_to_alpha);
  rt_patch_cache_cleanup();

  free(self->data);
  self->data = NULL;
}

void gui_focus(dt_iop_module_t *self, const gboolean in)
{
  if(self->enabled
     && !darktable.develop->full.pipe->loading)
  {
    dt_iop_retouch_gui_data_t *g = self->gui_data;

    if(in)
    {
      const dt_iop_retouch_params_t *p = self->params;
      rt_brush_conf_sync(p->algorithm == DT_IOP_RETOUCH_REMOVE);

      dt_iop_gui_blend_data_t *bd = self->blend_data;
      //only show shapes if shapes exist
      dt_masks_form_t *grp =
        dt_masks_get_from_id(darktable.develop, self->blend_params->mask_id);
      if(grp && (grp->type & DT_MASKS_GROUP) && grp->points)
      {
        // got focus, show all shapes
        if(bd->masks_shown == DT_MASKS_EDIT_OFF)
          dt_masks_set_edit_mode(self, DT_MASKS_EDIT_FULL);

        rt_show_forms_for_current_scale(self);

        gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_edit_masks),
                                     (bd->masks_shown != DT_MASKS_EDIT_OFF)
                                     && (darktable.develop->gui_module == self));
      }
    }
    else
    {
      // lost focus, hide all shapes and free if some are in creation
      if(darktable.develop->form_gui->creation
         && darktable.develop->form_gui->creation_module == self)
        dt_masks_change_form_gui(NULL);

      if(darktable.develop->form_gui->creation_continuous_module == self)
      {
        darktable.develop->form_gui->creation_continuous = FALSE;
        darktable.develop->form_gui->creation_continuous_module = NULL;
      }

      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_path), FALSE);
      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_circle), FALSE);
      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_ellipse), FALSE);
      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_brush), FALSE);
      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_edit_masks), FALSE);

      dt_masks_set_edit_mode(self, DT_MASKS_EDIT_OFF);
    }

    // if we are switching between display modes we have to reprocess the main image
    if(g->display_wavelet_scale
       || g->mask_display
       || g->suppress_mask)
      dt_iop_refresh_center(self);
  }
}

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  dt_iop_retouch_params_t *p = self->params;
  const float require = 2.0f;
  const float require_cl = 1.0f  // in_retouch
     + ((p->num_scales > 0) ? 4.0f : 2.0f); // dwt_wavelet_decompose_cl
                                            // requires 4 buffers,
                                            // otherwise 2.0f is
                                            // enough

  // FIXME the above are worst case values, we might iterate through
  // the dt_iop_retouch_form_data_t to get the largest bounding box

  tiling->factor = 2.0f + require; // input & output buffers + internal requirements
  tiling->factor_cl = 2.0f + require_cl;
  tiling->maxbuf = 1.0f;
  tiling->maxbuf_cl = 1.0f;
  tiling->overhead = 0;
  tiling->overlap = 0;
  tiling->align = 1;
}

void init_pipe(dt_iop_module_t *self,
               dt_dev_pixelpipe_t *pipe,
               dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = malloc(sizeof(dt_iop_retouch_data_t));
}

void cleanup_pipe(dt_iop_module_t *self,
                  dt_dev_pixelpipe_t *pipe,
                  dt_dev_pixelpipe_iop_t *piece)
{
  free(piece->data);
  piece->data = NULL;
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  dt_iop_retouch_params_t *p = self->params;

  // check if there is new or deleted forms
  rt_resynch_params(self);

  if(darktable.develop->form_gui->creation_continuous
     && darktable.develop->form_gui->creation_continuous_module == self
     && !rt_allow_create_form(self))
  {
    dt_masks_change_form_gui(NULL);
    darktable.develop->form_gui->creation_continuous = FALSE;
    darktable.develop->form_gui->creation_continuous_module = NULL;
  }

  // update clones count
  const dt_masks_form_t *grp =
    dt_masks_get_from_id(self->dev, self->blend_params->mask_id);
  guint nb = 0;
  if(grp && (grp->type & DT_MASKS_GROUP))
    nb = g_list_length(grp->points);
  gchar *str = g_strdup_printf("%u", nb);
  gtk_label_set_text(g->label_form, str);
  g_free(str);

  // update wavelet decompose labels
  rt_update_wd_bar_labels(p, g);

  // update selected shape label
  rt_display_selected_shapes_lbl(g);

  // show the shapes for the current scale
  rt_show_forms_for_current_scale(self);

  // update algorithm toolbar
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_clone),
                               p->algorithm == DT_IOP_RETOUCH_CLONE);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_blur),
                               p->algorithm == DT_IOP_RETOUCH_BLUR);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_heal),
                               p->algorithm == DT_IOP_RETOUCH_HEAL);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_fill),
                               p->algorithm == DT_IOP_RETOUCH_FILL);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_remove),
                               p->algorithm == DT_IOP_RETOUCH_REMOVE);
  rt_brush_conf_sync(p->algorithm == DT_IOP_RETOUCH_REMOVE);

  // update shapes toolbar
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_circle),
                               rt_shape_is_being_added(self, DT_MASKS_CIRCLE));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_path),
                               rt_shape_is_being_added(self, DT_MASKS_PATH));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_ellipse),
                               rt_shape_is_being_added(self, DT_MASKS_ELLIPSE));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_brush),
                               rt_shape_is_being_added(self, DT_MASKS_BRUSH));

  // update masks related buttons
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_showmask), g->mask_display);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_suppress), g->suppress_mask);

  // update the rest of the fields
  gtk_widget_queue_draw(GTK_WIDGET(g->wd_bar));

  dt_bauhaus_combobox_set(g->cmb_blur_type, p->blur_type);
  dt_bauhaus_slider_set(g->sl_blur_radius, p->blur_radius);
  dt_bauhaus_slider_set(g->sl_fill_brightness, p->fill_brightness);
  dt_bauhaus_combobox_set(g->cmb_fill_mode, p->fill_mode);

  rt_display_selected_fill_color(self);

  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_display_wavelet_scale),
                               g->display_wavelet_scale);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_copy_scale),
                               g->copied_scale >= 0);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_paste_scale),
                               g->copied_scale >= 0);
  gtk_widget_set_sensitive(g->bt_paste_scale,
                           g->copied_scale >= 0);

  // show/hide some fields
  rt_show_hide_controls(self);
  rt_update_remove_strip(self);

  // update edit shapes status
  dt_iop_gui_blend_data_t *bd = self->blend_data;
  if(darktable.develop->history_updating)
    bd->masks_shown = DT_MASKS_EDIT_OFF;

  //only toggle shape show button if shapes exist
  if(grp && (grp->type & DT_MASKS_GROUP) && grp->points)
  {
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_edit_masks),
                                 (bd->masks_shown != DT_MASKS_EDIT_OFF)
                                 && (darktable.develop->gui_module == self));
  }
  else
  {
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->bt_edit_masks), FALSE);
  }

  // update the gradient slider
  double dlevels[3];
  for(int i = 0; i < 3; i++)
    dlevels[i] = p->preview_levels[i];
  dtgtk_gradient_slider_multivalue_set_values(g->preview_levels_gslider, dlevels);
}

void change_image(dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  if(g)
  {
    g->copied_scale = -1;
    g->mask_display = FALSE;
    g->suppress_mask = FALSE;
    g->display_wavelet_scale = FALSE;
    g->displayed_wavelet_scale = 0;
    g->first_scale_visible = RETOUCH_MAX_SCALES + 1;

    g->preview_auto_levels = 0;
    g->preview_levels[0] = RETOUCH_PREVIEW_LVL_MIN;
    g->preview_levels[1] = 0.f;
    g->preview_levels[2] = RETOUCH_PREVIEW_LVL_MAX;

    g->is_dragging = 0;
    g->wdbar_mouse_x = g->wdbar_mouse_y = -1;
    g->curr_scale = -1;
    g->lower_cursor = g->upper_cursor = FALSE;
    g->lower_margin = g->upper_margin = FALSE;
    g->strip_formid = NO_MASKID;
  }
#ifdef HAVE_AI
  // fills for the image left would be dropped when they arrive
  if(_gen_running && _gen_running->self == self) g_atomic_int_set(&_gen_cancel, 1);
#endif
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = IOP_GUI_ALLOC(retouch);
  const dt_iop_retouch_params_t *const p = self->default_params;

  change_image(self);

  // shapes toolbar
  g->label_form = GTK_LABEL(gtk_label_new("-1"));
  GtkWidget *hbox_shapes = dt_gui_hbox(dt_ui_label_new(_("shapes:")), g->label_form);
  gtk_widget_set_tooltip_text
    (hbox_shapes,
     _("to add a shape select an algorithm and a shape type and click on the image.\n"
       "shapes are added to the current scale"));

  g->bt_edit_masks = dt_iop_togglebutton_new
    (self, N_("editing"),
     N_("show and edit shapes on the current scale"),
     N_("show and edit shapes in restricted mode"),
     G_CALLBACK(rt_edit_masks_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_masks_eye, hbox_shapes);

  g->bt_brush = dt_iop_togglebutton_new
    (self, N_("shapes"),
     N_("add brush"), N_("add multiple brush strokes"),
     G_CALLBACK(rt_add_shape_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_masks_brush, hbox_shapes);

  g->bt_path = dt_iop_togglebutton_new
    (self, N_("shapes"), N_("add path"), N_("add multiple paths"),
     G_CALLBACK(rt_add_shape_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_masks_path, hbox_shapes);

  g->bt_ellipse = dt_iop_togglebutton_new
    (self, N_("shapes"), N_("add ellipse"), N_("add multiple ellipses"),
     G_CALLBACK(rt_add_shape_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_masks_ellipse, hbox_shapes);

  g->bt_circle = dt_iop_togglebutton_new
    (self, N_("shapes"), N_("add circle"), N_("add multiple circles"),
     G_CALLBACK(rt_add_shape_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_masks_circle, hbox_shapes);

  // algorithm toolbar
  GtkWidget *hbox_algo = dt_gui_hbox(dt_ui_label_new(_("algorithms:")));

  g->bt_blur = dt_iop_togglebutton_new(
      self, N_("tools"), N_("activate blur tool"), NULL,
      G_CALLBACK(rt_select_algorithm_callback),
      TRUE, 0, 0, dtgtk_cairo_paint_tool_blur, hbox_algo);

  g->bt_fill = dt_iop_togglebutton_new(
      self, N_("tools"), N_("activate fill tool"), NULL,
      G_CALLBACK(rt_select_algorithm_callback),
      TRUE, 0, 0, dtgtk_cairo_paint_tool_fill, hbox_algo);

  g->bt_remove = dt_iop_togglebutton_new(
      self, N_("tools"), N_("activate remove tool"), NULL,
      G_CALLBACK(rt_select_algorithm_callback),
      TRUE, 0, 0, dtgtk_cairo_paint_wand, hbox_algo);

  g->bt_clone = dt_iop_togglebutton_new(
      self, N_("tools"), N_("activate cloning tool"), NULL,
      G_CALLBACK(rt_select_algorithm_callback),
      TRUE, 0, 0, dtgtk_cairo_paint_tool_clone, hbox_algo);

  g->bt_heal = dt_iop_togglebutton_new(
      self, N_("tools"), N_("activate healing tool"), NULL,
      G_CALLBACK(rt_select_algorithm_callback),
      TRUE, 0, 0, dtgtk_cairo_paint_tool_heal, hbox_algo);

  // overwrite tooltip ourself to handle shift+click
  gchar b[1000];
  gchar *c = _("ctrl+click to change tool for current form");
  gchar *s = _("shift+click to set the tool as default");
  gtk_widget_set_tooltip_text(g->bt_blur , dt_buf_printf(b, "%s\n%s\n%s", _("activate blur tool"), c, s));
  gtk_widget_set_tooltip_text(g->bt_fill , dt_buf_printf(b, "%s\n%s\n%s", _("activate fill tool"), c, s));
  gtk_widget_set_tooltip_text(g->bt_clone, dt_buf_printf(b, "%s\n%s\n%s", _("activate cloning tool"), c, s));
  gtk_widget_set_tooltip_text(g->bt_heal , dt_buf_printf(b, "%s\n%s\n%s", _("activate healing tool"), c, s));
  gtk_widget_set_tooltip_text(g->bt_remove, dt_buf_printf(b, "%s\n%s\n%s",
                              _("activate remove tool: paint over an object with a hard brush,\n"
                                "an AI model offers three fills and a smooth one to choose from"), c, s));
#ifndef HAVE_AI
  // without the model no new removal can be made; existing ones still render
  gtk_widget_set_no_show_all(g->bt_remove, TRUE);
  gtk_widget_set_visible(g->bt_remove, FALSE);
#endif

  // wavelet decompose bar labels
  GtkWidget *grid_wd_labels = gtk_grid_new();
  gtk_grid_set_column_homogeneous(GTK_GRID(grid_wd_labels), FALSE);

  gtk_grid_attach(GTK_GRID(grid_wd_labels),
                  dt_ui_label_new(_("scales:")), 0, 0, 1, 1);
  g->lbl_num_scales = GTK_LABEL(dt_ui_label_new(NULL));
  gtk_label_set_width_chars(g->lbl_num_scales, 2);
  gtk_grid_attach(GTK_GRID(grid_wd_labels),
                  GTK_WIDGET(g->lbl_num_scales), 1, 0, 1, 1);

  gtk_grid_attach(GTK_GRID(grid_wd_labels),
                  dt_ui_label_new(_("current:")), 0, 1, 1, 1);
  g->lbl_curr_scale = GTK_LABEL(dt_ui_label_new(NULL));
  gtk_label_set_width_chars(g->lbl_curr_scale, 2);
  gtk_grid_attach(GTK_GRID(grid_wd_labels),
                  GTK_WIDGET(g->lbl_curr_scale), 1, 1, 1, 1);

  gtk_grid_attach(GTK_GRID(grid_wd_labels),
                  dt_ui_label_new(_("merge from:")), 0, 2, 1, 1);
  g->lbl_merge_from_scale = GTK_LABEL(dt_ui_label_new(NULL));
  gtk_label_set_width_chars(g->lbl_merge_from_scale, 2);
  gtk_grid_attach(GTK_GRID(grid_wd_labels),
                  GTK_WIDGET(g->lbl_merge_from_scale), 1, 2, 1, 1);

  // wavelet decompose bar
  g->wd_bar = gtk_drawing_area_new();

  gtk_widget_set_tooltip_text
    (g->wd_bar,
     _("top slider adjusts where the merge scales start\n"
       "bottom slider adjusts the number of scales\n"
       "dot indicates the current scale\n"
       "top line indicates that the scale is visible at current zoom level\n"
       "bottom line indicates that the scale has shapes on it"));

  g_signal_connect(G_OBJECT(g->wd_bar), "draw",
                   G_CALLBACK(rt_wdbar_draw), self);
  dt_gui_connect_click(g->wd_bar, rt_wdbar_button_press, rt_wdbar_button_release, self);
  dt_gui_connect_motion(g->wd_bar, rt_wdbar_motion_notify, NULL, rt_wdbar_leave_notify, self);
  dt_gui_connect_scroll(g->wd_bar, GTK_EVENT_CONTROLLER_SCROLL_BOTH_AXES
                                   | GTK_EVENT_CONTROLLER_SCROLL_DISCRETE,
                        rt_wdbar_scrolled, self);
  gtk_widget_set_size_request(g->wd_bar, -1, DT_PIXEL_APPLY_DPI(40));

  // toolbar display current scale / cut&paste / suppress&display masks

  // display & suppress masks
  GtkWidget *scale_end = dt_gui_hbox();
  g->bt_showmask = dt_iop_togglebutton_new
    (self, N_("editing"), N_("display masks"), NULL,
     G_CALLBACK(rt_showmask_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_showmask, scale_end);
  dt_gui_add_class(g->bt_showmask, "dt_transparent_background");

  g->bt_suppress = dt_iop_togglebutton_new
    (self, N_("editing"), N_("temporarily switch off shapes"), NULL,
     G_CALLBACK(rt_suppress_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_eye_toggle, scale_end);
  dt_gui_add_class(g->bt_suppress, "dt_transparent_background");

  // copy/paste shapes
  GtkWidget *scale_middle = dt_gui_hbox();
  g->bt_paste_scale = dt_iop_togglebutton_new
    (self, N_("editing"), N_("paste cut shapes to current scale"), NULL,
     G_CALLBACK(rt_copypaste_scale_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_paste_forms, scale_middle);

  g->bt_copy_scale = dt_iop_togglebutton_new
    (self, N_("editing"), N_("cut shapes from current scale"), NULL,
     G_CALLBACK(rt_copypaste_scale_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_cut_forms, scale_middle);

  // display final image/current scale
  GtkWidget *scale_start = dt_gui_hbox();
  g->bt_display_wavelet_scale = dt_iop_togglebutton_new
    (self, N_("editing"), N_("display wavelet scale"), NULL,
     G_CALLBACK(rt_display_wavelet_scale_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_display_wavelet_scale, scale_start);
  dt_gui_add_class(g->bt_display_wavelet_scale, "dt_transparent_background");

  // preview single scale
  // gradient slider
  #define NEUTRAL_GRAY 0.5
  static const GdkRGBA _gradient_L[]
      = { { 0, 0, 0, 1.0 }, { NEUTRAL_GRAY, NEUTRAL_GRAY, NEUTRAL_GRAY, 1.0 } };
  GtkDarktableGradientSlider *gslider = g->preview_levels_gslider =
    DTGTK_GRADIENT_SLIDER_MULTIVALUE
    (dtgtk_gradient_slider_multivalue_new_with_color_and_name
     (_gradient_L[0], _gradient_L[1], 3, "preview-levels"));
  gtk_widget_set_tooltip_text(GTK_WIDGET(gslider), _("adjust preview levels"));
  dtgtk_gradient_slider_multivalue_set_marker(gslider, GRADIENT_SLIDER_MARKER_LOWER_OPEN_BIG, 0);
  dtgtk_gradient_slider_multivalue_set_marker(gslider, GRADIENT_SLIDER_MARKER_LOWER_FILLED_BIG, 1);
  dtgtk_gradient_slider_multivalue_set_marker(gslider, GRADIENT_SLIDER_MARKER_LOWER_OPEN_BIG, 2);
  (gslider)->scale_callback = rt_gslider_scale_callback;
  double vdefault[3] = {RETOUCH_PREVIEW_LVL_MIN,
                        (RETOUCH_PREVIEW_LVL_MIN + RETOUCH_PREVIEW_LVL_MAX) / 2.0,
                        RETOUCH_PREVIEW_LVL_MAX};
  dtgtk_gradient_slider_multivalue_set_values(gslider, vdefault);
  dtgtk_gradient_slider_multivalue_set_resetvalues(gslider, vdefault);
  (gslider)->markers_type = PROPORTIONAL_MARKERS;
  (gslider)->min_spacing = 0.05;
  g_signal_connect(G_OBJECT(gslider), "value-changed",
                   G_CALLBACK(rt_gslider_changed), self);

  // auto-levels button
  g->bt_auto_levels = dt_iop_togglebutton_new
    (self, N_("editing"), N_("auto levels"), NULL,
     G_CALLBACK(rt_auto_levels_callback), TRUE, 0, 0,
     dtgtk_cairo_paint_auto_levels, NULL);

  g->vbox_preview_scale = dt_gui_vbox(dt_ui_section_label_new(C_("section", "preview single scale")),
                                      dt_gui_hbox(dt_gui_expand(gslider), g->bt_auto_levels));

  // shapes selected (label)
  GtkWidget *label1 = gtk_label_new(_("shape selected:"));
  gtk_label_set_ellipsize(GTK_LABEL(label1), PANGO_ELLIPSIZE_START);
  g->label_form_selected = GTK_LABEL(gtk_label_new("-1"));
  GtkWidget *hbox_shape_sel = dt_gui_hbox(label1, g->label_form_selected);
  gtk_widget_set_tooltip_text
    (hbox_shape_sel,
     _("click on a shape to select it,\nto unselect click on an empty space"));

  // fill properties
  g->vbox_fill = self->widget = dt_gui_vbox();

  g->cmb_fill_mode = dt_bauhaus_combobox_from_params(self, "fill_mode");
  gtk_widget_set_tooltip_text
    (g->cmb_fill_mode, _("erase the detail or fills with chosen color"));

  // color for fill algorithm
  GdkRGBA color
      = (GdkRGBA){.red   = p->fill_color[0],
                  .green = p->fill_color[1],
                  .blue  = p->fill_color[2],
                  .alpha = 1.0 };

  g->colorpick = gtk_color_button_new_with_rgba(&color);
  gtk_color_chooser_set_use_alpha(GTK_COLOR_CHOOSER(g->colorpick), FALSE);
  gtk_color_button_set_title(GTK_COLOR_BUTTON(g->colorpick), _("select fill color"));
  gtk_widget_set_tooltip_text(g->colorpick, _("select fill color"));
  g_signal_connect(G_OBJECT(g->colorpick), "color-set",
                   G_CALLBACK(rt_colorpick_color_set_callback), self);

  g->colorpicker = dt_color_picker_new
    (self,
     DT_COLOR_PICKER_POINT | DT_COLOR_PICKER_IO,
     NULL);
  gtk_widget_set_tooltip_text(g->colorpicker, _("pick fill color from image"));
  dt_action_define_iop(self, NULL, N_("pick fill color"),
                       g->colorpicker, &dt_action_def_color_picker);

  g->hbox_color_pick = dt_gui_hbox(dt_ui_label_new(_("fill color: ")),
                                   dt_gui_expand(g->colorpick), g->colorpicker);
  dt_gui_box_add(g->vbox_fill, g->hbox_color_pick);

  g->sl_fill_brightness = dt_bauhaus_slider_from_params(self, "fill_brightness");
  dt_bauhaus_slider_set_digits(g->sl_fill_brightness, 4);
  dt_bauhaus_slider_set_format(g->sl_fill_brightness, "%");
  gtk_widget_set_tooltip_text
    (g->sl_fill_brightness,
     _("adjusts color brightness to fine-tune it. works with erase as well"));

  // blur properties
  g->vbox_blur = self->widget = dt_gui_vbox();

  g->cmb_blur_type = dt_bauhaus_combobox_from_params(self, "blur_type");
  gtk_widget_set_tooltip_text(g->cmb_blur_type, _("type for the blur algorithm"));

  g->sl_blur_radius = dt_bauhaus_slider_from_params(self, "blur_radius");
  dt_bauhaus_slider_set_format(g->sl_blur_radius, _(" px"));
  gtk_widget_set_tooltip_text(g->sl_blur_radius, _("radius of the selected blur type"));

  // remove: the fills of the selected remove shape
  GtkWidget *strip = dt_gui_hbox();
  for(int k = 0; k < RETOUCH_PATCH_OPTIONS; k++)
  {
    g->area_option[k] = dtgtk_drawing_area_new_with_aspect_ratio(1.0);
    g_signal_connect(G_OBJECT(g->area_option[k]), "draw", G_CALLBACK(rt_option_draw), self);
    dt_gui_connect_click(g->area_option[k], rt_option_click, NULL, self);
    dt_gui_box_add(strip, dt_gui_expand(g->area_option[k]));
  }
  GtkWidget *hbox_remove = dt_gui_hbox();
#ifdef HAVE_AI
  g->bt_regenerate = dt_iop_button_new(self, N_("regenerate"),
                                       G_CALLBACK(rt_regenerate_callback), FALSE, 0, 0,
                                       dtgtk_cairo_paint_refresh, 0, hbox_remove);
  gtk_widget_set_tooltip_text(g->bt_regenerate,
                              _("make three new fills for the selected remove shape"));
#endif
  g->bt_next_option = dt_iop_button_new(self, N_("next remove option"),
                                        G_CALLBACK(rt_next_option_callback), FALSE, 0, 0,
                                        dtgtk_cairo_paint_solid_arrow, CPF_DIRECTION_RIGHT,
                                        hbox_remove);
  gtk_widget_set_tooltip_text(g->bt_next_option,
                              _("show the next fill of the selected remove shape"));
  g->lbl_remove = GTK_LABEL(dt_ui_label_new(""));
  gtk_label_set_ellipsize(g->lbl_remove, PANGO_ELLIPSIZE_END);
  gtk_widget_set_no_show_all(GTK_WIDGET(g->lbl_remove), TRUE);
  g->vbox_remove = dt_gui_vbox(strip, hbox_remove, g->lbl_remove);
  gtk_widget_show_all(g->vbox_remove);
  gtk_widget_set_no_show_all(g->vbox_remove, TRUE);

  // mask opacity
  g->sl_mask_opacity = dt_bauhaus_slider_new_with_range(self, 0.0, 1.0, 0, 1., 3);
  dt_bauhaus_widget_set_label(g->sl_mask_opacity, NULL, N_("mask opacity"));
  dt_bauhaus_slider_set_format(g->sl_mask_opacity, "%");
  gtk_widget_set_tooltip_text(g->sl_mask_opacity,
                              _("set the opacity on the selected shape"));
  g_signal_connect(G_OBJECT(g->sl_mask_opacity), "value-changed",
                   G_CALLBACK(rt_mask_opacity_callback), self);

  GtkWidget *wavelet_label = dt_ui_section_label_new(C_("section", "wavelet decompose"));
  GtkWidget *wavelet_toolbar =
    dt_gui_hbox(scale_start, dt_gui_expand(scale_middle), dt_gui_expand(scale_end));

  // start building top level widget
  self->widget = dt_gui_vbox
    (dt_ui_section_label_new(C_("section", "retouch tools")),
     hbox_shapes, hbox_algo,
     wavelet_label, grid_wd_labels, g->wd_bar, wavelet_toolbar,
     g->vbox_preview_scale,
     dt_ui_section_label_new(C_("section", "shapes")),
     hbox_shape_sel, g->vbox_blur, g->vbox_fill, g->vbox_remove, g->sl_mask_opacity);

  // the lightroom workflow keeps what Lightroom's healing tool has: the brush,
  // heal and clone. Edits made with the hidden tools still render
  if(dt_is_camera_profile_workflow())
  {
    GtkWidget *unused[] = { g->bt_circle, g->bt_ellipse, g->bt_path,
                            g->bt_blur, g->bt_fill,
                            wavelet_label, grid_wd_labels, g->wd_bar, wavelet_toolbar };
    for(size_t i = 0; i < sizeof(unused) / sizeof(unused[0]); i++)
    {
      gtk_widget_set_no_show_all(unused[i], TRUE);
      gtk_widget_set_visible(unused[i], FALSE);
    }
  }

  /* add signal handler for preview pipe finish to redraw the preview */
  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_UI_PIPE_FINISHED, rt_develop_ui_pipe_finished_callback);
}

void gui_cleanup(dt_iop_module_t *self)
{
  dt_iop_retouch_gui_data_t *g = self->gui_data;
  for(int k = 0; k < RETOUCH_PATCH_OPTIONS; k++)
    if(g->thumb[k]) cairo_surface_destroy(g->thumb[k]);
#ifdef HAVE_AI
  // leaving the darkroom: the running fills would be dropped, and the
  // queued ones belong to this module
  if(_gen_running && _gen_running->self == self) g_atomic_int_set(&_gen_cancel, 1);
  for(GList *l = _gen_queue; l;)
  {
    GList *next = g_list_next(l);
    if(((rt_gen_t *)l->data)->self == self)
    {
      g_free(l->data);
      _gen_queue = g_list_delete_link(_gen_queue, l);
    }
    l = next;
  }
  if(!_gen_running) rt_gen_release_model(NULL);
#endif
}

void gui_reset(dt_iop_module_t *self)
{
  // hide the previous masks
  dt_masks_reset_form_gui();
  // set the algo to the default one
  dt_iop_retouch_params_t *p = self->params;
  p->algorithm = rt_default_algorithm();
}

void reload_defaults(dt_iop_module_t *self)
{
  // set the algo to the default one
  dt_iop_retouch_params_t *p = self->default_params;
  p->algorithm = rt_default_algorithm();
}

static void rt_compute_roi_in(dt_iop_module_t *self,
                              dt_dev_pixelpipe_iop_t *piece,
                              dt_iop_roi_t *roi_in,
                              int *_roir,
                              int *_roib,
                              int *_roix,
                              int *_roiy)
{
  dt_iop_retouch_params_t *p = piece->data;
  dt_develop_blend_params_t *bp = piece->blendop_data;

  int roir = *_roir;
  int roib = *_roib;
  int roix = *_roix;
  int roiy = *_roiy;

  // We iterate through all forms
  const dt_masks_form_t *grp = dt_masks_get_from_id_ext(piece->pipe->forms, bp->mask_id);
  if(grp && (grp->type & DT_MASKS_GROUP))
  {
    for(const GList *forms = grp->points; forms; forms = g_list_next(forms))
    {
      const dt_masks_point_group_t *grpt = forms->data;
      if(grpt)
      {
        const dt_mask_id_t formid = grpt->formid;
        const int index = rt_get_index_from_formid(p, formid);
        if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_FILL)
        {
          continue;
        }

        // we get the spot
        dt_masks_form_t *form = dt_masks_get_from_id_ext(piece->pipe->forms, formid);
        if(form)
        {
          // if the form is outside the roi, we just skip it
          // we get the area for the form
          int fl, ft, fw, fh;
          if(!dt_masks_get_area(self, piece, form, &fw, &fh, &fl, &ft))
          {
            continue;
          }

          // is the form outside of the roi?
          fw *= roi_in->scale;
          fh *= roi_in->scale;
          fl *= roi_in->scale;
          ft *= roi_in->scale;

          if(ft >= roi_in->y + roi_in->height
             || ft + fh <= roi_in->y
             || fl >= roi_in->x + roi_in->width
             || fl + fw <= roi_in->x)
          {
            continue;
          }

          // heal need the entire area
          if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_HEAL)
          {
            // we enlarge the roi if needed
            roiy = fminf(ft, roiy);
            roix = fminf(fl, roix);
            roir = fmaxf(fl + fw, roir);
            roib = fmaxf(ft + fh, roib);
          }
          // blur need an overlap of 4 * radius (scaled)
          if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_BLUR)
          {
            if(index >= 0)
            {
              const int overlap =
                ceilf(4 * (p->rt_forms[index].blur_radius * roi_in->scale / piece->iscale));
              if(roiy > ft)
                roiy = MAX(roiy - overlap, ft);
              if(roix > fl)
                roix = MAX(roix - overlap, fl);
              if(roir < fl + fw)
                roir = MAX(roir + overlap, fl + fw);
              if(roib < ft + fh)
                roib = MAX(roib + overlap, ft + fh);
            }
          }
          // heal and clone need both source and destination areas
          if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_HEAL
             || p->rt_forms[index].algorithm == DT_IOP_RETOUCH_CLONE)
          {
            float dx = 0.f, dy = 0.f, angle = 0.f;
            if(rt_masks_get_transform_to_destination(
                 self, piece, roi_in, form, &dx, &dy, &angle, p->rt_forms[index].distort_mode))
            {
              // source region = destination box translated by (-dx, -dy)
              roiy = fminf(ft - dy, roiy);
              roix = fminf(fl - dx, roix);
              roir = fmaxf(fl + fw - dx, roir);
              roib = fmaxf(ft + fh - dy, roib);

              // when the source is rotated, the box above does not bound the
              // rotated footprint. dt_masks_get_source_area already applies the
              // source rotation (it goes through the source point generation), so
              // it gives the true rotated source bbox -- union it in.
              if(!feqf(angle, 0.0f, 0.01f))
              {
                int sfl, sft, sfw, sfh;
                if(dt_masks_get_source_area(self, piece, form, &sfw, &sfh, &sfl, &sft))
                {
                  sfw *= roi_in->scale;
                  sfh *= roi_in->scale;
                  sfl *= roi_in->scale;
                  sft *= roi_in->scale;
                  roiy = fminf(sft, roiy);
                  roix = fminf(sfl, roix);
                  roir = fmaxf(sfl + sfw, roir);
                  roib = fmaxf(sft + sfh, roib);
                }
              }
            }
          }
        }
      }
    }
  }

  *_roir = roir;
  *_roib = roib;
  *_roix = roix;
  *_roiy = roiy;
}

// for a given form, if a previous clone/heal destination intersects the source area,
// include that area in roi_in too
static void rt_extend_roi_in_from_source_clones(dt_iop_module_t *self,
                                                dt_dev_pixelpipe_iop_t *piece,
                                                dt_iop_roi_t *roi_in,
                                                const dt_mask_id_t formid_src,
                                                const int fl_src,
                                                const int ft_src,
                                                const int fw_src,
                                                const int fh_src,
                                                int *_roir,
                                                int *_roib,
                                                int *_roix,
                                                int *_roiy)
{
  dt_iop_retouch_params_t *p = piece->data;
  dt_develop_blend_params_t *bp = piece->blendop_data;

  int roir = *_roir;
  int roib = *_roib;
  int roix = *_roix;
  int roiy = *_roiy;

  // We iterate through all forms
  const dt_masks_form_t *grp = dt_masks_get_from_id_ext(piece->pipe->forms, bp->mask_id);

  if(grp && (grp->type & DT_MASKS_GROUP))
  {
    for(const GList *forms = grp->points; forms; forms = g_list_next(forms))
    {
      const dt_masks_point_group_t *grpt = forms->data;
      if(grpt)
      {
        const dt_mask_id_t formid = grpt->formid;

        // just need the previous forms
        if(formid == formid_src) break;

        const int index = rt_get_index_from_formid(p, formid);

        // only process clone and heal
        if(p->rt_forms[index].algorithm != DT_IOP_RETOUCH_HEAL
           && p->rt_forms[index].algorithm != DT_IOP_RETOUCH_CLONE)
        {
          continue;
        }

        // we get the spot
        dt_masks_form_t *form = dt_masks_get_from_id_ext(piece->pipe->forms, formid);
        if(form)
        {
          // we get the source area
          int fl, ft, fw, fh;
          if(!dt_masks_get_source_area(self, piece, form, &fw, &fh, &fl, &ft))
          {
            continue;
          }
          fw *= roi_in->scale;
          fh *= roi_in->scale;
          fl *= roi_in->scale;
          ft *= roi_in->scale;

          // get the destination area
          int fl_dest, ft_dest;
          float dx = 0.f, dy = 0.f;
          if(!rt_masks_get_transform_to_destination(self, piece, roi_in, form, &dx, &dy, NULL,
                                                p->rt_forms[index].distort_mode))
          {
            continue;
          }

          ft_dest = ft + dy;
          fl_dest = fl + dx;

          // check if the destination of this form intersects the source of the formid_src
          const int intersects = !(ft_dest + fh < ft_src
                                   || ft_src + fh_src < ft_dest
                                   || fl_dest + fw < fl_src
                                   || fl_src + fw_src < fl_dest);
          if(intersects)
          {
            // we enlarge the roi if needed
            roiy = fminf(ft, roiy);
            roix = fminf(fl, roix);
            roir = fmaxf(fl + fw, roir);
            roib = fmaxf(ft + fh, roib);

            // need both source and destination areas
            roiy = fminf(ft + dy, roiy);
            roix = fminf(fl + dx, roix);
            roir = fmaxf(fl + fw + dx, roir);
            roib = fmaxf(ft + fh + dy, roib);
          }
        }
      }
    }
  }

  *_roir = roir;
  *_roib = roib;
  *_roix = roix;
  *_roiy = roiy;
}

// for clone and heal, if the source area is the destination from another clone/heal,
// we also need the area from that previous clone/heal
static void rt_extend_roi_in_for_clone(dt_iop_module_t *self,
                                       dt_dev_pixelpipe_iop_t *piece,
                                       dt_iop_roi_t *roi_in,
                                       int *_roir,
                                       int *_roib,
                                       int *_roix,
                                       int *_roiy)
{
  dt_iop_retouch_params_t *p = piece->data;
  dt_develop_blend_params_t *bp = piece->blendop_data;

  int roir = *_roir;
  int roib = *_roib;
  int roix = *_roix;
  int roiy = *_roiy;

  // go through all clone and heal forms
  const dt_masks_form_t *grp = dt_masks_get_from_id_ext(piece->pipe->forms, bp->mask_id);
  if(grp && (grp->type & DT_MASKS_GROUP))
  {
    for(const GList *forms = grp->points; forms; forms = g_list_next(forms))
    {
      dt_masks_point_group_t *grpt = forms->data;
      if(grpt)
      {
        const dt_mask_id_t formid = grpt->formid;
        const int index = rt_get_index_from_formid(p, formid);

        if(p->rt_forms[index].algorithm != DT_IOP_RETOUCH_HEAL
           && p->rt_forms[index].algorithm != DT_IOP_RETOUCH_CLONE)
        {
          continue;
        }

        // we get the spot
        dt_masks_form_t *form = dt_masks_get_from_id_ext(piece->pipe->forms, formid);
        if(form == NULL)
        {
          continue;
        }

        // get the source area
        int fl_src, ft_src, fw_src, fh_src;
        if(!dt_masks_get_source_area(self, piece, form,
                                     &fw_src, &fh_src, &fl_src, &ft_src))
        {
          continue;
        }

        fw_src *= roi_in->scale;
        fh_src *= roi_in->scale;
        fl_src *= roi_in->scale;
        ft_src *= roi_in->scale;

        // we only want to process forms already in roi_in
        const int intersects
            = !(roib < ft_src
                || ft_src + fh_src < roiy
                || roir < fl_src
                || fl_src + fw_src < roix);
        if(intersects)
          rt_extend_roi_in_from_source_clones(self, piece, roi_in,
                                              formid, fl_src, ft_src, fw_src, fh_src,
                                              &roir, &roib, &roix, &roiy);
      }
    }
  }

  *_roir = roir;
  *_roib = roib;
  *_roix = roix;
  *_roiy = roiy;
}

// needed if mask dest is in roi and mask src is not
void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *roi_out,
                   dt_iop_roi_t *roi_in)
{
  *roi_in = *roi_out;

  int roir = roi_in->width + roi_in->x;
  int roib = roi_in->height + roi_in->y;
  int roix = roi_in->x;
  int roiy = roi_in->y;

  rt_compute_roi_in(self, piece, roi_in, &roir, &roib, &roix, &roiy);

  int roir_prev = -1, roib_prev = -1, roix_prev = -1, roiy_prev = -1;

  while(roir != roir_prev
        || roib != roib_prev
        || roix != roix_prev
        || roiy != roiy_prev)
  {
    roir_prev = roir;
    roib_prev = roib;
    roix_prev = roix;
    roiy_prev = roiy;

    rt_extend_roi_in_for_clone(self, piece, roi_in, &roir, &roib, &roix, &roiy);
  }

  // now we set the values
  const float scwidth = piece->buf_in.width * roi_in->scale;
  const float scheight = piece->buf_in.height * roi_in->scale;

  roi_in->x = CLAMP(roix, 0, scwidth - 1);
  roi_in->y = CLAMP(roiy, 0, scheight - 1);
  roi_in->width = CLAMP(roir - roi_in->x, 1, scwidth + .5f - roi_in->x);
  roi_in->height = CLAMP(roib - roi_in->y, 1, scheight + .5f - roi_in->y);
}

//--------------------------------------------------------------------------------------------------
// process
//--------------------------------------------------------------------------------------------------

static void image_rgb2lab(float *img_src,
                          const int width,
                          const int height)
{
  const size_t npixels = (size_t)width * height;

  DT_OMP_FOR()
  for(size_t i = 0; i < npixels; i++)
  {
    dt_aligned_pixel_t XYZ;
    dt_linearRGB_to_XYZ(img_src + 4*i, XYZ);
    dt_XYZ_to_Lab(XYZ, img_src + 4*i);
  }
}

static void image_lab2rgb(float *img_src,
                          const int width,
                          const int height)
{
  const size_t npixels = (size_t)width * height;

  DT_OMP_FOR()
  for(size_t i = 0; i < npixels; i++)
  {
    dt_aligned_pixel_t XYZ;
    dt_Lab_to_XYZ(img_src + 4*i, XYZ);
    dt_XYZ_to_linearRGB(XYZ, img_src + 4*i);
  }
}

static void rt_process_stats(dt_iop_module_t *self,
                             dt_dev_pixelpipe_iop_t *piece,
                             float *const img_src,
                             const int width,
                             const int height,
                             const int ch,
                             float levels[3])
{
  const size_t size = (size_t)width * height * ch;
  float l_max = -FLT_MAX;
  float l_min = FLT_MAX;
  float l_sum = 0.f;
  int count = 0;
  const dt_iop_order_iccprofile_info_t *const work_profile =
    dt_ioppr_get_pipe_work_profile_info(piece->pipe);

  DT_OMP_FOR(reduction(+ : count, l_sum) reduction(max : l_max) reduction(min : l_min))
  for(int i = 0; i < size; i += ch)
  {
    dt_aligned_pixel_t Lab = { 0 };

    if(work_profile)
    {
      dt_ioppr_rgb_matrix_to_lab(img_src + i, Lab, work_profile->matrix_in_transposed,
                                  work_profile->lut_in, work_profile->unbounded_coeffs_in,
                                  work_profile->lutsize, work_profile->nonlinearlut);
    }
    else
    {
      dt_aligned_pixel_t XYZ;
      dt_linearRGB_to_XYZ(img_src + i, XYZ);
      dt_XYZ_to_Lab(XYZ, Lab);
    }

    l_max = MAX(l_max, Lab[0]);
    l_min = MIN(l_min, Lab[0]);
    l_sum += Lab[0];
    count++;
  }

  levels[0] = l_min / 100.f;
  levels[2] = l_max / 100.f;
  levels[1] = (l_sum / (float)count) / 100.f;
}

static void rt_adjust_levels(dt_iop_module_t *self,
                             dt_dev_pixelpipe_iop_t *piece,
                             float *img_src,
                             const int width,
                             const int height,
                             const int ch,
                             const float levels[3])
{
  const int size = width * height * ch;
  const dt_iop_order_iccprofile_info_t *const work_profile =
    dt_ioppr_get_pipe_work_profile_info(piece->pipe);

  const float left = levels[0];
  const float middle = levels[1];
  const float right = levels[2];

  if(left == RETOUCH_PREVIEW_LVL_MIN && middle == 0.f
     && right == RETOUCH_PREVIEW_LVL_MAX) return;

  const float delta = (right - left) / 2.0f;
  const float mid = left + delta;
  const float tmp = (middle - mid) / delta;
  const float in_inv_gamma = powf(10, tmp);

  DT_OMP_FOR()
  for(int i = 0; i < size; i += ch)
  {
    if(work_profile)
    {
      dt_ioppr_rgb_matrix_to_lab(img_src + i, img_src + i,
                                 work_profile->matrix_in_transposed,
                                 work_profile->lut_in,
                                 work_profile->unbounded_coeffs_in,
                                 work_profile->lutsize,
                                 work_profile->nonlinearlut);
    }
    else
    {
      dt_aligned_pixel_t XYZ;

      dt_linearRGB_to_XYZ(img_src + i, XYZ);
      dt_XYZ_to_Lab(XYZ, img_src + i);
    }

    for(int c = 0; c < 1; c++)
    {
      const float L_in = img_src[i + c] / 100.0f;

      if(L_in <= left)
      {
        img_src[i + c] = 0.f;
      }
      else
      {
        const float percentage = (L_in - left) / (right - left);
        img_src[i + c] = 100.0f * powf(percentage, in_inv_gamma);
      }
    }

    if(work_profile)
    {
      dt_ioppr_lab_to_rgb_matrix(img_src + i, img_src + i,
                                 work_profile->matrix_out_transposed,
                                 work_profile->lut_out,
                                 work_profile->unbounded_coeffs_out,
                                 work_profile->lutsize,
                                 work_profile->nonlinearlut);;
    }
    else
    {
      dt_aligned_pixel_t XYZ;

      dt_Lab_to_XYZ(img_src + i, XYZ);
      dt_XYZ_to_linearRGB(XYZ, img_src + i);
    }
  }
}

#undef RT_WDBAR_INSET

#undef RETOUCH_NO_FORMS
#undef RETOUCH_MAX_SCALES
#undef RETOUCH_NO_SCALES

#undef RETOUCH_PREVIEW_LVL_MIN
#undef RETOUCH_PREVIEW_LVL_MAX

static void rt_intersect_2_rois(dt_iop_roi_t *const roi_1,
                                dt_iop_roi_t *const roi_2,
                                const int dx,
                                const int dy,
                                const int padding,
                                dt_iop_roi_t *roi_dest)
{
  const int x_from = MAX(MAX((roi_1->x + 1 - padding),
                             roi_2->x),
                         (roi_2->x + dx));
  const int x_to
      = MIN(MIN((roi_1->x + roi_1->width + 1 + padding),
                roi_2->x + roi_2->width),
            (roi_2->x + roi_2->width + dx));

  const int y_from = MAX(MAX((roi_1->y + 1 - padding),
                             roi_2->y),
                         (roi_2->y + dy));
  const int y_to = MIN(MIN((roi_1->y + roi_1->height + 1 + padding),
                           (roi_2->y + roi_2->height)),
                       (roi_2->y + roi_2->height + dy));

  roi_dest->x = x_from;
  roi_dest->y = y_from;
  roi_dest->width = x_to - x_from;
  roi_dest->height = y_to - y_from;
}

// opacity-weighted centroid (center of mass) of a single-channel mask, in
// roi_mask_scaled-local coords. The centroid is rotation-invariant, which is why
// it -- not the bounding-box center -- is used as the rotation pivot: it stays
// put as the source is rotated, matching the overlay which pivots about the same
// (area) centroid (see _path_centroid / _brush_centroid).
static void rt_mask_centroid(const float *const mask_scaled,
                             const dt_iop_roi_t *const roi_mask_scaled,
                             float *const cx,
                             float *const cy)
{
  const int w = roi_mask_scaled->width;
  const int h = roi_mask_scaled->height;
  double sx = 0.0, sy = 0.0, sw = 0.0;

  for(int y = 0; y < h; y++)
  {
    const float *const m = mask_scaled + (size_t)y * w;
    for(int x = 0; x < w; x++)
    {
      const float v = m[x];
      sx += (double)v * x;
      sy += (double)v * y;
      sw += v;
    }
  }

  if(sw > 1e-6)
  {
    *cx = (float)(sx / sw);
    *cy = (float)(sy / sw);
  }
  else
  {
    *cx = w * 0.5f;
    *cy = h * 0.5f;
  }
}

// (cx, cy) is the rotation pivot in roi_out-local coords (the mask centroid);
// only used when angle != 0.
static void rt_copy_in_to_out(const float *const in,
                              const dt_iop_roi_t *const roi_in,
                              float *const out,
                              const dt_iop_roi_t *const roi_out,
                              const int ch,
                              const int dx,
                              const int dy,
                              const float angle,
                              const float cx,
                              const float cy)
{
  const size_t rowsize = sizeof(float) * ch * MIN(roi_out->width, roi_in->width);
  const int xoffs = roi_out->x - roi_in->x - dx;
  const int yoffs = roi_out->y - roi_in->y - dy;
  const int y_to = MIN(roi_out->height, roi_in->height);

  // treat a negligibly small rotation as no rotation: skips the resampling
  // path (cheaper) and avoids artifacts from repeated UI actions
  if(feqf(angle, 0.0f, 0.01f))
  {
    DT_OMP_FOR()
    for(int y = 0; y < y_to; y++)
    {
      const size_t iindex = ((size_t)(y + yoffs) * roi_in->width + xoffs) * ch;
      const size_t oindex = (size_t)y * roi_out->width * ch;
      const float *in1 = in + iindex;
      float *out1 = out + oindex;

      memcpy(out1, in1, rowsize);
    }
  }
  else
  {
    // Sampling with rotation: the destination pixel at offset (rx,ry) from the
    // mask centroid is filled with the image pixel that lies under the rotated
    // source overlay at the matching offset, i.e. centroid + R(angle)*(rx,ry).
    // This uses the SAME rotation and pivot as the on-screen source outline
    // (masks code), so the overlay marks the region being copied.
    const float c = cosf(angle);
    const float s = sinf(angle);
    // Rotation pivot: the mask centroid (passed in as cx, cy in roi_out-local
    // coords), mapped into the source region in roi_in coordinates.
    const float cx_source = cx + xoffs;
    const float cy_source = cy + yoffs;
    const int x_to = MIN(roi_out->width, roi_in->width);

    DT_OMP_FOR()
    for(int y = 0; y < y_to; y++)
    {
      for(int x = 0; x < x_to; x++)
      {
        // Translate to source, rotate around source center, get final position
        const float sx = x + xoffs;
        const float sy = y + yoffs;
        const float rx = sx - cx_source;
        const float ry = sy - cy_source;
        const float ix = cx_source + rx * c - ry * s;
        const float iy = cy_source + rx * s + ry * c;

        const size_t oindex = ((size_t)y * roi_out->width + x) * ch;
        float *out1 = out + oindex;

        // Edge-clamp (replicate) rather than zero-filling out-of-bounds samples:
        // rt_compute_roi_in grows roi_in to the rotation-aware source area, but it
        // cannot grow past the actual image border (and the box corners outside
        // the mask are not covered), so a rotated source near the image edge can
        // still sample just outside roi_in. Replicating the border keeps a benign
        // smear there instead of seeding black pixels, which would otherwise
        // create a hard seam for heal.
        const float ixc = CLAMPF(ix, 0.0f, roi_in->width - 1.0f);
        const float iyc = CLAMPF(iy, 0.0f, roi_in->height - 1.0f);

        const int x0 = CLAMP((int)ixc, 0, roi_in->width - 2);
        const int y0 = CLAMP((int)iyc, 0, roi_in->height - 2);
        const float dx0 = ixc - x0;
        const float dy0 = iyc - y0;

        const float *in00 = in + ((size_t)y0 * roi_in->width + x0) * ch;
        const float *in10 = in + ((size_t)y0 * roi_in->width + x0 + 1) * ch;
        const float *in01 = in + ((size_t)(y0 + 1) * roi_in->width + x0) * ch;
        const float *in11 = in + ((size_t)(y0 + 1) * roi_in->width + x0 + 1) * ch;

        for(int c_idx = 0; c_idx < ch; c_idx++)
        {
          const float val = in00[c_idx] * (1.0f - dx0) * (1.0f - dy0) +
                            in10[c_idx] * dx0 * (1.0f - dy0) + in01[c_idx] * (1.0f - dx0) * dy0 +
                            in11[c_idx] * dx0 * dy0;
          out1[c_idx] = val;
        }
      }
    }
  }
}

// Return TRUE in case of an error
static gboolean rt_build_scaled_mask(float *const mask,
                                 dt_iop_roi_t *const roi_mask,
                                 float **mask_scaled,
                                 dt_iop_roi_t *roi_mask_scaled,
                                 dt_iop_roi_t *const roi_in,
                                 const int dx,
                                 const int dy,
                                 const int algo)
{
  float *mask_tmp = NULL;

  const int padding = (algo == DT_IOP_RETOUCH_HEAL) ? 1 : 0;
  gboolean error = FALSE;
  *roi_mask_scaled = *roi_mask;

  roi_mask_scaled->x = roi_mask->x * roi_in->scale;
  roi_mask_scaled->y = roi_mask->y * roi_in->scale;
  roi_mask_scaled->width = ((roi_mask->width * roi_in->scale) + .5f);
  roi_mask_scaled->height = ((roi_mask->height * roi_in->scale) + .5f);
  roi_mask_scaled->scale = roi_in->scale;

  rt_intersect_2_rois(roi_mask_scaled, roi_in, dx, dy, padding, roi_mask_scaled);
  if(roi_mask_scaled->width < 1 || roi_mask_scaled->height < 1)
    goto cleanup;

  const int x_to = roi_mask_scaled->width + roi_mask_scaled->x;
  const int y_to = roi_mask_scaled->height + roi_mask_scaled->y;

  mask_tmp = dt_alloc_align_float((size_t)roi_mask_scaled->width * roi_mask_scaled->height);
  if(mask_tmp == NULL)
  {
    error = TRUE;
    dt_print(DT_DEBUG_ALWAYS, "[retouch] rt_build_scaled_mask: error allocating memory");
    goto cleanup;
  }
  dt_iop_image_fill(mask_tmp, 0.0f, roi_mask_scaled->width, roi_mask_scaled->height, 1);

  DT_OMP_FOR()
  for(int yy = roi_mask_scaled->y; yy < y_to; yy++)
  {
    const int mask_index = ((int)(yy / roi_in->scale)) - roi_mask->y;
    if(mask_index < 0 || mask_index >= roi_mask->height) continue;

    const int mask_scaled_index = (yy - roi_mask_scaled->y) * roi_mask_scaled->width;

    const float *m = mask + mask_index * roi_mask->width;
    float *ms = mask_tmp + mask_scaled_index;

    for(int xx = roi_mask_scaled->x; xx < x_to; xx++, ms++)
    {
      const int mx = ((int)(xx / roi_in->scale)) - roi_mask->x;
      if(mx < 0 || mx >= roi_mask->width) continue;

      *ms = m[mx];
    }
  }

cleanup:
  *mask_scaled = mask_tmp;
  return error;
}

// img_src and mask_scaled must have the same roi
static void rt_copy_image_masked(float *const img_src,
                                 float *img_dest,
                                 dt_iop_roi_t *const roi_dest,
                                 float *const mask_scaled,
                                 dt_iop_roi_t *const roi_mask_scaled,
                                 const float opacity)
{
  DT_OMP_FOR()
  for(int yy = 0; yy < roi_mask_scaled->height; yy++)
  {
    const int mask_index = yy * roi_mask_scaled->width;
    const int src_index = 4 * mask_index;
    const int dest_index
      = 4 * (((yy + roi_mask_scaled->y - roi_dest->y)
              * roi_dest->width) + (roi_mask_scaled->x - roi_dest->x));

    const float *s = img_src + src_index;
    const float *m = mask_scaled + mask_index;
    float *d = img_dest + dest_index;

    for(int xx = 0; xx < roi_mask_scaled->width; xx++)
    {
      const float f = m[xx] * opacity;
      const float f1 = (1.0f - f);

      for_each_channel(c,aligned(s,d))
      {
        d[4*xx + c] = d[4*xx + c] * f1 + s[4*xx + c] * f;
      }
    }
  }
}

static void rt_copy_mask_to_alpha(float *const img,
                                  dt_iop_roi_t *const roi_img,
                                  const int ch,
                                  float *const mask_scaled,
                                  dt_iop_roi_t *const roi_mask_scaled,
                                  const float opacity)
{
  DT_OMP_FOR()
  for(int yy = 0; yy < roi_mask_scaled->height; yy++)
  {
    const int mask_index = yy * roi_mask_scaled->width;
    const int dest_index
        = (((yy + roi_mask_scaled->y - roi_img->y) * roi_img->width)
           + (roi_mask_scaled->x - roi_img->x)) * ch;

    float *d = img + dest_index;
    const float *m = mask_scaled + mask_index;

    for(int xx = 0; xx < roi_mask_scaled->width; xx++, d += ch, m++)
    {
      const float f = (*m) * opacity;
      if(f > d[3]) d[3] = f;
    }
  }
}

static void _retouch_fill(float *const in,
                          dt_iop_roi_t *const roi_in,
                          float *const mask_scaled,
                          dt_iop_roi_t *const roi_mask_scaled,
                          const float opacity,
                          const float *const fill_color)
{
  DT_OMP_FOR()
  for(int yy = 0; yy < roi_mask_scaled->height; yy++)
  {
    const int mask_index = yy * roi_mask_scaled->width;
    const int dest_index
        = (((yy + roi_mask_scaled->y - roi_in->y) * roi_in->width)
           + (roi_mask_scaled->x - roi_in->x)) * 4;

    float *d = in + dest_index;
    const float *m = mask_scaled + mask_index;

    for(int xx = 0; xx < roi_mask_scaled->width; xx++)
    {
      const float f = m[xx] * opacity;

      for_each_channel(c,aligned(d,fill_color))
        d[4*xx + c] = d[4*xx + c] * (1.0f - f) + fill_color[c] * f;
    }
  }
}

static void _retouch_clone(float *const in,
                           dt_iop_roi_t *const roi_in,
                           float *const mask_scaled,
                           dt_iop_roi_t *const roi_mask_scaled,
                           const int dx,
                           const int dy,
                           const float angle,
                           const float cx,
                           const float cy,
                           const float opacity)
{
  // alloc temp image to avoid issues when areas self-intersects
  float *img_src = dt_alloc_align_float((size_t)4 * roi_mask_scaled->width * roi_mask_scaled->height);
  if(img_src == NULL)
  {
    dt_print(DT_DEBUG_ALWAYS, "[retouch] error allocating memory for cloning");
    goto cleanup;
  }

  // copy source image to tmp
  rt_copy_in_to_out(in, roi_in, img_src, roi_mask_scaled, 4, dx, dy, angle, cx, cy);

  // clone it
  rt_copy_image_masked(img_src, in, roi_in, mask_scaled, roi_mask_scaled, opacity);

cleanup:
  dt_free_align(img_src);
}

static void _retouch_blur(dt_iop_module_t *self,
                          float *const in,
                          dt_iop_roi_t *const roi_in,
                          float *const mask_scaled,
                          dt_iop_roi_t *const roi_mask_scaled,
                          const float opacity,
                          const int blur_type,
                          const float blur_radius,
                          dt_dev_pixelpipe_iop_t *piece)
{
  if(fabsf(blur_radius) <= 0.1f) return;

  const float sigma = blur_radius * roi_in->scale / piece->iscale;

  // alloc temp image to blur
  float *img_dest = dt_alloc_align_float((size_t)4 * roi_mask_scaled->width * roi_mask_scaled->height);
  if(img_dest == NULL)
  {
    dt_print(DT_DEBUG_ALWAYS, "[retouch] error allocating memory for blurring");
    goto cleanup;
  }

  // copy source image so we blur just the mask area (at least the
  // smallest rect that covers it)
  rt_copy_in_to_out(in, roi_in, img_dest, roi_mask_scaled, 4, 0, 0, 0.0f, 0.0f, 0.0f);

  if(blur_type == DT_IOP_RETOUCH_BLUR_GAUSSIAN && fabsf(blur_radius) > 0.1f)
  {
    static const float Labmax[] = { FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX };
    static const float Labmin[] = { -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX };

    dt_gaussian_t *g = dt_gaussian_init(roi_mask_scaled->width,
                                        roi_mask_scaled->height,
                                        4, Labmax, Labmin, sigma,
                                        DT_IOP_GAUSSIAN_ZERO);
    if(g)
    {
      dt_gaussian_blur_4c(g, img_dest, img_dest);
      dt_gaussian_free(g);
    }
  }
  else if(blur_type == DT_IOP_RETOUCH_BLUR_BILATERAL && fabsf(blur_radius) > 0.1f)
  {
    const float sigma_r = 100.0f; // does not depend on scale
    const float sigma_s = sigma;
    const float detail = -1.0f; // we want the bilateral base layer

    dt_bilateral_t *b = dt_bilateral_init(roi_mask_scaled->width,
                                          roi_mask_scaled->height, sigma_s, sigma_r);
    if(b)
    {
      int converted_cst;
      const dt_iop_order_iccprofile_info_t *const work_profile =
        dt_ioppr_get_pipe_work_profile_info(piece->pipe);

      if(work_profile)
        dt_ioppr_transform_image_colorspace(self, img_dest, img_dest,
                                            roi_mask_scaled->width,
                                            roi_mask_scaled->height,
                                            IOP_CS_RGB, IOP_CS_LAB,
                                            &converted_cst,
                                            work_profile);
      else
        image_rgb2lab(img_dest, roi_mask_scaled->width, roi_mask_scaled->height);

      dt_bilateral_splat(b, img_dest);
      dt_bilateral_blur(b);
      dt_bilateral_slice(b, img_dest, img_dest, detail);
      dt_bilateral_free(b);

      if(work_profile)
        dt_ioppr_transform_image_colorspace(self, img_dest, img_dest,
                                            roi_mask_scaled->width,
                                            roi_mask_scaled->height,
                                            IOP_CS_LAB, IOP_CS_RGB,
                                            &converted_cst,
                                            work_profile);
      else
        image_lab2rgb(img_dest, roi_mask_scaled->width, roi_mask_scaled->height);
    }
  }

  // copy blurred (temp) image to destination image
  rt_copy_image_masked(img_dest, in, roi_in, mask_scaled, roi_mask_scaled, opacity);

cleanup:
  dt_free_align(img_dest);
}

static void _retouch_heal(float *const in,
                          dt_iop_roi_t *const roi_in,
                          float *const mask_scaled,
                          dt_iop_roi_t *const roi_mask_scaled,
                          const int dx,
                          const int dy,
                          const float angle,
                          const float cx,
                          const float cy,
                          const float opacity,
                          const int max_iter)
{
  // alloc temp images for source and destination
  float *img_src  = dt_alloc_align_float((size_t)4 * roi_mask_scaled->width * roi_mask_scaled->height);
  float *img_dest = dt_alloc_align_float((size_t)4 * roi_mask_scaled->width * roi_mask_scaled->height);
  if((img_src == NULL) || (img_dest == NULL))
  {
    dt_print(DT_DEBUG_ALWAYS, "[retouch] error allocating memory for healing");
    goto cleanup;
  }

  // copy source and destination to temp images
  rt_copy_in_to_out(in, roi_in, img_src, roi_mask_scaled, 4, dx, dy, angle, cx, cy);
  rt_copy_in_to_out(in, roi_in, img_dest, roi_mask_scaled, 4, 0, 0, 0.0f, 0.0f, 0.0f);

  // heal it
  dt_heal(img_src, img_dest, mask_scaled,
          roi_mask_scaled->width, roi_mask_scaled->height, 4, max_iter);

  // copy healed (temp) image to destination image
  rt_copy_image_masked(img_dest, in, roi_in, mask_scaled, roi_mask_scaled, opacity);

cleanup:
  dt_free_align(img_src);
  dt_free_align(img_dest);
}

// a remove shape's fill is blended by its own weight, not by the shape's
// mask or opacity: the brush is hard and the fill carries its blend
static void _retouch_remove(const dt_dev_pixelpipe_iop_t *piece,
                            const dt_iop_retouch_params_t *p,
                            const dt_mask_id_t formid,
                            float *const in,
                            dt_iop_roi_t *const roi_in,
                            dt_iop_roi_t *const roi)
{
  float *src = rt_remove_source(piece, p, formid, roi_in, roi);
  if(!src) return;

  float *weight = dt_alloc_align_float((size_t)roi->width * roi->height);
  if(weight)
  {
    // keep the layer's alpha, which carries the mask display
    DT_OMP_FOR()
    for(int yy = 0; yy < roi->height; yy++)
    {
      const float *d = in + 4 * ((size_t)(yy + roi->y - roi_in->y) * roi_in->width
                                 + roi->x - roi_in->x);
      float *s = src + 4 * (size_t)yy * roi->width;
      float *w = weight + (size_t)yy * roi->width;
      for(int xx = 0; xx < roi->width; xx++)
      {
        w[xx] = s[4 * xx + 3];
        s[4 * xx + 3] = d[4 * xx + 3];
      }
    }
    rt_copy_image_masked(src, in, roi_in, weight, roi, 1.0f);
  }
  dt_free_align(weight);
  dt_free_align(src);
}

static void rt_process_forms(float *layer, dwt_params_t *const wt_p, const int scale1)
{
  int scale = scale1;
  retouch_user_data_t *usr_d = wt_p->user_data;
  dt_iop_module_t *self = usr_d->self;
  dt_dev_pixelpipe_iop_t *piece = usr_d->piece;

  // if preview a single scale, just process that scale and original image
  // unless merge is activated
  if(wt_p->merge_from_scale == 0
     && wt_p->return_layer > 0
     && scale != wt_p->return_layer
     && scale != 0)
    return;
  // do not process the reconstructed image
  if(scale > wt_p->scales + 1) return;

  dt_develop_blend_params_t *bp = piece->blendop_data;
  dt_iop_retouch_params_t *p = piece->data;
  dt_iop_roi_t *roi_layer = &usr_d->roi;
  const gboolean mask_display = usr_d->mask_display && (scale == usr_d->display_scale);

  // when the requested scales is grather than max scales the residual
  // image index will be different from the one defined by the user,
  // so we need to adjust it here, otherwise we will be using the
  // shapes from a scale on the residual image
  if(wt_p->scales < p->num_scales
     && wt_p->return_layer == 0
     && scale == wt_p->scales + 1)
  {
    scale = p->num_scales + 1;
  }

  // iterate through all forms
  if(!usr_d->suppress_mask)
  {
    const dt_masks_form_t *grp = dt_masks_get_from_id_ext(piece->pipe->forms, bp->mask_id);
    if(grp && (grp->type & DT_MASKS_GROUP))
    {
      for(const GList *forms = grp->points; forms; forms = g_list_next(forms))
      {
        const dt_masks_point_group_t *grpt = forms->data;
        if(grpt == NULL)
        {
          dt_print(DT_DEBUG_ALWAYS, "rt_process_forms: invalid form");
          continue;
        }
        const dt_mask_id_t formid = grpt->formid;
        const float form_opacity = grpt->opacity;
        if(!dt_is_valid_maskid(formid))
        {
          dt_print(DT_DEBUG_ALWAYS, "rt_process_forms: form is null");
          continue;
        }
        const int index = rt_get_index_from_formid(p, formid);
        if(index == -1)
        {
          // FIXME: we get this error when user go back in history, so
          // forms are the same but the array has changed
          dt_print(DT_DEBUG_ALWAYS,
                   "rt_process_forms: missing form=%i from array", formid);
          continue;
        }

        // only process current scale
        if(p->rt_forms[index].scale != scale)
        {
          continue;
        }

        // get the spot
        dt_masks_form_t *form = dt_masks_get_from_id_ext(piece->pipe->forms, formid);
        if(form == NULL)
        {
          dt_print(DT_DEBUG_ALWAYS,
                   "rt_process_forms: missing form=%i from masks", formid);
          continue;
        }

        // if the form is outside the roi, we just skip it. a remove
        // shape's fill reaches a little past its mask: its own box counts
        dt_iop_roi_t roi_remove = { 0 };
        if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_REMOVE
           ? !rt_remove_roi(piece, p, formid, roi_layer, &roi_remove)
           : !rt_masks_form_is_in_roi(self, piece, form, roi_layer, roi_layer))
        {
          continue;
        }

        // get the mask
        float *mask = NULL;
        dt_iop_roi_t roi_mask = { 0 };

        dt_masks_get_mask(self, piece, form, &mask,
                          &roi_mask.width, &roi_mask.height, &roi_mask.x, &roi_mask.y);
        if(mask == NULL)
        {
          dt_print(DT_DEBUG_ALWAYS, "rt_process_forms: error retrieving mask");
          continue;
        }

        // search the delta with the source
        const dt_iop_retouch_algo_type_t algo = p->rt_forms[index].algorithm;
        float dx = 0.f, dy = 0.f, angle = 0.f;

        if(algo != DT_IOP_RETOUCH_BLUR && algo != DT_IOP_RETOUCH_FILL
           && algo != DT_IOP_RETOUCH_REMOVE)
        {
          if(!rt_masks_get_transform_to_destination(self, piece, roi_layer, form, &dx, &dy, &angle,
                                                p->rt_forms[index].distort_mode))
          {
            dt_free_align(mask);
            continue;
          }
        }

        // scale the mask
        float *mask_scaled = NULL;
        dt_iop_roi_t roi_mask_scaled = { 0 };

        rt_build_scaled_mask(mask, &roi_mask,
                             &mask_scaled, &roi_mask_scaled, roi_layer, dx, dy, algo);

        // we don't need the original mask anymore
        if(mask)
        {
          dt_free_align(mask);
          mask = NULL;
        }

        // a remove shape pastes its fill without the mask, which it
        // keeps only for the mask display
        if(mask_scaled == NULL && algo != DT_IOP_RETOUCH_REMOVE)
        {
          continue;
        }

        // rotation pivot: mask centroid in roi_mask_scaled-local coords
        float cx = 0.f, cy = 0.f;
        if(!feqf(angle, 0.0f, 0.01f))
          rt_mask_centroid(mask_scaled, &roi_mask_scaled, &cx, &cy);

        if(algo == DT_IOP_RETOUCH_REMOVE
           || ((dx != 0
                || dy != 0
                || algo == DT_IOP_RETOUCH_BLUR
                || algo == DT_IOP_RETOUCH_FILL)
               && ((roi_mask_scaled.width > 2)
                   && (roi_mask_scaled.height > 2))))
        {
          if(algo == DT_IOP_RETOUCH_CLONE)
          {
            _retouch_clone(layer, roi_layer, mask_scaled,
                           &roi_mask_scaled, dx, dy, angle, cx, cy, form_opacity);
          }
          else if(algo == DT_IOP_RETOUCH_HEAL)
          {
            _retouch_heal(layer, roi_layer, mask_scaled,
                          &roi_mask_scaled, dx, dy, angle, cx, cy, form_opacity, p->max_heal_iter);
          }
          else if(algo == DT_IOP_RETOUCH_BLUR)
          {
            _retouch_blur(self, layer, roi_layer, mask_scaled,
                          &roi_mask_scaled, form_opacity,
                          p->rt_forms[index].blur_type,
                          p->rt_forms[index].blur_radius, piece);
          }
          else if(algo == DT_IOP_RETOUCH_FILL)
          {
            // add a brightness to the color so it can be fine-adjusted by the user
            dt_aligned_pixel_t fill_color;

            if(p->rt_forms[index].fill_mode == DT_IOP_RETOUCH_FILL_ERASE)
            {
              fill_color[0] = fill_color[1] = fill_color[2] =
                p->rt_forms[index].fill_brightness;
            }
            else
            {
              fill_color[0] =
                p->rt_forms[index].fill_color[0] + p->rt_forms[index].fill_brightness;
              fill_color[1] =
                p->rt_forms[index].fill_color[1] + p->rt_forms[index].fill_brightness;
              fill_color[2] =
                p->rt_forms[index].fill_color[2] + p->rt_forms[index].fill_brightness;
            }
            fill_color[3] = 0.0f;

            _retouch_fill(layer, roi_layer, mask_scaled,
                          &roi_mask_scaled, form_opacity, fill_color);
          }
          else if(algo == DT_IOP_RETOUCH_REMOVE)
          {
            _retouch_remove(piece, p, formid, layer, roi_layer, &roi_remove);
          }
          else
            dt_print(DT_DEBUG_ALWAYS,
                     "rt_process_forms: unknown algorithm %i", algo);

          if(mask_display && mask_scaled)
            rt_copy_mask_to_alpha(layer, roi_layer, wt_p->ch,
                                  mask_scaled, &roi_mask_scaled, form_opacity);
        }

        dt_free_align(mask);
        dt_free_align(mask_scaled);
      }
    }
  }
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  if(!dt_iop_have_required_input_format(4 /*we need full-color pixels*/,
                                        self, piece->colors,
                                        ivoid, ovoid, roi_in, roi_out))
    return;

  dt_iop_retouch_params_t *p = piece->data;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  float *in_retouch = NULL;

  dt_iop_roi_t roi_retouch = *roi_in;
  dt_iop_roi_t *roi_rt = &roi_retouch;

  retouch_user_data_t usr_data = { 0 };
  dwt_params_t *dwt_p = NULL;

  const gboolean display_wavelet_scale = g && dt_iop_has_focus(self) ? g->display_wavelet_scale : FALSE;

  // we will do all the clone, heal, etc on the input image,
  // this way the source for one algorithm can be the destination from a previous one
  in_retouch = dt_alloc_align_float((size_t)4 * roi_rt->width * roi_rt->height);
  if(in_retouch == NULL)
  {
    dt_print(DT_DEBUG_ALWAYS,"[retouch] out of memory");
    goto cleanup;
  }
  dt_iop_image_copy_by_size(in_retouch, ivoid, roi_rt->width, roi_rt->height, 4);

  // user data passed from the decompose routine to the one that process each scale
  usr_data.self = self;
  usr_data.piece = piece;
  usr_data.roi = *roi_rt;
  usr_data.mask_display = FALSE;
  usr_data.suppress_mask = (g
                            && g->suppress_mask
                            && dt_iop_has_focus(self)
                            && (piece->pipe == self->dev->full.pipe));
  usr_data.display_scale = p->curr_scale;

  // init the decompose routine
  dwt_p = dt_dwt_init(in_retouch, roi_rt->width, roi_rt->height, 4, p->num_scales,
                      (!display_wavelet_scale
                       || !dt_pipe_is_full(piece->pipe))
                      ? 0
                      : p->curr_scale,
                      p->merge_from_scale, &usr_data,
                      roi_in->scale / piece->iscale);
  if(dwt_p == NULL) goto cleanup;

  // check if this module should expose mask.
  if(dt_pipe_is_full(piece->pipe) && g
     && (g->mask_display || display_wavelet_scale)
     && dt_iop_has_focus(self) && (piece->pipe == self->dev->full.pipe))
  {
    for(size_t j = 0; j < (size_t)roi_rt->width * roi_rt->height * 4; j += 4)
      in_retouch[j + 3] = 0.f;

    piece->pipe->mask_display =
      g->mask_display ? DT_DEV_PIXELPIPE_DISPLAY_MASK : DT_DEV_PIXELPIPE_DISPLAY_PASSTHRU;
    piece->pipe->bypass_blendif = TRUE;
    usr_data.mask_display = TRUE;
  }

  if(dt_pipe_is_full(piece->pipe))
  {
    // check if the image support this number of scales
    if(dt_iop_has_focus(self))
    {
      const int max_scales = dwt_get_max_scale(dwt_p);
      if(dwt_p->scales > max_scales)
      {
        dt_control_log(_("max scale is %i for this image size"), max_scales);
      }
    }
    // get first scale visible at this zoom level
    if(g) g->first_scale_visible = dt_dwt_first_scale_visible(dwt_p);
  }

  // decompose it
  dwt_decompose(dwt_p, rt_process_forms);

  dt_aligned_pixel_t levels = { p->preview_levels[0],
                                p->preview_levels[1],
                                p->preview_levels[2] };

  // process auto levels
  if(g && dt_pipe_is_full(piece->pipe))
  {
    dt_iop_gui_enter_critical_section(self);
    if(g->preview_auto_levels == 1 && !DT_IN_GUI_UPDATE())
    {
      g->preview_auto_levels = -1;

      dt_iop_gui_leave_critical_section(self);

      levels[0] = levels[1] = levels[2] = 0;
      rt_process_stats(self, piece, in_retouch,
                       roi_rt->width, roi_rt->height, 4, levels);
      rt_clamp_minmax(levels, levels);

      for(int i = 0; i < 3; i++) g->preview_levels[i] = levels[i];

      dt_iop_gui_enter_critical_section(self);
      g->preview_auto_levels = 2;
    }
    dt_iop_gui_leave_critical_section(self);
  }

  // if user wants to preview a detail scale adjust levels
  if(dwt_p->return_layer > 0
     && dwt_p->return_layer < dwt_p->scales + 1)
  {
    rt_adjust_levels(self, piece, in_retouch,
                     roi_rt->width, roi_rt->height, 4, levels);
  }

  // copy alpha channel if needed
  if((piece->pipe->mask_display & DT_DEV_PIXELPIPE_DISPLAY_MASK)
     && g
     && !g->mask_display)
  {
    dt_iop_alpha_copy(ivoid, in_retouch, roi_rt->width, roi_rt->height);
  }

  // return final image
  rt_copy_in_to_out(in_retouch, roi_rt, ovoid, roi_out, 4, 0, 0, 0.0f, 0.0f, 0.0f);

cleanup:
  dt_free_align(in_retouch);
  dt_dwt_free(dwt_p);
}

void distort_mask(dt_iop_module_t *self,
                  dt_dev_pixelpipe_iop_t *piece,
                  const float *const in,
                  float *const out,
                  const dt_iop_roi_t *const roi_in,
                  const dt_iop_roi_t *const roi_out)
{
  rt_copy_in_to_out(in, roi_in, out, roi_out, 1, 0, 0, 0.0f, 0.0f, 0.0f);
}

#ifdef HAVE_OPENCL

cl_int rt_process_stats_cl(dt_iop_module_t *self,
                           dt_dev_pixelpipe_iop_t *piece,
                           const int devid,
                           cl_mem dev_img,
                           const int width,
                           const int height,
                           float levels[3])
{
  cl_int err = DT_OPENCL_SYSMEM_ALLOCATION;

  const int ch = 4;

  float *src_buffer = dt_alloc_align_float((size_t)ch * width * height);
  if(src_buffer == NULL)
  {
    dt_print(DT_DEBUG_ALWAYS, "[retouch] error allocating memory for healing (OpenCL)");
    goto cleanup;
  }

  err = dt_opencl_read_buffer_from_device(devid,
                                          (void *)src_buffer, dev_img, 0,
                                          (size_t)width * height * ch * sizeof(float), TRUE);
  if(err != CL_SUCCESS)
    goto cleanup;

  // just call the CPU version for now
  rt_process_stats(self, piece, src_buffer, width, height, ch, levels);

  err = dt_opencl_write_buffer_to_device(devid, src_buffer, dev_img, 0,
                                         sizeof(float) * ch * width * height, TRUE);
cleanup:
  dt_free_align(src_buffer);

  return err;
}

cl_int rt_adjust_levels_cl(dt_iop_module_t *self,
                           dt_dev_pixelpipe_iop_t *piece,
                           const int devid,
                           cl_mem dev_img,
                           const int width,
                           const int height,
                           const float levels[3])
{
  cl_int err = DT_OPENCL_SYSMEM_ALLOCATION;

  const int ch = 4;

  float *src_buffer = dt_alloc_align_float((size_t)ch * width * height);
  if(src_buffer == NULL)
  {
    dt_print(DT_DEBUG_ALWAYS,
             "[retouch] error allocating memory for healing (OpenCL)");
    goto cleanup;
  }

  err = dt_opencl_read_buffer_from_device(devid, (void *)src_buffer, dev_img, 0,
                                          (size_t)width * height * ch * sizeof(float), TRUE);
  if(err != CL_SUCCESS)
    goto cleanup;

  // just call the CPU version for now
  rt_adjust_levels(self, piece, src_buffer, width, height, ch, levels);

  err = dt_opencl_write_buffer_to_device(devid, src_buffer, dev_img, 0,
                                         sizeof(float) * ch * width * height, TRUE);

cleanup:
  dt_free_align(src_buffer);

  return err;
}

static cl_int rt_copy_in_to_out_cl(const int devid,
                                   cl_mem dev_in,
                                   const dt_iop_roi_t *const roi_in,
                                   cl_mem dev_out,
                                   const dt_iop_roi_t *const roi_out,
                                   const int dx,
                                   const int dy,
                                   const float angle,
                                   const float cx,
                                   const float cy,
                                   const int kernel)
{
  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;

  const int xoffs = roi_out->x - roi_in->x - dx;
  const int yoffs = roi_out->y - roi_in->y - dy;

  cl_mem dev_roi_in = dt_opencl_copy_host_to_device_constant(devid, sizeof(dt_iop_roi_t), (void *)roi_in);
  cl_mem dev_roi_out = dt_opencl_copy_host_to_device_constant(devid, sizeof(dt_iop_roi_t), (void *)roi_out);
  if(dev_roi_in == NULL || dev_roi_out == NULL)
  {
    dt_print(DT_DEBUG_ALWAYS, "rt_copy_in_to_out_cl error 1");
    goto cleanup;
  }

  err = dt_opencl_enqueue_kernel_2d_args(devid, kernel, MIN(roi_out->width, roi_in->width), MIN(roi_out->height, roi_in->height),
     CLARG(dev_in), CLARG(dev_roi_in),
     CLARG(dev_out), CLARG(dev_roi_out),
     CLARG(xoffs), CLARG(yoffs), CLARG(angle), CLARG(cx), CLARG(cy));
  if(err != CL_SUCCESS)
    dt_print(DT_DEBUG_ALWAYS, "rt_copy_in_to_out_cl error 2");

cleanup:
  dt_opencl_release_mem_object(dev_roi_in);
  dt_opencl_release_mem_object(dev_roi_out);

  return err;
}

static cl_int rt_build_scaled_mask_cl(const int devid,
                                      float *const mask,
                                      dt_iop_roi_t *const roi_mask,
                                      float **mask_scaled,
                                      cl_mem *p_dev_mask_scaled,
                                      dt_iop_roi_t *roi_mask_scaled,
                                      dt_iop_roi_t *const roi_in,
                                      const int dx,
                                      const int dy,
                                      const int algo)
{
  cl_int err = rt_build_scaled_mask(mask, roi_mask, mask_scaled, roi_mask_scaled, roi_in, dx, dy, algo)
                ? CL_MEM_OBJECT_ALLOCATION_FAILURE : CL_SUCCESS;

  if(*mask_scaled == NULL)
    goto cleanup;

  const cl_mem dev_mask_scaled = dt_opencl_alloc_device_buffer(devid,
                                  sizeof(float) * roi_mask_scaled->width * roi_mask_scaled->height);
  if(dev_mask_scaled == NULL)
    goto cleanup;

  err = dt_opencl_write_buffer_to_device(devid, *mask_scaled, dev_mask_scaled, 0,
          sizeof(float) * roi_mask_scaled->width * roi_mask_scaled->height, TRUE);
  if(err != CL_SUCCESS)
    goto cleanup;

  *p_dev_mask_scaled = dev_mask_scaled;

cleanup:
  if(err != CL_SUCCESS) dt_print(DT_DEBUG_ALWAYS, "rt_build_scaled_mask_cl error");

  return err;
}

static cl_int rt_copy_image_masked_cl(const int devid,
                                      cl_mem dev_src,
                                      cl_mem dev_dest,
                                      dt_iop_roi_t *const roi_dest,
                                      cl_mem dev_mask_scaled,
                                      dt_iop_roi_t *const roi_mask_scaled,
                                      const float opacity, const int kernel)
{
  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;

  const cl_mem dev_roi_dest = dt_opencl_copy_host_to_device_constant(devid, sizeof(dt_iop_roi_t), roi_dest);
  const cl_mem dev_roi_mask_scaled = dt_opencl_copy_host_to_device_constant(devid, sizeof(dt_iop_roi_t), roi_mask_scaled);

  if(dev_roi_dest == NULL || dev_roi_mask_scaled == NULL)
    goto cleanup;

  err = dt_opencl_enqueue_kernel_2d_args(devid, kernel,
                                         roi_mask_scaled->width,
                                         roi_mask_scaled->height,
                                         CLARG(dev_src), CLARG(dev_dest),
                                         CLARG(dev_roi_dest),
                                         CLARG(dev_mask_scaled),
                                         CLARG(dev_roi_mask_scaled),
                                         CLARG(opacity));

cleanup:
  dt_opencl_release_mem_object(dev_roi_dest);
  dt_opencl_release_mem_object(dev_roi_mask_scaled);

  return err;
}

static cl_int rt_copy_mask_to_alpha_cl(const int devid,
                                       cl_mem dev_layer,
                                       dt_iop_roi_t *const roi_layer,
                                       cl_mem dev_mask_scaled,
                                       dt_iop_roi_t *const roi_mask_scaled,
                                       const float opacity,
                                       dt_iop_retouch_global_data_t *gd)
{
  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;

  // fill it
  const int kernel = gd->kernel_retouch_copy_mask_to_alpha;

  const cl_mem  dev_roi_layer = dt_opencl_copy_host_to_device_constant(devid, sizeof(dt_iop_roi_t), roi_layer);
  const cl_mem dev_roi_mask_scaled = dt_opencl_copy_host_to_device_constant(devid, sizeof(dt_iop_roi_t), roi_mask_scaled);
  if(dev_roi_layer == NULL || dev_roi_mask_scaled == NULL)
    goto cleanup;

  err = dt_opencl_enqueue_kernel_2d_args(devid, kernel,
                                         roi_mask_scaled->width,
                                         roi_mask_scaled->height,
                                         CLARG(dev_layer), CLARG(dev_roi_layer),
                                         CLARG(dev_mask_scaled),
                                         CLARG(dev_roi_mask_scaled),
                                         CLARG(opacity));

cleanup:
  dt_opencl_release_mem_object(dev_roi_layer);
  dt_opencl_release_mem_object(dev_roi_mask_scaled);

  return err;
}

static cl_int _retouch_clone_cl(const int devid,
                                cl_mem dev_layer,
                                dt_iop_roi_t *const roi_layer,
                                cl_mem dev_mask_scaled,
                                dt_iop_roi_t *const roi_mask_scaled,
                                const int dx,
                                const int dy,
                                const float angle,
                                const float cx,
                                const float cy,
                                const float opacity,
                                dt_iop_retouch_global_data_t *gd)
{
  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;

  // alloc source temp image to avoid issues when areas self-intersects
  const cl_mem dev_src = dt_opencl_alloc_device_buffer(devid, sizeof(float)*4 * roi_mask_scaled->width * roi_mask_scaled->height);
  if(dev_src == NULL)
    goto cleanup;

  // copy source image to tmp
  err = rt_copy_in_to_out_cl(devid, dev_layer, roi_layer, dev_src, roi_mask_scaled, dx, dy, angle, cx, cy,
                             gd->kernel_retouch_copy_buffer_to_buffer);
  if(err != CL_SUCCESS)
    goto cleanup;

  // clone it
  err = rt_copy_image_masked_cl(devid, dev_src, dev_layer, roi_layer, dev_mask_scaled, roi_mask_scaled, opacity,
                              gd->kernel_retouch_copy_buffer_to_buffer_masked);

cleanup:
  dt_opencl_release_mem_object(dev_src);

  return err;
}

static cl_int _retouch_fill_cl(const int devid,
                               cl_mem dev_layer,
                               dt_iop_roi_t *const roi_layer,
                               cl_mem dev_mask_scaled,
                               dt_iop_roi_t *const roi_mask_scaled,
                               const float opacity,
                               float *color,
                               dt_iop_retouch_global_data_t *gd)
{
  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;

  // fill it
  const int kernel = gd->kernel_retouch_fill;

  const cl_mem dev_roi_layer = dt_opencl_copy_host_to_device_constant(devid, sizeof(dt_iop_roi_t), roi_layer);
  const cl_mem dev_roi_mask_scaled = dt_opencl_copy_host_to_device_constant(devid, sizeof(dt_iop_roi_t), roi_mask_scaled);
  if(dev_roi_layer == NULL || dev_roi_mask_scaled == NULL)
    goto cleanup;

  err = dt_opencl_enqueue_kernel_2d_args(devid, kernel,
                                         roi_mask_scaled->width,
                                         roi_mask_scaled->height,
                                         CLARG(dev_layer), CLARG(dev_roi_layer),
                                         CLARG(dev_mask_scaled),
                                         CLARG(dev_roi_mask_scaled),
                                         CLARG(opacity),
                                         CLARG((color[0])),
                                         CLARG((color[1])),
                                         CLARG((color[2])));
cleanup:
  dt_opencl_release_mem_object(dev_roi_layer);
  dt_opencl_release_mem_object(dev_roi_mask_scaled);

  return err;
}

static cl_int _retouch_blur_cl(const int devid,
                               cl_mem dev_layer,
                               dt_iop_roi_t *const roi_layer,
                               cl_mem dev_mask_scaled,
                               dt_iop_roi_t *const roi_mask_scaled,
                               const float opacity,
                               const int blur_type,
                               const float blur_radius,
                               dt_dev_pixelpipe_iop_t *piece,
                               dt_iop_retouch_global_data_t *gd)
{
  if(fabsf(blur_radius) <= 0.1f) return CL_SUCCESS;

  const float sigma = blur_radius * roi_layer->scale / piece->iscale;

  const cl_mem dev_dest = dt_opencl_alloc_device(devid, roi_mask_scaled->width, roi_mask_scaled->height, sizeof(float) * 4);
  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;

  if(dev_dest == NULL)
    goto cleanup;

  if(blur_type == DT_IOP_RETOUCH_BLUR_BILATERAL)
  {
    const int kernel = gd->kernel_retouch_image_rgb2lab;
    err = dt_opencl_enqueue_kernel_2d_args(devid, kernel, roi_layer->width,
                                           roi_layer->height,
                                           CLARG(dev_layer), CLARG((roi_layer->width)),
                                           CLARG((roi_layer->height)));
    if(err != CL_SUCCESS) goto cleanup;
  }

  err = rt_copy_in_to_out_cl(devid, dev_layer, roi_layer, dev_dest,
                             roi_mask_scaled, 0, 0, 0.0f, 0.0f, 0.0f,
                             gd->kernel_retouch_copy_buffer_to_image);
  if(err != CL_SUCCESS)
    goto cleanup;

  err = DT_OPENCL_PROCESS_CL;
  if(blur_type == DT_IOP_RETOUCH_BLUR_GAUSSIAN && fabsf(blur_radius) > 0.1f)
  {
    static const float Labmax[] = { FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX };
    static const float Labmin[] = { -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX };

    dt_gaussian_cl_t *g = dt_gaussian_init_cl(devid, roi_mask_scaled->width,
                                              roi_mask_scaled->height, 4, Labmax,
                                              Labmin, sigma, DT_IOP_GAUSSIAN_ZERO);
    if(g)
    {
      err = dt_gaussian_blur_cl(g, dev_dest, dev_dest);
      dt_gaussian_free_cl(g);
    }
    if(err != CL_SUCCESS) goto cleanup;
  }
  else if(blur_type == DT_IOP_RETOUCH_BLUR_BILATERAL && fabsf(blur_radius) > 0.1f)
  {
    const float sigma_r = 100.0f; // does not depend on scale
    const float sigma_s = sigma;
    const float detail = -1.0f; // we want the bilateral base layer

    dt_bilateral_cl_t *b = dt_bilateral_init_cl(devid, roi_mask_scaled->width,
                               roi_mask_scaled->height, sigma_s, sigma_r);
    if(b)
    {
      err = dt_bilateral_splat_cl(b, dev_dest);
      if(err == CL_SUCCESS) err = dt_bilateral_blur_cl(b);
      if(err == CL_SUCCESS) err = dt_bilateral_slice_cl(b, dev_dest, dev_dest, detail);
      dt_bilateral_free_cl(b);
    }
    if(err != CL_SUCCESS) goto cleanup;
  }

  // copy blurred (temp) image to destination image
  err = rt_copy_image_masked_cl(devid, dev_dest, dev_layer, roi_layer,
                                dev_mask_scaled, roi_mask_scaled, opacity,
                                gd->kernel_retouch_copy_image_to_buffer_masked);
  if(err != CL_SUCCESS)
    goto cleanup;

  if(blur_type == DT_IOP_RETOUCH_BLUR_BILATERAL)
  {
    const int kernel = gd->kernel_retouch_image_lab2rgb;
    err = dt_opencl_enqueue_kernel_2d_args(devid, kernel, roi_layer->width,
                                           roi_layer->height,
                                           CLARG(dev_layer),
                                           CLARG((roi_layer->width)),
                                           CLARG((roi_layer->height)));
  }

cleanup:
  dt_opencl_release_mem_object(dev_dest);

  return err;
}

static cl_int _retouch_heal_cl(const int devid,
                               cl_mem dev_layer,
                               dt_iop_roi_t *const roi_layer,
                               cl_mem dev_mask_scaled,
                               float *const mask_scaled,
                               dt_iop_roi_t *const roi_mask_scaled,
                               const int dx,
                               const int dy,
                               const float angle,
                               const float cx,
                               const float cy,
                               const float opacity,
                               const int max_iter,
                               dt_iop_retouch_global_data_t *gd)
{
  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;

  cl_mem dev_src = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * roi_mask_scaled->width * roi_mask_scaled->height);
  cl_mem dev_dest = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * roi_mask_scaled->width * roi_mask_scaled->height);

  if(dev_dest == NULL || dev_src == NULL)
    goto cleanup;

  err = rt_copy_in_to_out_cl(devid, dev_layer, roi_layer, dev_src,
                             roi_mask_scaled, dx, dy, angle, cx, cy,
                             gd->kernel_retouch_copy_buffer_to_buffer);
  if(err != CL_SUCCESS)
    goto cleanup;

  err = rt_copy_in_to_out_cl(devid, dev_layer, roi_layer, dev_dest,
                             roi_mask_scaled, 0, 0, 0.0f, 0.0f, 0.0f,
                             gd->kernel_retouch_copy_buffer_to_buffer);
  if(err != CL_SUCCESS)
    goto cleanup;

  // heal it
  heal_params_cl_t *hp = dt_heal_init_cl(devid);
  if(hp)
  {
    err = dt_heal_cl(hp, dev_src, dev_dest, mask_scaled, dev_mask_scaled,
                     roi_mask_scaled->width, roi_mask_scaled->height, max_iter);
    dt_heal_free_cl(hp);

    dt_opencl_release_mem_object(dev_src);
    dev_src = NULL;

    if(err != CL_SUCCESS) goto cleanup;
  }

  // copy healed (temp) image to destination image
  err = rt_copy_image_masked_cl(devid, dev_dest, dev_layer, roi_layer,
                                dev_mask_scaled, roi_mask_scaled, opacity,
                                gd->kernel_retouch_copy_buffer_to_buffer_masked);

cleanup:
  dt_opencl_release_mem_object(dev_src);
  dt_opencl_release_mem_object(dev_dest);

  return err;
}

// as _retouch_remove(): the fill's weight stands in for the mask
static cl_int _retouch_remove_cl(const int devid,
                                 const dt_dev_pixelpipe_iop_t *piece,
                                 const dt_iop_retouch_params_t *p,
                                 const dt_mask_id_t formid,
                                 cl_mem dev_layer,
                                 dt_iop_roi_t *const roi_layer,
                                 dt_iop_roi_t *const roi,
                                 dt_iop_retouch_global_data_t *gd)
{
  float *src = rt_remove_source(piece, p, formid, roi_layer, roi);
  if(!src) return CL_SUCCESS;

  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  cl_mem dev_src = NULL, dev_weight = NULL;
  const size_t n = (size_t)roi->width * roi->height;
  float *weight = dt_alloc_align_float(n);
  if(!weight) goto cleanup;
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++) weight[k] = src[4 * k + 3];

  dev_src = dt_opencl_copy_host_to_device_constant(devid, sizeof(float) * 4 * n, src);
  dev_weight = dt_opencl_copy_host_to_device_constant(devid, sizeof(float) * n, weight);
  if(dev_src && dev_weight)
    // the kernel keeps the layer's alpha
    err = rt_copy_image_masked_cl(devid, dev_src, dev_layer, roi_layer, dev_weight,
                                  roi, 1.0f, gd->kernel_retouch_copy_buffer_to_buffer_masked);

cleanup:
  dt_opencl_release_mem_object(dev_src);
  dt_opencl_release_mem_object(dev_weight);
  dt_free_align(weight);
  dt_free_align(src);
  return err;
}

static cl_int rt_process_forms_cl(cl_mem dev_layer,
                                  dwt_params_cl_t *const wt_p,
                                  const int scale1)
{
  cl_int err = CL_SUCCESS;

  int scale = scale1;
  retouch_user_data_t *usr_d = wt_p->user_data;
  dt_iop_module_t *self = usr_d->self;
  dt_dev_pixelpipe_iop_t *piece = usr_d->piece;

  // if preview a single scale, just process that scale and original image
  // unless merge is activated
  if(wt_p->merge_from_scale == 0
     && wt_p->return_layer > 0
     && scale != wt_p->return_layer
     && scale != 0)
    return err;
  // do not process the reconstructed image
  if(scale > wt_p->scales + 1) return err;

  dt_develop_blend_params_t *bp = piece->blendop_data;
  dt_iop_retouch_params_t *p = piece->data;
  dt_iop_retouch_global_data_t *gd = self->global_data;
  const int devid = piece->pipe->devid;
  dt_iop_roi_t *roi_layer = &usr_d->roi;
  const gboolean mask_display = usr_d->mask_display && (scale == usr_d->display_scale);

  // when the requested scales is grather than max scales the residual
  // image index will be different from the one defined by the user,
  // so we need to adjust it here, otherwise we will be using the
  // shapes from a scale on the residual image
  if(wt_p->scales < p->num_scales
     && wt_p->return_layer == 0
     && scale == wt_p->scales + 1)
  {
    scale = p->num_scales + 1;
  }

  // iterate through all forms
  if(!usr_d->suppress_mask)
  {
    dt_masks_form_t *grp = dt_masks_get_from_id_ext(piece->pipe->forms, bp->mask_id);
    if(grp && (grp->type & DT_MASKS_GROUP))
    {
      for(const GList *forms = grp->points;
          forms && err == CL_SUCCESS;
          forms = g_list_next(forms))
      {
        dt_masks_point_group_t *grpt = forms->data;
        if(grpt == NULL)
        {
          dt_print(DT_DEBUG_ALWAYS, "rt_process_forms: invalid form");
          continue;
        }
        const dt_mask_id_t formid = grpt->formid;
        const float form_opacity = grpt->opacity;
        if(!dt_is_valid_maskid(formid))
        {
          dt_print(DT_DEBUG_ALWAYS, "rt_process_forms: form is null");
          continue;
        }
        const int index = rt_get_index_from_formid(p, formid);
        if(index == -1)
        {
          // FIXME: we get this error when user go back in history, so
          // forms are the same but the array has changed
          dt_print(DT_DEBUG_ALWAYS,
                   "rt_process_forms: missing form=%i from array", formid);
          continue;
        }

        // only process current scale
        if(p->rt_forms[index].scale != scale)
        {
          continue;
        }

        // get the spot
        dt_masks_form_t *form = dt_masks_get_from_id_ext(piece->pipe->forms, formid);
        if(form == NULL)
        {
          dt_print(DT_DEBUG_ALWAYS,
                   "rt_process_forms: missing form=%i from masks", formid);
          continue;
        }

        // if the form is outside the roi, we just skip it. a remove
        // shape's fill reaches a little past its mask: its own box counts
        dt_iop_roi_t roi_remove = { 0 };
        if(p->rt_forms[index].algorithm == DT_IOP_RETOUCH_REMOVE
           ? !rt_remove_roi(piece, p, formid, roi_layer, &roi_remove)
           : !rt_masks_form_is_in_roi(self, piece, form, roi_layer, roi_layer))
        {
          continue;
        }

        // get the mask
        float *mask = NULL;
        dt_iop_roi_t roi_mask = { 0 };

        dt_masks_get_mask(self, piece, form, &mask,
                          &roi_mask.width, &roi_mask.height,
                          &roi_mask.x, &roi_mask.y);
        if(mask == NULL)
        {
          dt_print(DT_DEBUG_ALWAYS, "rt_process_forms: error retrieving mask");
          continue;
        }

        float dx = 0.f, dy = 0.f, angle = 0.f;

        // search the delta with the source
        const dt_iop_retouch_algo_type_t algo = p->rt_forms[index].algorithm;
        if(algo != DT_IOP_RETOUCH_BLUR && algo != DT_IOP_RETOUCH_FILL
           && algo != DT_IOP_RETOUCH_REMOVE)
        {
          if(!rt_masks_get_transform_to_destination(self, piece, roi_layer, form, &dx, &dy, &angle,
                                                p->rt_forms[index].distort_mode))
          {
            dt_free_align(mask);
            continue;
          }
        }

        // scale the mask
        cl_mem dev_mask_scaled = NULL;
        float *mask_scaled = NULL;
        dt_iop_roi_t roi_mask_scaled = { 0 };

        err = rt_build_scaled_mask_cl(devid, mask,
                                      &roi_mask,
                                      &mask_scaled,
                                      &dev_mask_scaled,
                                      &roi_mask_scaled,
                                      roi_layer, dx, dy, algo);

        // rotation pivot: mask centroid in roi_mask_scaled-local coords
        // (computed before mask_scaled may be freed below)
        float cx = 0.f, cy = 0.f;
        if(!feqf(angle, 0.0f, 0.01f) && mask_scaled != NULL)
          rt_mask_centroid(mask_scaled, &roi_mask_scaled, &cx, &cy);

        // only heal needs mask scaled
        if(algo != DT_IOP_RETOUCH_HEAL && mask_scaled != NULL)
        {
          dt_free_align(mask_scaled);
          mask_scaled = NULL;
        }

        // we don't need the original mask anymore
        dt_free_align(mask);
        mask = NULL;

        if(mask_scaled == NULL && algo == DT_IOP_RETOUCH_HEAL)
        {
          dt_opencl_release_mem_object(dev_mask_scaled);
          dev_mask_scaled = NULL;
          continue;
        }

        if((err == CL_SUCCESS)
           && (algo == DT_IOP_RETOUCH_REMOVE
               || ((dx != 0
                    || dy != 0
                    || algo == DT_IOP_RETOUCH_BLUR
                    || algo == DT_IOP_RETOUCH_FILL)
                   && ((roi_mask_scaled.width > 2) && (roi_mask_scaled.height > 2)))))
        {
          if(algo == DT_IOP_RETOUCH_CLONE)
          {
            err = _retouch_clone_cl(devid, dev_layer, roi_layer,
                                    dev_mask_scaled, &roi_mask_scaled, dx, dy, angle, cx, cy,
                                    form_opacity, gd);
          }
          else if(algo == DT_IOP_RETOUCH_HEAL)
          {
            err = _retouch_heal_cl(devid, dev_layer, roi_layer,
                                   dev_mask_scaled, mask_scaled, &roi_mask_scaled, dx,
                                   dy, angle, cx, cy, form_opacity, p->max_heal_iter, gd);
          }
          else if(algo == DT_IOP_RETOUCH_BLUR)
          {
            err = _retouch_blur_cl(devid, dev_layer, roi_layer,
                                   dev_mask_scaled, &roi_mask_scaled,
                                   form_opacity,
                                   p->rt_forms[index].blur_type,
                                   p->rt_forms[index].blur_radius, piece, gd);
          }
          else if(algo == DT_IOP_RETOUCH_FILL)
          {
            // add a brightness to the color so it can be fine-adjusted by the user
            dt_aligned_pixel_t fill_color;

            if(p->rt_forms[index].fill_mode == DT_IOP_RETOUCH_FILL_ERASE)
            {
              fill_color[0] = fill_color[1] = fill_color[2] =
                p->rt_forms[index].fill_brightness;
            }
            else
            {
              fill_color[0] =
                p->rt_forms[index].fill_color[0] + p->rt_forms[index].fill_brightness;
              fill_color[1] =
                p->rt_forms[index].fill_color[1] + p->rt_forms[index].fill_brightness;
              fill_color[2] =
                p->rt_forms[index].fill_color[2] + p->rt_forms[index].fill_brightness;
            }

            err = _retouch_fill_cl(devid, dev_layer, roi_layer,
                                   dev_mask_scaled, &roi_mask_scaled, form_opacity,
                                   fill_color, gd);
          }
          else if(algo == DT_IOP_RETOUCH_REMOVE)
          {
            err = _retouch_remove_cl(devid, piece, p, formid, dev_layer, roi_layer,
                                     &roi_remove, gd);
          }
          else
          {
            dt_print(DT_DEBUG_ALWAYS,
                     "rt_process_forms: unknown algorithm %i", algo);
          }

          if(mask_display && dev_mask_scaled)
          {
            err = rt_copy_mask_to_alpha_cl(devid, dev_layer, roi_layer,
                                     dev_mask_scaled, &roi_mask_scaled,
                                     form_opacity,
                                     gd);
          }
        }

        dt_free_align(mask);
        dt_free_align(mask_scaled);
        dt_opencl_release_mem_object(dev_mask_scaled);
      }
    }
  }

  return err;
}

int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  dt_iop_retouch_params_t *p = piece->data;
  dt_iop_retouch_global_data_t *gd = self->global_data;
  dt_iop_retouch_gui_data_t *g = self->gui_data;

  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  const int devid = piece->pipe->devid;

  dt_iop_roi_t roi_retouch = *roi_in;
  dt_iop_roi_t *roi_rt = &roi_retouch;

  retouch_user_data_t usr_data = { 0 };
  dwt_params_cl_t *dwt_p = NULL;

  const gboolean display_wavelet_scale = g && dt_iop_has_focus(self) ? g->display_wavelet_scale : FALSE;

  // we will do all the clone, heal, etc on the input image, this way
  // the source for one algorithm can be the destination from a
  // previous one
  const cl_mem in_retouch = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * roi_rt->width * roi_rt->height);
  if(in_retouch == NULL)
    goto cleanup;

  // copy input image to the new buffer
  {
    const size_t region[2] = { roi_rt->width, roi_rt->height };
    err = dt_opencl_enqueue_copy_image_to_buffer(devid, dev_in, in_retouch, CLIMG_ORIGIN, region, 0);
    if(err != CL_SUCCESS) goto cleanup;
  }

  // user data passed from the decompose routine to the one that process each scale
  usr_data.self = self;
  usr_data.piece = piece;
  usr_data.roi = *roi_rt;
  usr_data.mask_display = FALSE;
  usr_data.suppress_mask = (g
                            && g->suppress_mask
                            && dt_iop_has_focus(self)
                            && (piece->pipe == self->dev->full.pipe));
  usr_data.display_scale = p->curr_scale;

  // init the decompose routine
  dwt_p = dt_dwt_init_cl(devid, in_retouch, roi_rt->width, roi_rt->height, p->num_scales,
                         (!display_wavelet_scale || !dt_pipe_is_full(piece->pipe))
                         ? 0 : p->curr_scale,
                         p->merge_from_scale,
                         &usr_data,
                         roi_in->scale / piece->iscale);
  if(dwt_p == NULL)
  {
    err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    goto cleanup;
  }

  // check if this module should expose mask.
  if(dt_pipe_is_full(piece->pipe)
     && g && g->mask_display
     && dt_iop_has_focus(self)
     && (piece->pipe == self->dev->full.pipe))
  {
    const int kernel = gd->kernel_retouch_clear_alpha;
    err = dt_opencl_enqueue_kernel_2d_args(devid, kernel,
                                           roi_rt->width, roi_rt->height,
                                           CLARG(in_retouch),
                                           CLARG((roi_rt->width)),
                                           CLARG((roi_rt->height)));
    if(err != CL_SUCCESS) goto cleanup;

    piece->pipe->mask_display = DT_DEV_PIXELPIPE_DISPLAY_MASK;
    piece->pipe->bypass_blendif = TRUE;
    usr_data.mask_display = TRUE;
  }

  if(dt_pipe_is_full(piece->pipe))
  {
    // check if the image support this number of scales
    if(dt_iop_has_focus(self))
    {
      const int max_scales = dwt_get_max_scale_cl(dwt_p);
      if(dwt_p->scales > max_scales)
      {
        dt_control_log(_("max scale is %i for this image size"), max_scales);
      }
    }
    // get first scale visible at this zoom level
    if(g) g->first_scale_visible = dt_dwt_first_scale_visible_cl(dwt_p);
  }

  // decompose it
  err = dwt_decompose_cl(dwt_p, rt_process_forms_cl);
  if(err != CL_SUCCESS) goto cleanup;

  dt_aligned_pixel_t levels = { p->preview_levels[0],
                                p->preview_levels[1],
                                p->preview_levels[2] };

  // process auto levels
  if(g && dt_pipe_is_full(piece->pipe))
  {
    dt_iop_gui_enter_critical_section(self);
    if(g->preview_auto_levels == 1 && !DT_IN_GUI_UPDATE())
    {
      g->preview_auto_levels = -1;

      dt_iop_gui_leave_critical_section(self);

      levels[0] = levels[1] = levels[2] = 0;
      err = rt_process_stats_cl(self, piece, devid, in_retouch,
                                roi_rt->width, roi_rt->height, levels);
      if(err != CL_SUCCESS) goto cleanup;

      rt_clamp_minmax(levels, levels);

      for(int i = 0; i < 3; i++) g->preview_levels[i] = levels[i];

      dt_iop_gui_enter_critical_section(self);
      g->preview_auto_levels = 2;
    }
    dt_iop_gui_leave_critical_section(self);
  }

  // if user wants to preview a detail scale adjust levels
  if(dwt_p->return_layer > 0
     && dwt_p->return_layer < dwt_p->scales + 1)
  {
    err = rt_adjust_levels_cl(self, piece, devid, in_retouch,
                              roi_rt->width, roi_rt->height, levels);
    if(err != CL_SUCCESS) goto cleanup;
  }

  // copy alpha channel if needed
  if((piece->pipe->mask_display & DT_DEV_PIXELPIPE_DISPLAY_MASK)
     && g
     && !g->mask_display)
  {
    const int kernel = gd->kernel_retouch_copy_alpha;
    err = dt_opencl_enqueue_kernel_2d_args(devid, kernel, roi_rt->width, roi_rt->height,
                                           CLARG(dev_in),
                                           CLARG(in_retouch),
                                           CLARG((roi_rt->width)),
                                           CLARG((roi_rt->height)));
    if(err != CL_SUCCESS) goto cleanup;
  }

  // return final image
  err = rt_copy_in_to_out_cl(devid, in_retouch, roi_in, dev_out, roi_out, 0, 0, 0.0f, 0.0f, 0.0f,
                             gd->kernel_retouch_copy_buffer_to_image);

cleanup:
  if(dwt_p) dt_dwt_free_cl(dwt_p);

  dt_opencl_release_mem_object(in_retouch);

  return err;
}
#endif

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
