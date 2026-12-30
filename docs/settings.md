# Render settings

Put these keys in the `settings` object of a [render configuration](configuration.md).
Scene values take precedence over settings. Settings take precedence over environment variables.

For a single top-level `field` and `iso` or a simple `--field` and `--iso` request, the
defaults are `"iso"` and `"fullhd"`. The tables show the defaults for legacy batches.

<!-- Generated with PYTHONPATH=src python docs/settings_reference.py > docs/settings.md -->

## Scene defaults and geometry

| JSON key | Default | Environment variable |
| --- | --- | --- |
| `body_center` | `[0.0, 0.0, 0.0]` | `NEK_BODY_CENTER` |
| `body_diameter` | `1.0` | `NEK_BODY_D` |
| `body_object` | `"auto"` | `NEK_OBJECT` |
| `camera_file` | `""` | `PYVISTA_CAMERA_FILE` |
| `camera_zoom` | `1.18` | `PYVISTA_CAMERA_ZOOM` |
| `case_label_override` | `"auto"` | `NEK_CASE_LABEL` |
| `iso_specs_text` | `"u=+-0.01;v=+-0.02;w=+-0.01"` | `NEK_ISO_SPECS` |
| `roi_downstream_d` | `12.0` | `NEK_ROI_DOWNSTREAM_D` |
| `roi_radius_d` | `4.0` | `NEK_ROI_RADIUS_D` |
| `roi_text` | `"auto"` | `NEK_ROI` |
| `roi_upstream_d` | `1.5` | `NEK_ROI_UPSTREAM_D` |
| `scene_subdirs` | `false` | `PYVISTA_SCENE_SUBDIRS` |
| `show_bounds` | `false` | `PYVISTA_SHOW_BOUNDS` |
| `skip_missing_iso` | `false` | `NEK_SKIP_MISSING_ISO` |
| `view_names_text` | `"top,side,front,iso,side_iso_left,side_iso_right"` | `PYVISTA_VIEWS` |

## Image output

| JSON key | Default | Environment variable |
| --- | --- | --- |
| `high_res_subdir_min_height` | `1440` | `PYVISTA_HIGH_RES_SUBDIR_MIN_HEIGHT` |
| `high_res_subdir_min_width` | `2560` | `PYVISTA_HIGH_RES_SUBDIR_MIN_WIDTH` |
| `image_format` | `"png"` | `PYVISTA_IMAGE_FORMAT` |
| `image_quality` | `95` | `PYVISTA_IMAGE_QUALITY` |
| `png_compress_level` | `6` | `PYVISTA_PNG_COMPRESS_LEVEL` |
| `resolution_presets_text` | `"fullhd,2k,4k"` | `PYVISTA_RESOLUTION_PRESETS` |
| `resolution_scale` | `1` | `PYVISTA_RESOLUTION_SCALE` |
| `window_height` | `850` | `PYVISTA_WINDOW_HEIGHT` |
| `window_width` | `1200` | `PYVISTA_WINDOW_WIDTH` |

## Contour extraction

| JSON key | Default | Environment variable |
| --- | --- | --- |
| `contour_compute_gradients` | `false` | `NEK_CONTOUR_COMPUTE_GRADIENTS` |
| `contour_compute_normals` | `true` | `NEK_CONTOUR_COMPUTE_NORMALS` |
| `contour_compute_scalars` | `true` | `NEK_CONTOUR_COMPUTE_SCALARS` |
| `contour_method` | `"contour"` | `NEK_CONTOUR_METHOD` |
| `surface_clean` | `true` | `NEK_SURFACE_CLEAN` |
| `surface_clean_tolerance` | `1e-10` | `NEK_SURFACE_CLEAN_TOLERANCE` |

## Surface smoothing

| JSON key | Default | Environment variable |
| --- | --- | --- |
| `surface_smooth_boundary` | `true` | `NEK_SURFACE_SMOOTH_BOUNDARY` |
| `surface_smooth_edge_angle` | `15.0` | `NEK_SURFACE_SMOOTH_EDGE_ANGLE` |
| `surface_smooth_feature` | `false` | `NEK_SURFACE_SMOOTH_FEATURE` |
| `surface_smooth_feature_angle` | `45.0` | `NEK_SURFACE_SMOOTH_FEATURE_ANGLE` |
| `surface_smooth_iterations` | `0` | `NEK_SURFACE_SMOOTH_ITERATIONS` |
| `surface_smooth_method` | `"laplacian"` | `NEK_SURFACE_SMOOTH_METHOD` |
| `surface_smooth_relaxation` | `0.01` | `NEK_SURFACE_SMOOTH_RELAXATION` |
| `surface_taubin_pass_band` | `0.1` | `NEK_SURFACE_TAUBIN_PASS_BAND` |

## Appearance

| JSON key | Default | Environment variable |
| --- | --- | --- |
| `annotation` | `true` | `NEK_ANNOTATION` |
| `anti_aliasing` | `"msaa"` | `PYVISTA_ANTI_ALIASING` |
| `anti_aliasing_samples` | `8` | `PYVISTA_ANTI_ALIASING_SAMPLES` |
| `background` | `"white"` | `NEK_BACKGROUND` |
| `body_ambient` | `0.4` | `NEK_BODY_AMBIENT` |
| `body_color` | `"#8A8A8A"` | `NEK_BODY_COLOR` |
| `body_diffuse` | `0.7` | `NEK_BODY_DIFFUSE` |
| `body_lighting` | `true` | `NEK_BODY_LIGHTING` |
| `body_specular` | `0.08` | `NEK_BODY_SPECULAR` |
| `body_specular_power` | `16.0` | `NEK_BODY_SPECULAR_POWER` |
| `centerline` | `""` | `NEK_CENTERLINE` |
| `centerline_color` | `"#E04040"` | `NEK_CENTERLINE_COLOR` |
| `centerline_width` | `2.0` | `NEK_CENTERLINE_WIDTH` |
| `depth_peeling` | `false` | `NEK_DEPTH_PEELING` |
| `depth_peels` | `8` | `NEK_DEPTH_PEELS` |
| `environment_texture` | `""` | `NEK_ENVIRONMENT` |
| `iso_ambient` | `0.3` | `NEK_ISO_AMBIENT` |
| `iso_color_override` | `"auto"` | `NEK_ISO_COLOR` |
| `iso_colors_text` | `""` | `NEK_ISO_COLORS` |
| `iso_diffuse` | `0.75` | `NEK_ISO_DIFFUSE` |
| `iso_lighting` | `true` | `NEK_ISO_LIGHTING` |
| `iso_metallic` | `0.4` | `NEK_ISO_METALLIC` |
| `iso_opacities_text` | `""` | `NEK_ISO_OPACITIES` |
| `iso_opacity` | `0.62` | `NEK_ISO_OPACITY` |
| `iso_pbr` | `false` | `NEK_ISO_PBR` |
| `iso_roughness` | `0.35` | `NEK_ISO_ROUGHNESS` |
| `iso_smooth_shading` | `true` | `NEK_ISO_SMOOTH_SHADING` |
| `iso_specular` | `0.22` | `NEK_ISO_SPECULAR` |
| `iso_specular_power` | `24.0` | `NEK_ISO_SPECULAR_POWER` |
| `iso_split_sharp_edges` | `false` | `NEK_ISO_SPLIT_SHARP_EDGES` |
| `light_fill` | `0.4` | `NEK_LIGHT_FILL` |
| `light_key` | `0.95` | `NEK_LIGHT_KEY` |
| `light_rig` | `false` | `NEK_LIGHT_RIG` |
| `light_rim` | `0.75` | `NEK_LIGHT_RIM` |
| `ssao` | `false` | `NEK_SSAO` |

## Gradient averaging

| JSON key | Default | Environment variable |
| --- | --- | --- |
| `gradient_averaging` | `"off"` | `NEK_GRADIENT_AVERAGE` |
| `gradient_margin` | `1.0` | `NEK_GRADIENT_AVERAGE_MARGIN` |
| `gradient_tolerance` | `1e-05` | `NEK_GRADIENT_AVERAGE_TOLERANCE` |
