# GPU Renderer Log

## 2026-12-25

* **Update** (uncommitted): Rain and snow have a direction, as seen, and no longer lean with the wind ([decisions](decisions.md)). Tests: `test_weather_motion.py`, `test_precipitation.py`, `test_weather_gpu.py`, `test_video_gpu.py`.
* **Creation** (uncommitted): A moon and stars fixed in the sky for the normal look ([decisions](decisions.md)). Off, 21 frames are pixel-identical to before: Jackson Hole, and a test scene with and without water, weather and each vibe. Tests: `test_night_sky.py`, `test_look_settings.py`, `test_uniform_block.py`.

## 2026-12-24

* **Update** (uncommitted): Clouds, weather haze and a vibe's haze and horizon glow cover the sky, sun and moon in water ([decisions](decisions.md)). Seattle over the Sound, 3200x1800, vaporwave, ripples moving, fast mirror, ms a frame before and after: 17.0 and 17.2 with a clear sky, 18.3 and 21.0 with clouds. Frames without water in Seattle and New York are pixel-identical to before, and so are New York's with water and neither weather nor a vibe. Tests: `test_water_gpu.py`, `test_uniform_block.py`.
* **Update** (uncommitted): The water's calm and rough patches drift at a speed of their own ([decisions](decisions.md)), and ripples too long for their loop no longer stand still. Tests: `test_water_waves.py`, `test_water_frame.py`, `test_studio_app.py`.
* **Update** (uncommitted): Fixed lights in a compute pass, a flipped water mirror, and no dark patch in the fast one ([decisions](decisions.md)); `water.is_fast` is gone. Seattle in the Studio window at 3200x1800, everything moving and the camera turning: 32 fps from the air and 27 at the shore before, 55 and 55 with the lighter picture and the fast mirror. Full screen (3456x2160), High, flipped: 56 and 49. Exports are pixel-identical to before in New York, Seattle, Chicago and San Bernardino. Tests: `test_fixed_lights.py`, `test_water_gpu.py`, `test_water_frame.py`, `test_uniform_block.py`.
* **Update** (uncommitted): A second, faster way to draw buildings in water, `water.is_fast` ([decisions](decisions.md)). New York with ripples moving and a still camera, median ms a frame dry, full and fast: 3200x1800 35, 83 and 63 from the air, 50, 88 and 63 from the shore; 1600x900 20, 34 and 34, and 25, 36 and 31. The full method is pixel-identical to before in 24 frames, and so are frames without water in New York, Seattle, Chicago and San Bernardino. Tests: `test_water_gpu.py`, `test_water_frame.py`.
* **Creation** (uncommitted): Water ripples and reflects ([decisions](decisions.md)). Off, the place configs are pixel-identical to before, with and without vibes. New York, ms a frame without and with water, still camera: 1600x900 19 and 26 (from the shore 26 and 37), 3200x1800 53 and 100 (73 and 125), 8K 562 and 1,051. Tests: `test_water_gpu.py`, `test_water_waves.py`, `test_water_frame.py`, `test_water_lamps.py`, `test_light_table.py`, `test_look_settings.py`, `test_uniform_block.py`.
* **Creation** (uncommitted): Rain, snow, clouds and lightning ([decisions](decisions.md)). Off, 112 frames across the 8 place configs, with and without vibes, are pixel-identical to before. Tests: `test_weather_gpu.py`, `test_precipitation.py`, `test_sky_glow.py`, `test_storm.py`, `test_weather_motion.py`, `test_look_settings.py`.
* **Update** (uncommitted): The normal look and the vibes share one composite, and every setting a vibe doesn't replace now acts in it ([decisions](decisions.md)). Without a vibe, 6 frames in each of the 8 place configs match the ones from before, except one pixel in Seattle, off by 1 of 255 (rounding). Tests: `test_look_settings.py`, `test_uniform_block.py`, `test_city_gpu.py`.
* **Fix** (uncommitted): In a vibe, sky > Stars also scaled the glow of lights in front of the sky, and roofs took the walls' color with reflectance and side shading at 0. Star count at 0 raised an error when the sky was in view. Tests: `test_city_gpu.py`, `test_city_buffers.py`.
* **Creation** (uncommitted): Building outlines and side shading, in the plain look (`[relief]`) and in each vibe ([decisions](decisions.md)). At 0, frames of Rochester and New York are pixel-identical to before. Tests: `test_city_gpu.py`, `test_city_buffers.py`.
* **Fix** (uncommitted): Vibe haze was too thin and too close to the walls' color to see ([decisions](decisions.md)).
* **Creation** (uncommitted): Windows light their walls (`[windows] wall_glow`, `wall_glow_reach_m`), and haze and the sun or moon affect each other (`disc_share`) ([decisions](decisions.md)). With both at 0, 12 frames of Rochester and New York are pixel-identical to before. Tests: `test_window_glow.py`, `test_city_gpu.py`, `test_vibe_uniforms.py`.
* **Creation** (uncommitted): The moon shows its seas, from `assets/images/moon_map.png` ([decisions](decisions.md)). At `moon.surface` 0 night frames differ from before by at most 1 of 255, in under 60 pixels; day frames are identical. Tests: `test_moon_map.py`, `test_city_gpu.py`.
* **Creation** (uncommitted): Vibes draw a moon at night, lit by its phase ([decisions](decisions.md)). `gpu/vibes.py` is now `gpu/vibe_uniforms.py`. Vaporwave by day, Cyberpunk with its moon hidden and no vibe are pixel-identical to before in two Rochester views. Tests: `test_vibe_uniforms.py`, `test_city_gpu.py`.
* **Fix** (uncommitted): Seattle ran at 3 fps. Pool boxes were sized by the steepest slope on the whole terrain, and one bad elevation pixel made that 220 ([data](../data/log.md)), so each of 272,700 boxes was up to 24 km tall. They now use the steepest slope within 250 m of the light, share corners through an index buffer, and are depth-tested. Still frame at 3200x1800: 296 to 17 ms. Still frames of Rochester and San Bernardino are pixel-identical; Seattle changes by 2 of 255 at most, from the repaired ground, and frames with driving cars by 1 (2 in Seattle). Tests: `test_light_table.py`, `test_terrain.py`.
* **Update** (uncommitted): `light_table.evaluate` runs big tables in parallel: 46 to 16 ms for Seattle's 311,196 lights, same records. Moving the camera there: 76 to 40 ms a frame.

## 2026-12-23

* **Update** (uncommitted): `city_cyberpunk.wgsl` is now `city_neon.wgsl` and draws either vibe from its `NeonConfig`. New: sun opacity, and neon windows ([decisions](decisions.md)). Tests: `test_city_gpu.py`, `test_vibes.py`.
* **Creation** (uncommitted): Buildings with a mesh (`gpu/mesh_buffers.py`, `CityGeometry.building_keys`). Rochester with 744,513 more triangles: same frame times (about 22 ms still, 100 to 110 ms with a light re-evaluation, 1600x900), geometry rebuild 3.5 s. Skyline off, and off again after being on, is pixel-identical. Tests: `test_city_buffers.py`.
* **Update** (uncommitted): The cyberpunk composite reads its colors, sun, sky and haze from `[cyberpunk]`, and gained hue, saturation, contrast and brightness. Its sky and sun ramps went from five colors to three.
* **Creation** (uncommitted): Cyberpunk composite ([decisions](decisions.md)). Off, both cities' config views are pixel-identical to before. Tests: `test_city_gpu.py`, `test_cyberpunk.py`.
* **Fix** (uncommitted): The horizon glow band drew a quarter of the way down the image whenever the horizon was out of view: `compute_horizon_y` had a `height // 4` fallback. It now returns the real row, off the image if need be, and stars are drawn only when there is sky. Tests: `test_render_utils.py`, `test_city_buffers.py`.
* **Update** (uncommitted): Physical pool records carry the road direction times the stretch in `b.xy`, and decal boxes turn with the road. San Bernardino's terrain view at 1280x720, old look to new (24,405 more lights): 113 to 110 ms moving, 19 to 22 ms still.
* **Fix** (uncommitted): Moving headlights blinked: `sprites.wgsl` hid a lamp by the one depth sample at its pixel, whose center can lie on the road in front of it. A light is now hidden only when all four pixel centers around it are nearer. San Bernardino, 1600x900, cameras 200 to 600 m from traffic: brightness jumps over 25% fell from 6 to 11 per car per second to 0.33 or less. Applies to every light, in stills and `tune` too. Tests: `test_city_gpu.py`.
* **Creation** (uncommitted): Moving cars (`gpu/car_renderer.py`, `gpu/car_buffers.py`, `city_cars.wgsl`, `CityView.draw(car_travel=...)`; [decisions](decisions.md)). San Bernardino's terrain view, 59,768 cars: no measurable cost at 1280x720 (19 to 21 ms parked, 19 to 20 driving) or 3840x2160 (49 parked, 47 driving). Tests: `test_car_renderer.py` compares every record with numpy, on hills and a bridge.
* **Creation** (uncommitted): Lights shimmer live (`gpu/haze_buffers.py`, `city_haze.wgsl`, `CityView.draw(shimmer_time=...)`; [decisions](decisions.md)). Off, San Bernardino's terrain view is pixel-identical to before at 1280x720 and 3840x2160. On, it adds 0.2 ms at 720p and 1.8 ms at 4K. Tests: `test_haze_buffers.py`, `test_city_gpu.py`.
* **Update** (uncommitted): Lights stay on the GPU between frames (`CityRenderer.set_lights`) instead of uploading every frame. San Bernardino's terrain view, still camera, pixel-identical: 22.9 to 11.2 ms at 1280x720, 60.5 to 27.0 ms at 3840x2160 (medians). Tests: `test_city_gpu.py`.

## 2026-12-22

* **Fix** (uncommitted): Two faults in roof light with terrain on. A pool on a roof lower than the ground at the pole ran past its decal box and ended in a line, and deck lights lit roofs far below them ([decisions](../lighting-model/decisions.md)). Tests: `test_city_gpu.py`.
* **Creation** (uncommitted): Buildings catch light from nearby pools, `[buildings] reflectance` ([decisions](decisions.md)). At 0, 16 views of both cities (terrain on and off, 1600x900 and 7680x4320) are pixel-identical to before. At 0.4, a 7680x4320 config view takes 152 ms against 131 (San Bernardino, terrain on), 125 against 112 (terrain off), 154 against 144 and 114 against 110 (Rochester). Tests: `test_city_gpu.py`, with a GPU/CPU comparison of a lit wall and roof.
* **Update** (uncommitted): Walls of bridges and approaches catch 40% of nearby pools, fading with height ([decisions](decisions.md)). In eight terrain views of both cities (1600x900 and 7680x4320) only wall pixels changed; terrain-off 7680x4320 exports are pixel-identical. Frame time didn't measurably change (San Bernardino config view at 7680x4320: 141 ms before, 146 ms after). Tests: `test_city_gpu.py`, `test_deck_buffers.py`.
* **Creation** (uncommitted): Bridge and overpass heights with `[terrain]` on: `scene/bridge_decks.py`, `gpu/deck_buffers.py`, `city_decks.wgsl`; lights, cars and pools on decks (`LightTable.road`/`lift`, `CITY_POOL_FLOATS`).

  | | San Bernardino | Rochester |
  | --- | --- | --- |
  | Bridge spans | 888 | 628 |
  | Roads raised somewhere | 1,179 | 1,050 |
  | Bridge height above ground, median / 95% / max | 4.7 / 7.6 / 24.3 m | 5.5 / 11.8 / 53.2 m |
  | Crossings, all at 6.5 m or more | 791 | 553 |
  | Largest step where roads join | 0.006 m | 0.0 m |

  Rochester's highest are Avenue E (53 m) and NY 104 (47 m) over the Genesee gorge. Frame time didn't measurably change (San Bernardino config view: 7680x4320 141 ms before, 135 to 146 ms after, readback included). `CityView` takes 1 to 2 s longer to build. Terrain-off 7680x4320 exports of both cities are pixel-identical to before. Tests: `test_bridge_decks.py`, `test_deck_buffers.py`, `test_light_table.py`, `test_city_buffers.py`, `test_city_gpu.py`.
* **Fix** (uncommitted): The bridge height solver never returned on steep ground ([decisions](decisions.md)). Now, with every height finite and every crossing at 6.5 m or more:

  | Vertical exaggeration | San Bernardino: solve, highest deck | Rochester: solve, highest deck |
  | --- | --- | --- |
  | 1x | 0.33 s, 24.3 m | 0.26 s, 53.2 m |
  | 1.5x | 0.33 s, 35.5 m | 0.29 s, 79.8 m |
  | 2x | 0.33 s, 48.6 m | 0.28 s, 107.4 m |
  | 3x | 0.35 s, 74.9 m | 0.29 s, 164.2 m |
  | 5x | 0.39 s, 127.5 m | 0.28 s, 278.0 m |

* **Fix** (uncommitted): Reversed depth in the city renderer, so low far lights no longer flicker with a small near plane. San Bernardino with terrain, 1600x900, camera moved 5 cm at a time (10 moves). "Wrong" is against the new renderer at near = 100 m:

  | View, near plane | Lights that flip per move, before | after | Wrong per frame, before | after |
  | --- | --- | --- | --- | --- |
  | 100 m over the mountain, 1 m | 722 | 62 | 11,489 | 1 |
  | 100 m over the mountain, 100 m | 89 | 61 | 273 | 0 |
  | 3 km from the target, 1 m | 67 | 37 | 1,169 | 0.5 |
  | 3 km from the target, 100 m | 42 | 37 | 46 | 0 |

  The flips left are the one-sample occlusion test ([future work](future-work.md)), the same at both near planes. Terrain off, config view at 3840x2160: 0.05% of San Bernardino's pixels and 0.77% of Rochester's differ by more than 2 levels (0.03% and 0.08% by more than 10), all from the old depth's error ([decisions](decisions.md)). `tune` renders are pixel-identical. Tests: `test_city_frame.py`, `test_city_gpu.py`.
* **Creation** (uncommitted): `scene_config_SanBernardino_Terrain.toml`, rendered with `render --gpu` at 1920x1080 and 7680x4320: at 7,483 ft the city fills the middle of the frame and the ridge in front of the old camera no longer hides the near streets.
* **Update** (uncommitted): `Terrain.is_flat`; `Terrain.get_heights` converts to float64 after indexing, so a small query no longer copies the whole grid.
* **Creation** (uncommitted): `reference_width` on `light_table.evaluate`, `CityView.draw` and `pack_city_frame`, for Studio's "Match export brightness". Sprites are sized as a frame that wide draws them, then each core and glow is redrawn for this frame with the same share of the frame's light (`_match_reference_frame`, `_get_glow_light`); the horizon glow band keeps its share of the frame height. Unset (the default, and always for `render_image`) nothing changes: export, `render --gpu` and the live view with the toggle off are pixel-identical to before (Rochester, 7680x4320 and 1600x900). Set, a light re-evaluation takes about 53 ms instead of 39 ms (Rochester, 259k lights), so orbiting with the toggle on is slower.
* **Update** (uncommitted): Windows as wide as their pitch (`pitch_fill`) reach the shader through the window table's width; no WGSL change. New test in `test_window_buffers.py`: `point_emission` and `area_emission` cover the same stretches of wall as the CPU's window grid at `pitch_fill` 0, 0.85 and 1.
* **Investigation**: Checked the live/export gap against the code. Mean linear HDR light per pixel (pools + windows + lights targets, config camera):

  | City, look | Export 7680x4320 | 1600x900, off | 1600x900, on |
  | --- | --- | --- | --- |
  | Rochester, `night.toml` | 0.004542 | 0.015959 (3.51x) | 0.004498 (0.990x) |
  | San Bernardino, `night_v2.toml` | 0.001006 | 0.008284 (8.23x) | 0.001008 (1.001x) |

  Finished 8-bit image mean against the export: Rochester 1.85x off, 1.04x on; San Bernardino 1.78x off, 1.03x on. At 3200x1800 (a Retina window) the image is 1.20x / 1.21x off and 1.02x on. What makes up the gap is in [decisions](decisions.md).

## 2026-11-29

* **Creation** (uncommitted): Terrain. The ground is a 2048² terrain grid (`city_terrain.wgsl`, one triangle strip per row from an r32float height texture) painted per pixel from a top-down zone color map (rendered once, rgba8 sRGB, ≤ 8192², about 5.6 m texels for San Bernardino) and road segments found through a 128 m cell grid. The flat ground-layer, road-ribbon and depth-plane pipelines and `city_ground.wgsl` are gone. Pool decals are front-face boxes lit only where albedo alpha says ground. Walls/roofs stand on each building's lowest ground (wall record `centroid.z` = base). `LightTable.ground_z`/`ground_slope`, `set_light_ground`; frame glow bound from the nearest building (`get_nearest_building_m`). `CityView` and `build_city_geometry` take a `Terrain`. Terrain off renders like before (config view: 0.05% of pixels differ by more than 10); terrain adds about 2 ms per 1600x900 frame (7.6 to 9.6 ms).
* **Update** (uncommitted): Windows read the `WindowTable` from two storage buffers (`gpu/window_buffers.py`, bindings 2 and 3); wall records carry the building index; frame uniforms keep only window globals (76 floats). `CityView.refresh_windows()`. Tests: `test_window_hash.py` (WGSL hash equals numpy), `test_window_buffers.py` (shader windows equal CPU draws).

## 2026-10-21

* **Investigation**: Found the live/export brightness gap from 1 px light-core floors; recorded as an open decision.
* **Investigation**: Listed the GPU-vs-May-CPU look gaps while tuning `looks/night_v2.toml`.

## 2026-10-18

* **Creation** (uncommitted): City renderer: `city_buffers`, `city_frame`, `city_renderer`, `city_view`, `city_*.wgsl` and shared `pool_falloff.wgsl`.
* **Creation** (uncommitted): `LightTable` with vectorized re-evaluation (about 40 ms for 260k lights).
* **Creation** (uncommitted): `render --gpu` export.
* **Update** (uncommitted): Glow culling by glow-square overlap (also in CPU `light_pass`).
* **Update** (uncommitted): `window_glow_px` replaced by `window_glow_m`.
* **Creation** (`ff2d267`): First GPU code for the `tune` scene: `renderer.py`, `gpu_scene.py`, shaders, `test_gpu_parity.py`. Shared CPU helpers extracted so CPU and GPU call the same code.
