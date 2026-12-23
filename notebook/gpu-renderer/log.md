# GPU Renderer Log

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
