# GPU Renderer Log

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
