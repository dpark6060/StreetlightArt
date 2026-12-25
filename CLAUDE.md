# CLAUDE.md

## Product

Renders an aerial night view of San Bernardino, CA using OpenStreetMap road data, a 3D perspective camera, a linear-HDR light/atmosphere pipeline, and a flat-map warp preview. Personal art project targeting large-format print.

**What it does:**

1. **`verify`** — Downloads road, land use, and building data from OSM via `osmnx` for a bounding box (default: San Bernardino area, `scene_config.toml [bounds]`). Caches raw data as `.gpkg` files in `cache/`. Classifies roads by OSM `highway` tag into 7 `RoadType` categories (`motorway_link`/`trunk_link` → `HIGHWAY_RAMP`) and drops osmnx's reverse-duplicate edges of two-way streets. OSM `ref` is kept in the roads gpkg (it feeds `RoadSegment.road_key`). Saves a matplotlib verification plot to `output/verify.png`.
2. **`preview`** — Builds a fully populated `Scene` (roads, zones, streetlights, cars, commercial lights, and lit-window buildings; ENU meters via the origin's UTM zone; spatial index at 500m cell size). Generates a flat top-down road map (`PIL.Image`, cached as `cache/flat_map_*.png`). Runs a pygame event loop at 1280x720 where each frame raycasts every screen pixel through the camera to the z=0 ground plane and samples the flat map, then optionally applies heat-haze distortion. WASD/QE/arrows/mouse-drag for camera control. P for screenshot, R for reset, C to save the current camera position back to the TOML config, ESC to quit. `--no-lights` skips light rendering for a faster preview.
3. **`render`** — Builds the same fully populated Scene, but renders via `PillowBackend` at a configurable quality preset (low=1920x1080, medium=3840x2160, high=7680x4320, overridable with `--width`/`--height`). Runs the full linear-HDR pass pipeline (ground, roads, buildings, illumination, lights, atmosphere, compositor) with progress reporting per pass. Saves PNG or TIFF to `output/render.png` (`--format`, `--no-lights` to skip illumination/light passes, `--no-scene-cache` to force a scene rebuild, `--gpu` for the GPU renderer, see 9).
4. **`animate`** — Animates Kolmogorov heat-haze distortion over a previously rendered still image (`output/render.png` by default). Two modes: an interactive pygame window (default, press P to save a frame, ESC to quit), or `--record FILE` which renders frames offline through `imageio`/ffmpeg to an MP4 at a chosen quality/resolution, optionally with `--seamless` looping via a crossfade tail. Requires `[heat_haze] enabled = true` in the config; the depth map used for haze distortion is rebuilt from the config camera at the target resolution, on the terrain when `[terrain]` is on (`--cache-dir` says where its elevation tiles are).
5. **`devmode`** — Alias that opens the tabbed `ui` directly on its Devmode tab (`run_ui(..., initial_tab="Devmode")`). Keeps `--cache-dir`; the old `--real-tiles` flag is gone (the tab has a synthetic/real toggle). The standalone `cmd_devmode` event loop and hand-written control panel were removed in the Fable UI rework — the Devmode tab now owns scene rendering and panel construction.
6. **`ui`** — Launches the tabbed pygame + pygame-gui window (`ui/app.py`, `run_ui`) that wraps every command as a tab (Verify, Preview, Render, Animate, Devmode) behind a shared config bar. `--tab` picks the tab to open on launch (default `Verify`); `--cache-dir` sets the OSM cache directory. Tabs run work off the main thread via `ui/jobs.py` (`JobRunner`) and share an `AppState` (`ui/app_state.py`) holding the working `SceneConfig`, its path, and the cache dir.

7. **`tune`** — Opens a separate real-time GPU window (`gpu/tune_app.py`, wgpu on Metal + rendercanvas/glfw + imgui) with a human-scale scene: an E-W road, a small shop with lit windows/sign/storefronts, a 4.7 m car, a 1.75 m person, and 4 poles at the selected fixture's sampled spacing. Panel tabs: Road / Commercial (streetlight pools, parking — picking one mounts it on the poles — head/taillights), Building (window globals and the shop's resolved window style via the `gpu/ui` inspector, then signs, storefronts), Scene (illumination brightness, knee, grade, glow shape). Drag orbits, shift+drag pans, scroll zooms, R resets. Save writes via `config_writer`. The light math is a WGSL port of the CPU passes; `tests/test_gpu_parity.py` renders on the GPU and compares against the numpy functions (skipped without a wgpu adapter).

8. **`studio`** — GPU Studio (`gpu/studio_app.py`): the whole city rendered live on the GPU, starting at the config camera (`OrbitCamera.from_camera`; drag orbits, shift+drag pans, scroll zooms, limits 2× near to far/2, no reset key, view is never saved to TOML; over terrain `OrbitCamera.set_terrain` puts the pivot on the ground at the view center, pans follow the ground, and the eye stays 6 ft above it, with the near plane moved in while it is low), with every setting in a main menu bar (Adobe-style): File (Save, Save As via a native non-blocking dialog `gpu/ui/save_dialog.py`, Export, Export Video), Edit (Undo: last 10 changes, one change = one press-to-release gesture, whole-config snapshots restored in place, `gpu/ui/history.py`), one menu per settings category (Streetlights > road class > All pools / Unlit share / Pool N, Commercial, Cars, Buildings incl. Windows, Ground incl. Terrain, Scene), View (view quality, Match export brightness, Shimmer, Moving cars, Vibe panels, and a Camera panel with editable coordinates, altitude, heading, tilt, fov), Window (close all panels), and a status bar along the bottom. File and Edit items have shortcuts shown beside them (Cmd+S Save, Cmd+Shift+S Save As, Cmd+E Export, Cmd+Z Undo; Ctrl off macOS): each is a `MenuAction` in `gpu/ui/shortcuts.py`, so the keys share the item's enabled state, and a chord an active text field uses (Cmd+Z) stays with the field. Each item opens a floating settings panel; several can be open and they dock together (ImGui docking). Each panel has a Revert button that copies its own fields back from a config copy taken when the panel opened (`PanelEntry.revert`); a Revert is one undoable change. Catalog: `gpu/studio_menus.py`; most panels are hand-written sections (`gpu/studio_spec.py`: every field has a control, range, tooltip, and a work tag); window panels are drawn by the generic `gpu/ui` inspector from `ui(...)` metadata on the schema fields. Edits re-render immediately; light value edits re-evaluate the `LightTable` (~40 ms); window style edits re-evaluate the `WindowTable` (~50 ms); spacing/weights/density/palettes re-place lights in the background (~3 s); baked colors rebuild GPU geometry in the background. Streetlight classes have an "All pools" section that writes only the edited field to every pool. Placement/geometry jobs are debounced 0.35 s and run one at a time. A Low/High "View quality" combo picks point-sampled vs area-integrated windows. View > Match export brightness (off by default; session only, not saved, not an undo step) passes the export width to `CityView.draw` as `reference_width`, so light cores, glows and the horizon glow band add the share of the frame's light they have in the export; off, the live view is brighter than the export because of the 1 px core floor. Export and `render --gpu` never set it. View > Shimmer (off by default; session only) runs the live light shimmer; Scene > Shimmer panels edit `[heat_haze]`. View > Moving cars (off by default; session only) drives the cars; Cars > Traffic has Density, Speed and Gaps panels per road class. Save goes through `write_config`; Export renders the current orbit view at the `--quality` preset (default `high`, always High view quality) to `output/<region>_studio_<timestamp>.png`. Camera moves re-run the light eval (~20 fps dragging); the ground disc stays baked for the config camera.

9. **`render --gpu`** — the same GPU city renderer as a CLI export from the config camera (8K Rochester ≈ 11 s including scene load). Rejects `--no-lights`. With `[terrain] enabled`, `render` without `--gpu` exits (the CPU renderer is always flat).

**Key constraints:**

- Camera defaults: position at 34.23°N 117.31°W at 5186ft, target at 34.11°N 117.30°W at 1000ft, 60° FOV, near=100m, far=60000m
- Coordinate system is ENU (East-North-Up) in meters, origin at camera/target midpoint
- UTM zone is derived from the coordinate origin longitude/latitude (`get_utm_epsg` in `camera/coordinates.py`), so any city projects correctly; the zone EPSG is exposed as `CoordinateTransformer.utm_epsg`
- Road classification drops footways, cycleways, paths, pedestrian, tracks, steps, bridleway
- Flat map capped at 8000px in either dimension; resolution auto-scales coarser if exceeded
- Zones, streetlights, cars, commercial lights, atmosphere, and heat haze are all implemented (not stubs); houses render as extruded building geometry with lit windows (`models/building.py`, `placement/building_builder.py`, `rendering/building_pass.py`) rather than point lights, with a single-row window fallback for one-story heights; `zone_builder.py` builds residential/commercial/dark zones from OSM land use + building footprints, `RoadSegment.fixture_profile` drives streetlight sampling
- Streetlight fixture picks are per road, not per segment: `place_streetlights` shares one `FixturePool.pick()` per `(road_type, road_key)`, where `road_key` is the first OSM `ref` route (split on `;`), else `name`, else None (`scene_builder._road_keys`). Unkeyed segments (most ramps) still pick individually
- Streetlight pools are centered on the road (`BeamIllumination.offset`, up to 4 m from the pole) and stretched along it by the profile's `road_stretch` (`direction`, `stretch`; equal light, 1 = round). Profiles with `at_intersections` go through `_place_lights_by_block`: roads joined with `build_car_roads`, one round pool per crossing times `intersection_boost`, blocks divided evenly. A streetlight with no direction is an intersection pole. The shape math is `get_beam_distance` (`illumination_pass.py`) and `beam_distance` (`pool_falloff.wgsl`)
- Wall lights: `commercial_placer.place_wall_lights` rings low commercial buildings (`zone_class` commercial, height and area limits in `[lights.commercial] wall_light_*`) with evenly spaced lamps; color, brightness, height and spacing are picked once per building
- Parking lots: with `[lights.commercial] parking_by_property` (on in `looks/night_v2.toml`) `data/properties.py` splits commercial zones into `CommercialZone.properties` by road and nearest building, and `placement/parking_placer.py` gives most of them a lot beside the building plus a dark/yard/driveway mix for the rest. Off: `place_parking_grid` over `parking_areas`. Driveways and parking aisles come from `osm_loader.load_service_roads` (own `service_roads_*.gpkg`); nothing draws them
- Synthetic houses line the local roads at `zones.house.setback` (`data/house_lots.py`), never closer than 5 m to a road's edge; a zone without local roads gets the grid
- `compute_horizon_y` can return a row off the image (negative when looking down); don't clamp it, the glow band and stars rely on it
- One-way handling: `RoadSegment.oneway`; cars obey it and drive on the right; one-way highway carriageways and ramps light only the right (outer) edge. A dedupe pass drops poles within 0.6 × road width of an already-placed pole
- Built scenes are cached on disk (`scene/scene_cache.py`), keyed on seed, region, bounds, origin, `[lights]`, `[zones]`, `[buildings]`, and the OSM gpkg signatures (not `[windows]`, `[terrain]`, `buildings.reflectance` or car speeds). Bump `SCENE_CACHE_VERSION` when placement logic changes output for the same inputs
- Terrain (GPU only, `[terrain]`, a place key): the Scene stays flat (placed heights are above the ground); the GPU stands it on a `Terrain` (`models/terrain.py`, heights in m above sea level on a 2048² grid over camera ± far, interpolated on the same triangles the GPU draws). `scene_loader.load_terrain` returns flat ground when off, else elevation from public Terrarium tiles (`data/elevation_loader.py`, cached under `<cache>/terrain/`) × vertical exaggeration. The terrain shader (`gpu/shaders/city_terrain.wgsl`) draws the grid and paints each pixel from a top-down zone color map plus road segments found through a cell grid, so roads on the ground are never separate geometry (no z-fighting). Albedo alpha 1 marks ground; pool decals are front-face boxes around each pool lit only on ground pixels. Buildings stand on the lowest ground under their footprint (walls sink 1 m); `LightTable.ground_z` lifts lights. The animate heat-haze depth and Studio's orbit pivot trace the same `Terrain` (`rendering/terrain_raycast.py`). The CPU renderer, preview and devmode stay flat; tunnels are painted on the surface
- Bridges (GPU, only with `[terrain]` on; terrain off paints them like any road): `osm_loader.load_bridges` reads unmerged `bridge`/`layer` pieces into their own `bridges_*.gpkg` (rebuilt offline from the saved osmnx response; the roads gpkg is untouched), `data/bridge_spans.py` matches them to each road's points as `RoadSegment.bridge_spans`. `scene/bridge_decks.py` solves heights: straight between abutments, 6.5 m over whatever is crossed, stacked by layer, ≤ 6% extra climb, which also lifts the roads leading up to a bridge. `gpu/deck_buffers.py` draws raised roads as decks. Streetlights and cars carry their road's index (`LightTag.road`, `CarLightPair.road`) so `LightTable` stands them on the deck. Deck tops write albedo alpha 1 + raised share (1.5 to 3.5 m up), which keeps pools on the surface their light stands on. Scenes without decks use the original decal shader entry point, so flat exports stay pixel-identical
- Buildings catch light (`[buildings] reflectance`, 0 to 1, default 0.4) from streetlight, parking and headlight pools: walls facing a light, roofs under one. Same math in `rendering/building_light.py` (CPU) and `building_match` in `city_decals.wgsl` (GPU); `tests/test_city_gpu.py` compares them. At 0 both renderers take the old code path and give the old image exactly: the GPU picks its decal pipeline by it (`CityRenderer._get_decal_pipeline`), and buildings write albedo alpha 3 (roof) or 8 + facing angle (wall) only above 0. Above 0 the CPU also stops ground pools from showing through buildings. Devmode and `tune` don't light buildings
- City renderer depth is reversed (1 at the near plane, 0 at the far plane, cleared to 0, compare `greater`; `city_frame.get_reversed_view_projection`, `SKY_DEPTH` in `city_common.wgsl`). `tune` keeps standard depth; the shared `sprites.wgsl` compares through `is_behind`, which each renderer's common WGSL file defines
- Windows: each `Building` has a `zone_class` (residential/commercial: specific OSM kind, else residential-zone membership); its window style is the `[windows.styles.<name>]` entry with that `base` and the highest `min_height_m` at or below its height (styles are config, adding one needs no code). `rendering/window_table.py` evaluates the config into a `WindowTable` (per building: picked floor height, window size, pitch, margins, color slice; per floor: Kelvin and lit probability, commercial floors grouped into runs). The CPU pass and the WGSL wall shader both read it and make only per-window draws from one PCG hash (`rendering/window_hash.py` is the numpy port), so they light the same windows. A style's `pitch_fill` (default `[0, 0]`, off) makes windows at least that share of the picked pitch wide, up to a continuous band at 1; the wider of it and `width_m` wins. Ranges are `FloatRange`/`KelvinRange`, TOML `[lo, hi]`; `window_*` keys left in `[buildings]` fail to load
- Configs are layered (`config/layers.py`): a place file sets `look = "looks/night.toml"`; load merges DEFAULTS ← look ← place, and `split_for_save` routes saved values back to the file they came from
- Light glows are culled when their glow square misses the frame (not by center), in both the CPU `light_pass` and GPU sprites
- Export lighting is a linear-HDR pipeline: light contributions accumulate unclamped in a float32 linear buffer (`PillowBackend._light`), and a single compositor pass at the end applies exposure, ACES tone mapping, and sRGB encoding — intermediate passes never clamp
- Atmosphere includes airlight/extinction: the same `falloff_distance` extinction coefficient that dims lights with range also drives a depth-based airlight veil in `atmosphere_pass.py`
- Streetlight ground pools can be "physical" (derived from pole height + `beam_angle_deg`, when both are set) or a legacy authored two-zone cone (inner flat zone + falloff curve), selected per-fixture in `illumination_pass.py`
- Live shimmer (GPU, Studio only): `CityView.draw(shimmer_time=...)` shifts each light sprite by the `[heat_haze]` noise at its pixel, scaled by its distance (`gpu/haze_buffers.py`, `light_shimmer` in `city_haze.wgsl`; `tune`'s `common.wgsl` has a stub that returns 0). Without a time, frames are pixel-identical to a still
- Traffic: `scene/car_roads.py` joins road pieces of one class, `road_key` and one-way flag into whole roads (`CarRoads`); `car_placer.py` fills two lanes per road with Cowan M3 gaps from `[lights.cars]` `density_/min_gap_/platoon_<class>` and returns `(lights, pairs, Traffic)`. Old `density_*_min/_max` spacings convert to cars per km per file in `layers.read_toml`. A car shows head- or taillights by its own angle to the camera (`models/car.get_facing`, stills too)
- Moving cars (GPU, Studio only): `CityView.draw(car_travel=...)` takes meters driven per traffic class (`scene/traffic.TRAFFIC_CLASSES`). A compute pass (`gpu/car_renderer.py`, `city_cars.wgsl`) finds every car's place, keeps those in view and writes them as sprites and pools drawn with `draw_indirect`; the light table then draws without cars. `scene/traffic.get_car_poses` is the numpy reference, compared in `tests/test_car_renderer.py`. None = cars stand where they were placed, as in exports
- Faster while moving (Studio only, View menu, session only, off by default): `gpu/live_picture.MovingQuality` says what is left out while `ChangeWatch` sees movement: a 0.75 scale picture that `LivePicture` enlarges and sharpens (with `reference_width` at the window's width, so it stays as bright), another water mirror, and `CityView.draw(lights_on_gpu=True)`. With or without it, `StudioApp._draw_city` draws only when its `shown` tuple changed: anything new that changes the picture must be in that tuple or raise `_revision`
- Lights on the GPU (`gpu/fixed_lights.py`, `city_fixed_lights.wgsl`): a compute pass does the camera's part of `light_table.evaluate` for every light that isn't a car's; parked cars stay in numpy. `evaluate` is the reference (`tests/test_fixed_lights.py`) and what stills and exports use, so change both. `city_light_records.wgsl` holds the math it shares with `city_cars.wgsl`; `gpu/indirect_lights.py` holds their buffers
- Vibes (View > Vibe, Studio only, one at a time): each look is a `Vibe` in `config/vibes.py` (name, description, song, starting settings). To add one, define it there and list it in `VIBES`; its menu item, panel, song, export and `[vibes.<name>]` settings (in the look, `SceneConfig.vibes`, a `VibeConfig` each) all come from that. `CityView.draw/render_image(vibe=config.vibes[name])` swaps the look in the composite, `city_plain.wgsl`, for `city_neon.wgsl` (recolor, sky, sun or moon, haze, neon windows); Studio's Export passes it, `render --gpu` never does. On/off is session only; `is_night` is saved and picks `day` (sun) or `night` (moon with a phase), each with its own sky and haze; the city's own light doesn't change. The moon's seas come from `assets/images/moon_map.png` (`gpu/moon_map.py`, strength `moon.surface`), git-ignored for its license and written by `tools/write_moon_map.py`; without it the moon is a plain disc. `gpu/vibe_uniforms.pack_vibe` packs the settings by name (`VIBE_BLOCK`). `gpu/song_player.SongPlayer` loops the song: Vaporwave's git-ignored `assets/music/Home - Resonance.mp3`, or Cyberpunk's `Night Grid.ogg`, written by `tools/write_night_grid.py`. Off is pixel-identical to before vibes existed
- Looping video (Studio only, File > Export Video, Cmd+Shift+E): `gpu/video_loop.VideoLoop` works out every frame ahead as 1 to 4 `CityMoment`s with shares, `gpu/video_recorder.VideoRecorder` renders them with `CityView.render_moment`, mixes them as light and writes the MP4 (or a lossless FFV1 `.mkv`, `VideoSettings.is_lossless`), one frame per window frame while Studio is locked. The length is whole wave periods (`water.loop_s / water.speed`), or seconds without waves. Anything new that moves must loop too: either it repeats within the video by itself (ripples; `weather_motion.get_looped_motion` for wind and what falls, `storm.StormLoop`, `haze_buffers.fit_haze_to_loop`), or it goes into a fade to where it was before the start (cars; clouds and the water's calm patches). `tests/test_video_gpu.py` checks that the frame after the last is the first. Stills and the live view don't use any of it and are pixel-identical to before
- The composite (GPU) is one chain, `city_composite.wgsl`: read the surface, `look_light`, sum, exposure, tone map, `look_color`, encode. A look is one shader file that defines those two functions. Every setting outside View > Vibe acts in every vibe, except those with a `vibe_note` (haze on/off, strength and color, horizon glow color, outline color), which a vibe has its own of; Studio grays them out while one is on
- To add an effect or a vibe:
  1. New setting: a schema field with `ui(...)` metadata, or a `Field` in `studio_spec.py`. It belongs outside the vibes unless a vibe must replace it (colors, sky, haze)
  2. New uniform: add it to `FRAME_BLOCK` (`city_frame.py`) and `Frame` (`city_common.wgsl`), or `VIBE_BLOCK` and `Neon`; `test_uniform_block.py` compares them
  3. Shader math both looks need goes in `city_composite.wgsl` and is called from both look files; only what differs goes in a look file
  4. A setting a vibe replaces gets a `vibe_note` saying where the vibe's own is
  5. Run `test_look_settings.py`. It finds every setting by itself and fails if one does nothing in some vibe, or works although it is grayed out. If it says the test scene lacks what the setting acts on, add that to its scene
  6. Off must stay pixel-identical: compare frames without a vibe before and after any shader edit, since Metal can round differently
- Windows light their own wall (GPU only, `[windows] wall_glow`, `wall_glow_reach_m`): `gpu/window_glow.WindowGlow` stores each window cell's light once in a compute pass (`city_window_glow.wgsl`) and `fs_wall` blends between cells. It runs again only when geometry, window styles or the reach change. At 0 it never runs and frames are pixel-identical to before it. `city_windows.wgsl` holds the window grid and draws both shaders use
- Relief (GPU only, `[relief]`, the same for the normal look and every vibe, which has its own outline color, `lights.outline`; `config/relief_schema.ReliefConfig`): outlines from bends in the depth buffer and side shading by the angle a wall faces, both in the composite (`building_outline`, `wall_facing` in `city_composite.wgsl`). Side shading, or a vibe, makes buildings write their surface into albedo alpha even at reflectance 0 (`city_frame.marks_buildings`). At 0 frames are pixel-identical to before it
- Weather (GPU only, `[weather]`, a place key, off by default; `config/weather_schema.WeatherConfig`): rain, snow, clouds and lightning, under any look or over it (`is_over_look`). `gpu/weather_renderer.WeatherRenderer` owns the passes; the composite calls `city_weather.wgsl`, or its empty stand-in `city_clear.wgsl` when all are off, which is pixel-identical to before it. Falling things are `Precipitation` subclasses in `gpu/precipitation.py`: to add one, subclass it, list it in `PRECIPITATION` and give it a config. `scene/storm.py` works out strikes from a seed, `scene/weather_motion.py` how far things have moved. Studio's `gpu/live_weather.LiveWeather` runs both plus the thunder (`assets/sounds/thunder_*.ogg`, written by `tools/write_thunder.py`); stills take `CityView.get_still_weather`. Settings that only act on movement or sound have the work tag MOTION
- Rain and snow go where `[weather.rain|snow] direction` points as the viewer sees it (0 down, ±180 level right/left; `weather_motion.get_fall_way`), not with the wind, which only pushes clouds and turns ripples; its gusts vary their lean. `WeatherMotion.rain`/`.snow` add up the way in the world, so `advance` and `get_looped_motion` take the view's right vector
- Night sky (GPU only, normal look only, both off by default and pixel-identical to before then): `[moon]` (`config/moon_schema.NightMoonConfig`, Scene > Moon) adds its light in `city_plain.wgsl` through `city_night_moon.wgsl`, or the empty `city_moonless.wgsl`; `city_moon_face.wgsl` (phase, seas) is shared with the vibes' moon. `[stars] real_sky` draws stars as directions (`gpu/night_sky.py`, `city_sky_stars.wgsl`) instead of `build_stars`' screen dots. Placed against the config camera. The composite's shader files per look are `city_renderer._Look`
- Water (GPU only, `[water]`, in the look, off by default; `config/water_schema.WaterConfig`): the sea, lakes and rivers ripple and reflect the sky, sun or moon, lit buildings and lamps (not cars). `scene_loader.load_ground` returns the `Terrain` leveled under a `Water` (`models/water.py`), whose outlines come from `osm_loader.load_water` through `data/water_shapes.py`. Ripples are one looping FFT tile (`gpu/water_waves.WaveTile`); those smaller than a pixel become blur. `gpu/water_renderer.WaterRenderer` owns the passes: buildings by rays through the depth buffer, in one of three ways picked by `CityView.draw(mirror=...)` (`gpu/water_mirrors.py`: `FullMirror`, `city_mirror.wgsl`, always used by exports; `FastMirror`, `city_mirror_fast.wgsl`, few rays that read smaller copies of the picture; `FlippedMirror`, `city_mirror_flipped.wgsl`, rays that start at the shore), lamps as streaks (`city_streaks.wgsl`) for lamps near a shore (`gpu/water_lamps.py`, `LightTable.water_z`), and the sky from each look's `look_sky`, behind the clouds and haze over the water (`weather_sky`, `clouds_above` in `city_cloud_layer.wgsl`) and the vibe's haze in front of it (`look_air`). The composite calls `city_water.wgsl`, or the empty `city_dry.wgsl` without water, which is pixel-identical to before it. The live view traces fewer rays than High quality and exports (`WaterQuality`). Studio's View > Moving water (session only) passes `water_time`
- Skyline (GPU only, `[skyline]`, a place key, off by default): `placement/skyline.Skyline` swaps the scene's boxes for real buildings around a point: public I3S city models (`data/scene_layers.py`, catalog `data/skyline_models.json`), then landmarks mapped in OSM `building:part` pieces (`osm_loader.load_building_parts`, `placement/building_parts.py`), then lidar tiers (`data/lidar_loader.py`, `placement/roof_tiers.py`) for bigger buildings no model covers, then the box. A box far taller than the survey found is newer and stays. Only buildings surveyed at `min_height_m` (30 m) or more are swapped, with their podiums; everything is still measured, because OSM heights miss most towers. `Building.mesh` holds the shape; `gpu/mesh_buffers.py` sorts its upright triangles into walls for the window shader. `gpu/skyline_loader.py` follows Studio's orbit pivot in the background; `render --gpu` loads around the camera target. Light placement and the scene cache keep using the boxes. `CityGeometry.building_keys` keeps the window table in step with the drawn buildings
- Pool decal boxes are the city renderer's main cost. Each is as tall as its reach times the steepest slope within 250 m (`Terrain.get_slopes_around`, `LightTable.nearby_slope`); sizing them all by the steepest slope anywhere took Seattle to 3 fps. The depth test drops their pixels before shading. `evaluate` runs a big table in parallel runs of 40,000 lights
- `CityRenderer` keeps uploaded lights between frames (`set_lights`); `CityView` re-evaluates and uploads only when the camera, size, reference width or a light setting changes
- Heat haze (`rendering/heat_haze.py`) is MPS-accelerated via `torch.nn.functional.grid_sample`; it falls back to whatever `torch` device is available if MPS isn't present (see `select_torch_device`)
- Devmode config edits only persist when explicitly saved via its Save button; the CLI's other commands always read `scene_config.toml` (or `--config`) directly
- The `ui` and `devmode` subcommands both dispatch to `run_ui`; `main()` passes `config_path=None` when the `--config` file does not exist so the UI opens in a blank/save-as state
- The UI holds one in-memory "working config" (`AppState.config`) shared by every tab; edits mutate it and only reach disk on a tab's Save/Render. Slow work (OSM load, verify, render, MP4 record) runs on a single background `JobRunner` — one job at a time, and the tab bar is disabled while a job runs so a result can't be delivered to the wrong tab

## Notebook

`notebook/` is the project notebook, an OKF bundle with one folder per component (data, placement, lighting-model, cpu-renderer, gpu-renderer, studio-and-tune, config, animation, ui-devmode). Each folder has `overview.md`, `decisions.md`, `future-work.md`, `log.md`, and an `index.md`.

When you make a decision, finish work, add a feature, or change behavior, record it in the affected component's folder in the same session:

- `log.md`: a dated entry (`## YYYY-MM-DD`, newest first) with the commit hash or "uncommitted"
- `decisions.md`: what was decided, why, and what was rejected (including open questions)
- `future-work.md`: bugs found, limitations, and follow-ups; remove items once done
- `overview.md`: update when how the component works changes

Read the component's notebook entries before changing it. After editing, run `python3 ~/.claude/skills/okf-lint/scripts/okf_lint.py notebook --fix` and clear the findings.

## Structure

```text
scene_config.toml          # Place file: region, camera, bounds, devmode; `look = "looks/night.toml"` supplies the rest
looks/night.toml           # Shared look: lights, zones, buildings, windows, atmosphere, grade, stars, heat_haze
scene_config_*.toml        # Other places/variants (NewDevmode_Rochester, LosAngeles, Chicago, Seattle, NewYork: skyline on; SanBernardino_Terrain = scene_config.toml with terrain on and the camera raised to 7,483 ft)
pyproject.toml             # uv/hatchling build config
cache/                     # OSM .gpkg caches, flat map PNG/JSON cache, ground tile cache
output/                    # Rendered images, screenshots, recorded animations
src/streets_at_night/
  __main__.py              # python -m entry, calls main()
  main.py                  # CLI: verify/preview/render/animate/ui/devmode subcommands, scene loading
  scene_loader.py          # load_scene / load_ground / load_terrain / bounds_to_bbox — OSM→Scene assembly, and the ground and water under it, shared by CLI + UI
  config/
    schema.py              # Dataclasses: SceneConfig and all nested config sections
    defaults.py            # DEFAULTS dict — base config values
    loader.py              # load_config() — TOML → SceneConfig with deep merge
    layers.py              # Place/look layering: `look = "..."` merges DEFAULTS ← look ← place; split_for_save routes saves back
    serde.py               # dataclass_from_dict / dataclass_to_dict reflection walkers (+ range, [windows], migration hooks)
    relief_schema.py       # ReliefConfig — building outlines and side shading, for the normal look and every vibe
    vibe_schema.py         # VibeConfig — what a vibe can be tuned with: day (sun) and night (moon) skies and haze, light filter, windows, picture
    vibes.py               # Vibe — one look's name, description, song and starting settings; VIBES lists them all
    moon_schema.py         # NightMoonConfig — the moon outside the vibes
    weather_schema.py      # WeatherConfig — wind, rain, snow, clouds, lightning
    water_schema.py        # WaterConfig — ripples, and how strongly water reflects
    ui_meta.py             # UiMeta / ui() field metadata (label, tooltip, range, work tag, vibe_note) read by the gpu/ui inspector
    camera_io.py           # save_camera_position — write camera pose back to a TOML config
    paths.py               # resolve_cache_dir and other path helpers
  models/
    road_types.py          # RoadType enum (HIGHWAY..MINOR)
    road_segment.py        # RoadSegment dataclass — geometry, type, width, oneway, road_key, bridge_spans, fixture_profile; BridgeSpan
    illumination.py        # Ground-pool models attached to a LightSource (physical or authored cone)
    light_source.py        # LightSource dataclass — universal light model consumed by renderer
    streetlight.py         # FixtureProfile, FixturePool, StreetLight factory
    car.py                 # CarLightPair — paired headlight/taillight set for one car
    house.py                # House data model — footprint and colors
    building.py              # Building dataclass — extruded footprint geometry for mass/window rendering
    terrain.py               # Terrain — ground heights on a grid, interpolated on the GPU mesh's triangles
    water.py                 # Water, WaterBody — outlines of the sea, lakes and rivers; level_terrain flattens the ground under them
    commercial.py            # Factory functions for commercial zone light sources
    zones.py                # ResidentialZone, CommercialZone, Property, DarkZone data containers
    color_pool.py            # Weighted random color selection from a named palette
    range_param.py           # Numeric parameter with configurable min/max + distribution
  data/
    osm_loader.py           # load_roads/bridges/service_roads/land_use/buildings/building_parts/water — osmnx download + .gpkg cache
    water_shapes.py         # build_water — OSM water and coastline → Water
    bridge_spans.py         # add_bridge_spans — which stretches of each road are bridges, and their layer
    elevation_loader.py     # load_elevation_grid — Terrarium elevation tiles (AWS Open Data) → ENU height grid, bad pixels repaired and reported, cached
    scene_layers.py         # get_places / SceneLayerReader — real 3D buildings from public I3S city models, cached
    skyline_models.json     # Those models: name, credit, year, address, bounding box; earlier entries win
    lidar_loader.py         # load_lidar_tile — USGS lidar → heights above ground per web map tile, cached
    road_classifier.py      # classify_roads — OSM highway tag → RoadType
    verify_plot.py          # save_verification_plot — matplotlib dark-theme figure
    zone_builder.py         # build_zones — OSM land use/buildings → residential/commercial/dark zones
    house_lots.py           # build_roadside_houses — synthetic houses facing the local roads
    properties.py           # PropertyBuilder — commercial zones split by road and nearest building
    road_lines.py           # RoadLines — indexed centerlines: corridors, nearest road, clearance checks
  camera/
    camera.py               # Camera class — position/target/FOV, view+projection matrices
    coordinates.py          # CoordinateTransformer — WGS84↔ENU via pyproj, UTM zone from origin
    projection.py           # project_points (vectorized), frustum_cull_segments, near-plane clip
    controls.py             # handle_input — pygame WASD/mouse/scroll → camera mutations, HUD
  scene/
    scene.py                # Scene facade — road_segments + zones + lights + camera + spatial index
    spatial_index.py        # SpatialIndex — uniform grid, 500m cells, O(1) insert/query
    ground_tiles.py         # Tile-based ground color cache for the export ground pass
    scene_cache.py          # Disk cache for built Scene content, keyed on scene-determining inputs
    car_roads.py            # build_car_roads / add_decks — road pieces joined into whole roads, with bridge heights
    traffic.py              # Traffic + get_car_poses — cars on lanes, and where each is after driving a while
    storm.py                # Storm — when and where lightning strikes, its bolt and its light
    weather_motion.py       # WeatherMotion — how far wind, rain, snow and clouds have moved
    bridge_decks.py         # build_bridge_decks — heights of bridges and the roads leading up to them, on a Terrain
  placement/
    scene_builder.py        # build_scene / populate_lights — orchestrates all placers into a Scene
    streetlight_placer.py   # Place streetlights along road segments using fixture profiles
    car_placer.py            # Place cars on whole roads with Cowan M3 gaps -> lights, CarLightPairs, Traffic
    commercial_placer.py     # Signs, storefronts, and parking lot lights in commercial zones; wall lights on low commercial buildings
    parking_placer.py        # Lots per property, and yard/driveway lights on the rest of the ground
    building_builder.py      # Build Building objects from OSM footprints + residential house lots
    skyline.py               # Skyline — swap boxes for real buildings around a point (models, then lidar)
    building_parts.py        # build_part_meshes — solids from OSM building parts (landmarks)
    roof_tiers.py            # build_tiers — measured roof heights → a stack of flat-topped tiers
    geometry_utils.py        # Shared 2D geometry helpers (perpendicular_2d, etc.) for placers
  rendering/
    backend.py               # RenderBackend ABC — draw_line/draw_polygon/get_image/add_linear/etc.
    pillow_backend.py        # PillowBackend — sRGB substrate + float32 linear light buffer for export
    pygame_backend.py        # PygameBackend — pygame.Surface for interactive preview
    render_pipeline.py       # render_scene_frame(_with_progress), get_preview_passes(_warp), get_export_passes
    color_space.py            # sRGB<->linear conversions, ACES tone mapping
    raycast.py                # build_ground_gbuffer — shared per-pixel ground raycast (G-buffer)
    terrain_raycast.py        # get_terrain_distances — distance along rays to a Terrain (haze depth, Studio pivot)
    render_utils.py           # Shared helpers: brightness falloff, camera distance, horizon calc
    flat_map.py               # FlatMapMeta, generate_flat_map, get_flat_map (with disk cache)
    warp_preview.py           # Per-pixel raycast preview — _build_ray_directions, _raycast_to_flat_map
    road_pass.py              # render_roads_from_scene / render_roads_export — road projection + drawing
    ground_pass.py            # render_ground / render_ground_export — sky/ground fill, tiled zone colors
    illumination_pass.py      # render_illumination — world-space ground light pools, raycast-sampled
    light_pass.py             # render_lights_preview / render_lights_export — cores + glow halos
    building_pass.py          # Building mass render — extruded walls/roofs + lit windows (additive linear)
    building_light.py         # BuildingSurfaces (face per pixel) + render_building_light — light walls and roofs catch
    window_table.py           # WindowTable — per-building/per-floor window values from [windows]; per-window draws
    window_hash.py            # numpy port of the WGSL PCG window hash (CPU and GPU draw the same windows)
    atmosphere_pass.py        # render_atmosphere — horizon glow + depth-based airlight veil
    compositor.py             # render_composite — stars, vignette, exposure, tone-map, sRGB encode
    phase_screen.py            # kolmogorov_screen_fft — tiling turbulence noise, torch-free (heat_haze and the GPU shimmer)
    heat_haze.py               # HeatHaze — multi-layer Kolmogorov phase-screen distortion (torch/MPS)
    animate_service.py         # build_animate_haze / load_animate_base_frame / record_haze[_seamless] — heat-haze animation helpers shared by CLI + Animate tab
  ui/
    app.py                     # UIApp + run_ui — window, tab bar, shared config bar, event loop
    app_state.py               # AppState — working SceneConfig, config_path, cache_dir
    jobs.py                    # JobRunner — runs tab work off-thread, polled per frame
    imaging.py                 # compute_viewport_fit + PIL↔pygame surface helpers (was in cmd_devmode)
    tabs/
      base.py                  # Tab ABC — build/destroy/update/draw/handle_event/refresh_from_state
      verify_tab.py            # Verify tab — bounds entry + OSM verification plot
      preview_tab.py           # Preview tab — interactive warp preview + camera controls
      render_tab.py            # Render tab — quality/output controls + export render
      animate_tab.py           # Animate tab — heat-haze preview/record over a still
      devmode_tab.py           # Devmode tab — synthetic/real scene, dynamic light-kind panel, draggable minimap
    widgets/
      file_picker.py           # FilePickerRow — text entry + browse dialog
      labeled_entry.py         # LabeledEntry — label + text entry row
  gpu/                         # wgpu renderers: the `tune` scene and the city renderer (`studio`, `render --gpu`)
    orbit_camera.py            # OrbitCamera — orbit/pan/zoom around a ground pivot, above the terrain → camera.Camera
    tuning_scene.py            # build_tuning_scene — road, shop, car, person, poles; lights via real factories
    gpu_scene.py               # Pack geometry/pool lights/sprites/uniforms into float32 arrays for upload
    renderer.py                # TuningRenderer — HDR scene pass, sprite pass (source-occlusion), composite
    tuning_view.py             # TuningView — scene + renderer glue (window and headless renders)
    field_editor.py            # imgui slider rows for a LightKind (reuses devmode field_meta/light_catalog)
    tune_app.py                # run_tune — glfw window, imgui panel, input, Save
    city_buffers.py            # Scene + Terrain → static GPU arrays (zone map triangles, road segments + cell grid, walls + per-wall records on the ground, roofs, bridge decks)
    deck_buffers.py            # Raised roads → deck triangles, and what stays painted on the ground
    city_frame.py              # City per-frame uniform block, reversed-depth matrix + CPU-identical star positions
    city_renderer.py           # CityRenderer — terrain (painted ground + roads), surfaces (+procedural windows), pool decals, sprites, window blur, composite
    city_view.py               # CityView — scene on its terrain + LightTable + WindowTable + renderer glue (window and offscreen export)
    light_table.py             # LightTable — every light as arrays + its random draws; vectorized re-evaluation from config; optional reference_width matches sprite light to a frame of another width
    car_buffers.py             # Traffic -> GPU buffers and the per-frame CarFrame block for city_cars.wgsl
    car_renderer.py            # CarRenderer — compute pass that drives cars and writes the lights of those in view
    fixed_lights.py            # FixedLights — compute pass that dims and culls every light that stands still, for a moving camera
    indirect_lights.py         # IndirectLights — buffers and indirect draws of a pass that writes lights (cars, fixed lights)
    live_picture.py            # MovingQuality, ChangeWatch, LivePicture — Studio's lighter picture while moving, and the kept one
    haze_buffers.py            # Live shimmer: [heat_haze] noise tiles + uniform block for city_haze.wgsl
    camera_panel.py            # CameraPanel — View > Camera: shows and moves the live orbit camera
    mesh_buffers.py            # Building meshes → walls (for the window shader) and roofs
    skyline_loader.py          # SkylineLoader (background, follows the view) and load_skyline (waits, for exports)
    uniform_block.py           # UniformBlock — packs and reads a shader's uniform struct by member name
    vibe_uniforms.py           # pack_vibe — a VibeConfig as city_neon.wgsl's uniform block
    moon_map.py                # load_moon_mips — the moon's surface map, or a white pixel without the file
    night_sky.py               # The normal look's moon uniforms, and stars fixed in the sky
    song_player.py             # SongPlayer — loops a vibe's song
    video_loop.py              # VideoLoop — where everything is in each frame of a looping video, and its fades
    video_recorder.py          # VideoRecorder — renders those frames and writes the MP4 or lossless MKV
    video_panel.py             # VideoPanel — File > Export Video: the options, and the progress
    weather_renderer.py        # WeatherRenderer — the cloud, falling and bolt passes, and what the composite reads
    weather_frame.py           # build_weather_frame — config + motion + strike → one frame's weather and its uniforms
    precipitation.py           # Precipitation (Rain, Snow) and the pass that draws them
    clouds.py                  # The cloud layer's noise, uniforms and pass
    sky_glow.py                # SkyGlow — the city's light from above, blurred, for the clouds
    bolts.py                   # Lightning bolts as ribbons
    live_weather.py            # LiveWeather — Studio's weather clock, storm and thunder
    thunder_player.py          # ThunderPlayer — plays each strike's thunder late, by its distance
    water_renderer.py          # WaterRenderer — the ripple, streak and mirror passes, and what the composite reads
    water_mirrors.py           # Mirror (FullMirror, FastMirror, FlippedMirror) — the ways to draw buildings in water
    water_passes.py            # WaterPasses — builds and runs the water's passes
    water_frame.py             # WaterFrame, WaterQuality, pack_water — one frame's water and its uniforms
    water_waves.py             # WaveTile — looping ripples from an FFT, with their mips
    water_lamps.py             # find_water_heights — which lamps the water shows
    window_buffers.py          # WindowTable -> per-building and per-floor storage buffers for city_windows.wgsl
    window_glow.py             # WindowGlow — light windows cast on their walls, worked out once per window setup
    studio_spec.py             # Studio settings sections (one menu item each; category > group > title, incl. "All pools" masters), fields, tooltips, work tags
    studio_controls.py         # imgui widgets per control kind; read_values / apply_edit (master semantics)
    studio_app.py              # run_studio — window, menu bar (File/Edit/settings/View/Window), File/Edit shortcuts, panels, status bar, edit routing + undo, background jobs, Save/Save As/Export, Match export brightness
    studio_menus.py            # Studio's menu catalog: spec sections + window inspector panels as PanelEntries
    ui/                        # App-agnostic editor UI: widgets, inspector (dataclass + UiMeta -> rows, revert), registry (PanelEntry: menu path + draw + revert), popouts (menus + panel windows + Revert), history (undo), save_dialog (native Save As), shortcuts (MenuAction: one menu item + its Cmd/Ctrl key chord)
    shaders/*.wgsl             # tune: common, illumination, geometry, sprites, composite; shared: pool_falloff; city: city_* (terrain, decks, windows, window_glow, buildings, decals, haze, post (blur, stars), composite, and its looks plain and neon)
  devmode/
    synthetic_scene.py        # Builds the 12-row synthetic ENU test scene (incl. a Houses row of buildings and two parking-lot cluster rows)
    real_scene.py              # Loads a clipped strip of real OSM road data for devmode
    devmode_camera.py          # Builds an ENU-space Camera from DevmodeCameraConfig
    dynamic_panel.py           # build_dynamic_section — data-driven slider panel from field metadata
    field_meta.py              # Per-field slider ranges for the dynamic panel; widens to contain the current value (never clamps)
    light_catalog.py           # Enumerates the light config fields the devmode panel exposes
    render_helpers.py          # should_render_full / build_render_passes / render_devmode_scene (was in cmd_devmode)
    widget_sync.py             # Paired slider/entry/toggle update handlers used by the Devmode tab
    minimap.py                 # Top-down minimap overlay for the devmode scene
    color_swatch.py            # Color-preview swatches beside hex entries; click opens a picker
    scale_marker_pass.py       # Render pass drawing a car-length scale line at each synthetic row start
    panel_sections.py          # build_atmosphere_section + build_devmode_camera_section (light-section builders removed in change 09)
    slider_registry.py         # Maps pygame-gui slider widgets to SceneConfig field paths
    config_bridge.py           # Two-way sync between SceneConfig and slider widget values
    config_writer.py           # Serializes SceneConfig back to a TOML-compatible dict and writes it
    label_pass.py              # Render pass that draws row identification labels onto the scene
  utils/
    colors.py                  # Shared color utilities (hex_to_rgb, kelvin_to_rgb, etc.)
tools/
  write_night_grid.py          # Synthesizes the Cyberpunk vibe's song
  write_moon_map.py            # Picture of the full moon → assets/images/moon_map.png
  write_thunder.py             # Synthesizes the thunder → assets/sounds/
tests/
  conftest.py                  # Shared fixtures
  test_*.py                    # One test file per source module (see tests/ directory listing)
```

**Data flow (render):**

```text
main.py:main()
  -> load_config(toml_path)                      # TOML → SceneConfig
  -> cmd_render(config, quality, ...)
       -> scene_loader.load_scene(config, quality, cache_dir, use_scene_cache)
            |-- compute_scene_cache_key / load_scene_content   # hit: rebuild Scene from cached content, skip the rest
            |-- load_roads/bridges/service_roads/land_use/buildings(bbox, cache_dir)  # osmnx download or .gpkg cache
            |-- classify_roads(roads_raw)          # highway tag → RoadType column
            |-- add_bridge_spans(roads, bridges)   # bridge stretches of each road + layer
            |-- create_transformer(origin_lat/lon) # pyproj UTM transformer (zone from origin)
            |-- create_camera(pos, target, ...)    # Camera with view/proj matrices
            `-- build_scene(roads, transformer, camera, config, land_use, buildings, service_roads)
                 |-- convert_road_geometry()       # WGS84 LineStrings → ENU (N,3) arrays
                 |-- build_zones()                 # land use + buildings → residential/commercial/dark zones
                 |-- _build_buildings_if_configured() # OSM footprints + residential lots → Building list
                 |-- scene.build_spatial_index()   # uniform grid, 500m cells
                 `-- populate_lights()             # streetlight/car/commercial placers → scene lights
       -> [--gpu] _render_gpu: CityView(scene, config).render_image(scene.camera, size) -> save; return
       -> get_export_passes(cache_dir, no_lights, quality_preset)
       -> render_scene_frame_with_progress(scene, PillowBackend, passes)
            |-- render_ground_export      # sky/ground fill, tiled per-zone colors
            |-- render_roads_export       # per-segment 3D projection + frustum culling
            |-- render_buildings          # extruded walls/roofs (opaque) + lit windows (additive linear)
            |-- render_illumination       # world-space light-pool map, raycast-sampled, additive linear
            |     + render_building_light # light on walls and roofs (reflectance above 0)
            |-- render_lights_export      # bright cores + gaussian glow halos, additive linear
            |-- render_atmosphere         # horizon glow + airlight veil, additive linear
            `-- render_composite          # resolve_linear() -> exposure -> ACES tonemap -> sRGB -> paste
       -> image.save(output_path)
```

**Data flow (animate --record):**

```text
cmd_animate_record(args, config, heat_haze_cfg)
  |-- _load_animate_base_frame(image_path, w, h)   # load + resize a pre-rendered PNG/TIFF
  |-- _build_animate_haze(config, ...)             # build Camera, compute_depth_map, construct HeatHaze
  `-- _record_haze[_seamless](haze, fps, n_frames, out_path)
       -> haze.apply(t) per frame                  # phase-screen advection -> torch grid_sample warp
       -> imageio writer.append_data(frame)         # streamed to ffmpeg/libx264 MP4
```

**Conventions:**

- All config dataclasses in `config/schema.py`; defaults in `config/defaults.py`
- `RoadType` enum centralizes road categories; `_HIGHWAY_TO_ROAD_TYPE` dict in `road_classifier.py` maps OSM tags
- Render passes are `Callable[[Scene, Camera, RenderBackend], Any]` — pluggable via lists in `render_pipeline.py`
- `RenderBackend` ABC has two implementations; preview uses `blit_pil_image`, export uses `draw_line`/`add_linear`/`resolve_linear`
- Export passes share a single per-frame ground raycast G-buffer (`raycast.build_ground_gbuffer`) rather than recomputing it per pass
- All light-emitting passes (illumination, lights, atmosphere) write into the backend's linear buffer via `add_linear` — never draw light directly into the sRGB substrate; only the compositor tone-maps and encodes
- Coordinate conversion always flows WGS84 → origin's UTM zone → ENU offset; `CoordinateTransformer` encapsulates origin and zone
- Devmode config edits go through `config_bridge`/`slider_registry`, which map slider widgets to dataclass field paths on `SceneConfig` by tuple path (string = attribute, int = list index)

## Tech

- **Language**: Python >=3.11
- **Package manager**: `uv`
  - Install: `uv sync`
  - Run: `uv run streets-at-night <command>`
  - Test: `uv run pytest tests/`
- **Build system**: hatchling; package name `streets-at-night`

**Runtime dependencies:**

| Package | Constraint | Purpose |
| --- | --- | --- |
| osmnx | >=1.9 | Download OSM road/building/land use data |
| geopandas | >=0.14 | GeoDataFrame for spatial data |
| shapely | >=2.0 | Geometry operations on OSM features |
| numpy | >=1.26 | Array math, vectorized raycast |
| matplotlib | >=3.8 | Verification plot rendering |
| pyproj | >=3.6 | WGS84 ↔ UTM coordinate transformation |
| tomli-w | >=1.0 | TOML writing (config round-trip, devmode/tune/studio save) |
| pygame | >=2.5 | Interactive preview/devmode window + input |
| pygame-gui | >=0.6 | Devmode control panel widgets |
| Pillow | >=10.0 | Flat map generation, warp output, export |
| laspy[lazrs] | >=2.5 | Reading USGS lidar tiles for the skyline |
| torch | >=2.1 | MPS/CPU-accelerated heat-haze frame warping (`grid_sample`) |
| imageio[ffmpeg] | >=2.34 | MP4 encoding for `animate --record` |
| wgpu | >=0.32 | GPU rendering (Metal) for `tune`, `studio`, `render --gpu` |
| rendercanvas, glfw | >=2.7.2, >=2.11 | Window + event loop for `tune` and `studio` |
| imgui-bundle | >=1.92.0,<1.92.900 | `tune`/`studio` control panels. Capped: 1.92.900 dropped `ImDrawData.cmd_lists_count`, which wgpu 0.32's imgui backend uses |

**Dev dependencies:**

| Package | Constraint | Purpose |
| --- | --- | --- |
| pytest | >=7.0 | Test runner |

**Test patterns**: pytest with `unittest.mock`. Fixtures at file top. Naming: `test_method_scenario_behavior`. One file per source module. `spec=True` on mocks. `MagicMock()` for Scene (no spec). Tests prefixed with `# Radical`.
