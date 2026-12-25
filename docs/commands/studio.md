# `studio` — Live GPU city with settings menus

```bash
uv run streets-at-night studio
uv run streets-at-night studio --quality medium
uv run streets-at-night --config scene_config_NewDevmode_Rochester.toml studio
```

Opens a wgpu (Metal) window that renders the whole city live from the config
camera. Every setting is in the menu bar: pick an item and its settings panel
pops up over the view. Every edit shows up on the next frame or within a few
seconds. **Edit > Undo** takes back the last change, and each panel's
**Revert** button puts that panel back the way it was when you opened it.
**File > Save** writes the TOML, **File > Save As...** writes it somewhere new,
**File > Export** renders a print-size PNG of the current view, and
**File > Export Video...** a [video that loops](#looping-video). Save,
Save As, both exports and Undo have [keyboard shortcuts](#keyboard-shortcuts).

This is the main tool for dialing in the look on the real city. Use
[`tune`](tune.md) to get one fixture right up close, and
[`render --gpu`](render.md#gpu-renderer---gpu) for scripted exports.

## Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--quality` | `high` | Quality preset Export renders at: `low`, `medium`, `high` |
| `--cache-dir` | `cache` | Directory for OSM data and the scene cache |

The global `--config` flag (before `studio`) picks the TOML to load and to Save
back to. If that file does not exist, Studio opens with defaults and Save is
disabled until you pick a file with Save As.

## Startup

Studio loads the scene through the same path as `render`: OSM caches, then the
built-scene cache when the config's scene inputs haven't changed. A cold build
of a large city takes a while; a cached load is a few seconds. Geometry goes to
the GPU before the window shows.

## Camera

The view starts at the config camera. It can come down to 6 ft above the ground.
Buildings don't stop it. Dragging up lowers the camera to the ground or level
with the pivot; keep dragging and it looks up at the sky from there.

| Input | Action |
| --- | --- |
| Drag | Orbit around the pivot |
| Shift + drag | Pan |
| Scroll | Zoom toward the pivot |

Zoom is limited to 2× the camera's near plane (closest) and half its far plane
(farthest). There is no reset key and no "save view to TOML". Moving the camera
does not change the config.

Camera moves re-evaluate the light table (about 40 ms), so dragging runs around
20 fps on a big city. Car head/tail facing and the ground disc are still baked
for the config camera, so they can look off from far-orbited views.

## Menus

| Menu | Items |
| --- | --- |
| File | **Save to `<file>`** (Cmd+S; writes through `write_config`; disabled with no config file), **Save As...** (Cmd+Shift+S; see [Saving](#saving)), **Export (`<quality>`)** (Cmd+E; renders the current orbit view offscreen at the `--quality` preset size to `output/<region_name>_studio_<YYYYmmdd_HHMMSS>.png`, always High view quality), **Export Video...** (Cmd+Shift+E; see [Looping video](#looping-video)) |
| Edit | **Undo** (Cmd+Z): takes back the last change (see [Undo and Revert](#undo-and-revert)). Disabled when there is nothing to undo |
| Streetlights | A submenu per road class (Highway, Highway ramp, Major road, Collector, Residential, Service) with **All pools** (when the class has more than one pool), **Unlit share** (when it has one), and **Pool 0**, **Pool 1**, ... |
| Commercial | Parking lots, Signs, Storefronts, Wall lights |
| Cars | Headlights, Taillights, **Traffic** submenu: Density, Speed, Gaps (see [Moving cars](#moving-cars)) |
| Buildings | **Windows** submenu: All buildings (glow, glow fade, fade with distance, max distance) and one item per window style in `[windows.styles]`. **Walls and roofs** (colors, shading). **Outlines and shading**: a faint outline and lighter and darker sides, which set overlapping buildings apart. **Surface**: Reflectance, how much light walls and roofs catch from nearby streetlights, parking lights and headlights (re-renders live). **Skyline**: real 3D buildings (see [Skyline](#skyline)). Only when the config has `[buildings]` |
| Ground | Ground and road colors, **Terrain** (on/off, vertical exaggeration; see [Terrain](#terrain)), **Water** (see [Water](#water)) |
| Scene | Ground pools (pool brightness, knee, citywide color shift), Atmosphere, Glow, Grade and sky (exposure, tone map, vignette, stars), **Moon** (see [Moon and stars](#moon-and-stars)), **Shimmer** submenu (see [Shimmer](#shimmer)) |
| Weather | All weather (its own colors or a vibe's, and the wind), Rain, Snow, Clouds, Lightning (see [Weather](#weather)) |
| View | View quality: **Low** point-samples building windows (fast), **High** area-integrates them like the CPU render. **Match export brightness** (see [Matching the export's brightness](#matching-the-exports-brightness)). **Shimmer** (see [Shimmer](#shimmer)). **Moving cars** (see [Moving cars](#moving-cars)). **Moving weather** (see [Weather](#weather)). **Moving water** (see [Water](#water)). **Faster while moving** and its **While moving** submenu (see [Faster while moving](#faster-while-moving)). **Vibe** submenu: Vaporwave and Cyberpunk (see [Vibes](#vibes)). **Camera** (see [Camera](#camera)). Session only, not saved, except the settings in the Vibe panels |
| Window | Close all panels |

### Keyboard shortcuts

| Keys | Action |
| --- | --- |
| Cmd+S | File > Save |
| Cmd+Shift+S | File > Save As... |
| Cmd+E | File > Export |
| Cmd+Shift+E | File > Export Video... |
| Cmd+Z | Edit > Undo |

The keys are shown beside each menu item. Off macOS, use Ctrl in place of Cmd.
A shortcut does exactly what its menu item does, and does nothing while the
item is greyed out (Save with no config file, Save As while its dialog is open,
Undo with nothing to undo). While you are typing in a text field, Cmd+Z undoes
the typing and leaves Studio's changes alone; Cmd+S and Cmd+E still work.

### Looping video

**File > Export Video...** writes a video of the current view that loops without a
jump, to `output/<region_name>_loop_<YYYYmmdd_HHMMSS>.mp4` (or `.mkv`). It starts from what is
on screen, has no sound, and is always High view quality.

- **Wave periods**: how often the waves repeat before the video does. One period is
  **Ground > Water > Loop** divided by its **Speed**; the window shows the total.
  Where no water moves you pick **Seconds** instead.
- **Cars**, **Clouds**: Moving or Still. The window opens with what the view does.
- **Car fade**, **Cloud fade**: nothing brings cars or clouds back by the end, so
  the last seconds fade into where they would have been just before the start. The
  water's calm patches fade with the clouds. A fade takes at most half the video.
- **Size** and **30 or 60 fps**.
- **MP4** or **Lossless**. Lossless keeps every pixel exactly as rendered, in an
  `.mkv` file (FFV1) that VLC plays and QuickTime doesn't. 20 rainy seconds at 30 fps
  take about 0.7 GB at 1920 x 1080 and 1.8 GB at 3840 x 2160; the MP4 takes 0.14 GB at
  1920 x 1080.

Ripples, rain, snow and lightning always move and always loop. Shimmer does when
**View > Shimmer** is on. Shimmer and gusts change speed a little to fit. A video
with lightning on has at least one flash, if it is long enough for one.

While it is written, Studio shows its progress and a **Cancel** button, and nothing
else can be changed. Frames inside a fade take 2 to 4 times as long.

### Matching the export's brightness

The live view is brighter than an export of the same look. A far lamp is never
drawn smaller than one pixel, and one pixel is a much bigger part of the window
than of an 8K export. The same goes for the horizon glow band, which is set in
pixels. At 1600x900 the live view has about 3.5 to 8 times the export's light
from lamps, pools and windows together.

**View > Match export brightness** (off by default) draws the live view with
the light level of an export at the `--quality` size Studio was started with:
far lamps get dimmer, small glows the export draws come back, and the horizon
band gets thinner. The status bar shows "export brightness" while it is on.
It only changes the view. It is not saved, Undo ignores it, and Export writes
the same picture either way. Orbiting is a little slower with it on (each
light re-evaluation takes about 53 ms instead of 39 ms on Rochester).

With it on, total light is within about 1% of the export's. The picture's mean
pixel value stays 2 to 4% above the export's, because a small view averages
light before the tone map instead of after.

### Faster while moving

**View > Faster while moving** (off by default, not saved) draws a lighter picture
while the camera, cars, water, shimmer or weather move, or for a moment after a
setting changes. Full quality comes back a quarter second after everything stops. If
cars or water keep moving, so does the lighter picture. Export is always full quality.

**View > While moving** picks what it leaves out:

- **Smaller picture**: draws at three quarters of the window's size, with Low view
  quality, and enlarges it. Its **Sharpness** slider (0 to 2, 1 by default, not saved)
  brings back some of the crispness that costs.
- **Lights on the GPU**: works out how lights look from a moving camera on the
  graphics card. The picture is the same.
- **Buildings in water**: **Full** is the still picture's way. **Fast** is a little
  coarser. **Flipped** mirrors the picture at the shore, and is finer. Its
  **Flipped brightness** slider (0.7 by default, not saved) shows only while it is picked.

With or without it, Studio draws the city again only when something changes.

### Shimmer

**View > Shimmer** (off by default) makes lights shimmer live through the air,
more with distance. Only lights move; ground and buildings stay still. Export
is always still.

**Scene > Shimmer > All layers** sets the amount (pixels of a 1920 pixel wide
view), an overall speed, the distance where it starts, the distance where it
reaches full strength, and how it grows in between. **Layer 0**, **1** and **2**
set each layer's strength, swirl size and speed. These are the [`[heat_haze]`](animate.md#tuning-the-look-heat_haze-config-section)
settings, so saving them changes `animate` too.

### Moving cars

**View > Moving cars** (off by default) makes cars drive along their roads, each
lane at its own steady speed. Cars go one way per lane, loop on their road, and
fade in and out over its last 15 m. They don't turn or stop. Turning it off puts
them back where they were placed, which is also where Export draws them.

**Cars > Traffic** has three panels, each with a control per road type (minor
roads use Residential):

- **Density**: cars per km of road, both directions together. Re-places lights.
- **Speed**: driving speed in m/s. Takes effect at once.
- **Gaps**: the closest two cars in a lane get, and how bunched traffic is
  (the share of cars following at that distance). Re-places lights.

### Moon and stars

**Scene > Moon** puts a moon in the normal night sky (off by default): place, size,
phase, surface, tint, brightness and glow. Left / right 0 is where the config camera
faces, so a camera that looks down has to tilt up to see it. Hills, buildings and
clouds hide it, and water mirrors it. It doesn't light the land.

**Scene > Grade and sky > Real sky** (off by default, needs **Stars** on) fixes the
stars in the sky, a few bright ones among many faint ones. Off, they are dim dots
that stay in the same place on the screen. Star count and brightness work for both.

Both show in Export, Export Video and `render --gpu`, and are saved in the look file.
A vibe has its own moon and keeps the stars on the screen, so these are grayed out in one.

### Weather

The **Weather** menu has a panel each for rain, snow, clouds and lightning. Each
has an **On** box, and any of them can be on together. They work with the normal
look and with every vibe, and Export and `render --gpu` draw them.

- **All weather > Keep its own colors**: off, the weather lies under a vibe, which
  recolors it. On, it lies over the vibe in its own colors. **Wind** pushes the
  clouds and turns the ripples on water. **Gusts** also vary the lean of rain and snow.
- **Rain** also darkens the ground and lets it mirror lamps. **Snow** also whitens
  ground and roofs. Both make the far city fade.
- **Rain** and **Snow** each have a **Speed** and a **Direction**. Direction is as you
  see it: 0 is straight down, -180 all the way to the left, 180 all the way to the
  right. It stays that way when you turn the view.
- **Clouds** are one layer. Height, thickness, coverage, color and darkness are
  settings. The city lights it from below, and the camera can go above it.
- **Lightning > Frequency** is flashes per minute. **Bolts** is the share that
  reach the ground; the rest light up the clouds from inside. Thunder comes 3
  seconds later for every kilometer. **No flicker** makes each flash one soft swell.

**View > Moving weather** (on by default, not saved) holds the weather still when
it is off. A still has no lightning unless **Lightning > Strike in exports** picks
a flash; turn Moving weather off to see that flash.

The settings are saved in the place file ([`[weather]`](../config.md#weather)).
The thunder is `assets/sounds/thunder_*.ogg`, which is ours:
`uv run python tools/write_thunder.py` writes it again.

### Water

**Ground > Water > Reflections** (off by default) makes the sea, lakes and rivers
ripple and reflect the sky, the sun or moon, lit buildings and lamps. Clouds and
haze cover the sun or moon in the water too. Cars, lightning bolts, falling rain or snow
and stars don't show in it. Ponds and other water under 0.25 km² (about
60 acres) stay plain. The first time in a place it downloads the
water's outlines; if that fails, the status bar says so and the water stays plain.

**Ripple strength** sets how long reflections stretch, **Ripple size** how long the
ripples are (up to 200 m), **Patch speed** how fast calm and rough spots drift, and **Buildings** and **Lamps** how bright each is in the water. A
building shows only while it is in the picture.

**View > Moving water** (off by default, not saved) moves the ripples, which loop
without a jump. Export draws them as they are at that moment, with more rays and so
less grain than the Low view quality.

The settings are saved in the look ([`[water]`](../config.md#water)).

### Camera

**View > Camera** opens a panel that follows the camera as you drag, and moves
it when you edit a value:

- **Camera position**: latitude, longitude and altitude. Coordinates apply on
  Enter and move the whole view. Altitude moves the camera straight up or down
  while it keeps looking at the same spot. Beside it is the height above the
  ground under the camera, in meters.
- **Looking at**: the ground in the middle of the view. A new coordinate moves
  the view there.
- **Direction**: heading, tilt and field of view. Tilt turns the camera where it
  stands, from 89 degrees down to 89 up (negative).

Coordinates farther from the city than the config's `camera.far` are refused.
**Revert** goes back to the view the panel was opened on. The camera isn't part
of Undo, and Save doesn't write it.

### Vibes

**View > Vibe** has looks that recolor the finished picture, each with its own
panel, song, day and night:

- **Vaporwave**: indigo ground and buildings, pink streetlights, purple haze,
  and a purple sky with a huge sun on the horizon. Opens on day.
- **Cyberpunk**: navy buildings, cyan and orange streets, a dark blue sky with a
  moon, and half the lit windows in red, orange, magenta or cyan. Opens on night.

The **On** box at the top of a panel (off by default) switches its look on and
the other one off. Export draws it too while it is on; `render` and
`render --gpu` never do.

**Night** swaps the sun for the moon, and the sky and haze with it. Day and night
keep their own settings. The city stays lit as it is: the sun and moon cast no
light on it.

The settings, Night included, are saved with the look ([`[vibes.<name>]`](../config.md#vibesname)),
and Undo and Revert work on them. The On box is not saved.

| Group | Settings |
| --- | --- |
| Day > Sun | Opacity (0 hides it), Left / right (0 is where the config camera faces), Down / up, Size, Glow, and its colors |
| Night > Moon | The same, with one Tint, and Phase: new at 0, waxing to full in the middle, waning to new at 1. The glow follows the phase. Surface sets how dark its seas are: 0 is a plain disc |
| Day sky, Night sky | Three gradient colors, how high the gradient reaches, Stars |
| Day haze, Night haze | Amount, Distance, near and far color, and Sun/moon in haze: how much the haze hides the disc near the horizon and glows in its color, over the sky and the far city. 0 turns both off; Amount scales it |
| Light filter | Filter strength (0 keeps the city's own colors), brightness into the filter, where warm lights split from cool ones, the color each brightness turns into, and the color of the building outlines (their strength and width are under Buildings > Outlines and shading) |
| Neon windows | Share of the lit windows in sign colors, their brightness, and the four colors |
| Whole picture | Hue shift, Saturation, Contrast, Brightness |

To add a vibe, define a `Vibe` in `config/vibes.py` (name, description, song,
starting settings) and list it in `VIBES`. Studio does the rest.

Vaporwave loops `assets/music/Home - Resonance.mp3`, which is copyrighted and
ignored by git; without the file it is silent. Cyberpunk loops
`assets/music/Night Grid.ogg`, which is ours: `uv run python tools/write_night_grid.py`
writes it again after a change to the notes or sounds in that script.

The moon's surface is `assets/images/moon_map.png`, which git ignores because the
picture it's made from can't be passed on; without the file the moon is a plain
disc. `uv run python tools/write_moon_map.py <picture.png>` makes it from any
picture of the full moon on a transparent background.

The other menus act on a vibe as they do on the normal look. The few settings a
vibe has its own of are grayed out while one is on, and their tooltips say where
the vibe's are: haze on/off, strength and color, horizon glow color, and outline
color.

## Settings panels

Picking a settings item opens its panel as a floating window titled with its
menu path (e.g. "Streetlights > Highway > Pool 0"). Pick the item again, or use
the panel's close button, to close it; open panels are checked in the menu.
Several panels can be open at once, each edits live, and new ones open
cascaded down the right side. Drag one panel's title bar onto another to dock
them together as tabs (ImGui docking), or drag a tab out to float it again.
Hover any control for a tooltip describing what it does to the picture.

Most panels are hand-written sections (`gpu/studio_spec.py`). The window
panels are drawn by a generic inspector (`gpu/ui/`) that reads each config
field's `ui(...)` metadata in `config/schema.py`, so a window style added to the
TOML gets its own menu item with no code change. The menu catalog is
`gpu/studio_menus.py`.

The status bar along the bottom shows the status (Ready, waiting, re-placing,
rebuilding, saved, undid, exported, or a failure message), fps, the view
quality, and the camera controls. Background work has a progress bar there:
with a count while 3D buildings or lidar load, and a sliding block where there is
nothing to count (landmarks, re-placing lights, rebuilding geometry).

### Undo and Revert

**Edit > Undo** takes back the last change and redoes whatever that change
caused (a light re-eval, a re-place, a geometry rebuild). Studio keeps the last
10 changes. One change is one press-to-release on a control: a whole slider
drag, one checkbox click, one color pick. Picking Undo again keeps stepping
back. There is no redo. The camera is not part of undo.

Every panel has a **Revert** button at the top. It puts every value in that
panel back to what it was when you opened the panel, and only that panel's
values: reverting "Pool 0" doesn't touch "Pool 1". Closing and reopening a
panel starts its revert point over. A Revert is one change, so Undo takes it
back.

### All pools

An "All pools" panel edits every pool of that road class at once. An edit
writes only the field you changed to every pool. Other fields keep their
per-pool values, so a sodium/LED mix survives a brightness change here. When
pools differ, the control shows "(mixed)" and the tooltip lists each pool's
value.

### What an edit costs

Each field is tagged with the work it triggers. Studio runs the cheapest work
that covers the frame's edits.

| Work | Examples | Cost |
| --- | --- | --- |
| Render | Grade, knee, haze, window glow/fade/max distance, glow shape | Next frame |
| Lights | Lamp color/brightness, pool strength, beam angle, glow size, air clarity | Light table re-eval, about 40 ms |
| Windows | Every window style field | Window table re-eval and upload, about 50 ms for 328k buildings |
| Placement | Pole spacing, sides lit, pool weights, palettes, car density and gaps | Lights re-placed in the background, about 3 s |
| Geometry | Wall/roof/ground/road colors, wall shading | GPU geometry rebuilt in the background, about 4 s |

Placement and geometry jobs wait 0.35 s after your last edit, so a slider drag
starts one job, not one per frame. The last frame stays on screen until the job
finishes. One job runs at a time.

Per-road fixture picks: all segments sharing an OSM `ref` (or `name` when there
is no ref) get the same fixture pool and brightness. Unnamed segments, which is
most ramps, still pick per segment.

### Terrain

**Ground > Terrain** turns real ground elevation on and off and sets the vertical exaggeration ([`[terrain]`](../config.md#terrain)). The ground, roads, buildings, and lights then follow the hills, hills hide what's behind them, and bridges rise over what they cross. A change rebuilds the geometry in the background like a color edit. The first time a place turns terrain on, the elevation tiles download (about 10 MB), which takes longer. Heights are meters above sea level, so the ground rises toward the camera; you may need to raise the camera altitude in the config.

With terrain on, the pivot is the ground at the center of the view and follows the ground as you pan. The camera stays at least 6 ft above the ground: where an orbit or zoom would enter a hill, it rides over it. A camera that opens lower than that starts where it is and gains the clearance as it climbs. Studio still opens at the config camera, unless that camera is under the ground, in which case it opens above it.

### Skyline

**Buildings > Skyline > Real buildings** draws the real shape of tall
buildings around the middle of the view, from public 3D city models,
landmarks mapped piece by piece on OSM, and lidar for bigger buildings both lack ([sources](../skyline_sources.md)).
Turn it off to go back to plain boxes everywhere. **Only taller than** (30 m,
about 10 stories) picks which buildings get their real shape; the rest stay
boxes. It goes by the surveyed height, because OSM lists many towers as a few
meters high. The low parts of a tall building count as tall. They load
in the background and appear when they arrive; the status bar shows what is
loading and how far it is. Moving the view by a quarter of the **Radius** loads what is around the
new place. Everything loaded stays until Studio closes, and downloads are cached.

Only the drawn buildings change. Streetlights, parking lots, signs and wall
lights stay where they were placed around the OSM buildings.

### Saving

**File > Save As...** opens the macOS save dialog, starting at the current
config file. Studio keeps running while the dialog is up. After you pick a
file, Studio writes it and **Save** then writes to that file.

A config that names a look (`look = "looks/night_v2.toml"`) saves as two files,
the same as every other Save: place settings go to the file you picked, and
look settings go to the look file, resolved relative to that file. Saving into
a different folder therefore writes a new copy of the look there (e.g.
`<folder>/looks/night_v2.toml`) and leaves the original look file unchanged.

### Not in the menus

Fields the GPU renderer doesn't use or that are baked when the scene is built
are left out (`STALE_OR_SCENE_FIELDS` in `gpu/studio_spec.py`). These include
house/zone placement, building heights, road pixel widths, CPU ground tiles,
`[devmode]`, and the `[heat_haze]` noise grain. Edit those in the TOML and restart Studio. The
scene cache key includes `[lights]`, `[zones]`, and `[buildings]`, so the scene
rebuilds on its own when they change. `[windows]` is not in the key, so saved
window edits never force a rebuild.

## Related

- [`render`](render.md): CPU and `--gpu` exports from the config camera
- [`tune`](tune.md): human-scale single-fixture tuning
- [`docs/config.md`](../config.md): every field Studio edits
