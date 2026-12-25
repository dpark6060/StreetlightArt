---
type: Decision Record
title: GPU renderer decisions
description: Choices made in the wgpu city renderer, why, and the ones still open.
tags: [gpu, rendering, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## Rain and snow go where a slider points (2026-12-25, uncommitted)

The user asked for a speed and a direction slider each: 0 straight down, -180 all
left, 180 all right.

- **Direction replaces the wind's lean**, or 0 would not be straight down. The wind
  keeps the clouds and ripples, and its gusts still vary the lean.
- **180 is level**, so the slider's number is twice the angle from straight down.
- **Left and right are the viewer's**, and turn with the view. The distance moved is
  added up in the world, so turning the view doesn't throw the drops about.
- **`speed` is along the way**, not downward, and was `fall_speed`. No config in the
  repo had one, so there is no migration.
- Each particle's own speed scales its whole way, so all go in one direction.

## The normal night has a moon and a real sky (2026-12-25, uncommitted)

The user asked for the vibes' moon and stars in the normal look.

- **The moon only adds light.** The vibes' moon is mixed into a painted sky; this one
  goes into the scene's light before the tone map. Its face is `city_moon_face.wgsl`,
  shared with the vibes. `city_moonless.wgsl` stands in while it is off, so off is
  pixel-identical to before.
- **Settings of its own** (`[moon]`), so a vibe's moon stays as the user set it.
- **Its sky is dithered**, or the wide faint glow shows bands.
- **Real sky is a switch, not a replacement**: the old stars stay for saved looks, for
  the vibes and for the CPU renderer. Stars are directions drawn as soft dots, and get
  rarer with brightness as in the real sky.
- **Stars behind the moon's disc are left out**, or they would shine through its dark side.
- Left out: moonlight on the land, and real star places or phases by date.

## Movement gets a lighter picture, stills never do (2026-12-24, uncommitted)

The user saw 18 fps in Seattle and asked for "cheaty strategies", as toggles, with
full quality kept for stills. Fable measured the pipeline and designed them.

- **Lighter only while something moves.** Exports take none of it and use today's code.
- **Drawn at 0.75 scale and enlarged.** Lights are sized for the window's width, or the
  smaller picture would be brighter.
- **The enlarged picture is sharpened** (`city_shown.wgsl`), in the pass that enlarges
  it, for about 0.1 ms at 2560x1440. No pixel goes past the ones around it, or lamps
  would get dark rings. At the default of 1, contrast between neighboring pixels goes
  from 70 to 82% of full size's from the air and from 83 to 91% at the shore. It looks
  crisper but isn't closer to the full picture pixel by pixel: detail that wasn't drawn
  stays gone.
- **Fixed lights are seen in a compute pass**, with numpy as the reference. It differs
  by at most 1 of 255 levels. Parked cars stay in numpy, since which lamps show depends
  on the camera, and there are few enough. Rejected: numpy on another thread, a few
  frames late, because the picture would no longer be the same.
- **The flipped mirror corrects its depth.** The user's idea of flipping the picture is
  wrong from the air, where it smears downtown across the bay. So each ray starts at
  the shore and moves twice to where the thing it found stands. A compute pass finds
  the shore above every texel in one sweep per column.
- **Flipped has a brightness slider, 0.7 by default**, because the user found it too
  bright. No one value matches Full: in Seattle, Flipped at 1 adds 1.72 times Full's
  light at the shore and 0.72 times from the air; at 0.7, 1.26 and 0.51.
- **Fast and Flipped are both kept** until the user picks one; they cost the same.
- **`water.is_fast` is gone**: a saved setting that also changed exports.

## Rust won't make frames faster yet (2026-12-24)

The user asked, half joking, when to rewrite in Rust. A Fable review read the code
(it ran nothing) next to these New York timings at 1600x900: 19 to 26 ms still
without water, 26 to 37 with it, about 80 with everything moving.

- **No rewrite.** Still frames are GPU time, which is WGSL in any language, and
  wgpu-py already calls the Rust wgpu library.
- **The CPU cost is one job**: moving the camera re-evaluates every light in numpy
  (`light_table.evaluate`, about 39 ms). A compute pass now does it while moving.
- **When Rust would pay**: more than about 8 ms a frame left in branchy Python that
  fits neither numpy nor a compute pass, such as cars that turn and change lanes.
  Then a small native module, not a rewrite.

## Water sees the clouds by a look of its own (2026-12-24, uncommitted)

The user expected clouds and the horizon's haze to change how the sun and moon reflect.

- **Clouds are looked up again from the water** (`clouds_above` in
  `city_cloud_layer.wgsl`), along the reflected ray. The drawn clouds can't be reused:
  what a wave reflects is often outside the picture.
- **One look at the thickness, not steps**, in 4 directions for the sky's 16. One per
  direction cost 7.6 ms at 3200x1800, four cost 2.6.
- **Rejected: a ready-made cloud map or a kept picture of the clouds.** Prototypes at
  3200x1800 over Seattle (clear 24.2 ms, clouds 27.8): a top-down map for the water to
  read saves 0.7 to 0.8 ms before the cost of drawing it. Clouds that cost nothing at
  all, in the sky and the water, save 1.0 to 1.3, and keeping them still would stop
  their drift. The other 2.2 to 2.3 ms comes with turning weather on, not from working
  out clouds; which step it is wasn't measured.
- **Gaps and distance thin the cover, not the cloud's thickness.** At a low angle any
  thin cloud is opaque, which gave the reflections hard edges.
- **`look_air`** lays a vibe's haze and horizon glow between the water and the camera over
  the reflection, at full strength. Before, the reflected sun skipped it. The normal look
  leaves the reflection alone: its air only adds light.

## Fast water is a second mirror, not a replacement (2026-12-24, uncommitted)

The user saw about 9 fps with water, liked the look, and asked for an optimization
as a second option. Fable designed it; its first settings looked blocky up close.

- **The rays to buildings were the cost to cut, not the ripples**, which take about
  3 ms to animate. So the fast way keeps the same ripples, lamps and sky.
- **Fewer rays, each reading an average.** One texel per 3 by 3 pixels sends 6 rays,
  and each reads smaller copies of the picture over the strip its neighbors would
  have hit.
- **Rays are shared out by a hash.** Fable's 2 by 2 pattern showed blocks and a 4 by
  4 one a grid of dots; the hash looks like glitter. It flickers about a quarter as
  much from frame to frame as the full way at the shore, a third from the air.
- **`SMOOTH` is 0.4.** Fable's 0.8 smeared the glitter into blocks.
- **Each of a texel's rays looks at other distances.** With one offset for all, whole
  texels went dark in a patch near the shore.
- **Only while something moves**, never in exports (see above).
- Rejected: one flat ray with ripples that shift the lookup. How far to shift isn't
  known, and there is nothing to read past the shoreline.

## Water reflects by a different method per source (2026-12-24, uncommitted)

The user asked for a cheap reflection, perhaps the picture above flipped, with
ripples of adjustable size and strength that move and loop, perhaps from an FFT.

- **Buildings: rays through the depth buffer.** A flipped picture is right only for
  things standing at the shore of flat water. Rays follow the ripples. The cost is
  that what is off screen doesn't reflect.
- **Lamps: one additive streak each.** They are too small for a few rays to hit.
  Only lamps within 200 m of water with no building between get one, worked out when
  the geometry is built.
- **Sky, sun and moon: each look's own `look_sky`**, blurred by the ripples, so a new
  vibe's sky reflects without extra work.
- **Ripples: an FFT tile of slopes**, as the user suggested. Every frequency is
  rounded to whole turns per loop, so it repeats exactly. Two turned copies hide the
  tiling. Mips hold squared slopes too, so ripples smaller than a pixel turn into blur
  instead of noise. Nothing is displaced: from the air only the slope shows.
- **Calm and rough patches drift; they don't churn.** They were the moving ripple tile
  stretched to 8 km, so 500 m patches changed as fast as 1.5 m ripples, which the user
  found too fast. Now they are the tile's still first moment (its fourth channel) and
  move with the wind at `patch_speed`. They come around after 8 km, not with `loop_s`,
  without a jump.
- **Buildings and lamps default to 4 times real.** Real strength was right but dim
  next to photos, which are long exposures.
- **Streaks are drawn into a smaller texture** that reads the ripples once per texel.
  At full size they cost about 82 ms a frame. The live view uses 4 rays and 3 pixel
  texels, High quality and exports 8 and 2; 2 rays looked dotty.
- Rejected: drawing the city a second time upside down (twice the geometry and light
  cost), and displaced water geometry.

## Weather is a layer beside the looks (2026-12-24, uncommitted)

The user asked for rain and snow "vibes" that go over or under any vibe, plus
clouds and lightning. A vibe replaces the look, so weather can't be one.

- **Its own passes and one hook in the shared composite.** Clouds and falling
  things are drawn into their own targets. The composite lays them under the look
  (before the tone map) or over it (after). `city_clear.wgsl` is the stand-in with
  no weather, so weather off compiles to the old picture.
- **Rain and snow are particles in boxes around the camera**, placed in the vertex
  shader from a hash and wrapped, so nothing is simulated. Each checks the depth
  buffer. `Precipitation` is the base class, `Rain` and `Snow` the kinds; a new
  kind is a subclass listed in `PRECIPITATION`.
- **Drops take the light behind them**, from the pools, lights, windows and clouds.
  Evenly gray rain looked like scratches on the lens.
- **Clouds are a slab stepped through 10 times** (40 in stills), with thickness
  from two drifting noise tiles. The city lights them from a blurred top-down map
  of its lamps (`SkyGlow`).
- **Lightning is worked out from a seed and a strike number**, so a still can show
  a given flash again. There is always a second of dark between two flashes, for
  safety, and `is_smooth` removes the flicker.
- Measured on New York at 1600x900: everything on adds 3 to 7 ms a frame, no single
  kind over 2.5 ms.
- Rejected: scrolling 2D rain layers (no depth, and they swim when the camera
  turns), and a compute particle simulation (state to keep, and stills would depend
  on history).

## One composite, two looks (2026-12-24, uncommitted)

The outline sliders worked without a vibe and did nothing with one. The vibe
composite was a second copy of the whole last step, and each vibe had its own
outline settings, so anything added to one could be missed in the other. The user
wants the normal sliders to act in vibes too, except where a vibe replaces them.

- **One chain**, `city_composite.wgsl`: sum, exposure, tone map and encode are
  written once. A look is a file that adds light before (`look_light`) and recolors
  after (`look_color`). `city_plain.wgsl` and `city_neon.wgsl` are the two.
- **Shared settings by default.** A vibe holds only what it replaces: colors, sky,
  sun or moon, light filter, neon windows, picture adjustments, haze. Outlines, side
  shading, horizon band, vignette, exposure and stars are the normal ones.
- **Haze stays separate.** A vibe's haze has two colors and builds up over 4 km,
  where the normal veil uses the lights' own distance (8 km). One set of values
  can't suit both. The user agreed.
- **A test holds it in place.** `test_look_settings.py` reads Studio's own lists of
  settings and moves each one in every vibe, day and night. A setting must change
  the picture, or carry a `vibe_note` and change nothing.
- **Uniforms go by name** (`gpu/uniform_block.py`), and `test_uniform_block.py`
  compares them with the shader structs.
- Vibes look slightly different: the vignette now works on linear light, so corners
  are lighter; stars pass through the tone map; the horizon band shows in the vibe's
  horizon color. Frames without a vibe match the old ones ([log](log.md)).
- Rejected: one shader with a branch (Metal rounds the normal frame differently),
  and five hooks for each stage (only two are used).

## No distance detail for buildings (2026-12-24, uncommitted)

The user suggested drawing far buildings with fewer polygons, down to a
rectangle. Measured in Seattle at 3200x1800 (342,374 buildings): 16 ms a frame as
is, 13 ms with every building a rectangle, 11 ms with none. The most it could
save is 3 ms, for shapes that visibly change as the camera moves, so it wasn't
built. The slow part was the light pools ([log](log.md)).

## Outlines and side shading set buildings apart (2026-12-24, uncommitted)

Vibes paint every unlit wall one color and the plain look leaves them near black,
so overlapping buildings merged. The composite now draws two cues. (Each vibe first
had its own settings for them; now all share one set, see above.)

- **Outline:** reversed depth changes evenly across a flat surface at any angle, so
  its second difference is 0 except at edges, and positive only on the near side.
  That needs four depth reads and no normals. Corners get 0.4 of the line's
  strength, gaps to something behind get all of it. It fades once a line covers 2
  to 8 m of city, or low distant roofs turn into scribble.
- **Side shading:** walls are lit by the angle they already write into albedo alpha,
  from the vibe's sun or moon, or the northeast without one. With reflectance at 0
  that alpha needs the building decal pipeline, which then adds nothing.
- Widths are for a 1080 px high picture, so exports match the window.
- In the plain look the line's strength is squared: at the same number it looked much
  stronger on black than in a vibe.
- No measurable cost (about 26 ms with and without, New York at 1600x900).
- Rejected: a bottom-to-top fade (weak where rooflines match), and outlines as
  geometry (2.6M walls).

## Vibe haze builds up over 4 km (2026-12-24, uncommitted)

The user saw no haze in the vibes. It ran, but over 14 to 16 km and in nearly the
walls' own color: a New York wall changed by about 4 of 255. It now starts at 4 km
with lighter colors, turns to its far color as it thickens instead of from 25 km
out, and Distance goes down to 0.2 km. Wide views like San Bernardino are hazier
than before; raising Distance clears them.

## Windows light their wall from stored cells (2026-12-24, uncommitted)

Unlit walls read as plain black. The user asked for glow around windows that is
worked out once, not per frame. A compute pass writes one color per window cell
(4 bytes): the lit windows around it, spread as a gaussian in two passes, along
rows and up columns. The wall shader blends the four nearest cells. New York: 15.0M
cells (60 MB), about 70 ms once, no change in frame time (18 ms at 1600x900).
Strength is applied when drawing, so its slider costs nothing; reach runs the pass
again (110 ms at 40 m).

- Weights add up to 1, so reach spreads the light without adding any.
- Starts at 0.4 and 25 m by eye. At 8 m single windows sat in spotty halos.
- Pixels bigger than the reach blend to the building's average, or far walls would
  flicker.
- The glow goes into the wall's color, not the window target, or neon windows would
  recolor it and the blur would smear it.
- Known limits: walls too narrow for a window stay dark, and at a setback the
  wall below also gets a little light from rows above its top, which aren't drawn.
- Rejected: a texture per wall (2.6M walls), and summing nearby windows per pixel.

## Haze and the sun or moon (2026-12-24, uncommitted)

`haze.disc_share` times the haze amount does two things in `city_neon.wgsl`: the
disc fades into the sky behind it toward the horizon, and haze near it, in the sky
and over the ground, turns toward its glow color. It fades into the sky and not
the haze color, so no outline shows. Starts at 0.4.

## The moon's seas come from a picture (2026-12-24, uncommitted)

The user supplied a painted full moon and asked for something much lighter.
`tools/write_moon_map.py` keeps its brightness only and removes 65% of the shading
across the disc, because the picture is dark on its left and the phase does the
shading. `moon.surface` (0.25) mixes the map in, so the tint still sets the color.
The map has mips, or a small moon would flicker. It is a Vecteezy picture and this
repo is public, so git ignores the map; without it the moon is plain.

## The moon is a lit ball, the sun a flat disc (2026-12-24, uncommitted)

Both are one disc in `city_neon.wgsl`. For the moon, `moon_light` shades it as a
ball with the light coming round from behind by the right, so one phase angle
gives every crescent, and it waxes from the right as in the northern hemisphere.
The dark side is the sky plus 7% of the tint, and hides the stars. The glow
scales with the lit share, computed once per frame in `MoonConfig.lit_share`.
Rejected: two overlapping circles, which give the wrong shape near the quarters.

## Two vibes share one shader (2026-12-23, uncommitted)

The user asked for a cyberpunk look from a picture: navy blocks, cyan and orange
light, red signs. The vaporwave shader already did all but the signs, so both
looks are one `VibeConfig` with different values. Neon windows hash the wall's
world position in 9 x 9 x 3.5 m cells, so neighbors share a color and it stays
put as the camera moves. Cells double in size with each doubling of distance past
1.5 km, or they would flicker as single pixels.

## Vibes are a second composite (2026-12-23, uncommitted)

The user asked for a mode that shifts every color to a vaporwave picture. It
recolors the finished frame instead of the config's colors, so no light is
re-placed and the config never changes. Brightness picks the color along a
ramp, and warmth picks the ramp: sodium pink, white and blue lamps cyan.
Rejected: a hue rotation, which leaves the picture's black ground black, and a
branch in `fs_composite`, which could change the normal image's rounding.

The sun is an angular disc, so it is round and the same size at any resolution,
fixed in the config camera's compass direction. Building and terrain depth
hides it.

## Cars move in a compute pass, from distance driven (2026-12-23, uncommitted)

A car's place is a function of how far its traffic class has driven, with no
other state. Each lane has one pace (within 6% of its class), so gaps hold and
cars can't collide. Studio adds up speed x time instead of multiplying by the
clock, so changing a speed doesn't make cars jump. Distance is wrapped per lane
on the CPU in float64; float32 would lose the motion after hours.

The pass writes the sprite and pool records the existing pipelines read, so
bridges, hills, shimmer, lit walls and "Match export brightness" work on moving
cars with no second light path. Headlight pools reaching 0.75 to 1.5 px fade
out, moving cars only: smaller ones flicker as they cross pixel centers.

Head- or taillights go by each car's own angle to the camera, dimming to nothing
side on, in stills too. It used to be the camera's look direction for every car.
No twinkle: the user expects shimmer to cover it.

## Shimmer moves lights, not pixels (2026-12-23, uncommitted)

The live shimmer shifts each light sprite in the vertex shader by the three
`[heat_haze]` noise layers at its own pixel, scaled by its own distance.

- **Per light, not a warp of the finished frame.** Warping resamples 1 px lamp
  cores and dims far lights by 3 to 8%. The shimmer was visible almost only on
  lights anyway, so ground and buildings stay still.
- **One smooth function of distance**, as in `heat_haze.py`. Stepped distance
  levels would cost the same and show their edges.
- **Tiles of 512 px, not the 2048x4096 screens** `animate` uses. Eddies are a few
  pixels wide and the layers slide apart.
- **Occlusion is tested where the light really is**, before the shift.
- **No separate brightness twinkle** (David's call): a sub-pixel shift already
  makes 1 px cores flicker, and the amount can go above a pixel.
- Stars don't shimmer, and exports and `render --gpu` are still.

## Bridges: solved heights, decks as geometry (2026-12-22, uncommitted)

The elevation data is bare earth, so painted bridges lay in the river or on the
road under them.

- **Heights are solved on the road network** (`scene/bridge_decks.py`). Roads
  that share an end point share its height, so a bridge split into segments, and
  the ramps joining it, can't come apart. A deck starts straight between its
  abutments. Joints of bridges in the air sit on the line between the far ends.
- **Heights only go up.** Each deck is raised to 6.5 m over what it crosses
  (about 5 m of headroom plus the deck), and roads next to it are raised until
  nothing climbs more than 6% beyond its own slope. That makes the approaches,
  which the 59 m elevation grid smears away. The alternative, moving only the
  bridge, leaves a step at each end.
- **Layers decide who is on top**, and same-layer bridges are left alone. The
  layer number isn't a height: a layer 5 bridge over bare ground doesn't float.
- **Loops too short for 6%.** Where a deck and the road under it join close by
  (CA 138/CA 18), each raised the other without end, to 107 m. Roads still
  rising after 8 rounds may climb twice as steeply and everything is solved
  again, up to 4 times. Rejected: a fixed height for those decks, which put one
  road above the bridge over it.
- **No sample raises another above itself.** A bridge passes on its height and a
  ground road its lift, so a loop of bridge downhill and road back up gained
  height every lap and the solver never returned (San Bernardino from 1.5x
  vertical exaggeration; a 60 m bridge in a 240 m loop on a 26% slope at 1x).
  Going uphill a ground road now passes on its height too, which can only
  settle. As a backstop, 100 steps per sample (real roads take under 1) puts
  every bridge on the ground and logs a warning.
- **Only with terrain on.** Flat scenes keep painted bridges.
- **Pools need the light's surface, not just the box.** A deck and the road below
  are both inside a pool's box. Matching by height alone cut pools off on slopes,
  and a hard deck/ground switch left a dark edge where an approach leaves the
  ground, so both sides blend by raised share (1.5 to 3.5 m).
- **Two decal entry points.** The extra branch changed how Metal rounds the
  falloff and moved 2 and 6 pixels of the flat 8K exports by 1/255. Scenes
  without decks use the original code, and are pixel-identical again.

## Bridge and approach walls catch some light (2026-12-22, uncommitted)

They were pure black next to lit ground. The pool decals now light them too, at
`WALL_LIGHT_SHARE` = 0.4 of what the ground gets (`wall_match` in
`city_decals.wgsl`). An approximation, not bounced light.

- **Two ways to be lit.** A light in front of the wall washes it, brightest at
  the light's own ground level and gone 6 m higher (`WALL_RISE_M`). A light on
  the road on top spills over the edge and is gone 2.5 m down (`WALL_SPILL_M`).
- **The marker carries the distance below the top**: albedo alpha -1 and down.
  Buildings, roofs and sky are 0, so they stay unlit. With the distance, a
  light counts as spill only if it is level with that wall's own top, so a lower
  road's light behind a tall wall doesn't show through.
- **The wall's direction is stored, not derived.** It goes in the window target's
  alpha, which decks don't use. Deriving it from depth is wrong at silhouettes
  and on walls a few pixels high.
- **Facing goes by angle.** Switching on within 1 m in front of the wall put a
  hard step at a 9 degree bend, for a lamp on the road's edge.
- **0.4 by eye.** At 0.25 walls still read as black. At 0.6 the spill hid the
  deck's edge.
- **Undersides stay unlit**: nothing above ground level shines up at them. The
  rounded road ends are part of the top and are lit like it.
- Rejected for now: a Studio slider. Buildings were added right after, with
  their own setting (next section).

## Lit buildings run in their own decal pipeline (2026-12-22, uncommitted)

The model is in [lighting model decisions](../lighting-model/decisions.md).

- **Chosen by reflectance.** Extra branches in a decal shader change how Metal
  rounds the falloff, so at 0 the two older pipelines run and exports stay
  pixel-identical.
- **A wall's direction goes in albedo alpha** (8 plus the angle), not in the
  window target's alpha as for decks: on buildings that one holds the glow
  radius for the window blur. Windows are added on top of the pools, so they
  keep their light.
- **The decal boxes draw their far side.** They reach up to the lamp, so a low
  camera can be inside one, and its near side would be behind the camera.

## Reversed depth in the city renderer (2026-12-22, uncommitted)

Low lights far away flickered with near = 1 m. Standard depth is
`1 - near / distance`, so everything past a few hundred meters sits in the last
float32 steps below 1: one step is about 1.5 m of distance at 5 km, and
rounding in the float32 matrix adds more. A light 1 m above the ground can't be
told from the ground. Reversed, depth is about `near / distance`, near 0, where
floats are finest.

- **The whole city renderer uses it**: matrix, clear value, compare function,
  the decal and composite sky tests, and the world position rebuilt from depth.
- **`tune` keeps standard depth.** It looks at a 2 km scene from close up and
  has no such problem, and its pixels stay as they were. The two share
  `sprites.wgsl`, so its occlusion test calls `is_behind`, which `common.wgsl`
  and `city_common.wgsl` each define for their own depth. Rejected: a direction
  flag in the uniforms (a runtime branch for a compile-time fact).
- **The far plane stays finite.** The sky's airlight needs a point on it.
- **Flat exports change slightly, for the better.** The old depth was up to
  1.7 m off (p99, Rochester, near = 100 m), which moved pool light and misjudged
  some lamps. Checked against the old renderer with near = 2000 m, where its
  depth is precise: the old image has 5,091 wrong light pixels and 159,692
  wrong pool pixels at 3840x2160, the new one 140 and 55. Numbers in the
  [log](log.md).

## Terrain: one painted ground surface (2026-11-29, uncommitted)

The user asked for hills, with streets and buildings on the ground, and chose
"paint the roads onto the terrain in the shader" over cutting road outlines into
the mesh (heavy CDT surgery, fragile at intersections, rebuild on every width
change) and over draping road strips with a lift or depth bias (flicker at range
with our standard depth buffer: about 0.5 m resolution at 30 km).

- **One surface.** The terrain is the only ground geometry. Each pixel takes its
  zone color from a top-down map and paints every road segment its cell lists,
  in scene order, with one-pixel anti-aliased edges and the old half-pixel
  minimum width. Nothing is coplanar, so nothing can flicker.
- **Zones as a texture, roads as vectors.** Zones are coarse and dark, so a
  texture (5.6 m texels for San Bernardino) is fine; roads are thin and need
  to stay crisp at 8K, so they are segments. Rejected: zones as vector
  triangles in the cell grid (long CDT slivers land in many cells).
- **Heights in meters above sea level**, the camera's scale (user's call over a
  datum at the scene center). Saved cameras now sit closer to the ground; San
  Bernardino's is 4 m under the mountainside. Its terrain framing is a separate
  place file (2026-12-22, [config decisions](../config/decisions.md)).
- **Grid over camera ± far, 2048 points a side** (about 59 m). One grid for
  drawing and for placing: `Terrain.get_heights` interpolates on the GPU's own
  triangles, so buildings and lights sit on the drawn surface.
- **The Scene stays flat.** Placement is unchanged (heights above ground); the
  GPU adds the ground (`ground_z`, building bases), so terrain isn't in the
  scene cache key and toggling it is a geometry rebuild, not a re-place.
- **Ground is flagged in albedo alpha** for the pool decals, instead of the old
  `|z| < 0.3 m` test, which failed with depth precision far away and lit the
  bottom 0.3 m of walls.
- **Decals are boxes** (front faces only, so each pixel is lit once) reaching
  `1 m + reach * steepest slope` above and below the ground at the light.
- **Terrain off still draws through the terrain path** (a 2x2 flat grid), so
  there is one way to draw ground and roads.
- **CPU renderer stays flat**; `render` without `--gpu` refuses terrain.

Source: user request 2026-11-29; terrain estimate and option discussion in the
same session.

## Open: sub-pixel light cores (pin prick vs. resolution-independent)

Status: open. Raised 2026-10-21. The export still uses the 1 px floor and the
live view still shows it by default; since 2026-12-22 Studio's
View > Match export brightness shows the export's light level live, so both
looks can be compared before the user picks one (see "The toggle" below).

### What happens now

`light_table.evaluate` sizes each lamp core as
`core_px = max(1.0, size / distance * focal * effective)` and draws it at the
lamp's full effective brightness (`sprites.wgsl`, `fs_sprite`). Most lamps in the
city view are far enough away that their true core is well under a pixel, so
nearly every core is the 1 px floor. The glow has the same kind of floors:
`sigma >= 0.5 px` and `knee >= 1 px` in `fs_sprite`, and glows under
`MIN_GLOW_RADIUS_PX` are dropped.

A 1 px floor is a fixed share of the *screen*, not of the scene. At lower
resolution each pixel covers more of the frame, so every distant lamp adds more
total light to the picture. Studio's live window (about 3200 px wide on a
Retina screen) has pixels 2.4x wider than an 8K export, about 5.8x more area per
core.

Measured 2026-10-21, same camera and `looks/night_v2.toml`, each render box-
downsampled to 1600x900 (ground region):

| Render | Ground mean | p90 | p99 |
| --- | --- | --- | --- |
| 3200x1800 (live size) | 0.057 | 0.124 | 0.428 |
| 7680x4320 (export) | 0.044 | 0.076 | 0.250 |

Window quality (Low point test vs High area integration) made no difference
(0.0574 vs 0.0576). The gap is all light sprites.

### Why the floor exists

The intent is that a distant lamp still reads as a single sharp, bright pin
prick, not a dim smudge. That matches how a far streetlight looks to the eye or
a camera at these scales: it gets a little dimmer with distance, but it stays a
point at near-full brightness. A physically energy-conserving core would shrink
its brightness with its area and make the far city fade into a dim haze.

### The trade-off

- Keep the floor (current): far lamps stay crisp pin pricks, but the image's
  overall brightness depends on output resolution. A look tuned at 8K reads
  brighter in Studio, and an 8K export of a look tuned in Studio reads dimmer.
- Energy-conserving core: when the core is clamped to 1 px, scale its brightness
  by `(true_px)^2`. Total light is then the same at any resolution, but far
  lamps turn into dim points, which is the look the floor was there to avoid.

### Options to consider later

1. A partial compensation: scale clamped cores by `(true_px)^k` with `0 < k < 2`,
   or clamp to a minimum brightness, so far lamps stay visible points but
   resolution matters less.
2. Make the floor in *reference* pixels, not output pixels: size the core as if
   rendering at a fixed reference width (for example 7680) and scale brightness
   by `(output_width / reference_width)^2` only below that. Studio would then
   preview what the 8K export will show.
3. Leave it as is and treat the 8K export as the source of truth. Tune in
   Studio with exposure pulled down about 0.4 stops, or add a "preview at
   export brightness" toggle.

Option 2 is the one that matches the stated goal (pin prick at print size,
Studio shows the print) most directly.

### The toggle (2026-12-22, uncommitted)

"Match export brightness" is option 2 applied to the live view only, as a view
setting. It decides nothing: the export and the default live view are
unchanged.

What the 2026-12-22 measurements showed (numbers in the [log](log.md)):

- **Cores are the cause, as recorded.** Pools are the same at every size
  (ratio 1.000) and windows nearly so. Almost every core is at the 1 px floor
  (99.9% even at 8K for Rochester), so cores add 21.7x the export's share of
  the frame at 1600x900, close to the pixel-area ratio (4.8² = 23).
- **Glows pull the other way.** A glow under `MIN_GLOW_RADIUS_PX` (2 px) is
  dropped. 27% of Rochester's lamps draw a glow at 8K, 0.3% at 1600x900, so
  the export has glow light the live view never had. Fixing cores alone would
  leave the live view about half the export's sprite light.
- **The horizon glow band is a pixel count too** (`horizon_glow_width_px`):
  433 px is 10% of an 8K frame's height and 48% of a 900 px window. That was
  11 points of the finished image's gap for San Bernardino.

So with `reference_width` set (`light_table.evaluate`):

1. Sprites are sized with the reference frame's focal length: the same cores
   hit the floor and the same glows are dropped as in the export.
2. Each core is redrawn at `max(1 px, radius * scale)` with its brightness
   times `scale² * (r_ref² + 1/12) / (r² + 1/12)`. `pi * (r² + 1/12)` is the
   light `fs_sprite`'s soft-edged core adds; a floored core ends up `scale²`
   as bright.
3. Each glow is redrawn at `radius * scale`, however small, with its peak
   scaled so the glow adds `scale²` times the light it adds in the reference
   frame. That light is the shader's profile (sigma floor 0.5 px, knee floor
   1 px, square cutoff `floor(radius * cutoff) + 2`) integrated over its
   square, done in numpy as eight wedges of a radial integral
   (`_get_glow_light`).
4. `pack_city_frame` scales the horizon band's half width by `scale`.

Rejected: one gain on the whole sprite layer (needs the same integrals and
dims near lamps that were already right); drawing sprites at their reference
size and letting pixel centers sample them (right on average, but a far lamp
is then hit or missed, so it flickers as the camera moves); rendering the
light layer at 8K and downsampling it each frame (exact, but a second target
size, a second uniform block and a resampling pass for a view toggle).

What the match leaves, toggle on:

- The finished image's mean pixel value is still 2 to 4% over the export's
  while the linear light matches. The tone map and sRGB curve are applied to
  light already averaged over a big pixel, which gives a higher value than
  averaging finished pixels: encoding a 5x5 average of the Rochester export's
  linear pixels raises its mean value 8.6%. Any smaller view of the same light
  does this, so it is not something the match can remove.
- Sprite light is 1 to 4% under for Rochester because the occlusion test (one
  depth sample at the lamp's pixel) hides more low lamps when pixels are big.
  Lifting every sprite 20 m takes the core difference from 6% to 0.05%. This
  is in the default live view too ([future work](future-work.md)).
- Stars are still a fixed count of pixel-sized dots. Their light is under
  0.1% of the frame at either size, so they are left alone.
- A matched far lamp is a dim 1 px dot, not a pin prick. That is the trade-off
  this decision is about, now visible live.

### Related

- Look tuning that exposed this: [config decisions](../config/decisions.md)
- Code: `src/streets_at_night/gpu/light_table.py` (`evaluate`,
  `_match_reference_frame`), `src/streets_at_night/gpu/shaders/sprites.wgsl`
  (`fs_sprite`), `src/streets_at_night/gpu/city_frame.py` (horizon band)
- Tests: `tests/test_light_table.py` (glow light checked against a brute-force
  pixel sum), `tests/test_city_gpu.py` (a small frame matched to a wide one)
- The CPU light pass has the same 1 px core floor (`rendering/light_pass.py`).

## Procedural windows in the shader (2026-10-18)

Windows are hashed per building, wall, row and column in the wall fragment
shader instead of being generated as instances in Python. Python generation of
the ~10.6M lit windows took about 200 s. Cost: GPU windows are not
pixel-identical to the CPU's, only statistically alike. Source: plan-06 §1, §3.

## Pools as deferred, depth-tested ground decals (2026-10-18)

Ground pools are drawn as decals on the depth buffer instead of the CPU's
2 m/px top-down illumination map. Pools no longer paint over walls, and they are
sharp at any zoom. Roads became world-width ribbons instead of pixel-width
lines. Source: plan-06 §3.

## Ground zones triangulated once (2026-10-18)

Zone polygons are triangulated with `shapely.constrained_delaunay_triangles` at
upload, which removes the need for the CPU ground tile cache. Source: plan-06 §3.

## LightTable instead of re-placement on every edit (2026-10-18)

Re-placing all lights takes about 3 s, too slow for a slider drag. The table
stores each light's random draws and re-evaluates attributes from config in
numpy (about 40 ms). Only spacing, weights, palettes and density edits re-place.
It lives in `gpu/`, not `placement/` as plan-06 §4 proposed. Source: plan-06 §1,
§4; `light_table.py` docstring.

## CPU renderer kept as reference (2026-10-18)

The CPU pass pipeline stays as the reference and fallback, and parity tests
compare against it. Source: plan-06 §2.

## Stack (2026-10-18)

wgpu 0.32, rendercanvas 2.7.2 (glfw), imgui-bundle 1.92 (capped below 1.92.900,
which broke the wgpu imgui backend), Metal on an M4 Pro. Chosen after a spike.
Source: plan-05 header, `pyproject.toml`.

## Glow culling by glow square, not center (2026-10-18, uncommitted)

A light now draws when its glow square overlaps the frame, not only when its
center is on screen. Lights near the frame edge were popping in and out. Same
change in the CPU `light_pass`.
