# Streetlight tuning cheat sheet

Research-backed values for realistic streetlight ground pools (2026-07-10),
updated 2026-10-21 for the bulb/reflector pool shape, the highway-ramp class,
and the physical parking-lot beam. Full sources, IES photometric reasoning, and
the unit-label code plan: `investigation/plan-03-streetlight-pool-size.md`.

Light values live in the look file (`looks/night.toml`), not the place file,
so a change here applies to every city that uses that look.

## Units and the radius formula

Every radius / height / spacing box in the devmode panel is world-space ENU
**meters**, and the labels say so (`(m)`, `(deg)`, `(K)`). Streetlight pools
have no radius box — the pool size is derived:

```text
pool_radius_m = pole_height_m * tan(beam_angle_deg / 2)
```

So `Height Min/Max` and `Beam Angle Deg` are the knobs. Target from IES
Type II/III half-max throw: pool radius ≈ 1.2–1.9× pole height.

## Pool shape: bulb zone and reflector fade

Since the lighting realism pass the pool has two zones:

- **Bulb zone.** Out to `bulb_fraction × pool_radius` the pool follows the
  plain inverse-square + cosine curve, `1 / (1 + (r/h)²)^1.5`, which is 1.0
  under the pole and about 0.35 at a distance of one pole height.
- **Reflector band.** Past that, only the reflector lights the ground, and the
  same curve is multiplied by a fade that reaches zero at `pool_radius`.
  `reflector_falloff` sets the fade: 1.0 is a gentle smoothstep, higher dies
  off faster, below 1.0 holds brightness further out. The band always covers at
  least the outer 15% of the radius, so there is never a hard ring.

Both radii scale with pole height. Peak strength is also scaled by
`(13.5 m / pole_height)²`, so a shorter pole gives a smaller but brighter pool
and total light depends on `illumination_intensity`, not height.

This changes how to read beam angle. With `bulb_fraction` well below 1, a wide
beam (150–170°) no longer means a kilometer-wide blowout: the reflector fade
starts at the bulb radius, and the wide beam just stretches the dim tail. With
`bulb_fraction = 1.0` (the code default) the July numbers below still apply as
written.

## Pole heights — already realistic, don't touch

| Class | height_min–height_max |
| --- | --- |
| Residential | 5–7 m (decorative pool 4–5 m) |
| Collector | 7–9 m |
| Major Road | 8–10 m |
| Highway Ramp | 10–12 m |
| Highway | 12–15 m |
| Service | 4–6 m |

## July baseline (bulb_fraction = 1.0)

Values from the July research, written before the bulb/reflector split. Same
numbers in every pool of the class; [`studio`](commands/studio.md) has a
"(master)" section per class that writes one field to every pool at once.

| Devmode section | Beam Angle Deg | Illumination Intensity | Resulting pool radius |
| --- | --- | --- | --- |
| Streetlight: Highway | **120** (was 147.7) | **0.9** (was 1.48) | 21–26 m |
| Streetlight: Major Road | **115** (was 147.0) | 0.75 (keep) | 12.6–15.7 m |
| Streetlight: Collector | **110** (was 179.0!) | **0.65** (was 2.13) | 10–13 m (was 802–1031 m) |
| Streetlight: Residential | **100** (was 136.0) | **0.5** (was 1.85) | 6–8.3 m |
| Streetlight: Service | **100** (was 138.3) | **0.4** (was 1.94) | 4.8–7.2 m |

Sanity check: residential pool diameter comes out 12–17 m ≈ one US house
frontage, matching real aerial night photos. The collector class at 179° was
the blowout — `tan(89.5°) = 114.6`, giving kilometer-wide pools per fixture.
Highway Ramp had no July value; the code default is 150° / 0.7.

## Current look (`looks/night.toml`)

What the shipped look actually uses now, first lit pool of each class. "Bulb
radius" is where the reflector fade starts.

| Class | Beam | bulb_fraction | Intensity | Outer radius | Bulb radius |
| --- | --- | --- | --- | --- | --- |
| Highway | 123° | 0.37 | 1.0 | 22–28 m | 8–10 m |
| Highway Ramp | 123° | 0.37 | 0.65 | 18–22 m | 7–8 m |
| Major Road | 161° | 0.22 | 0.76 | 48–61 m | 11–13 m |
| Collector | 147° | 0.32 | 0.92 | 24–31 m | 8–10 m |
| Residential | 170° | 0.23 | 1.0 | 57–80 m | 13–18 m |
| Service | 144° | 0.31 | 0.67 | 12–19 m | 4–6 m |

The residential bulb disc (26–37 m across) is about twice the July
house-frontage target; compare that, not the outer radius.

## Secondary pools (non-streetlight)

| Section | Field | Current (look) | Suggested |
| --- | --- | --- | --- |
| Commercial: Parking | Height Min/Max, Beam Angle Deg | 8–12 m, 153° (bulb 0.0) | Physical beam now, same formula as streetlights. The July "Illumination Radius 71.7 → 20–25" fix no longer applies |
| Cars: Headlights | Beam Length, Beam Angle Deg | 22.4 m, 43° | One forward cone per car; July suggested 10–15 m reach |
| Commercial: Signs | Illumination Radius | 2.9 | 8–12 |
| Commercial: Storefronts | Illumination Radius | 7.9 | 10–14 |

## If everything reads too dim afterward

Raise the global `Atmosphere → illumination_brightness` instead of
re-inflating per-fixture intensities — that preserves the relative pool sizes
you just fixed. For the whole frame (lights, windows, glow), use
`Grade → exposure` in stops. If overlapping pools blow out where they stack,
lower `Illumination: Ground Pools → knee_start` / `knee_max` rather than
dimming every fixture.
