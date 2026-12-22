# `verify` — OSM data sanity-check plot

```bash
uv run streets-at-night verify
uv run streets-at-night verify --output output/mycheck.png
uv run streets-at-night verify --cache-dir /tmp/osm_cache
```

Downloads (or loads cached) OSM road, land use, and building data for the bounding box in `[bounds]` and produces a top-down matplotlib plot showing what was loaded. **Run this first when changing your bounding box** to confirm the data covers the area you expect before kicking off a long render.

The verify pass does not run any of the rendering pipeline — it stops after the matplotlib figure is written.

> **In the UI:** this is the **Verify** tab of [`ui`](ui.md) — edit the N/S/E/W
> bounds inline, click Rerender to fetch and plot, and Save to write `[bounds]`
> back to the config.

## Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--output` | `output/verify.png` | Output image path |
| `--cache-dir` | `cache` | Base directory for cached OSM `.gpkg` files. If the config sets `region_name`, the effective directory is `<cache-dir>/<region_name>` |

## What's in the plot

- Roads color-coded by classification (highway / highway ramp / major / collector / residential / service / minor). `motorway_link` and `trunk_link` are their own **highway ramp** class, drawn in a lighter red than the mainline
- Land use polygons, bucketed the same way the zone builder buckets them (residential, commercial, industrial, park, water)
- Building footprints
- The camera position (yellow star) and target (cyan dot) from `[camera]`, each labeled with its altitude in feet

The plot title is hard-coded to "San Bernardino, CA" regardless of `region_name`.

## Cache behavior

The first run downloads three datasets from OSM via `osmnx` into `<cache-dir>[/<region_name>]/osm/`:

- `roads_<hash>.gpkg`
- `land_use_<hash>.gpkg`
- `buildings_<hash>.gpkg`

The `<hash>` is derived from the bounding box, the per-dataset download parameters, and an internal cache schema version, so changing `[bounds]` triggers a fresh download, and so does a code change that bumps the schema (the roads cache now keeps the OSM `ref` column, which groups a road's segments for fixture picks). Cache files are typically 30–100 MB depending on density; a fresh download for the default San Bernardino bbox takes ~30–60 seconds depending on OSM API load.

## Related config

- [`[bounds]`](../config.md#bounds) — controls what gets downloaded
- `region_name` — names the per-city cache subdirectory
- [`[camera]`](../config.md#camera) — drives the camera/target markers on the plot
