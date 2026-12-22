# Subdirectories

Project notebook: per component, what it is, why it's built that way, what
changed, and what's left. User-facing docs live in `docs/`; plans and reviews in
`investigation/`.

* [Data](data/index.md) - OSM download and caching, road classification, zones, coordinates, and the built-scene disk cache.
* [Placement](placement/index.md) - How streetlights, cars, commercial lights and buildings are placed onto the road network and zones.
* [Lighting model](lighting-model/index.md) - How lights, glow and ground pools turn into pixels, shared by both renderers.
* [CPU renderer](cpu-renderer/index.md) - The numpy/Pillow pass pipeline behind render, preview and devmode.
* [GPU renderer](gpu-renderer/index.md) - The wgpu city renderer behind studio and render --gpu.
* [Studio and tune](studio-and-tune/index.md) - The two GPU tuning windows.
* [Config](config/index.md) - Schema, place/look layering, load/save, and the current look.
* [Animation](animation/index.md) - Kolmogorov heat-haze shimmer over a finished still.
* [UI and devmode](ui-devmode/index.md) - The tabbed pygame UI, preview, and the devmode tuning tab.

## History

* [Log](log.md) - Notebook-level change history.
