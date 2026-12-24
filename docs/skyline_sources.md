# Where the real buildings come from

With [`[skyline]`](config.md#skyline) on, each building is drawn from the first source that has it:

1. A published 3D city model.
2. The parts it is mapped in on OSM.
3. Its OSM footprint, shaped by lidar.
4. Its OSM footprint pulled up to one height, as when the skyline is off.

Nothing needs an account or an API key. Downloads are kept in `<cache>/skyline/`, OSM's in `<cache>/osm/`.

## 3D models

`src/streets_at_night/data/skyline_models.json` lists 116 layers over 109 places. Each one was opened and checked.

| City | Made by | Year | License on the layer |
| --- | --- | --- | --- |
| Seattle | City of Seattle | 2015 | Public, no-warranty disclaimer |
| Chicago | NGA (buildings in parts), plus city building models for the gaps | 2011 | None stated |
| Los Angeles | NGA | 2012 | None stated |
| New York (five boroughs) | NYC | 2014 | NYC.gov Terms of Use |
| Rochester | NGA | 2014 | None stated |
| About 100 more US cities (San Francisco, Boston, Philadelphia, Miami, Denver, ...) | NGA | 2008 to 2015 | None stated |

NGA is the National Geospatial-Intelligence Agency, which modeled US cities with USGS. Works of the US government are generally public domain, but these layers leave their license field blank, so check before selling prints that depend on it.

San Bernardino has no model: the Riverside one stops at 34.08 N. It would use lidar.

The layers are Esri I3S scene layers. To add a city, find its "SceneServer" address (search ArcGIS Online for `buildings type:"Scene Service"`) and add an entry with its name, credit, year, address and bounding box. Entries nearer the top win, and entries with the same name load together. The reader handles uncompressed geometry with positions in degrees, which is what all listed layers use.

## OSM building parts

Mappers build landmarks out of [`building:part`](https://wiki.openstreetmap.org/wiki/Simple_3D_Buildings) outlines, each with its own height, starting height and roof. The Space Needle, which Seattle's model leaves out, is 17 of them. They also cover many towers newer than a city's model: 103 of 30 m or more within 4 km of downtown Seattle. A building uses its parts when they have heights and fill at least 70% of its footprint. Pyramid, cone and dome roofs are drawn; other shapes are flat.

They download once for the whole `[bounds]` (46 s for Seattle). To improve a landmark, edit it on OSM. Data © OpenStreetMap contributors, ODbL.

## Lidar

USGS 3DEP point clouds, public domain, on AWS Open Data (`usgs-lidar-public`). `lidar_loader.py` finds the newest survey over a building, and `roof_tiers.py` turns the measured roof into a stack of flat tiers.

It only fills in buildings of at least 300 m² that no model covers. An area of about 450 m square is a few MB, and a 3 km radius around downtown Rochester took about 80 seconds the first time, downtown Los Angeles about 4 minutes. After that it is read from the cache.

## Newer towers

A building that OSM says is more than 1.5 times the surveyed height plus 20 m went up after the survey. The model is dropped, and the building is shaped from lidar if the scan is new enough, else it keeps its OSM box. The Wilshire Grand in Los Angeles (2017) comes from lidar.

## Looked at and not used

- **Google Photorealistic 3D Tiles**: needs a billed Maps key, the terms bar caching, extracting and offline use, and daytime photos are baked in.
- **Overture Maps buildings**: open, but its heights are wrong downtown in Rochester (Legacy Tower is 19 m; it has 20 floors).
