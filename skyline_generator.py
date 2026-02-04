import math
import numpy as np
import pandas as pd
import osmnx as ox
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
from pyproj import Transformer


# ----------------------------
# Config (edit these)
# ----------------------------
# Downtown-ish bounding box (Loop + Near North + West Loop)
# You can widen these if you want a broader skyline.
'''
original view
NORTH = 41.900
SOUTH = 41.865
WEST  = -87.665
EAST  = -87.605
'''

NORTH = 42.00   # up past Rogers Park / near Evanston edge
SOUTH = 41.65   # down past South Shore / near city edge
WEST  = -87.640  # enough to include west-side taller clusters
EAST  = -87.50  # includes the lakefront (:contentReference[oaicite:1]{index=1})


# View direction: from east (lake) looking west.
# This code uses an "orthographic" skyline projection:
# screen-x = northing, skyline height = building height.
# (So the skyline spans north-south across the silhouette.)
SVG_WIDTH  = 1800
SVG_HEIGHT = 600
GROUND_PX  = 520

# Height fallback if OSM has no height/levels (meters)
DEFAULT_HEIGHT_M = 18.0
METERS_PER_LEVEL = 3.0

# Sampling resolution across screen-x (more = finer outline)
SAMPLES = 2400

OUT_SVG = "chicago_skyline.svg"


# ----------------------------
# Helpers
# ----------------------------
def _to_float(x):
    try:
        if x is None:
            return None
        # handle strings like "250", "250 m", "250.5"
        s = str(x).lower().replace("meters", "").replace("meter", "").replace("m", "").strip()
        return float(s)
    except Exception:
        return None


def _estimate_height_m(row) -> float:
    # Prefer explicit height
    h = _to_float(row.get("height"))
    if h is not None and h > 0:
        return h

    # Try building:levels / levels
    lv = _to_float(row.get("building:levels"))
    if lv is None:
        lv = _to_float(row.get("levels"))
    if lv is not None and lv > 0:
        return lv * METERS_PER_LEVEL

    return DEFAULT_HEIGHT_M


def _ensure_polygons(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    # Keep only polygons (OSM sometimes returns points/lines)
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()

    # Explode multipolygons to polygons for simpler processing
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    gdf = gdf[gdf.geometry.type == "Polygon"].copy()
    return gdf


def _project_to_utm16(gdf_wgs84: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    # UTM zone 16N fits Chicago well (EPSG:32616)
    return gdf_wgs84.to_crs(epsg=32616)


def _skyline_profile(buildings_utm: gpd.GeoDataFrame, samples: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      xs: sampled northing positions (meters)
      hs: skyline height at each x (meters)
    We approximate a silhouette by taking each building's northing bounds
    and applying its height across that span.
    """
    minx, miny, maxx, maxy = buildings_utm.total_bounds
    # In EPSG:32616: x=easting, y=northing
    y_min = miny
    y_max = maxy

    xs = np.linspace(y_min, y_max, samples)
    hs = np.zeros(samples, dtype=float)

    # Apply each building height across its northing extent (bounds-based approximation)
    for geom, h in zip(buildings_utm.geometry.values, buildings_utm["height_m"].values):
        if geom is None:
            continue
        b_minx, b_miny, b_maxx, b_maxy = geom.bounds  # x=easting, y=northing
        # Find indices in xs that fall within [b_miny, b_maxy]
        left = np.searchsorted(xs, b_miny, side="left")
        right = np.searchsorted(xs, b_maxy, side="right")
        if right > left:
            hs[left:right] = np.maximum(hs[left:right], h)

    return xs, hs


def _profile_to_svg_path(xs_m: np.ndarray, hs_m: np.ndarray) -> str:
    """
    Map profile to pixels and return an SVG path string for a filled silhouette.
    screen-x: along xs
    screen-y: ground - scaled height
    """
    # Normalize x to [0, SVG_WIDTH]
    x0 = xs_m[0]
    x1 = xs_m[-1]
    span = (x1 - x0) if (x1 - x0) != 0 else 1.0

    # Scale height so tallest building uses most of available vertical space
    max_h = max(float(np.max(hs_m)), 1.0)
    usable_h_px = max(GROUND_PX - 40, 50)
    y_scale = usable_h_px / max_h

    pts = []
    for i in range(len(xs_m)):
        x_px = (xs_m[i] - x0) / span * SVG_WIDTH
        y_px = GROUND_PX - hs_m[i] * y_scale
        pts.append((x_px, y_px))

    # Build a closed silhouette path: start at ground-left → up to skyline → ground-right → close
    d = []
    d.append(f"M 0 {GROUND_PX:.2f}")
    d.append(f"L {pts[0][0]:.2f} {pts[0][1]:.2f}")

    for (x, y) in pts[1:]:
        d.append(f"L {x:.2f} {y:.2f}")

    d.append(f"L {SVG_WIDTH:.2f} {GROUND_PX:.2f}")
    d.append(f"L {SVG_WIDTH:.2f} {SVG_HEIGHT:.2f}")
    d.append(f"L 0 {SVG_HEIGHT:.2f}")
    d.append("Z")
    return " ".join(d)


def write_svg(path_d: str, out_svg: str):
    svg = f"""<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}">
  <rect x="0" y="0" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" fill="white"/>
  <path d="{path_d}" fill="black" stroke="black" stroke-width="2" />
</svg>
"""
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    # 1) Query only "skyline-relevant" buildings:
    #    - those with explicit height
    #    - OR those with building:levels
    # This avoids downloading *all* buildings in the wide bbox (which is huge).
    tags_height = {"building": True, "height": True}
    tags_levels = {"building": True, "building:levels": True}

    print("Query 1/2: buildings with height tag…")
    bbox = (NORTH, SOUTH, EAST, WEST)
    gdf_h = ox.features_from_bbox(bbox=bbox, tags=tags_height)

    print("Query 2/2: buildings with building:levels tag…")
    gdf_l = ox.features_from_bbox(bbox=bbox, tags=tags_height)


    # Combine and clean
    gdf = gpd.GeoDataFrame(
        pd.concat([gdf_h, gdf_l], ignore_index=True),
        crs=gdf_h.crs if gdf_h is not None and len(gdf_h) else gdf_l.crs
    )

    gdf = _ensure_polygons(gdf)

    # Drop duplicates (same OSM element may appear in both queries)
    # OSMnx usually includes an 'osmid' index/column; handle both cases.
    if "osmid" in gdf.columns:
        gdf = gdf.drop_duplicates(subset=["osmid"]).copy()
    else:
        gdf = gdf[~gdf.index.duplicated(keep="first")].copy()

    # 2) Estimate heights
    gdf["height_m"] = gdf.apply(_estimate_height_m, axis=1)

    # Optional: ignore short buildings so the silhouette is cleaner (tweak as desired)
    MIN_HEIGHT_M = 30.0  # ~6 floors
    gdf = gdf[gdf["height_m"] >= MIN_HEIGHT_M].copy()

    # 3) Project to UTM and build skyline profile
    gdf_utm = _project_to_utm16(gdf)
    xs, hs = _skyline_profile(gdf_utm, SAMPLES)

    # 4) Export SVG silhouette
    path_d = _profile_to_svg_path(xs, hs)
    write_svg(path_d, OUT_SVG)

    print(f"Buildings used: {len(gdf_utm)}")
    print(f"Wrote: {OUT_SVG}")


if __name__ == "__main__":
    main()
