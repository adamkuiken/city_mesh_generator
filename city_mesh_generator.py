"""
city_mesh_generator.py

Generate a simple 3D mesh (OBJ) by extruding OSM building footprints
around a user-specified center location.

Examples:
  python city_mesh_generator.py --place "Willis Tower, Chicago, IL" --span-m 400
  python city_mesh_generator.py --place "John Hancock Center, Chicago, IL" --span-m 350 --out hancock.obj
  python city_mesh_generator.py --center-lat 41.8988 --center-lon -87.6234 --span-m 450

Dependencies:
  pip install osmnx geopandas shapely pyproj numpy
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import List, Tuple, Dict, Iterable, Optional

import numpy as np
import geopandas as gpd
import osmnx as ox
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import triangulate


# ----------------------------
# Height settings
# ----------------------------
DEFAULT_HEIGHT_M = 18.0     # fallback if no tags (~6 floors)
METERS_PER_LEVEL = 3.0      # rough conversion
DEFAULT_MIN_HEIGHT_M = 6.0  # ignore sheds


# ----------------------------
# Mesh settings
# ----------------------------
SIMPLIFY_TOL_M = 0.15       # polygon simplification in meters
DEFAULT_TAGS = {"building": True}


@dataclass
class ObjMesh:
    vertices: List[Tuple[float, float, float]]
    faces: List[Tuple[int, int, int]]  # triangle faces, 1-based indices for OBJ


def _to_float(x) -> Optional[float]:
    try:
        if x is None:
            return None
        s = str(x).lower().strip()
        for token in ["meters", "meter", "m"]:
            s = s.replace(token, "")
        s = s.strip()
        return float(s)
    except Exception:
        return None


def estimate_height_m(row: Dict) -> float:
    # Prefer explicit height
    h = _to_float(row.get("height"))
    if h is not None and h > 0:
        return float(h)

    # building:levels fallback
    lv = _to_float(row.get("building:levels"))
    if lv is None:
        lv = _to_float(row.get("levels"))
    if lv is not None and lv > 0:
        return float(lv) * METERS_PER_LEVEL

    return float(DEFAULT_HEIGHT_M)


def local_utm_epsg_from_lon_lat(lon: float, lat: float) -> int:
    zone = int(math.floor((lon + 180.0) / 6.0) + 1)
    is_northern = lat >= 0
    return (32600 + zone) if is_northern else (32700 + zone)


def clean_polygons(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    gdf = gdf[gdf.geom_type == "Polygon"].copy()
    return gdf


def geocode_place(place: str) -> Tuple[float, float]:
    """
    Returns (lat, lon).
    Uses OSMnx geocoder (Nominatim under the hood).
    """
    # ox.geocode returns (lat, lon)
    lat, lon = ox.geocode(place)
    return float(lat), float(lon)


def fetch_buildings_near_point(center_lat: float, center_lon: float, dist_m: float, tags=None) -> gpd.GeoDataFrame:
    tags = tags or DEFAULT_TAGS
    gdf = ox.features_from_point((center_lat, center_lon), tags=tags, dist=dist_m)

    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    return clean_polygons(gdf)


def gdf_to_utm(gdf: gpd.GeoDataFrame, center_lon: float, center_lat: float) -> gpd.GeoDataFrame:
    utm_epsg = local_utm_epsg_from_lon_lat(center_lon, center_lat)
    return gdf.to_crs(epsg=utm_epsg)


def polygon_to_extruded_mesh(poly: Polygon, height_m: float, simplify_tol_m: float = SIMPLIFY_TOL_M) -> ObjMesh:
    if poly.is_empty:
        return ObjMesh([], [])

    if simplify_tol_m and simplify_tol_m > 0:
        poly = poly.simplify(simplify_tol_m, preserve_topology=True)

    if poly.is_empty or (not poly.is_valid):
        return ObjMesh([], [])

    tris = triangulate(poly)
    if not tris:
        return ObjMesh([], [])

    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    vmap: Dict[Tuple[float, float, float], int] = {}

    def vid(v: Tuple[float, float, float]) -> int:
        if v in vmap:
            return vmap[v]
        vmap[v] = len(verts) + 1  # OBJ is 1-based
        verts.append(v)
        return vmap[v]

    # Roof and floor
    for t in tris:
        coords = list(t.exterior.coords)[:-1]
        if len(coords) != 3:
            continue
        a2, b2, c2 = coords

        aT = (a2[0], a2[1], height_m)
        bT = (b2[0], b2[1], height_m)
        cT = (c2[0], c2[1], height_m)
        faces.append((vid(aT), vid(bT), vid(cT)))

        aB = (a2[0], a2[1], 0.0)
        bB = (b2[0], b2[1], 0.0)
        cB = (c2[0], c2[1], 0.0)
        # reverse winding for bottom
        faces.append((vid(cB), vid(bB), vid(aB)))

    # Side walls
    ring = list(poly.exterior.coords)
    if ring[0] != ring[-1]:
        ring.append(ring[0])

    for i in range(len(ring) - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        if (x1 == x2) and (y1 == y2):
            continue

        v1B = (x1, y1, 0.0)
        v2B = (x2, y2, 0.0)
        v2T = (x2, y2, height_m)
        v1T = (x1, y1, height_m)

        i1B = vid(v1B)
        i2B = vid(v2B)
        i2T = vid(v2T)
        i1T = vid(v1T)

        faces.append((i1B, i2B, i2T))
        faces.append((i1B, i2T, i1T))

    return ObjMesh(verts, faces)


def merge_meshes(meshes: Iterable[ObjMesh]) -> ObjMesh:
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    offset = 0
    for m in meshes:
        if not m.vertices or not m.faces:
            continue
        verts.extend(m.vertices)
        faces.extend([(a + offset, b + offset, c + offset) for (a, b, c) in m.faces])
        offset += len(m.vertices)
    return ObjMesh(verts, faces)


def write_obj(mesh: ObjMesh, out_obj: str) -> None:
    out_mtl = out_obj.rsplit(".", 1)[0] + ".mtl"
    mtl_basename = out_mtl.split("/")[-1].split("\\")[-1]

    with open(out_obj, "w", encoding="utf-8") as f:
        f.write("# Generated by city_mesh_generator.py\n")
        f.write(f"mtllib {mtl_basename}\n")
        f.write("o CityBuildings\n")
        f.write("usemtl BuildingMat\n")

        for (x, y, z) in mesh.vertices:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")

        for (a, b, c) in mesh.faces:
            f.write(f"f {a} {b} {c}\n")

    with open(out_mtl, "w", encoding="utf-8") as f:
        f.write("# Material for CityBuildings\n")
        f.write("newmtl BuildingMat\n")
        f.write("Ka 0.15 0.15 0.15\n")
        f.write("Kd 0.60 0.60 0.60\n")
        f.write("Ks 0.05 0.05 0.05\n")
        f.write("Ns 10.0\n")
        f.write("d 1.0\n")
        f.write("illum 2\n")


def main():
    parser = argparse.ArgumentParser(description="Generate an extruded building mesh around a place or lat/lon.")
    parser.add_argument("--place", type=str, default="", help='Place name or address (e.g. "Willis Tower, Chicago, IL")')
    parser.add_argument("--center-lat", type=float, default=None, help="Center latitude (if not using --place)")
    parser.add_argument("--center-lon", type=float, default=None, help="Center longitude (if not using --place)")
    parser.add_argument("--span-m", type=float, default=400.0, help="Diameter of the area in meters (approx).")
    parser.add_argument("--out", type=str, default="city_mesh.obj")
    parser.add_argument("--min-height-m", type=float, default=DEFAULT_MIN_HEIGHT_M)
    parser.add_argument("--max-buildings", type=int, default=0, help="0 means no cap")
    parser.add_argument("--simplify-m", type=float, default=SIMPLIFY_TOL_M, help="Footprint simplify tolerance in meters")
    args = parser.parse_args()

    # Resolve center
    if args.place.strip():
        center_lat, center_lon = geocode_place(args.place.strip())
        print(f'Geocoded "{args.place}" -> lat={center_lat:.6f}, lon={center_lon:.6f}')
    else:
        if args.center_lat is None or args.center_lon is None:
            raise ValueError("Provide either --place or both --center-lat and --center-lon.")
        center_lat, center_lon = float(args.center_lat), float(args.center_lon)

    # Sanity check
    if not (-90 <= center_lat <= 90) or not (-180 <= center_lon <= 180):
        raise ValueError("Center lat/lon out of range. Did you swap them?")

    # Use point-distance query (robust; avoids huge bbox / subdivide warnings)
    dist_m = max(args.span_m / 2.0, 50.0)
    print(f"Fetching buildings within {dist_m:.1f}m of center…")

    gdf = fetch_buildings_near_point(center_lat, center_lon, dist_m)
    if len(gdf) == 0:
        print("No buildings found. Increase --span-m or try a different --place.")
        return

    # Estimate heights and filter
    gdf["height_m"] = gdf.apply(lambda r: estimate_height_m(r), axis=1)
    gdf = gdf[gdf["height_m"] >= args.min_height_m].copy()
    if len(gdf) == 0:
        print("Buildings found, but none met --min-height-m. Lower the threshold.")
        return

    # Optionally cap
    gdf = gdf.sort_values("height_m", ascending=False)
    if args.max_buildings and args.max_buildings > 0:
        gdf = gdf.head(args.max_buildings)

    # Project to local UTM meters
    gdf_utm = gdf_to_utm(gdf, center_lon, center_lat)

    # Build meshes
    meshes: List[ObjMesh] = []
    used = 0
    for _, row in gdf_utm.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        h = float(row["height_m"])
        if isinstance(geom, Polygon):
            m = polygon_to_extruded_mesh(geom, h, simplify_tol_m=args.simplify_m)
            if m.vertices:
                meshes.append(m)
                used += 1
        elif isinstance(geom, MultiPolygon):
            for p in geom.geoms:
                m = polygon_to_extruded_mesh(p, h, simplify_tol_m=args.simplify_m)
                if m.vertices:
                    meshes.append(m)
                    used += 1

    merged = merge_meshes(meshes)
    write_obj(merged, args.out)

    print(f"Buildings meshed: {used}")
    print(f"Vertices: {len(merged.vertices)}  Faces (tri): {len(merged.faces)}")
    print(f"Wrote: {args.out} (and matching .mtl)")


if __name__ == "__main__":
    main()

