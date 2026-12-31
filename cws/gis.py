"""Two-recorder spatial check.

Hearing species X at recorder A then recorder B only shows the movement is
*not ruled out*; d/dt is a MINIMUM speed. The check can positively say
"different individuals" (speed impossible) but never "same individual".
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from datetime import datetime
from math import asin, atan2, cos, degrees, isnan, radians, sin, sqrt

import pandas as pd

EARTH_R_M = 6_371_008.8

# Map colours: no green anywhere. Steel blue = in range / movement possible; signal orange = warning.
MAP_OK, MAP_WARN = "#4A7C96", "#E65100"
MAX_ZOOM = 15          # Esri World Topo has no tiles for much of rural India beyond z15 ("Map data not yet available")
MASK_DECIMALS = 1      # 0.1 degree is about 11 km of latitude (about 9-11 km of longitude across India)
REGIONS_PATH = Path(__file__).resolve().parent.parent / "config" / "regions.json"

# (label, streamlit level). Raw strings like "cannot_exclude_same_individual" never reach the UI.
VERDICT_UI = {
    "different_individuals": ("Different individuals: this speed is not physically possible", "warning"),
    "cannot_exclude_same_individual": ("Could be one animal moving: speed is possible (not proof)", "success"),
}


def verdict_label(verdict: str) -> str:
    return VERDICT_UI.get(verdict, (str(verdict).replace("_", " ").capitalize(), "info"))[0]


def verdict_level(verdict: str) -> str:
    return VERDICT_UI.get(verdict, ("", "info"))[1]


@dataclass
class Detection:
    recorder_id: str
    lat: float
    lon: float
    timestamp: datetime
    species: str


def mask_value(x, decimals: int = MASK_DECIMALS):
    """Round one coordinate for display (anti-poaching masking). None / NaN pass through unchanged."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    return v if isnan(v) else round(v, decimals)


def format_coord(lat, lon, decimals=None) -> str:
    """'11.4, 76.7' when masked (decimals given), else 4-decimal exact."""
    d = 4 if decimals is None else decimals
    return f"{float(lat):.{d}f}, {float(lon):.{d}f}"


def mask_frame(df: pd.DataFrame, decimals: int = MASK_DECIMALS, lat_col: str = "latitude", lon_col: str = "longitude") -> pd.DataFrame:
    """Copy of `df` with its coordinate columns rounded for DISPLAY. Never feed the result to physics: speed and
    distance must always be computed from the exact coordinates."""
    out = df.copy()
    for c in (lat_col, lon_col):
        if c in out:
            out[c] = out[c].map(lambda v: mask_value(v, decimals))
    return out


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = radians(lat1), radians(lat2)
    dp, dl = p2 - p1, radians(lon2 - lon1)
    a = sin(dp / 2) ** 2 + cos(p1) * cos(p2) * sin(dl / 2) ** 2
    return 2 * EARTH_R_M * asin(sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    p1, p2, dl = radians(lat1), radians(lat2), radians(lon2 - lon1)
    y = sin(dl) * cos(p2)
    x = cos(p1) * sin(p2) - sin(p1) * cos(p2) * cos(dl)
    return (degrees(atan2(y, x)) + 360) % 360


def assess_movement(a: Detection, b: Detection, max_speed_ms: float = 18.0,
                    clock_tolerance_s: float = 1.0, detection_range_m: float = 100.0) -> dict:
    """Compare two detections of the same species at two recorders."""
    if b.timestamp < a.timestamp:
        a, b = b, a
    d = haversine_m(a.lat, a.lon, b.lat, b.lon)
    dt = (b.timestamp - a.timestamp).total_seconds()
    eff_dt = dt + clock_tolerance_s          # most generous reading for clock drift
    min_speed = d / eff_dt if eff_dt > 0 else float("inf")
    if dt <= clock_tolerance_s and d > 2 * detection_range_m:
        verdict, note = "different_individuals", "heard at both sites at (nearly) the same time, too far apart for one animal"
    elif min_speed > max_speed_ms:
        verdict, note = "different_individuals", f"would need >= {min_speed:.1f} m/s, above plausible flight speed"
    else:
        verdict, note = "cannot_exclude_same_individual", "speed is physically possible; this does not prove it is one animal"
    return dict(species=a.species, from_recorder=a.recorder_id, to_recorder=b.recorder_id,
                distance_m=d, dt_s=dt, min_speed_ms=min_speed,
                bearing_deg=bearing_deg(a.lat, a.lon, b.lat, b.lon), verdict=verdict, note=note,
                from_lat=a.lat, from_lon=a.lon, to_lat=b.lat, to_lon=b.lon)


def find_movement_pairs(dets, max_gap_s: float = 600.0, **kw) -> pd.DataFrame:
    """For each species, compare consecutive detections that occur at different recorders."""
    rows = []
    by_sp = {}
    for d in sorted(dets, key=lambda d: d.timestamp):
        by_sp.setdefault(d.species, []).append(d)
    for seq in by_sp.values():
        for a, b in zip(seq, seq[1:]):
            if a.recorder_id != b.recorder_id and (b.timestamp - a.timestamp).total_seconds() <= max_gap_s:
                rows.append(assess_movement(a, b, **kw))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["verdict_label"] = df.verdict.map(verdict_label)
    return df


def render_leaflet_html(recorders: list, pairs: pd.DataFrame, mask_decimals=None) -> str:
    """Standalone Leaflet map (needs internet in the viewing browser for tiles and Leaflet).

    Tiles: Esri World Topo Map (terrain, forest cover and roads; no API key). OpenStreetMap's own tile servers
    answer 403 to iframes that send no Referer, and CartoDB showed an API-key watermark in Streamlit's iframe.
    Esri's public tile service is fine for demos; check Esri's terms before any production use.
    Zoom is capped at 15 (map and tile layer): Esri has no tiles beyond that over much of rural India.
    Recorders may carry status "ok" | "warn" to colour their marker (steel blue / signal orange) and a "note" for the popup.

    mask_decimals: None = exact coordinates. An int (normally 1, about 11 km) rounds every coordinate BEFORE it is
    written into the page, so exact positions never appear in the HTML, markers or popups. Distances, times and
    speeds in the popups still come from the exact analysis.
    """
    dec = mask_decimals
    recs = []
    for r in recorders:
        r = dict(r)
        if dec is not None:
            r["lat"], r["lon"] = mask_value(r["lat"], dec), mask_value(r["lon"], dec)
        r["coords"] = format_coord(r["lat"], r["lon"], dec) + (f" (masked to a ~{111 * 10 ** -dec:.0f} km grid)" if dec is not None else "")
        recs.append(r)
    segs = [] if pairs is None or pairs.empty else pairs.to_dict("records")
    if dec is not None:
        for s in segs:
            for k in ("from_lat", "from_lon", "to_lat", "to_lon"):
                s[k] = mask_value(s[k], dec)
    data = json.dumps(dict(recorders=recs, segments=segs, ok=MAP_OK, warn=MAP_WARN), default=str).replace("</", "<\\/")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Recorder map</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css"/>
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>html,body,#map{{height:100%;margin:0}}</style></head><body><div id="map"></div><script>
const D={data};
const MAXZ={MAX_ZOOM};
const map=L.map('map',{{maxZoom:MAXZ}});
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{{z}}/{{y}}/{{x}}',{{maxZoom:MAXZ,maxNativeZoom:MAXZ,attribution:'Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ, TomTom, Intermap, iPC, USGS, FAO, NPS, NRCAN, GeoBase, Kadaster NL, Ordnance Survey, Esri Japan, METI, Esri China (Hong Kong), and the GIS User Community'}}).addTo(map);
const pts=[];
D.recorders.forEach(r=>{{const c=r.status==='warn'?D.warn:D.ok;L.circleMarker([r.lat,r.lon],{{radius:9,color:'#ffffff',weight:2,fillColor:c,fillOpacity:0.95}}).addTo(map).bindPopup('<b>'+r.id+'</b><br>'+r.coords+(r.note?'<br>'+r.note:''));pts.push([r.lat,r.lon]);}});
D.segments.forEach(s=>{{
  const col=s.verdict==='different_individuals'?D.warn:D.ok;
  L.polyline([[s.from_lat,s.from_lon],[s.to_lat,s.to_lon]],{{color:col,weight:4}}).addTo(map)
   .bindPopup('<b>'+s.species+'</b><br>'+s.from_recorder+' to '+s.to_recorder+'<br>'+s.distance_m.toFixed(0)+' m in '+s.dt_s.toFixed(0)+' s<br>min speed '+s.min_speed_ms.toFixed(1)+' m/s<br>'+s.verdict_label);
}});
if(pts.length)map.fitBounds(pts,{{padding:[40,40],maxZoom:MAXZ}});else map.setView([12.97,77.59],10);
</script></body></html>"""


# ----------------------------------------------------------------------------- geographic range guardrail
RANGE_LEVEL = {"within": "success", "out_of_range": "warning", "unknown_species": "info", "no_location": "info"}


@lru_cache(maxsize=2)
def load_regions(path: str = None) -> dict:
    return json.loads(Path(path or REGIONS_PATH).read_text())["regions"]


def _xy_km(lat, lon, lat0):
    """Local flat-earth projection in km (error well under 1% over a few hundred km)."""
    return lon * 111.32 * cos(radians(lat0)), lat * 110.57


def _point_segment_km(lat, lon, a, b) -> float:
    px, py = _xy_km(lat, lon, lat)
    ax, ay = _xy_km(a[0], a[1], lat)
    bx, by = _xy_km(b[0], b[1], lat)
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return sqrt((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2)


def km_outside_region(lat: float, lon: float, region: dict) -> float:
    """0 if inside the region, else kilometres to its edge. Regions are either a ridge corridor or a bbox."""
    if "bbox" in region:
        la0, lo0, la1, lo1 = region["bbox"]
        dlat, dlon = max(la0 - lat, 0, lat - la1), max(lo0 - lon, 0, lon - lo1)
        return sqrt((dlat * 110.57) ** 2 + (dlon * 111.32 * cos(radians(lat))) ** 2)
    d = min(_point_segment_km(lat, lon, a, b) for ridge in region["ridges"] for a, b in zip(ridge, ridge[1:]))
    return max(0.0, d - region["buffer_km"])


def range_check(species: str, lat, lon, regions_path: str = None, show_distance: bool = True) -> dict:
    """Compare a GPS point with the documented region(s) of a species (config/species_config.json 'regions').

    Returns status: within | out_of_range | unknown_species | no_location, plus a message and a Streamlit level.
    This checks coarse region corridors (config/regions.json), NOT IUCN range polygons.
    show_distance=False leaves the "N km outside" figure out of the message (used while coordinates are masked, because
    a distance to a known ridge line would otherwise leak position beyond the masked grid). The check itself always
    uses the exact coordinates.
    """
    from .species import resolve
    e = resolve(species)
    out = dict(species=species, status="unknown_species", region=None, km_outside=None, regions=[], region_verified=None, approximate=True)
    if e is None:
        out["message"] = f"No documented range for {species}: cannot check location."
        return out
    out.update(regions=list(e.get("regions", [])), region_verified=e.get("region_verified"))
    try:
        bad = lat is None or lon is None or isnan(float(lat)) or isnan(float(lon))
    except (TypeError, ValueError):
        bad = True
    if bad:
        out.update(status="no_location", message="No recorder location, so range was not checked.")
        return out
    defs = load_regions(regions_path)
    dists = {r: km_outside_region(float(lat), float(lon), defs[r]) for r in e.get("regions", []) if r in defs}
    if not dists:
        out.update(status="unknown_species", message=f"No usable region listed for {species}.")
        return out
    nearest = min(dists, key=dists.get)
    if dists[nearest] <= 0:
        out.update(status="within", region=nearest, km_outside=0.0,
                   message=f"Within documented range: {nearest} (coarse corridor check)")
    else:
        where = f"{dists[nearest]:.0f} km outside {nearest}" if show_distance else f"outside {nearest}"
        out.update(status="out_of_range", region=nearest, km_outside=dists[nearest] if show_distance else None,
                   message=f"Out-of-range geographic anomaly: {where}. Route to expert.")
    return out


def range_level(check: dict) -> str:
    return RANGE_LEVEL.get(check["status"], "info")
