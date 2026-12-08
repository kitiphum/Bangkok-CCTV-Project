#!/usr/bin/env python3
"""
Bangkok CCTV Image Analysis — Master Execution Pipeline
Course: 2190513 Data Science (ICE), Semester 2026/1

Stages
  [Required Task] Additional data collection (4 external sources: 3 APIs + 1 HTML scrape)
  [Component 1]   Data Engineering: OpenCV quality audit, YOLOv8 detection, feature store
  [Component 2]   Data Science: hypothesis tests, clustering, forecasting, anomaly detection
  [Outputs]       CSV tables, model artifact and a JSON summary read by dashboard_app.py

Usage
  # Dress rehearsal on SIMULATED detections (no images needed). Never present these numbers
  # as findings: the rain / PM2.5 effects are planted by the simulator.
  python run_pipeline.py --mode demo

  # Real BMA dataset (cctv_images.zip extracted + cctv_info.csv from the course Drive folder):
  python run_pipeline.py --mode real --images-dir ./cctv_images --camera-info ./cctv_info.csv

  # Only look at how the image folder is organised (no YOLO, a few seconds):
  python run_pipeline.py --mode real --images-dir ./cctv_images --camera-info ./cctv_info.csv --inspect
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler

try:
    from ultralytics import YOLO

    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

try:
    from tqdm import tqdm
except ImportError:  # progress bars are optional

    def tqdm(iterable, **_kwargs):
        return iterable


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("bkk_cctv_pipeline")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Passenger Car Equivalent (PCE) weights used in traffic engineering
PCE_WEIGHTS = {"motorcycle": 0.33, "bicycle": 0.20, "car": 1.00, "bus": 2.50, "truck": 2.50}
VEHICLE_COLS = ["car", "motorcycle", "bus", "truck", "bicycle"]

# COCO class IDs kept from YOLOv8
COCO_TRAFFIC_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CITY_CENTER = (13.7456, 100.5341)  # Siam interchange, used for distance-to-centre
RAIN_THRESHOLD_MM = 0.5  # mm per hour: an hour counts as "rainy" above this
TRAIN_FRACTION = 0.80  # chronological split: first 80% of the period is the training window
MIN_HOURS_PER_GROUP = 8  # minimum rainy / dry hours needed to run the rain tests

STATUS_TO_AUDIT_COL = {
    "DROPPED_CORRUPT": "dropped_corrupt",
    "DROPPED_LOW_RES": "dropped_low_res",
    "DROPPED_DARK_OR_BLANK": "dropped_dark_blank",
    "DROPPED_BLURRY": "dropped_blurry",
    "DROPPED_DUPLICATE": "dropped_duplicate",
    "DROPPED_PLACEHOLDER": "dropped_placeholder",
    "DROPPED_NO_TIMESTAMP": "dropped_no_timestamp",
    "FLAGGED_HIGH_GLARE": "flagged_high_glare",
    "FLAGGED_LOW_LIGHT": "flagged_low_light",
    "FLAGGED_WET_REFLECTION": "flagged_wet_reflection",
    "VALID_CLEAR": "valid_clear",
}

# District anchors used ONLY by the demo simulator (district, lat, lon, corridor type)
DEMO_ZONES = [
    ("Pathum Wan", 13.7466, 100.5347, "CBD_Commercial"),
    ("Bang Rak", 13.7278, 100.5241, "CBD_Office"),
    ("Sathon", 13.7204, 100.5292, "CBD_Office"),
    ("Watthana", 13.7372, 100.5608, "CBD_Commercial"),
    ("Khlong Toei", 13.7196, 100.5621, "Arterial_Mixed"),
    ("Ratchathewi", 13.7588, 100.5344, "CBD_TransitHub"),
    ("Phaya Thai", 13.7796, 100.5447, "Commuter_Arterial"),
    ("Chatuchak", 13.8160, 100.5612, "Expressway_Hub"),
    ("Din Daeng", 13.7697, 100.5565, "Expressway_Hub"),
    ("Huai Khwang", 13.7767, 100.5794, "Nightlife_Commercial"),
    ("Lat Phrao", 13.8165, 100.6075, "Commuter_Arterial"),
    ("Bang Kapi", 13.7658, 100.6478, "Suburban_Arterial"),
    ("Phra Nakhon", 13.7563, 100.4997, "OldTown_Local"),
    ("Pom Prap Sattru Phai", 13.7511, 100.5131, "OldTown_Local"),
    ("Bang Sue", 13.8097, 100.5372, "Transit_Freight"),
    ("Thon Buri", 13.7249, 100.4859, "Bridge_Commuter"),
    ("Khlong San", 13.7306, 100.5093, "Bridge_Commuter"),
    ("Bang Na", 13.6682, 100.6140, "Expressway_Freight"),
    ("Phra Khanong", 13.7022, 100.6016, "Commuter_Arterial"),
    ("Yan Nawa", 13.6969, 100.5430, "Expressway_Freight"),
]


def ensure_dirs(base_dir: Path) -> Dict[str, Path]:
    paths = {
        "external": base_dir / "data" / "external",
        "processed": base_dir / "data" / "processed",
        "models": base_dir / "data" / "models",
        "cache": base_dir / "data" / "processed" / "_cache",
        "samples": base_dir / "data" / "processed" / "validation_samples",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def to_hour_index(series: pd.Series) -> pd.Series:
    """Hour-floored timestamps with one fixed resolution so joins never mismatch."""
    return pd.to_datetime(series).dt.floor("h").astype("datetime64[ns]")


def json_safe(obj):
    """Recursively converts NumPy / pandas scalars and NaN into JSON-friendly values."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ===========================================================================
# REQUIRED TASK: ADDITIONAL DATA COLLECTION (4 SOURCES)
# Separate from Component 1 (Data Engineering) per the project brief.
# ===========================================================================
def parse_district_table(html: str) -> pd.DataFrame:
    """
    Parses the Wikipedia "List of districts of Bangkok" table with BeautifulSoup.
    Columns are located by header text (District, Population, Latitude, Longitude), not by
    position, so the scraper survives column re-ordering.
    """
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table", class_="wikitable"):
        header_row = table.find("tr")
        if header_row is None:
            continue
        headers = [re.sub(r"[^a-z]", "", c.get_text(" ", strip=True).lower()) for c in header_row.find_all(["th", "td"])]

        def col(*keys: str) -> Optional[int]:
            return next((i for i, h in enumerate(headers) if any(k in h for k in keys)), None)

        i_name, i_pop, i_lat, i_lon = col("district", "khet"), col("popu"), col("latitude"), col("longitude")
        i_thai, i_sub = col("thai"), col("subdistrict", "khwaeng")
        if None in (i_name, i_pop, i_lat, i_lon):
            continue

        rows = []
        for tr in table.find_all("tr")[1:]:
            cells = [re.sub(r"\[.*?\]", "", c.get_text(" ", strip=True)).strip() for c in tr.find_all(["td", "th"])]
            if len(cells) <= max(i_name, i_pop, i_lat, i_lon):
                continue
            pop_digits = re.sub(r"[^\d]", "", cells[i_pop])
            lat_m = re.search(r"-?\d+(?:\.\d+)?", cells[i_lat])
            lon_m = re.search(r"-?\d+(?:\.\d+)?", cells[i_lon])
            if not (cells[i_name] and pop_digits and lat_m and lon_m):
                continue
            row = {
                "district": cells[i_name],
                "population": int(pop_digits),
                "lat": float(lat_m.group()),
                "lon": float(lon_m.group()),
            }
            if i_thai is not None and i_thai < len(cells):
                row["district_th"] = cells[i_thai]
            if i_sub is not None and i_sub < len(cells) and re.sub(r"[^\d]", "", cells[i_sub]):
                row["n_subdistricts"] = int(re.sub(r"[^\d]", "", cells[i_sub]))
            rows.append(row)
        if len(rows) >= 40:  # Bangkok has 50 districts
            return pd.DataFrame(rows)
    raise ValueError("No table with District / Population / Latitude / Longitude columns and >= 40 rows was found")


class ExternalDataScraper:
    """
    Collects 4 external Bangkok datasets.

    Every dataset records where it came from in `self.provenance`:
      live      - fetched from the web in this run
      cache     - network failed, reused the CSV saved by an earlier successful live fetch
      synthetic - network failed and no cache: generated placeholder numbers (demo only)
    Synthetic data is refused unless `allow_synthetic=True`, so a real analysis can never
    silently run on invented weather or demographics.
    """

    def __init__(self, out_dir: Path, start_date: str, end_date: str, allow_synthetic: bool = False):
        self.out_dir = out_dir
        self.start_date = start_date
        self.end_date = end_date
        self.allow_synthetic = allow_synthetic
        self.provenance: Dict[str, str] = {}
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Chula-2190513-BangkokCCTV-Research/1.0 (Educational Project)"})

    # -- shared live -> cache -> synthetic resolution -----------------------
    def _collect(
        self,
        key: str,
        filename: str,
        live_fn: Callable[[], pd.DataFrame],
        synthetic_fn: Callable[[], pd.DataFrame],
        covers_fn: Optional[Callable[[pd.DataFrame], bool]] = None,
    ) -> pd.DataFrame:
        cache_path = self.out_dir / filename
        try:
            df = live_fn()
            df["source"] = "live"
            df.to_csv(cache_path, index=False)
            self.provenance[key] = "live"
            logger.info(f"  -> {key}: {len(df):,} rows fetched live.")
            return df
        except Exception as exc:  # network errors, HTTP errors, parsing errors
            logger.warning(f"  -> {key}: live fetch failed ({type(exc).__name__}: {str(exc)[:160]})")

        if cache_path.exists():
            cached = pd.read_csv(cache_path)
            if "timestamp_hour" in cached.columns:
                cached["timestamp_hour"] = pd.to_datetime(cached["timestamp_hour"])
            if (cached.get("source") == "live").all() and (covers_fn is None or covers_fn(cached)):
                self.provenance[key] = "cache"
                logger.warning(f"  -> {key}: using cached copy of an earlier live fetch ({cache_path.name}).")
                return cached

        if not self.allow_synthetic:
            raise RuntimeError(
                f"External source '{key}' could not be fetched and no cached live copy exists. "
                "Check the internet connection and re-run. (--allow-synthetic-external generates placeholder "
                "numbers instead, but then the results must not be presented as real findings.)"
            )
        df = synthetic_fn()
        df["source"] = "synthetic"
        df.to_csv(self.out_dir / filename.replace(".csv", "_SYNTHETIC.csv"), index=False)
        self.provenance[key] = "synthetic"
        logger.warning(f"  -> {key}: using SYNTHETIC placeholder data ({len(df):,} rows). Not real measurements.")
        return df

    def _covers_period(self, df: pd.DataFrame) -> bool:
        ts = pd.to_datetime(df["timestamp_hour"])
        return ts.min() <= pd.Timestamp(self.start_date) and ts.max() >= pd.Timestamp(f"{self.end_date} 23:00")

    def _fetch_hourly(self, url: str, hourly_vars: str, must_have: str) -> pd.DataFrame:
        params = {
            "latitude": 13.7563,
            "longitude": 100.5018,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "hourly": hourly_vars,
            "timezone": "Asia/Bangkok",
        }
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        df = pd.DataFrame(resp.json()["hourly"])
        df["timestamp_hour"] = pd.to_datetime(df["time"])
        df = df.drop(columns=["time"])
        if df.empty or df[must_have].isna().all():
            raise ValueError(f"API returned no '{must_have}' values for {self.start_date}..{self.end_date}")
        return df

    # --- Source 1: Open-Meteo Historical Weather API (ERA5 reanalysis) ---
    def fetch_weather(self) -> pd.DataFrame:
        logger.info("[Scraping 1/4] Bangkok hourly weather — Open-Meteo Historical Weather API")
        return self._collect(
            "weather",
            "bkk_weather_hourly.csv",
            lambda: self._fetch_hourly(
                "https://archive-api.open-meteo.com/v1/archive",
                "temperature_2m,relative_humidity_2m,precipitation,rain,cloud_cover,wind_speed_10m",
                "rain",
            ),
            self._synthetic_weather,
            self._covers_period,
        )

    def _synthetic_weather(self) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        hours = pd.date_range(f"{self.start_date} 00:00", f"{self.end_date} 23:00", freq="h")
        h = hours.hour.values
        temp = 29.5 + 4.2 * np.sin((h - 9) * np.pi / 12) + rng.normal(0, 0.7, len(hours))
        humidity = np.clip(74 - 14 * np.sin((h - 9) * np.pi / 12) + rng.normal(0, 4, len(hours)), 45, 98)
        rain_prob = np.where((h >= 15) & (h <= 21), 0.32, 0.08)
        is_rain = rng.random(len(hours)) < rain_prob
        rain_mm = np.where(is_rain, np.round(rng.exponential(5.5, len(hours)) + 0.5, 2), 0.0)
        return pd.DataFrame(
            {
                "timestamp_hour": hours,
                "temperature_2m": np.round(temp, 1),
                "relative_humidity_2m": np.round(humidity, 1),
                "precipitation": rain_mm,
                "rain": rain_mm,
                "cloud_cover": np.round(np.clip(40 + 45 * is_rain + rng.normal(0, 12, len(hours)), 5, 100), 1),
                "wind_speed_10m": np.round(np.clip(rng.gamma(2.5, 3.2, len(hours)), 1.0, 28.0), 1),
            }
        )

    # --- Source 2: Open-Meteo Air Quality API (CAMS) ---
    def fetch_air_quality(self, weather_df: pd.DataFrame) -> pd.DataFrame:
        logger.info("[Scraping 2/4] Bangkok hourly PM2.5 — Open-Meteo Air Quality API")
        return self._collect(
            "air_quality",
            "bkk_air_quality_hourly.csv",
            lambda: self._fetch_hourly(
                "https://air-quality-api.open-meteo.com/v1/air-quality", "pm2_5,pm10,nitrogen_dioxide,us_aqi", "pm2_5"
            ),
            lambda: self._synthetic_air_quality(weather_df),
            self._covers_period,
        )

    def _synthetic_air_quality(self, weather_df: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(108)
        hours = pd.to_datetime(weather_df["timestamp_hour"])
        h = hours.dt.hour.values
        rush_lag = 12.0 * np.exp(-0.5 * ((h - 9.5) / 2.0) ** 2) + 14.0 * np.exp(-0.5 * ((h - 20.0) / 2.2) ** 2)
        washout = np.clip(1.0 - 0.35 * (weather_df["rain"].values > RAIN_THRESHOLD_MM), 0.5, 1.0)
        pm25 = np.clip((18.0 + rush_lag + rng.normal(0, 3.2, len(hours))) * washout, 6.0, 95.0)
        return pd.DataFrame(
            {
                "timestamp_hour": hours.values,
                "pm2_5": np.round(pm25, 1),
                "pm10": np.round(pm25 * rng.uniform(1.45, 1.75, len(hours)), 1),
                "nitrogen_dioxide": np.round(np.clip(15.0 + 1.1 * rush_lag + rng.normal(0, 2.5, len(hours)), 5.0, 80.0), 1),
                "us_aqi": np.round(np.clip(pm25 * 2.8 + 12, 20, 180), 0),
            }
        )

    # --- Source 3: OpenStreetMap Overpass API (rail transit stations + universities) ---
    def fetch_osm_transit_pois(self) -> pd.DataFrame:
        logger.info("[Scraping 3/4] BTS/MRT stations and universities — OpenStreetMap Overpass API")
        return self._collect("osm_pois", "bkk_osm_transit_pois.csv", self._live_osm, self._synthetic_osm)

    def _live_osm(self) -> pd.DataFrame:
        query = """
        [out:json][timeout:60];
        (
          node["railway"="station"]["station"~"subway|light_rail|monorail"](13.62,100.38,13.95,100.75);
          node["amenity"="university"](13.62,100.38,13.95,100.75);
        );
        out body;
        """
        last_exc: Optional[Exception] = None
        for endpoint in ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"):
            try:
                resp = self.session.post(endpoint, data={"data": query}, timeout=90)
                resp.raise_for_status()
                rows = []
                for el in resp.json().get("elements", []):
                    tags = el.get("tags", {})
                    if "lat" not in el or "lon" not in el:
                        continue
                    rows.append(
                        {
                            "osm_id": el["id"],
                            "name": tags.get("name:en", tags.get("name", "Unknown")),
                            "poi_type": "station" if tags.get("railway") == "station" else "university",
                            "lat": el["lat"],
                            "lon": el["lon"],
                        }
                    )
                df = pd.DataFrame(rows)
                if df.empty or (df["poi_type"] == "station").sum() < 10:
                    raise ValueError("Overpass returned fewer than 10 rail stations")
                return df
            except Exception as exc:
                last_exc = exc
        raise last_exc if last_exc else RuntimeError("Overpass query failed")

    def _synthetic_osm(self) -> pd.DataFrame:
        stations = [
            ("Siam (BTS)", 13.7456, 100.5341), ("Asok / Sukhumvit", 13.7370, 100.5603),
            ("Sala Daeng / Si Lom", 13.7285, 100.5341), ("Mo Chit / Chatuchak", 13.8025, 100.5538),
            ("Victory Monument", 13.7627, 100.5371), ("Phaya Thai", 13.7568, 100.5338),
            ("Phrom Phong", 13.7306, 100.5698), ("Thong Lo", 13.7243, 100.5785),
            ("On Nut", 13.7056, 100.6010), ("Bang Na", 13.6683, 100.6047),
            ("Ha Yaek Lat Phrao", 13.8165, 100.5612), ("Phra Ram 9", 13.7579, 100.5651),
            ("Huai Khwang", 13.7789, 100.5738), ("Sam Yan", 13.7327, 100.5297),
            ("Hua Lamphong", 13.7376, 100.5171), ("Bang Sue", 13.8041, 100.5422),
            ("Chong Nonsi", 13.7238, 100.5294), ("Saphan Taksin", 13.7188, 100.5142),
            ("Wongwian Yai", 13.7211, 100.4953), ("Sanam Chai", 13.7443, 100.4945),
        ]
        rows = [{"osm_id": 1000 + i, "name": n, "poi_type": "station", "lat": la, "lon": lo} for i, (n, la, lo) in enumerate(stations)]
        rows.append({"osm_id": 2000, "name": "Chulalongkorn University", "poi_type": "university", "lat": 13.7384, "lon": 100.5321})
        return pd.DataFrame(rows)

    # --- Source 4: BeautifulSoup HTML scraping (Wikipedia: districts of Bangkok) ---
    def scrape_bangkok_districts(self) -> pd.DataFrame:
        logger.info("[Scraping 4/4] Bangkok district population and centroids — Wikipedia (BeautifulSoup)")

        def live() -> pd.DataFrame:
            resp = self.session.get("https://en.wikipedia.org/wiki/List_of_districts_of_Bangkok", timeout=30)
            resp.raise_for_status()
            return parse_district_table(resp.text)

        return self._collect("districts", "bkk_districts_scraped.csv", live, self._synthetic_districts)

    def _synthetic_districts(self) -> pd.DataFrame:
        approx_pop = [44000, 46000, 76000, 87000, 99000, 68000, 68000, 155000, 114000, 84000,
                      117000, 144000, 43000, 41000, 122000, 102000, 69000, 89000, 88000, 76000]
        return pd.DataFrame(
            [{"district": d, "population": p, "lat": la, "lon": lo} for (d, la, lo, _), p in zip(DEMO_ZONES, approx_pop)]
        )


# ===========================================================================
# COMPONENT 1: DATA ENGINEERING
# ===========================================================================
def read_image(path: Path) -> Tuple[Optional[np.ndarray], str]:
    """Reads an image via a byte buffer (works with Thai / non-ASCII paths on Windows) and returns (BGR image, md5)."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None, ""
    if buf.size == 0:
        return None, ""
    digest = hashlib.md5(buf.tobytes()).hexdigest()
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), digest


def quality_from_array(img: Optional[np.ndarray]) -> Dict[str, object]:
    """Classifies one decoded frame: DROPPED_* frames are unusable, FLAGGED_* are kept but labelled."""
    empty = {"brightness": np.nan, "contrast": np.nan, "blur_score": np.nan, "glare_ratio": np.nan, "wet_glare_ratio": np.nan}
    if img is None or img.size == 0:
        return {"status": "DROPPED_CORRUPT", **empty}
    h, w = img.shape[:2]
    if h < 120 or w < 160:
        return {"status": "DROPPED_LOW_RES", **empty, "img_width": w, "img_height": h}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare_ratio = float(np.mean(gray > 245))
    wet_glare_ratio = float(np.mean(gray[h // 2 :, :] > 235))  # bright specular area in the road half

    if brightness < 15.0 or contrast < 8.0:
        status = "DROPPED_DARK_OR_BLANK"
    elif blur_score < 35.0:
        status = "DROPPED_BLURRY"
    elif glare_ratio > 0.22:
        status = "FLAGGED_HIGH_GLARE"
    elif brightness < 55.0:
        status = "FLAGGED_LOW_LIGHT"
    elif wet_glare_ratio > 0.12:
        status = "FLAGGED_WET_REFLECTION"
    else:
        status = "VALID_CLEAR"
    return {
        "status": status,
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "blur_score": round(blur_score, 2),
        "glare_ratio": round(glare_ratio, 4),
        "wet_glare_ratio": round(wet_glare_ratio, 4),
        "img_width": w,
        "img_height": h,
    }


def assess_image_quality(image_path: Path) -> Dict[str, object]:
    """Convenience wrapper: quality audit of one image file."""
    img, _ = read_image(Path(image_path))
    return quality_from_array(img)


_TS_YMD = re.compile(r"(?<!\d)(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})[T_\-\s.]?(\d{2})[:_\-.]?(\d{2})(?:[:_\-.]?(\d{2}))?(?!\d)")
_TS_DMY = re.compile(r"(?<!\d)(\d{2})[-_.](\d{2})[-_.](20\d{2})[T_\-\s.](\d{2})[:_\-.]?(\d{2})(?:[:_\-.]?(\d{2}))?(?!\d)")
_TS_EPOCH = re.compile(r"(?<!\d)(1[6-9]\d{8})(\d{3})?(?!\d)")


def parse_timestamp_from_filename(text: str) -> Optional[pd.Timestamp]:
    """
    Extracts a capture time from a file name / path. Supported:
      YYYYMMDD_HHMMSS, YYYY-MM-DD_HH-MM-SS, YYYYMMDDHHMM, DD-MM-YYYY_HH-MM-SS, Unix epoch (s or ms).
    Epoch values are converted to Bangkok local time. Returns None when nothing valid is found.
    """
    for m in _TS_YMD.finditer(text):
        y, mo, d, hh, mi, ss = (int(x) if x else 0 for x in m.groups())
        try:
            return pd.Timestamp(year=y, month=mo, day=d, hour=hh, minute=mi, second=ss)
        except ValueError:
            continue
    for m in _TS_DMY.finditer(text):
        d, mo, y, hh, mi, ss = (int(x) if x else 0 for x in m.groups())
        try:
            return pd.Timestamp(year=y, month=mo, day=d, hour=hh, minute=mi, second=ss)
        except ValueError:
            continue
    m = _TS_EPOCH.search(text)
    if m:
        return pd.Timestamp(int(m.group(1)), unit="s", tz="UTC").tz_convert("Asia/Bangkok").tz_localize(None)
    return None


def load_camera_info(csv_path: Path) -> pd.DataFrame:
    """
    Loads the course-provided cctv_info.csv (real camera IDs, names and coordinates).
    Cleans placeholder English names ("connect BMAcctv", "0") and coordinates outside Bangkok.
    """
    raw = pd.read_csv(csv_path, dtype=str, encoding="utf-8-sig")
    raw.columns = [c.strip().lower() for c in raw.columns]
    missing = {"camera_id", "latitude", "longitude"} - set(raw.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")

    placeholders = {"", "0", "nan", "connect bmacctv"}

    def clean(col: str) -> pd.Series:
        values = raw[col].tolist() if col in raw.columns else [None] * len(raw)
        cleaned = []
        for v in values:
            text = v.strip() if isinstance(v, str) else ""
            cleaned.append(text if text.lower() not in placeholders else None)
        return pd.Series(cleaned, index=raw.index, dtype="object")

    cam = pd.DataFrame(
        {
            "camera_id": [str(v).strip() for v in raw["camera_id"]],
            "location_th": clean("location"),
            "direction_th": clean("location_detail"),
            "location_en": clean("location_en"),
            "direction_en": clean("location_detail_en"),
            "lat": pd.to_numeric(raw["latitude"], errors="coerce"),
            "lon": pd.to_numeric(raw["longitude"], errors="coerce"),
        }
    )
    if "image_count" in raw.columns:
        cam["expected_image_count"] = pd.to_numeric(raw["image_count"], errors="coerce")
    # The Thai name is the reliable one: several English names in the file belong to other junctions.
    cam["location_name"] = cam["location_th"].fillna(cam["location_en"]).fillna("Camera " + cam["camera_id"])
    outside = ~(cam["lat"].between(13.4, 14.1) & cam["lon"].between(100.2, 100.95))
    if outside.any():
        logger.warning(f"  -> {int(outside.sum())} cameras have coordinates outside Bangkok; set to missing.")
        cam.loc[outside, ["lat", "lon"]] = np.nan
    if cam["camera_id"].duplicated().any():
        logger.warning("  -> duplicate camera_id rows in camera info; keeping the first of each.")
        cam = cam.drop_duplicates("camera_id")
    return cam.reset_index(drop=True)


def enrich_camera_metadata(cam_df: pd.DataFrame, osm_df: pd.DataFrame, district_df: pd.DataFrame) -> pd.DataFrame:
    """Adds spatial features from the scraped sources: transit proximity, universities, district, population."""
    cam = cam_df.copy()
    stations = osm_df[osm_df["poi_type"] == "station"]
    unis = osm_df[osm_df["poi_type"] == "university"]
    has_centroids = {"lat", "lon"}.issubset(district_df.columns)
    assign_district = "district" not in cam.columns and has_centroids

    nearest_km, nearest_name, st_1km, uni_1km, centre_km, district = [], [], [], [], [], []
    for lat, lon in zip(cam["lat"], cam["lon"]):
        if np.isnan(lat) or np.isnan(lon):
            nearest_km.append(np.nan); nearest_name.append(None); st_1km.append(np.nan)
            uni_1km.append(np.nan); centre_km.append(np.nan); district.append(None)
            continue
        d_st = haversine_km(lat, lon, stations["lat"].values, stations["lon"].values)
        nearest_km.append(round(float(d_st.min()), 3))
        nearest_name.append(stations["name"].iloc[int(d_st.argmin())])
        st_1km.append(int((d_st <= 1.0).sum()))
        d_un = haversine_km(lat, lon, unis["lat"].values, unis["lon"].values) if len(unis) else np.array([])
        uni_1km.append(int((d_un <= 1.0).sum()))
        centre_km.append(round(float(haversine_km(lat, lon, np.array([CITY_CENTER[0]]), np.array([CITY_CENTER[1]]))[0]), 3))
        if assign_district:
            d_di = haversine_km(lat, lon, district_df["lat"].values, district_df["lon"].values)
            district.append(district_df["district"].iloc[int(d_di.argmin())])

    cam["nearest_transit_km"] = nearest_km
    cam["nearest_transit_name"] = nearest_name
    cam["transit_stations_1km"] = st_1km
    cam["universities_1km"] = uni_1km
    cam["dist_to_center_km"] = centre_km
    if assign_district:
        # Approximation: nearest district centroid (no polygon lookup). Stated as a limitation in the README.
        cam["district"] = district
    elif "district" not in cam.columns:
        cam["district"] = "Unknown"
    pop = district_df[["district", "population"]].rename(columns={"population": "district_population"})
    cam = cam.merge(pop.drop_duplicates("district"), on="district", how="left")
    return cam


def discover_images(images_dir: Path, known_ids: Optional[set]) -> Tuple[Dict[str, List[Path]], str]:
    """
    Finds every image under images_dir and groups it by camera. The folder layout is inferred
    by testing which part of the path matches the camera IDs in cctv_info.csv best.
    """
    files = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"No image files found under {images_dir}")
    rels = [p.relative_to(images_dir) for p in files]

    def digits(s: Optional[str]) -> Optional[str]:
        m = re.search(r"\d+", s or "")
        return m.group().lstrip("0") or "0" if m else None

    strategies: Dict[str, Callable[[Path], Optional[str]]] = {
        "parent_folder": lambda r: r.parent.name or None,
        "top_folder": lambda r: r.parts[0] if len(r.parts) > 1 else None,
        "second_folder": lambda r: r.parts[1] if len(r.parts) > 2 else None,
        "filename_prefix": lambda r: re.split(r"[_\-\s.]", r.stem)[0] or None,
        "parent_folder_digits": lambda r: digits(r.parent.name),
        "filename_first_digits": lambda r: digits(r.stem),
    }
    scores = {}
    for name, fn in strategies.items():
        keys = [fn(r) for r in rels]
        if known_ids:
            scores[name] = float(np.mean([k in known_ids for k in keys]))
        else:
            scores[name] = float(np.mean([k is not None for k in keys])) if name in ("parent_folder", "filename_prefix") else 0.0
    best = max(scores, key=lambda k: (scores[k], -list(strategies).index(k)))
    if known_ids and scores[best] < 0.5:
        logger.warning(
            f"  -> Could not match image paths to camera IDs (best strategy '{best}' matched {scores[best]:.0%}). "
            "Run with --inspect and check the folder layout."
        )
    grouped: Dict[str, List[Path]] = {}
    for p, r in zip(files, rels):
        key = strategies[best](r) or "UNKNOWN"
        grouped.setdefault(key, []).append(p)
    return grouped, f"{best} (matched {scores[best]:.0%} of files)"


def summarize_audit(frame_audit: pd.DataFrame, cam_df: pd.DataFrame) -> pd.DataFrame:
    """Per-camera cleansing funnel built from the frame-level audit (same code path for demo and real)."""
    counts = pd.crosstab(frame_audit["camera_id"], frame_audit["status"])
    out = pd.DataFrame(index=counts.index)
    for status, col in STATUS_TO_AUDIT_COL.items():
        out[col] = counts[status] if status in counts.columns else 0
    out["raw_images"] = counts.sum(axis=1)
    dropped_cols = [c for c in out.columns if c.startswith("dropped_")]
    out["retained_images"] = out["raw_images"] - out[dropped_cols].sum(axis=1)
    out["retained_rate_pct"] = (100.0 * out["retained_images"] / out["raw_images"].clip(lower=1)).round(2)
    out = out.reset_index()
    keep = [c for c in ["camera_id", "location_name", "district", "expected_image_count"] if c in cam_df.columns]
    out = out.merge(cam_df[keep], on="camera_id", how="left")
    if "expected_image_count" in out.columns:
        out["missing_vs_expected"] = out["expected_image_count"] - out["raw_images"]
    return out


class DataEngineeringPipeline:
    """Turns raw CCTV frames (or a simulated feed) into a clean, enriched feature store."""

    def __init__(self, processed_dir: Path, cache_dir: Optional[Path] = None, samples_dir: Optional[Path] = None):
        self.out_dir = processed_dir
        self.cache_dir = cache_dir or processed_dir / "_cache"
        self.samples_dir = samples_dir or processed_dir / "validation_samples"
        self.info: Dict[str, object] = {}

    # ------------------------------------------------------------------ real images
    def process_real_images(
        self,
        images_dir: Path,
        camera_info: Optional[pd.DataFrame],
        yolo_model_name: str = "yolov8n.pt",
        max_images_per_cam: Optional[int] = None,
        batch_size: int = 32,
        imgsz: int = 640,
        conf: float = 0.25,
        device: Optional[str] = None,
        force: bool = False,
        validation_samples_per_cam: int = 1,
        inspect_only: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        OpenCV quality audit + YOLOv8 detection for every frame.
        Returns (detections of retained frames, frame-level audit of ALL frames).
        Results are cached per camera so an interrupted run resumes where it stopped.
        """
        if not images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {images_dir}")
        known_ids = set(camera_info["camera_id"]) if camera_info is not None else None
        grouped, strategy = discover_images(images_dir, known_ids)
        n_files = sum(len(v) for v in grouped.values())
        logger.info(f"[DE Real] {n_files:,} images in {len(grouped)} camera groups. Camera key: {strategy}")

        sample_paths = [paths[0] for paths in list(grouped.values())[:5]]
        ts_hits = [parse_timestamp_from_filename(str(p.relative_to(images_dir))) is not None for p in sample_paths]
        for p in sample_paths:
            logger.info(f"     e.g. {p.relative_to(images_dir)} -> {parse_timestamp_from_filename(str(p.relative_to(images_dir)))}")
        if known_ids:
            unmatched = sorted(set(grouped) - known_ids)
            absent = sorted(known_ids - set(grouped))
            logger.info(f"     camera groups not in cctv_info: {len(unmatched)} {unmatched[:5]} | cameras without images: {len(absent)} {absent[:5]}")
        self.info.update({"camera_key_strategy": strategy, "n_image_files": n_files})
        if inspect_only:
            logger.info(f"     timestamp parsed from name for {sum(ts_hits)}/{len(ts_hits)} sample files. Inspect only: stopping here.")
            return pd.DataFrame(), pd.DataFrame()

        if not HAS_YOLO:
            raise RuntimeError("ultralytics is not installed: `pip install ultralytics`. Real mode needs YOLOv8 to count vehicles.")
        model = YOLO(yolo_model_name)
        model_tag = Path(yolo_model_name).stem
        predict_kwargs = {"conf": conf, "imgsz": imgsz, "classes": list(COCO_TRAFFIC_CLASSES), "verbose": False}
        if device:
            predict_kwargs["device"] = device

        rng = np.random.default_rng(2026)
        class_names = list(COCO_TRAFFIC_CLASSES.values())
        all_frames: List[pd.DataFrame] = []
        t0, n_done = time.time(), 0

        for cam_id in tqdm(sorted(grouped), desc="cameras"):
            cache_file = self.cache_dir / f"frames_{re.sub(r'[^0-9A-Za-z_-]', '_', cam_id)}__{model_tag}.csv"
            if cache_file.exists() and not force:
                all_frames.append(pd.read_csv(cache_file, dtype={"camera_id": str}, parse_dates=["timestamp"]))
                continue

            entries = []
            for p in grouped[cam_id]:
                rel = str(p.relative_to(images_dir))
                ts = parse_timestamp_from_filename(p.name) or parse_timestamp_from_filename(rel)
                src = "filename"
                if ts is None:  # last resort: file modification time (preserved by most unzip tools)
                    ts, src = pd.Timestamp(datetime.fromtimestamp(p.stat().st_mtime)).floor("s"), "file_mtime"
                entries.append((ts, src, p))
            entries.sort(key=lambda e: (e[0], e[2].name))
            if max_images_per_cam:
                entries = entries[:max_images_per_cam]

            sample_idx = set(rng.choice(len(entries), size=min(validation_samples_per_cam * 3, len(entries)), replace=False).tolist())
            samples_saved = 0
            rows: List[Dict[str, object]] = []
            seen_digests: set = set()
            batch_rows: List[Dict[str, object]] = []
            batch_imgs: List[np.ndarray] = []
            batch_sample: List[bool] = []

            def flush() -> None:
                nonlocal samples_saved
                if not batch_imgs:
                    return
                results = model.predict(batch_imgs, **predict_kwargs)
                for row, res, want_sample in zip(batch_rows, results, batch_sample):
                    cls = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.array([], dtype=int)
                    confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.array([])
                    for cid, cname in COCO_TRAFFIC_CLASSES.items():
                        row[cname] = int((cls == cid).sum())
                    veh = cls != 0  # confidence of vehicle boxes only
                    row["n_detections"] = int(len(cls))
                    row["avg_detection_conf"] = round(float(confs[veh].mean()), 4) if veh.any() else np.nan
                    if want_sample and samples_saved < validation_samples_per_cam:
                        out_name = f"{re.sub(r'[^0-9A-Za-z_-]', '_', str(row['camera_id']))}__{Path(str(row['filename'])).stem}.jpg"
                        ok, enc = cv2.imencode(".jpg", res.plot())
                        if ok:
                            enc.tofile(str(self.samples_dir / out_name))
                            row["validation_sample"] = out_name
                            samples_saved += 1
                    rows.append(row)
                batch_rows.clear(); batch_imgs.clear(); batch_sample.clear()

            for i, (ts, src, p) in enumerate(entries):
                img, digest = read_image(p)
                q = quality_from_array(img)
                status = str(q.pop("status"))
                if not status.startswith("DROPPED") and digest in seen_digests:
                    status = "DROPPED_DUPLICATE"  # byte-identical to an earlier frame: stale / frozen feed
                seen_digests.add(digest)
                row = {"camera_id": cam_id, "filename": p.name, "timestamp": ts, "timestamp_source": src,
                       "status": status, "digest": digest, **q}
                if status.startswith("DROPPED"):
                    rows.append(row)
                else:
                    batch_rows.append(row); batch_imgs.append(img); batch_sample.append(i in sample_idx)
                    if len(batch_imgs) >= batch_size:
                        flush()
            flush()

            cam_frames = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
            for c in class_names + ["n_detections", "avg_detection_conf", "validation_sample"]:
                if c not in cam_frames.columns:
                    cam_frames[c] = np.nan
            cam_frames.to_csv(cache_file, index=False)
            all_frames.append(cam_frames)
            n_done += len(entries)
            rate = n_done / max(time.time() - t0, 1e-6)
            logger.info(f"     {cam_id}: {len(entries)} frames ({rate:.1f} img/s overall)")

        frames = pd.concat(all_frames, ignore_index=True)
        frames["timestamp"] = pd.to_datetime(frames["timestamp"])

        # A byte-identical image served by two different cameras is a "no signal" placeholder, not a road.
        shared = frames[frames["digest"].notna() & (frames["digest"] != "")].groupby("digest")["camera_id"].nunique()
        placeholder = frames["digest"].isin(shared[shared > 1].index) & ~frames["status"].str.startswith("DROPPED")
        frames.loc[placeholder, "status"] = "DROPPED_PLACEHOLDER"

        mtime_share = float((frames["timestamp_source"] == "file_mtime").mean())
        self.info["timestamp_from_file_mtime_pct"] = round(100 * mtime_share, 2)
        if mtime_share > 0.05:
            logger.warning(
                f"  -> {mtime_share:.0%} of timestamps come from file modification time, not the file name. "
                "Check they are capture times (not the time you unzipped the files) before trusting temporal results."
            )
        frames.drop(columns=["digest"]).to_csv(self.out_dir / "frame_quality_audit.csv", index=False)

        retained = frames[~frames["status"].str.startswith("DROPPED")].copy()
        retained = retained.rename(columns={"status": "quality_status"}).drop(columns=["digest"])
        for c in class_names:
            retained[c] = retained[c].fillna(0).astype(int)

        val = retained[retained["validation_sample"].notna()]
        if len(val):
            sheet = val[["camera_id", "filename", "timestamp", "quality_status", "validation_sample"]].copy()
            for c in ["car", "motorcycle", "bus", "truck"]:
                sheet[f"yolo_{c}"] = val[c].values
            sheet_path = self.out_dir / "detection_validation_sample.csv"
            if sheet_path.exists():  # keep manual counts a human already typed in
                old = pd.read_csv(sheet_path, dtype={"camera_id": str})
                manual_cols = [c for c in old.columns if c.startswith("manual_")]
                sheet = sheet.merge(old[["camera_id", "filename"] + manual_cols], on=["camera_id", "filename"], how="left")
            for c in ["car", "motorcycle", "bus", "truck"]:
                if f"manual_{c}" not in sheet.columns:
                    sheet[f"manual_{c}"] = np.nan
            sheet.to_csv(sheet_path, index=False)
            logger.info(f"  -> {len(sheet)} annotated frames saved for manual validation: {self.samples_dir}")

        logger.info(f"  -> {len(frames):,} frames audited, {len(retained):,} retained ({len(retained) / max(len(frames), 1):.1%}).")
        return retained.drop(columns=["validation_sample"]), frames.drop(columns=["digest"])

    # ------------------------------------------------------------------ demo simulator
    def build_demo_cameras(self, n_cams: int = 100) -> pd.DataFrame:
        rng = np.random.default_rng(2026)
        rows = []
        for i in range(n_cams):
            district, base_lat, base_lon, corridor = DEMO_ZONES[i % len(DEMO_ZONES)]
            rows.append(
                {
                    "camera_id": f"DEMO-{i + 1:03d}",
                    "location_name": f"Simulated camera {i + 1} ({district})",
                    "district": district,
                    "corridor_type": corridor,  # hidden simulator parameter, never used as a model feature
                    "lat": round(base_lat + rng.normal(0, 0.008), 5),
                    "lon": round(base_lon + rng.normal(0, 0.008), 5),
                    "road_lanes": int(rng.choice([2, 4, 6, 8], p=[0.2, 0.35, 0.3, 0.15])),  # simulator parameter
                }
            )
        return pd.DataFrame(rows)

    def generate_demo_detections(self, weather_df: pd.DataFrame, cam_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        SIMULATED frame-level detections (about 613 frames per camera, like the real dataset) so the
        whole pipeline and dashboard can be rehearsed without images. Effects of rain and time of day
        are planted here, so demo "findings" only prove that the code works.
        """
        logger.info("[DE Demo] Simulating frame-level detections for 100 cameras (NOT real data)...")
        rng = np.random.default_rng(2026)
        hours = to_hour_index(weather_df["timestamp_hour"])
        rain_by_hour = pd.Series(weather_df["rain"].values, index=hours.values)
        start, end = hours.min(), hours.max() + pd.Timedelta(hours=1)
        span_s = (end - start).total_seconds()

        frames = []
        for _, cam in cam_df.iterrows():
            corridor, lanes = cam["corridor_type"], cam["road_lanes"]
            is_cbd = "CBD" in corridor
            is_express = "Expressway" in corridor or "Freight" in corridor
            is_nightlife = "Nightlife" in corridor or "Commercial" in corridor
            is_local = "Local" in corridor or "Bridge" in corridor

            n = int(rng.integers(604, 632))
            offs = np.sort(np.clip((np.arange(n) + 0.5) * span_s / n + rng.normal(0, 180, n), 0, span_s - 1))
            ts = pd.DatetimeIndex(start + pd.to_timedelta(offs.round(), unit="s"))
            h = np.asarray(ts.hour + ts.minute / 60.0, dtype=float)
            wknd = np.asarray(ts.dayofweek >= 5, dtype=int)
            rain = rain_by_hour.reindex(ts.floor("h").astype("datetime64[ns]")).fillna(0.0).values
            is_rain = (rain > RAIN_THRESHOLD_MM).astype(int)

            am = np.exp(-0.5 * ((h - 8.0) / 1.4) ** 2) * (1.0 - 0.55 * wknd)
            pm = np.exp(-0.5 * ((h - 18.0) / 1.8) ** 2) * (1.0 - 0.25 * wknd)
            late = np.exp(-0.5 * ((h - 22.5) / 1.6) ** 2) * (1.2 if is_nightlife else 0.15)
            flow = 0.22 + 0.85 * am + 1.05 * pm + 0.45 * late
            flow = np.where((h >= 1) & (h < 5), flow * 0.28, flow)
            scale = (lanes / 4.0) * (1.25 if is_cbd else 1.15 if is_express else 0.85)

            cars = rng.poisson(np.maximum(0.5, 11.5 * flow * scale * np.where(is_rain, 1.24, 1.0)))
            motos = rng.poisson(np.maximum(0.3, 9.0 * flow * (1.35 if is_local else 0.45 if is_express else 0.95) * np.where(is_rain, 0.56, 1.0)))
            buses = rng.poisson(np.maximum(0.1, 1.4 * flow * (1.2 if is_cbd else 0.7)))
            trucks = rng.poisson(np.maximum(0.1, (2.2 if is_express else 0.5) * np.where((h >= 21) | (h < 6), 1.4, 0.6)))
            persons = rng.poisson(np.maximum(0.1, (4.0 if is_cbd else 1.2) * flow * np.where(is_rain, 0.4, 1.0)))
            incident = (rng.random(n) < 0.015) & (h >= 6) & (h <= 22)
            cars = np.where(incident, (cars * rng.uniform(2.0, 2.8, n)).astype(int) + 8, cars)

            night = ((h < 6) | (h >= 19)).astype(int)
            brightness = np.clip(rng.normal(np.where(night, 42, 148), 14), 18, 225)
            glare = np.clip(rng.beta(2, 14, n) + 0.09 * night * is_rain, 0.0, 0.35)
            blur = np.clip(rng.normal(135 - 30 * is_rain - 25 * night, 25), 36, 300)
            det_conf = np.clip(0.84 - 0.14 * night - 0.08 * is_rain - 0.35 * glare + rng.normal(0, 0.03, n), 0.35, 0.96)

            status = np.where(glare > 0.20, "FLAGGED_HIGH_GLARE",
                     np.where((is_rain == 1) & (night == 1), "FLAGGED_WET_REFLECTION",
                     np.where(brightness < 55, "FLAGGED_LOW_LIGHT", "VALID_CLEAR"))).astype(object)
            u = rng.random(n)
            status[u < 0.008] = "DROPPED_CORRUPT"
            status[(u >= 0.008) & (u < 0.008 + 0.015 + 0.02 * night)] = "DROPPED_DARK_OR_BLANK"
            status[(u >= 0.05) & (u < 0.05 + 0.012 + 0.02 * is_rain)] = "DROPPED_BLURRY"
            status[(u >= 0.09) & (u < 0.10)] = "DROPPED_DUPLICATE"

            frames.append(
                pd.DataFrame(
                    {
                        "camera_id": cam["camera_id"], "filename": [f"sim_{i:04d}.jpg" for i in range(n)],
                        "timestamp": ts, "timestamp_source": "simulated", "status": status,
                        "brightness": brightness.round(2), "blur_score": blur.round(2), "glare_ratio": glare.round(4),
                        "avg_detection_conf": det_conf.round(3),
                        "car": cars, "motorcycle": motos, "bus": buses, "truck": trucks,
                        "bicycle": rng.poisson(0.15, n), "person": persons,
                    }
                )
            )
        frames = pd.concat(frames, ignore_index=True)
        frames.to_csv(self.out_dir / "frame_quality_audit.csv", index=False)
        retained = frames[~frames["status"].str.startswith("DROPPED")].rename(columns={"status": "quality_status"})
        logger.info(f"  -> simulated {len(frames):,} frames, {len(retained):,} retained after the quality funnel.")
        return retained.reset_index(drop=True), frames

    # ------------------------------------------------------------------ feature store
    def engineer_features(self, det_df: pd.DataFrame, cam_df: pd.DataFrame, weather_df: pd.DataFrame, aq_df: pd.DataFrame) -> pd.DataFrame:
        """Joins camera metadata and external tables; computes PCE, Congestion Index, time and lag features."""
        logger.info("[DE Features] Joining cameras, weather, PM2.5; computing PCE and Congestion Index...")
        df = det_df.merge(cam_df, on="camera_id", how="left")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df[df["timestamp"].notna()].copy()
        df["timestamp_hour"] = to_hour_index(df["timestamp"])

        for ext in (weather_df, aq_df):
            clean = ext.drop(columns=["source"], errors="ignore").copy()
            clean["timestamp_hour"] = to_hour_index(clean["timestamp_hour"])
            df = df.merge(clean.drop_duplicates("timestamp_hour"), on="timestamp_hour", how="left")
        for col in ["temperature_2m", "relative_humidity_2m", "rain", "precipitation", "cloud_cover", "pm2_5", "us_aqi"]:
            if col in df.columns and df[col].isna().any():
                n_missing = int(df[col].isna().sum())
                logger.warning(f"  -> {n_missing:,} rows have no '{col}' after the join; filled with the median.")
                df[col] = df[col].fillna(df[col].median())

        # Traffic engineering metrics
        df["total_vehicles"] = df[VEHICLE_COLS].sum(axis=1)
        df["pce_volume"] = sum(df[c] * w for c, w in PCE_WEIGHTS.items()).round(2)
        df["motorcycle_share"] = np.where(df["total_vehicles"] > 0, df["motorcycle"] / df["total_vehicles"].clip(lower=1), np.nan)

        # Chronological split marker: everything "learned" below uses the training window only.
        cutoff = df["timestamp"].quantile(TRAIN_FRACTION)
        df["is_train_period"] = (df["timestamp"] <= cutoff).astype(int)
        self.info["train_cutoff"] = pd.Timestamp(cutoff).isoformat()
        train = df[df["is_train_period"] == 1]

        # Camera-normalised Congestion Index: PCE relative to that camera's own 95th percentile
        # (estimated on the training window, so the test window never shapes its own target scale).
        p95 = train.groupby("camera_id")["pce_volume"].quantile(0.95)
        cam_p95 = df["camera_id"].map(p95).fillna(df.groupby("camera_id")["pce_volume"].transform(lambda s: s.quantile(0.95)))
        df["congestion_index"] = np.clip(100.0 * df["pce_volume"] / cam_p95.clip(lower=1.0), 0.0, 100.0).round(2)

        # Temporal and cyclical features
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["day_name"] = df["timestamp"].dt.day_name()
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_rush_hour"] = df["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)
        df["is_raining"] = (df["rain"] > RAIN_THRESHOLD_MM).astype(int)
        df["lighting_period"] = np.where(df["hour"].between(6, 17), "Daytime", np.where(df["hour"].isin([5, 18, 19]), "Dusk/Dawn", "Night"))
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0).round(4)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0).round(4)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0).round(4)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0).round(4)

        # Typical congestion of this camera at this hour (weekday / weekend), from the training window
        df["expected_congestion"] = seasonal_baseline(df, "congestion_index", df["is_train_period"] == 1).round(2)

        # Strictly causal lag features. A lag is valid only if the previous frame is recent enough;
        # the first frame of each camera has no lag (never filled with the target itself).
        df = df.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
        grp = df.groupby("camera_id")
        df["obs_gap_min"] = grp["timestamp"].diff().dt.total_seconds() / 60.0
        median_gap = float(df["obs_gap_min"].median())
        valid_lag = df["obs_gap_min"] <= 3 * median_gap
        df["prev_congestion"] = grp["congestion_index"].shift(1).where(valid_lag)
        df["rolling_3step_congestion"] = grp["congestion_index"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()).where(valid_lag)
        self.info["median_obs_gap_min"] = round(median_gap, 1)
        logger.info(f"  -> feature store: {len(df):,} rows x {df.shape[1]} columns; median gap between frames {median_gap:.0f} min.")
        return df


def seasonal_baseline(df: pd.DataFrame, value: str, mask: Optional[pd.Series] = None) -> pd.Series:
    """Median of `value` per camera x hour x weekend flag (from rows in `mask`), with coarser fallbacks."""
    src = df if mask is None else df[mask]
    out = pd.Series(np.nan, index=df.index)
    for keys in (["camera_id", "hour", "is_weekend"], ["camera_id", "hour"], ["camera_id"]):
        level = src.groupby(keys)[value].median().rename("_b")
        out = out.fillna(df.join(level, on=keys)["_b"])
    return out.fillna(src[value].median())


# ===========================================================================
# COMPONENT 2: DATA SCIENCE
# ===========================================================================
def welch_summary(a: pd.Series, b: pd.Series) -> Dict[str, object]:
    """Welch's t-test of mean(a) - mean(b) with 95% CI and Cohen's d."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    diff = float(a.mean() - b.mean())
    half = float(stats.t.ppf(0.975, dof)) * se
    pooled = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return {
        "diff": round(diff, 3),
        "ci95": [round(diff - half, 3), round(diff + half, 3)],
        "t_stat": round(float(t), 3),
        "p_value": float(f"{p:.3e}"),
        "cohens_d": round(diff / pooled, 3) if pooled > 0 else None,
    }


class DataScienceAnalyzer:
    """Hypothesis tests, camera clustering, congestion forecasting and anomaly detection."""

    def __init__(self, processed_dir: Path, models_dir: Path):
        self.processed_dir = processed_dir
        self.models_dir = models_dir

    # ------------------------------------------------------------------ 1. hypothesis tests
    def run_hypothesis_tests(self, df: pd.DataFrame, aq_df: pd.DataFrame) -> Dict[str, object]:
        """
        Why not a plain t-test on rows?
          * Confounding: Bangkok rain falls mostly in the late afternoon, i.e. during the evening rush.
            Comparing raw rainy vs dry rows mixes the rain effect with the time-of-day effect.
          * Pseudo-replication: weather is one city-wide value per hour, so 100 cameras in the same hour
            are not 100 independent observations of "rain".
        Fix: subtract each camera's typical dry-weather value for that hour (weekday / weekend), average
        the residuals per hour, and test rainy hours against dry hours (n = hours, not rows).
        """
        logger.info("[DS 1/4] Hypothesis tests (hour-of-day adjusted, hour-level)...")
        work = df.copy()
        dry_rows = work["is_raining"] == 0
        results: Dict[str, object] = {"alpha": 0.05, "bonferroni_alpha_4_tests": 0.0125}

        for key, col, scale in (("rain_congestion", "congestion_index", 1.0), ("rain_motorcycle_share", "motorcycle_share", 100.0)):
            sub = work[work[col].notna()].copy()
            sub["_resid"] = (sub[col] - seasonal_baseline(sub, col, sub["is_raining"] == 0)) * scale
            hourly = sub.groupby("timestamp_hour").agg(resid=("_resid", "mean"), is_raining=("is_raining", "first"))
            wet_h, dry_h = hourly.loc[hourly["is_raining"] == 1, "resid"], hourly.loc[hourly["is_raining"] == 0, "resid"]
            dry_mean = float(sub.loc[sub["is_raining"] == 0, col].mean() * scale)
            wet_mean = float(sub.loc[sub["is_raining"] == 1, col].mean() * scale) if (sub["is_raining"] == 1).any() else np.nan
            entry: Dict[str, object] = {
                "n_rain_hours": int(len(wet_h)),
                "n_dry_hours": int(len(dry_h)),
                "naive": {
                    "dry_mean": round(dry_mean, 2),
                    "rain_mean": round(wet_mean, 2),
                    "lift_pct": round(100.0 * (wet_mean - dry_mean) / max(dry_mean, 1e-6), 2),
                    "note": "row-level, not adjusted for hour of day (confounded; shown for comparison only)",
                },
            }
            if len(wet_h) >= MIN_HOURS_PER_GROUP and len(dry_h) >= MIN_HOURS_PER_GROUP:
                adj = welch_summary(wet_h, dry_h)
                adj["lift_pct"] = round(100.0 * adj["diff"] / max(dry_mean, 1e-6), 2)
                entry.update({"status": "ok", "adjusted": adj})
            else:
                entry.update({"status": "insufficient_rain_hours", "adjusted": None})
            results[key] = entry

        # Detection confidence, day vs night: paired by camera (each camera is its own control)
        conf_entry: Dict[str, object] = {"status": "no_confidence_data"}
        if "avg_detection_conf" in work.columns and work["avg_detection_conf"].notna().any():
            per_cam = work.pivot_table(index="camera_id", columns="lighting_period", values="avg_detection_conf", aggfunc="mean")
            if {"Daytime", "Night"}.issubset(per_cam.columns):
                pair = per_cam[["Daytime", "Night"]].dropna()
                if len(pair) >= 5:
                    t, p = stats.ttest_rel(pair["Daytime"], pair["Night"])
                    conf_entry = {
                        "status": "ok", "n_cameras": int(len(pair)),
                        "day_mean": round(float(pair["Daytime"].mean()), 3), "night_mean": round(float(pair["Night"].mean()), 3),
                        "diff": round(float((pair["Daytime"] - pair["Night"]).mean()), 3),
                        "t_stat": round(float(t), 3), "p_value": float(f"{p:.3e}"),
                    }
        results["lighting_confidence"] = conf_entry

        # Traffic -> PM2.5: cross-correlation over lags, raw and after removing each series' daily cycle
        traffic = work.groupby("timestamp_hour")["pce_volume"].mean()
        pm = aq_df.drop_duplicates("timestamp_hour").assign(timestamp_hour=lambda d: to_hour_index(d["timestamp_hour"]))
        pm = pm.set_index("timestamp_hour")["pm2_5"].astype(float).dropna()

        def deseason(s: pd.Series) -> pd.Series:
            return s - s.groupby(s.index.hour).transform("mean")

        lags: Dict[str, Dict[str, object]] = {}
        for lag in range(-3, 7):
            row: Dict[str, object] = {}
            for label, t_s, p_s in (("raw", traffic, pm), ("deseason", deseason(traffic), deseason(pm))):
                shifted = p_s.copy()
                shifted.index = shifted.index - pd.Timedelta(hours=lag)  # pairs traffic(t) with PM2.5(t + lag)
                pair = pd.concat([t_s.rename("t"), shifted.rename("p")], axis=1, join="inner").dropna()
                if len(pair) >= 24 and pair["t"].std() > 0 and pair["p"].std() > 0:
                    r, p = stats.pearsonr(pair["t"], pair["p"])
                    row[f"r_{label}"], row[f"p_{label}"], row["n_hours"] = round(float(r), 3), float(f"{p:.3e}"), int(len(pair))
            lags[str(lag)] = row
        usable = {k: v for k, v in lags.items() if "r_raw" in v}
        if usable:
            best = max(usable, key=lambda k: usable[k]["r_raw"])
            results["traffic_pm25_lag"] = {
                "status": "ok", "lags": lags, "best_lag_h": int(best),
                "best_r_raw": usable[best]["r_raw"], "best_p_raw": usable[best]["p_raw"],
                "r_deseason_at_best_lag": usable[best].get("r_deseason"), "p_deseason_at_best_lag": usable[best].get("p_deseason"),
                "note": "raw r is dominated by the shared daily cycle and hourly values are autocorrelated, so raw "
                        "p-values are optimistic; the deseasonalised r is the stricter evidence. PM2.5 is one city-wide series.",
            }
        else:
            results["traffic_pm25_lag"] = {"status": "insufficient_overlap", "lags": lags}

        rc = results["rain_congestion"]
        if rc["status"] == "ok":
            logger.info(
                f"  -> rain vs congestion: naive {rc['naive']['lift_pct']:+.1f}% | adjusted {rc['adjusted']['diff']:+.2f} index points "
                f"(p={rc['adjusted']['p_value']}, {rc['n_rain_hours']} rainy vs {rc['n_dry_hours']} dry hours)"
            )
        else:
            logger.warning(f"  -> only {rc['n_rain_hours']} rainy hours in the period: rain tests skipped (need >= {MIN_HOURS_PER_GROUP}).")
        return results

    # ------------------------------------------------------------------ 2. clustering
    def run_spatial_clustering(self, df: pd.DataFrame, n_clusters: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, object]]:
        """
        K-Means on behavioural camera profiles only. Location is deliberately NOT a clustering input:
        clusters are formed from how traffic behaves, then compared with geography afterwards.
        """
        logger.info("[DS 2/4] K-Means clustering of camera traffic profiles...")
        g = df.groupby("camera_id")
        hour = df["hour"]
        night_mean = df[hour.isin([21, 22, 23, 0, 1, 2])].groupby("camera_id")["pce_volume"].mean()
        am_mean = df[hour.isin([7, 8, 9])].groupby("camera_id")["pce_volume"].mean()
        pm_mean = df[hour.isin([17, 18, 19])].groupby("camera_id")["pce_volume"].mean()
        total = g["total_vehicles"].sum().clip(lower=1)
        prof = pd.DataFrame(
            {
                "mean_congestion": g["congestion_index"].mean(),
                "peak_pce": g["pce_volume"].quantile(0.95),
                "motorcycle_share": g["motorcycle"].sum() / total,
                "truck_share": g["truck"].sum() / total,
                "bus_share": g["bus"].sum() / total,
                "night_ratio": night_mean / g["pce_volume"].mean().clip(lower=1e-6),
                "am_pm_log_ratio": np.log((am_mean + 0.5) / (pm_mean + 0.5)),
            }
        )
        prof = prof.fillna(prof.median())
        static_cols = [c for c in ["location_name", "district", "lat", "lon", "nearest_transit_km", "dist_to_center_km"] if c in df.columns]
        prof = prof.join(g[static_cols].first()).reset_index()

        cluster_cols = ["mean_congestion", "peak_pce", "motorcycle_share", "truck_share", "bus_share", "night_ratio", "am_pm_log_ratio"]
        X = prof[cluster_cols].copy()
        X["peak_pce"] = np.log1p(X["peak_pce"])
        X_std = StandardScaler().fit_transform(X.values)

        max_k = min(6, len(prof) - 1)
        scores = {}
        for k in range(2, max_k + 1):
            labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_std)
            scores[k] = round(float(silhouette_score(X_std, labels)), 4)
        if n_clusters is None:
            candidates = {k: s for k, s in scores.items() if k >= 3} or scores
            n_clusters = max(candidates, key=candidates.get)
            rule = "highest silhouette among k=3..6 (k=2 is reported but too coarse to act on)"
        else:
            rule = "set by --n-clusters"
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(X_std)
        prof["cluster_id"] = km.labels_

        # Name each cluster after its most distinctive standardised feature (data-driven, no guessing).
        labels_hi = {"peak_pce": "High-volume corridors", "motorcycle_share": "Motorcycle-heavy streets",
                     "truck_share": "Truck-heavy corridors", "bus_share": "Bus-heavy corridors",
                     "night_ratio": "Night-active roads", "am_pm_log_ratio": "Morning-peak roads",
                     "mean_congestion": "Persistently congested roads"}
        labels_lo = {"peak_pce": "Low-volume streets", "motorcycle_share": "Car-dominated roads",
                     "truck_share": "Few-truck roads", "bus_share": "Few-bus roads",
                     "night_ratio": "Daytime-only roads", "am_pm_log_ratio": "Evening-peak roads",
                     "mean_congestion": "Free-flowing roads"}
        used, names = set(), {}
        order = np.argsort(-np.abs(km.cluster_centers_).max(axis=1))
        for cid in order:
            centre = km.cluster_centers_[cid]
            for j in np.argsort(-np.abs(centre)):
                name = (labels_hi if centre[j] > 0 else labels_lo)[cluster_cols[j]]
                if name not in used:
                    used.add(name); names[int(cid)] = name
                    break
            else:
                names[int(cid)] = f"Cluster {cid}"
        prof["cluster_name"] = prof["cluster_id"].map(names)
        prof.to_csv(self.processed_dir / "camera_clusters.csv", index=False)
        info = {"silhouette_by_k": {f"k={k}": s for k, s in scores.items()}, "chosen_k": int(n_clusters), "selection_rule": rule,
                "features": cluster_cols, "cluster_sizes": prof["cluster_name"].value_counts().to_dict()}
        logger.info(f"  -> k={n_clusters} ({rule}); silhouettes {info['silhouette_by_k']}")
        return prof, info

    # ------------------------------------------------------------------ 3. forecasting
    def run_congestion_forecasting(self, df: pd.DataFrame) -> Dict[str, object]:
        """
        Predicts the Congestion Index of a frame from the previous frames of the same camera, the
        camera's usual profile, time of day and weather. Chronological split; two baselines:
          persistence = previous frame's value;  seasonal = camera's usual value at that hour.
        PM2.5 is not a predictor: traffic causes PM2.5, not the other way round.
        """
        logger.info("[DS 3/4] Congestion forecasting (chronological split, two baselines)...")
        candidates = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_rush_hour", "rain", "temperature_2m",
                      "relative_humidity_2m", "nearest_transit_km", "dist_to_center_km", "district_population",
                      "expected_congestion", "prev_congestion", "rolling_3step_congestion", "obs_gap_min"]
        feature_cols = [c for c in candidates if c in df.columns and df[c].notna().any()]
        data = df[df["prev_congestion"].notna()].sort_values("timestamp")
        train, test = data[data["is_train_period"] == 1], data[data["is_train_period"] == 0]
        if len(train) < 200 or len(test) < 50:
            logger.warning("  -> not enough rows for a train/test split; forecasting skipped.")
            return {"status": "insufficient_data"}
        medians = train[feature_cols].median()
        X_train, y_train = train[feature_cols].fillna(medians), train["congestion_index"]
        X_test, y_test = test[feature_cols].fillna(medians), test["congestion_index"]

        def metrics(pred: np.ndarray) -> Dict[str, float]:
            return {"MAE": round(float(mean_absolute_error(y_test, pred)), 3),
                    "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
                    "R2": round(float(r2_score(y_test, pred)), 4)}

        baselines = {"persistence": metrics(test["prev_congestion"].values), "seasonal_profile": metrics(test["expected_congestion"].values)}
        rf = RandomForestRegressor(n_estimators=150, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1).fit(X_train, y_train)
        hgb = HistGradientBoostingRegressor(max_iter=200, max_depth=8, learning_rate=0.06, random_state=42).fit(X_train, y_train)
        model_metrics = {"random_forest": metrics(rf.predict(X_test)), "hist_gradient_boosting": metrics(hgb.predict(X_test))}

        best_name = min(model_metrics, key=lambda k: model_metrics[k]["MAE"])
        best_baseline = min(baselines, key=lambda k: baselines[k]["MAE"])
        skill = 100.0 * (1 - model_metrics[best_name]["MAE"] / baselines[best_baseline]["MAE"])
        importance = dict(sorted(zip(feature_cols, np.round(rf.feature_importances_, 4).tolist()), key=lambda kv: -kv[1]))
        joblib.dump(
            {"model": rf if best_name == "random_forest" else hgb, "model_name": best_name, "features": feature_cols,
             "feature_defaults": medians.to_dict()},
            self.models_dir / "congestion_model.joblib",
        )
        result = {
            "status": "ok", "n_train": int(len(train)), "n_test": int(len(test)),
            "train_period_end": train["timestamp"].max().isoformat(), "test_period_start": test["timestamp"].min().isoformat(),
            "baselines": baselines, "models": model_metrics, "best_model": best_name, "best_baseline": best_baseline,
            "mae_improvement_vs_best_baseline_pct": round(float(skill), 2),
            "feature_importance_random_forest": importance, "features": feature_cols,
        }
        logger.info(
            f"  -> {best_name}: MAE {model_metrics[best_name]['MAE']} vs best baseline ({best_baseline}) "
            f"{baselines[best_baseline]['MAE']} => {skill:+.1f}% MAE improvement"
        )
        return result

    # ------------------------------------------------------------------ 4. anomalies
    def run_anomaly_detection(self, df: pd.DataFrame, contamination: float = 0.02) -> pd.DataFrame:
        """
        Isolation Forest on how far a frame is from its camera's usual level at that hour.
        `contamination` fixes the share flagged (2% by design), so the count is a setting, not a finding;
        what matters is WHICH frames rank highest. Rain is not an input, so wet hours are not flagged per se.
        """
        logger.info("[DS 4/4] Isolation Forest anomaly detection...")
        work = df.copy()
        work["congestion_residual"] = (work["congestion_index"] - seasonal_baseline(work, "congestion_index")).round(2)
        cam_std = work.groupby("camera_id")["congestion_residual"].transform("std").replace(0, np.nan)
        work["residual_z"] = (work["congestion_residual"] / cam_std).fillna(0.0).round(3)
        feats = work[["congestion_index", "congestion_residual", "residual_z"]].values
        iso = IsolationForest(contamination=contamination, random_state=42).fit(feats)
        work["anomaly_flag"] = (iso.predict(feats) == -1).astype(int)
        work["anomaly_score"] = np.round(-iso.decision_function(feats), 4)
        work["anomaly_direction"] = np.where(work["congestion_residual"] >= 0, "unusually busy", "unusually empty")
        anomalies = work[work["anomaly_flag"] == 1].sort_values("anomaly_score", ascending=False)
        anomalies.to_csv(self.processed_dir / "traffic_anomalies.csv", index=False)
        logger.info(f"  -> {len(anomalies):,} frames flagged ({contamination:.0%} by design); "
                    f"{int((anomalies['congestion_residual'] > 0).sum()):,} busier than usual.")
        return anomalies

    # ------------------------------------------------------------------ detection validation
    def evaluate_detection_validation(self) -> Dict[str, object]:
        """Compares YOLO counts with manual counts typed into detection_validation_sample.csv (if any)."""
        path = self.processed_dir / "detection_validation_sample.csv"
        if not path.exists():
            return {"status": "no_validation_sheet"}
        sheet = pd.read_csv(path)
        classes = [c for c in ["car", "motorcycle", "bus", "truck"] if f"manual_{c}" in sheet.columns]
        done = sheet.dropna(subset=[f"manual_{c}" for c in classes]) if classes else sheet.iloc[0:0]
        if len(done) < 5:
            return {"status": "not_filled_in", "n_frames_available": int(len(sheet))}
        out: Dict[str, object] = {"status": "ok", "n_frames": int(len(done)), "per_class": {}}
        for c in classes:
            err = done[f"yolo_{c}"] - done[f"manual_{c}"]
            out["per_class"][c] = {"MAE": round(float(err.abs().mean()), 2), "bias": round(float(err.mean()), 2),
                                   "manual_mean": round(float(done[f"manual_{c}"].mean()), 2)}
        pce = lambda prefix: sum(done[f"{prefix}_{c}"] * PCE_WEIGHTS[c] for c in classes)  # noqa: E731
        err = pce("yolo") - pce("manual")
        out["pce"] = {"MAE": round(float(err.abs().mean()), 2), "bias": round(float(err.mean()), 2),
                      "manual_mean": round(float(pce("manual").mean()), 2),
                      "pearson_r": round(float(np.corrcoef(pce("yolo"), pce("manual"))[0, 1]), 3)}
        return out


def save_outputs(
    paths: Dict[str, Path],
    mode: str,
    provenance: Dict[str, str],
    pipeline_info: Dict[str, object],
    cam_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    frame_audit: pd.DataFrame,
    master_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    hypothesis_results: Dict[str, object],
    cluster_info: Dict[str, object],
    forecast_results: Dict[str, object],
    anomalies_df: pd.DataFrame,
    validation: Dict[str, object],
) -> Dict[str, object]:
    """Writes every file the dashboard reads (tables + analysis_summary.json) and returns the summary."""
    cam_df.to_csv(paths["processed"] / "camera_metadata.csv", index=False)
    audit_df.to_csv(paths["processed"] / "data_quality_audit.csv", index=False)
    master = master_df.drop(columns=["cluster_id", "cluster_name"], errors="ignore").merge(
        cluster_df[["camera_id", "cluster_id", "cluster_name"]], on="camera_id", how="left"
    )
    master.to_csv(paths["processed"] / "master_traffic_dataset.csv", index=False)
    try:
        master.to_parquet(paths["processed"] / "master_traffic_dataset.parquet", index=False)
    except Exception as exc:
        logger.info(f"(parquet export skipped: {type(exc).__name__})")

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "is_simulated_traffic": mode == "demo",
        "external_data_provenance": provenance,
        "synthetic_external_sources": sorted(k for k, v in provenance.items() if v == "synthetic"),
        "period": {"start": master["timestamp"].min().isoformat(), "end": master["timestamp"].max().isoformat()},
        "total_cameras": int(master["camera_id"].nunique()),
        "total_structured_records": int(len(master)),
        "total_raw_images_audited": int(audit_df["raw_images"].sum()),
        "total_retained_images": int(audit_df["retained_images"].sum()),
        "retained_rate_pct": round(100.0 * audit_df["retained_images"].sum() / max(audit_df["raw_images"].sum(), 1), 2),
        "quality_status_counts": frame_audit["status"].value_counts().to_dict(),
        "pipeline_info": pipeline_info,
        "hypothesis_tests": hypothesis_results,
        "clustering": cluster_info,
        "forecasting": forecast_results,
        "anomalies": {
            "total": int(len(anomalies_df)),
            "busier_than_usual": int((anomalies_df["congestion_residual"] > 0).sum()),
            "contamination_setting": 0.02,
        },
        "detection_validation": validation,
    }
    summary = json_safe(summary)
    with open(paths["models"] / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Bangkok CCTV Image Analysis — full pipeline")
    parser.add_argument("--mode", choices=["demo", "real"], default="demo", help="demo = simulated detections, real = BMA images")
    parser.add_argument("--images-dir", default="./cctv_images", help="Folder with the extracted cctv_images.zip (real mode)")
    parser.add_argument("--camera-info", default="./cctv_info.csv", help="cctv_info.csv from the course Drive folder (real mode)")
    parser.add_argument("--yolo-model", default="yolov8n.pt", help="YOLOv8 weights (yolov8s.pt is more accurate, slower)")
    parser.add_argument("--max-images-per-cam", type=int, default=None, help="Limit frames per camera (quick tests)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--device", default=None, help="e.g. 0 for the first GPU, cpu, mps")
    parser.add_argument("--force", action="store_true", help="Ignore cached per-camera detections and recompute")
    parser.add_argument("--inspect", action="store_true", help="Real mode: only report the image folder layout, then stop")
    parser.add_argument("--n-clusters", type=int, default=None, help="Fix k for K-Means (default: best silhouette, k=3..6)")
    parser.add_argument("--start-date", default="2026-08-24", help="Demo mode period start")
    parser.add_argument("--end-date", default="2026-09-02", help="Demo mode period end")
    parser.add_argument("--allow-synthetic-external", action="store_true",
                        help="Real mode: allow placeholder external data if the web is unreachable (results are then flagged)")
    parser.add_argument("--output-dir", default=".", help="Project root for data/ outputs")
    args = parser.parse_args()

    t0 = time.time()
    base_dir = Path(args.output_dir).resolve()
    paths = ensure_dirs(base_dir)
    logger.info("=" * 72)
    logger.info(f"BANGKOK CCTV IMAGE ANALYSIS PIPELINE | mode={args.mode.upper()} | output={base_dir}")
    logger.info("=" * 72)

    de = DataEngineeringPipeline(paths["processed"], paths["cache"], paths["samples"])
    ds = DataScienceAnalyzer(paths["processed"], paths["models"])

    if args.mode == "real":
        info_path = Path(args.camera_info)
        if not info_path.exists():
            raise FileNotFoundError(f"{info_path} not found. Download cctv_info.csv from the course Drive folder (real coordinates).")
        cam_base = load_camera_info(info_path)
        det_df, frame_audit = de.process_real_images(
            Path(args.images_dir), cam_base, yolo_model_name=args.yolo_model, max_images_per_cam=args.max_images_per_cam,
            batch_size=args.batch_size, imgsz=args.imgsz, conf=args.conf, device=args.device, force=args.force,
            inspect_only=args.inspect,
        )
        if args.inspect:
            return
        start_date = det_df["timestamp"].min().strftime("%Y-%m-%d")
        end_date = det_df["timestamp"].max().strftime("%Y-%m-%d")
        logger.info(f"Image timestamps span {start_date} .. {end_date}; external data is fetched for exactly this period.")
        scraper = ExternalDataScraper(paths["external"], start_date, end_date, allow_synthetic=args.allow_synthetic_external)
    else:
        start_date, end_date = args.start_date, args.end_date
        scraper = ExternalDataScraper(paths["external"], start_date, end_date, allow_synthetic=True)

    # Required task: external data (4 sources)
    weather_df = scraper.fetch_weather()
    aq_df = scraper.fetch_air_quality(weather_df)
    osm_df = scraper.fetch_osm_transit_pois()
    district_df = scraper.scrape_bangkok_districts()

    # Component 1: data engineering
    if args.mode == "demo":
        cam_base = de.build_demo_cameras()
        det_df, frame_audit = de.generate_demo_detections(weather_df, cam_base)
    cam_df = enrich_camera_metadata(cam_base, osm_df, district_df)
    audit_df = summarize_audit(frame_audit, cam_df)
    master_df = de.engineer_features(det_df, cam_df, weather_df, aq_df)

    # Component 2: data science
    hypothesis_results = ds.run_hypothesis_tests(master_df, aq_df)
    cluster_df, cluster_info = ds.run_spatial_clustering(master_df, n_clusters=args.n_clusters)
    forecast_results = ds.run_congestion_forecasting(master_df)
    anomalies_df = ds.run_anomaly_detection(master_df)
    validation = ds.evaluate_detection_validation()

    summary = save_outputs(
        paths, args.mode, scraper.provenance, de.info, cam_df, audit_df, frame_audit, master_df, cluster_df,
        hypothesis_results, cluster_info, forecast_results, anomalies_df, validation,
    )
    synthetic_sources = summary["synthetic_external_sources"]

    logger.info("=" * 72)
    if args.mode == "demo" or synthetic_sources:
        logger.warning("These results use SIMULATED or SYNTHETIC inputs "
                       f"(traffic simulated: {args.mode == 'demo'}; synthetic external sources: {synthetic_sources or 'none'}). "
                       "Use them to rehearse, not as findings.")
    logger.info(f"Done in {time.time() - t0:.1f}s. Next: streamlit run dashboard_app.py")
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
