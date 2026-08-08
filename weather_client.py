"""
Client for the National Weather Service API (api.weather.gov).

Mirrors massive_client.py, minus the auth plumbing - NWS needs no API key. It
does require a User-Agent identifying your application and a contact address;
requests without one are rejected with 403.

Two kinds of free text are harvested, both normalized into the same document
shape so a single embedding pipeline covers them:

  - alerts    active warnings/watches/advisories. `description` + `instruction`
              are the narrative fields ("A Flash Flood Warning means...").
  - forecast  a multi-day forecast, one document per period, using the period's
              `detailedForecast` string.
"""

import hashlib
import os
from typing import Any

import requests

_BASE_URL = os.environ.get("NWS_API_BASE_URL", "https://api.weather.gov")
# NWS rejects a missing or empty User-Agent with 403, but accepts any non-empty
# string - verified against the live API. The default is the application name
# alone, so no contact address is committed to a public repository.
#
# NWS *asks* for an address they can reach if a client misbehaves. To supply
# one, set NWS_USER_AGENT in the environment rather than editing this line:
#     NWS_USER_AGENT="(assignment-day-2-weather-app, you@example.com)"
_USER_AGENT = os.environ.get("NWS_USER_AGENT", "(assignment-day-2-weather-app)")

_DEFAULT_TIMEOUT = 30

# NWS does not geocode - /points takes coordinates only. This covers the cities
# most likely to be asked for; anything else can be passed as a raw "lat,lon"
# pair, which parse_location() handles.
_CITY_COORDS: dict[str, tuple[float, float]] = {
    "chicago, il": (41.8781, -87.6298),
    "austin, tx": (30.2672, -97.7431),
    "new york, ny": (40.7128, -74.0060),
    "los angeles, ca": (34.0522, -118.2437),
    "houston, tx": (29.7604, -95.3698),
    "phoenix, az": (33.4484, -112.0740),
    "philadelphia, pa": (39.9526, -75.1652),
    "san antonio, tx": (29.4241, -98.4936),
    "san diego, ca": (32.7157, -117.1611),
    "dallas, tx": (32.7767, -96.7970),
    "denver, co": (39.7392, -104.9903),
    "seattle, wa": (47.6062, -122.3321),
    "miami, fl": (25.7617, -80.1918),
    "boston, ma": (42.3601, -71.0589),
    "new orleans, la": (29.9511, -90.0715),
    "oklahoma city, ok": (35.4676, -97.5164),
    "kansas city, mo": (39.0997, -94.5786),
    "minneapolis, mn": (44.9778, -93.2650),
    "atlanta, ga": (33.7490, -84.3880),
    "san francisco, ca": (37.7749, -122.4194),
}


class UnknownLocationError(ValueError):
    """Raised when a location string is neither a known city nor a lat,lon pair."""


def parse_location(location: str) -> tuple[float, float]:
    """Resolve "Chicago, IL" or "41.88,-87.63" to a (latitude, longitude) pair.

    Coordinates are rounded to 4 decimal places because NWS redirects requests
    with more precision, and the redirect costs an extra round trip.
    """
    key = location.strip().lower()
    if key in _CITY_COORDS:
        return _CITY_COORDS[key]

    parts = location.split(",")
    if len(parts) == 2:
        try:
            return round(float(parts[0]), 4), round(float(parts[1]), 4)
        except ValueError:
            pass

    raise UnknownLocationError(
        f"'{location}' is not a known city or a 'lat,lon' pair. "
        f"Known cities: {', '.join(sorted(_CITY_COORDS))}"
    )


def _document_id(*parts: str) -> str:
    """Build a stable dedup key for records that carry no natural id."""
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]


class WeatherClient:
    """Thin wrapper around api.weather.gov with the required User-Agent."""

    def __init__(self, base_url: str | None = None, timeout: int = _DEFAULT_TIMEOUT):
        self.base_url = (base_url or _BASE_URL).rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {
                # Without this NWS returns 403. It is not optional.
                "User-Agent": _USER_AGENT,
                "Accept": "application/geo+json",
            }
        )

    def get(self, path_or_url: str, params: dict[str, Any] | None = None) -> Any:
        """GET a path on the NWS base URL, or an absolute URL the API handed us."""
        url = path_or_url if path_or_url.startswith("http") else f"{self.base_url}{path_or_url}"
        resp = self._session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def resolve_point(self, latitude: float, longitude: float) -> dict:
        """Resolve coordinates to an NWS grid point.

        Returns the forecast URLs as absolute links rather than making callers
        rebuild /gridpoints/{office}/{x},{y} by hand, plus the city/state NWS
        itself considers nearest.
        """
        props = self.get(f"/points/{latitude},{longitude}")["properties"]
        relative = (props.get("relativeLocation") or {}).get("properties") or {}
        return {
            "grid_id": props.get("gridId"),
            "grid_x": props.get("gridX"),
            "grid_y": props.get("gridY"),
            "forecast_url": props.get("forecast"),
            "forecast_hourly_url": props.get("forecastHourly"),
            "city": relative.get("city"),
            "state": relative.get("state"),
            "latitude": latitude,
            "longitude": longitude,
        }

    def get_alerts(self, state: str) -> list[dict]:
        """Fetch active alerts for a two-letter state code.

        Returns the GeoJSON `features` list. An empty list is normal - it means
        the state has no active weather alerts, not that the call failed.
        """
        data = self.get("/alerts/active", params={"area": state.upper()})
        return data.get("features", [])

    def get_forecast(self, point: dict) -> list[dict]:
        """Fetch the multi-day forecast periods for a resolved grid point."""
        data = self.get(point["forecast_url"])
        return data.get("properties", {}).get("periods", [])


def normalize_alert(alert: dict, location: str, point: dict) -> dict | None:
    """Flatten one NWS alert feature into a weather_documents row.

    The embeddable text is `description` + `instruction` joined - the first says
    what is happening, the second what to do about it, and a query like "should I
    evacuate" only matches the second. Returns None when both are empty, since a
    document with no narrative has nothing to embed.
    """
    props = alert.get("properties") or {}

    narrative = "\n\n".join(
        part.strip() for part in (props.get("description"), props.get("instruction")) if part
    ).strip()
    if not narrative:
        return None

    return {
        # NWS gives alerts a stable id, so re-syncing updates rather than duplicates.
        "id": str(props.get("id") or alert.get("id")),
        "location": location,
        "latitude": point.get("latitude"),
        "longitude": point.get("longitude"),
        "source_type": "alert",
        "event": props.get("event"),
        "headline": props.get("headline"),
        "narrative_text": narrative,
        "severity": props.get("severity"),
        "area_desc": props.get("areaDesc"),
        "issued_at": props.get("sent"),
        "effective_at": props.get("effective") or props.get("onset"),
        "expires_at": props.get("expires") or props.get("ends"),
        "payload": alert,
    }


def normalize_forecast_period(period: dict, location: str, point: dict) -> dict | None:
    """Flatten one forecast period into a weather_documents row.

    Forecast periods carry no id of their own, so the key is hashed from the
    location and the period's start time - stable across re-syncs of the same
    forecast, distinct once the forecast rolls forward.
    """
    narrative = (period.get("detailedForecast") or "").strip()
    if not narrative:
        return None

    start_time = period.get("startTime") or ""
    name = period.get("name") or str(period.get("number") or "")

    return {
        "id": _document_id("forecast", location, start_time, name),
        "location": location,
        "latitude": point.get("latitude"),
        "longitude": point.get("longitude"),
        "source_type": "forecast",
        "event": name,
        "headline": period.get("shortForecast"),
        "narrative_text": narrative,
        "severity": None,
        "area_desc": f"{point.get('city') or location}, {point.get('state') or ''}".strip(", "),
        "issued_at": start_time or None,
        "effective_at": start_time or None,
        "expires_at": period.get("endTime"),
        "payload": period,
    }
