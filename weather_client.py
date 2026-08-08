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
# pair, which resolve_location() handles.
#
# Keys are the CANONICAL display form. Everything a user might type is folded
# onto one of these, so the same place always reaches the database under the
# same name - see resolve_location() for why that matters.
_CITY_COORDS: dict[str, tuple[float, float]] = {
    "Chicago, IL": (41.8781, -87.6298),
    "Austin, TX": (30.2672, -97.7431),
    "New York, NY": (40.7128, -74.0060),
    "Los Angeles, CA": (34.0522, -118.2437),
    "Houston, TX": (29.7604, -95.3698),
    "Phoenix, AZ": (33.4484, -112.0740),
    "Philadelphia, PA": (39.9526, -75.1652),
    "San Antonio, TX": (29.4241, -98.4936),
    "San Diego, CA": (32.7157, -117.1611),
    "Dallas, TX": (32.7767, -96.7970),
    "Denver, CO": (39.7392, -104.9903),
    "Seattle, WA": (47.6062, -122.3321),
    "Miami, FL": (25.7617, -80.1918),
    "Boston, MA": (42.3601, -71.0589),
    "New Orleans, LA": (29.9511, -90.0715),
    "Oklahoma City, OK": (35.4676, -97.5164),
    "Kansas City, MO": (39.0997, -94.5786),
    "Minneapolis, MN": (44.9778, -93.2650),
    "Atlanta, GA": (33.7490, -84.3880),
    "San Francisco, CA": (37.7749, -122.4194),
}


def _fold(text: str) -> str:
    """Reduce a typed location to a comparable key.

    Lowercases, collapses runs of whitespace, and tightens spacing around the
    comma, so "chicago , IL", "CHICAGO,IL" and "Chicago, Il" all fold together.
    """
    tightened = ",".join(part.strip() for part in text.split(","))
    return " ".join(tightened.lower().split())


# Bare city name -> canonical key, e.g. "chicago" -> "Chicago, IL".
#
# Built only for names that are unambiguous across the table. Add "Portland, OR"
# and "Portland, ME" and "portland" resolves to neither - it lands in
# _AMBIGUOUS_CITIES instead and asks the caller which one they meant. Silently
# picking the first would sync the wrong coast's weather.
_CITY_ALIASES: dict[str, str] = {}
_AMBIGUOUS_CITIES: dict[str, list[str]] = {}
for _canonical in _CITY_COORDS:
    _bare = _fold(_canonical).rsplit(",", 1)[0].strip()
    _AMBIGUOUS_CITIES.setdefault(_bare, []).append(_canonical)
for _bare, _matches in _AMBIGUOUS_CITIES.items():
    if len(_matches) == 1:
        _CITY_ALIASES[_bare] = _matches[0]
_AMBIGUOUS_CITIES = {k: v for k, v in _AMBIGUOUS_CITIES.items() if len(v) > 1}

# Full "city, state" in folded form -> canonical key.
_CITY_KEYS: dict[str, str] = {_fold(name): name for name in _CITY_COORDS}


class UnknownLocationError(ValueError):
    """Raised when a location string is neither a known city nor a lat,lon pair."""


class AmbiguousLocationError(UnknownLocationError):
    """Raised when a bare city name matches more than one known city."""


def known_cities() -> list[str]:
    """Canonical city names, for populating a picker in the UI."""
    return sorted(_CITY_COORDS)


def resolve_location(location: str) -> tuple[str, float, float]:
    """Resolve a typed location to (canonical_name, latitude, longitude).

    Accepts, in order of preference:
      - a full city and state, however spaced or cased ("chicago , il")
      - a bare city name, when it matches exactly one known city ("chicago")
      - a raw "lat,lon" pair ("41.88,-87.63")

    Returning the canonical name is the point, not a convenience. `location` is
    stored on every row and forecast document ids are hashed from it, so letting
    "chicago" and "Chicago, IL" through as written would file two copies of the
    same forecast under two names that never merge.

    Coordinates are rounded to 4 decimal places because NWS redirects requests
    with more precision, and the redirect costs an extra round trip.
    """
    key = _fold(location)

    canonical = _CITY_KEYS.get(key) or _CITY_ALIASES.get(key)
    if canonical:
        latitude, longitude = _CITY_COORDS[canonical]
        return canonical, latitude, longitude

    if key in _AMBIGUOUS_CITIES:
        options = ", ".join(_AMBIGUOUS_CITIES[key])
        raise AmbiguousLocationError(
            f"'{location}' matches more than one known city: {options}. "
            f"Include the state to pick one."
        )

    parts = location.split(",")
    if len(parts) == 2:
        try:
            latitude = round(float(parts[0]), 4)
            longitude = round(float(parts[1]), 4)
        except ValueError:
            pass
        else:
            # Canonical form for coordinates too, so "41.88, -87.63" and
            # "41.8800,-87.6300" do not become two locations.
            return f"{latitude},{longitude}", latitude, longitude

    raise UnknownLocationError(
        f"'{location}' is not a known city or a 'lat,lon' pair. "
        f"Known cities: {', '.join(known_cities())}"
    )


def parse_location(location: str) -> tuple[float, float]:
    """Resolve a typed location to a (latitude, longitude) pair.

    Kept for callers that only want coordinates; resolve_location() is the one
    to use when the result is going to be stored.
    """
    _canonical, latitude, longitude = resolve_location(location)
    return latitude, longitude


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
