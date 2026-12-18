"""Project configuration and geographic station definitions."""

from dataclasses import dataclass

ZONES: tuple[str, ...] = ("lv", "ee", "lt")

ZONE_TIMEZONES: dict[str, str] = {
    "lv": "Europe/Riga",
    "ee": "Europe/Tallinn",
    "lt": "Europe/Vilnius",
}

DEFAULT_HISTORY_START_DATE = "2023-01-01"
JAO_FLOW_BASED_START_UTC = "2024-10-29T00:00:00Z"


@dataclass(frozen=True)
class WeatherStation:
    """Weather observation/forecast location."""

    station_id: str
    latitude: float
    longitude: float
    zone: str


@dataclass(frozen=True)
class GeoPoint:
    """Named geographic coordinate."""

    point_id: str
    latitude: float
    longitude: float


BALTIC_WEATHER_STATIONS: tuple[WeatherStation, ...] = (
    WeatherStation("lv_riga", 56.9496, 24.1052, "lv"),
    WeatherStation("lv_liepaja", 56.5047, 21.0108, "lv"),
    WeatherStation("lv_daugavpils", 55.8747, 26.5362, "lv"),
    WeatherStation("ee_tallinn", 59.4370, 24.7536, "ee"),
    WeatherStation("ee_parnu", 58.6347, 24.5000, "ee"),
    WeatherStation("ee_tartu", 58.3780, 26.7290, "ee"),
    WeatherStation("lt_vilnius", 54.6872, 25.2797, "lt"),
    WeatherStation("lt_klaipeda", 55.7033, 21.1443, "lt"),
    WeatherStation("lt_kaunas", 54.8985, 23.9036, "lt"),
)

REGIONAL_WIND_HUBS: tuple[GeoPoint, ...] = (
    GeoPoint("eu_fi_vaasa", 63.0951, 21.6165),
    GeoPoint("eu_fi_south", 60.1699, 24.9384),
    GeoPoint("eu_se_north", 65.2536, 21.6020),
    GeoPoint("eu_se_south", 55.9903, 13.5958),
    GeoPoint("eu_dk_west", 56.4260, 8.1281),
    GeoPoint("eu_de_north", 54.2194, 9.6961),
    GeoPoint("eu_pl_north", 54.5000, 17.5000),
)

RIVER_STATIONS: tuple[GeoPoint, ...] = (
    GeoPoint("river_daugava", 56.61, 25.25),
    GeoPoint("river_nemunas", 54.87, 24.00),
)
