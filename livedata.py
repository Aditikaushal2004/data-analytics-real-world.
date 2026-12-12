"""Fetch live data from free public APIs (no account or key needed)."""
import pandas as pd
import requests

CITIES = {"Delhi": (28.61, 77.21), "Mumbai": (19.08, 72.88), "Bengaluru": (12.97, 77.59),
          "London": (51.51, -0.13), "New York": (40.71, -74.01), "Tokyo": (35.68, 139.69),
          "Sydney": (-33.87, 151.21), "Dubai": (25.20, 55.27)}

WB_INDICATORS = {"Population": "SP.POP.TOTL", "GDP per person (US$)": "NY.GDP.PCAP.CD",
                 "Life expectancy (years)": "SP.DYN.LE00.IN",
                 "Internet users (% of people)": "IT.NET.USER.ZS",
                 "Birth rate (per 1,000)": "SP.DYN.CBRT.IN"}

WB_COUNTRIES = ("IN;CN;US;BR;NG;GB;DE;FR;JP;ID;PK;BD;RU;MX;ZA;EG;TR;KR;AR;AU;"
                "SA;IT;ES;CA;KE;ET;VN;TH;PH;CO")


class LiveDataError(Exception):
    pass


def _get(url: str, params: dict):
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException as e:
        raise LiveDataError(f"Could not reach the data service. Check your internet. ({e.__class__.__name__})")
    except ValueError:
        raise LiveDataError("The service sent an answer we could not read.")


def parse_weather(js: dict) -> pd.DataFrame:
    if "daily" not in js:
        raise LiveDataError(js.get("reason", "No weather data returned."))
    df = pd.DataFrame(js["daily"]).rename(columns={
        "time": "date", "temperature_2m_max": "temp_max_C", "temperature_2m_min": "temp_min_C",
        "precipitation_sum": "rain_mm", "wind_speed_10m_max": "wind_max_kmh"})
    df["date"] = pd.to_datetime(df["date"])
    return df


def fetch_weather(city: str, start, end) -> pd.DataFrame:
    lat, lon = CITIES[city]
    js = _get("https://archive-api.open-meteo.com/v1/archive", {
        "latitude": lat, "longitude": lon, "start_date": str(start), "end_date": str(end),
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
        "timezone": "auto"})
    df = parse_weather(js)
    df.insert(1, "city", city)
    return df


def parse_worldbank(js, name: str) -> pd.DataFrame:
    if not isinstance(js, list) or len(js) < 2 or not js[1]:
        raise LiveDataError("No World Bank data returned.")
    rows = [{"country": r["country"]["value"], "year": int(r["date"]), name: r["value"]}
            for r in js[1]]
    return pd.DataFrame(rows)


def fetch_worldbank(indicator_names: list, start_year: int, end_year: int) -> pd.DataFrame:
    out = None
    for name in indicator_names:
        js = _get(f"https://api.worldbank.org/v2/country/{WB_COUNTRIES}/indicator/{WB_INDICATORS[name]}",
                  {"format": "json", "per_page": 5000, "date": f"{start_year}:{end_year}"})
        part = parse_worldbank(js, name)
        out = part if out is None else out.merge(part, on=["country", "year"], how="outer")
    return out.sort_values(["country", "year"]).reset_index(drop=True)
