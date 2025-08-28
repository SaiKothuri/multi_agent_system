import json
import logging
import re
from typing import Any, Dict, Optional, Tuple

import requests

class APIAgent:
    """Calls two public APIs without any LLM:
    - Open-Meteo: current weather by lat,lon
    - Wikipedia: fetch summary of a topic
    """
    def __init__(self):
        self.log = logging.getLogger("APIAgent")

    @staticmethod
    def _parse_latlon(text: str) -> Optional[Tuple[float, float]]:
        m = re.search(r"(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)", text)
        if not m:
            return None
        try:
            return float(m.group(1)), float(m.group(2))
        except ValueError:
            return None

    def open_meteo_current(self, lat: float, lon: float) -> Dict[str, Any]:
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code"
        )
        self.log.info("Calling Open-Meteo: %s", url)
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        data = r.json()
        current = data.get("current", {})
        return {
            "summary": {
                "latitude": data.get("latitude"),
                "longitude": data.get("longitude"),
                "temperature_2m": current.get("temperature_2m"),
                "apparent_temperature": current.get("apparent_temperature"),
                "relative_humidity_2m": current.get("relative_humidity_2m"),
                "weather_code": current.get("weather_code"),
            },
            "citations": [url],
        }
    def geocode_location(self, location: str) -> Optional[Tuple[float, float]]:
        """Convert a place name to latitude/longitude using Open-Meteo geocoding API."""
        url = f"https://geocoding-api.open-meteo.com/v1/search?name={location}&count=1"
        self.log.info("Geocoding location: %s", location)
        r = requests.get(url, timeout=20)
        if r.status_code != 200:
            self.log.error("Geocoding failed: %s", r.text)
            return None

        data = r.json()
        results = data.get("results", [])
        if not results:
            self.log.warning("No geocoding results for: %s", location)
            return None

        lat = results[0]["latitude"]
        lon = results[0]["longitude"]
        return lat, lon

    def wikipedia_summary(self, topic: str) -> Dict[str, Any]:
        topic = topic.strip().replace(" ", "_")

        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic}"
        headers = {"User-Agent": "multi-agent-system/1.0 (https://example.com)"}  # required

        self.log.info("Calling Wikipedia API: %s", url)
        r = requests.get(url, headers=headers, timeout=20)

        if r.status_code == 404:
            return {
                "summary": f"No Wikipedia page found for '{topic}'.",
                "citations": [url],
            }

        r.raise_for_status()
        data = r.json()

        return {
            "summary": data.get("extract", "No summary available."),
            "citations": [url],
        }

    def run(self, question: str) -> Dict[str, Any]:
        ql = question.lower()
        out = {"answer": "", "citations": []}

        # Detect lat/lon + weather
        latlon = self._parse_latlon(question)
        weather_hit = any(k in ql for k in ["weather", "temperature", "forecast", "humidity"]) and latlon

        # Detect Wikipedia-like query (even without explicit word 'wikipedia')
        wiki_hit = (
            "wikipedia" in ql
            or "wiki" in ql
            or any(k in ql for k in ["tell me about", "about", "who is", "what is", "on "])
        )

        # Detect weather queries
        weather_hit = any(k in ql for k in ["weather", "temperature", "forecast", "humidity"])

        if weather_hit:
            # Try lat,lon first
            latlon = self._parse_latlon(question)

            if latlon:
                lat, lon = latlon
            else:
                # fallback: extract location name (naive approach)
                m = re.search(r"(?:in|at)\s+([A-Za-z ]+)", question, re.IGNORECASE)
                if m:
                    location = m.group(1).strip(" ?.")
                    latlon = self.geocode_location(location)
                    if latlon:
                        lat, lon = latlon
                    else:
                        out["answer"] = f"Could not resolve location: {location}"
                        return out
                else:
                    out["answer"] = "Please provide a location (e.g., 'weather in London')."
                    return out

            self.log.debug("APIAgent -> Open-Meteo lat=%.4f lon=%.4f", lat, lon)
            w = self.open_meteo_current(lat, lon)
            out["answer"] += f"[Weather]\n{json.dumps(w['summary'], indent=2)}\n"
            out["citations"].extend(w["citations"])


        if wiki_hit:
            # Extract the likely topic
            m = re.search(r"(?:about|on|is)\s+([A-Za-z ]+)", question, re.IGNORECASE)
            if m:
                topic = m.group(1).strip(" ?.")
            else:
                words = question.replace("?", "").split()
                topic = words[-1]  # fallback to last word

            self.log.debug("APIAgent -> Wikipedia topic=%s", topic)
            w = self.wikipedia_summary(topic)
            out["answer"] += f"[Wikipedia: {topic}]\n{w['summary']}\n"
            out["citations"].extend(w["citations"])

        if not weather_hit and not wiki_hit:
            out["answer"] = "No matching API route. Ask about weather (include 'lat,lon') or general knowledge (e.g., 'tell me about <topic>')."

        out["citations"] = list(dict.fromkeys(out["citations"]))
        return out

