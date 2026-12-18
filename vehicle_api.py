"""
Vehicle data helpers.

NHTSA vPIC is a live public API for manufacturer-reported vehicle data.
Its dataset mainly covers vehicles intended for sale/import into the US;
Indian-market coverage may be incomplete.
"""
import requests

BASE_URL = "https://vpic.nhtsa.dot.gov/api/vehicles"
TIMEOUT = 12

def get_models(make: str, year: int | None = None) -> list[str]:
    """Fetch models for a make (and optionally model year) from NHTSA vPIC."""
    if not make:
        return []
    if year and year > 1995:
        url = f"{BASE_URL}/GetModelsForMakeYear/make/{requests.utils.quote(make)}/modelyear/{year}"
    else:
        url = f"{BASE_URL}/GetModelsForMake/{requests.utils.quote(make)}"
    response = requests.get(url, params={"format": "json"}, timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    results = payload.get("Results", [])
    names = sorted({
        str(item.get("Model_Name", "")).strip()
        for item in results if item.get("Model_Name")
    })
    return names

def decode_vin(vin: str, year: int | None = None) -> dict:
    """Decode a VIN through NHTSA vPIC. VIN decoding may not work for all markets."""
    vin = vin.strip().upper()
    if len(vin) != 17:
        raise ValueError("Enter a 17-character VIN.")
    url = f"{BASE_URL}/DecodeVinValues/{vin}"
    params = {"format": "json"}
    if year:
        params["modelyear"] = year
    response = requests.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    results = response.json().get("Results", [])
    return results[0] if results else {}
