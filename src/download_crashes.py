"""Download the Main Roads WA Crash Information (Last 5 Years) layer.

Run from the wa-crash-risk project root with the project's Python.
Source: https://catalogue.data.wa.gov.au/dataset/mrwa-crash-information-last-5-years-
Attribution and licence: Main Roads Western Australia, CC BY 4.0.
The CSV retains the original attributes, including longitude and latitude.
"""

import csv
import sys
import time
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import requests


URL = ("https://gisservices.mainroads.wa.gov.au/arcgis/rest/services/"
       "OpenData/RoadSafety_DataPortal/MapServer/2/query")
PAGE_SIZE = 2000
REQUIRED = {"OBJECTID", "ACC_ID", "CRASH_DATE", "CRASH_TIME",
            "SEVERITY", "LATITUDE", "LONGITUDE"}


def query(session, **params):
    """Retry short outages and detect ArcGIS errors even on HTTP 200."""
    for attempt in range(4):
        try:
            response = session.get(
                URL, params={"where": "1=1", **params, "f": "json"},
                timeout=(12, 90),
            )
            response.raise_for_status()
            data = response.json()
            if "error" in data:
                raise RuntimeError(f"ArcGIS: {data['error']}")
            return data
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            if attempt == 3:
                raise
            print(f"Request failed. Retrying ({attempt + 1}/3). {exc}", flush=True)
            time.sleep(2 ** attempt)


def download(session, folder):
    """Download crash records in pages and save a validated CSV file."""
    total = query(session, returnCountOnly="true")["count"]
    if not isinstance(total, int) or total <= 0:
        raise RuntimeError("Main Roads WA returned an invalid record count.")
    print(f"Total records: {total:,}", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"crash_information_{date.today().isoformat()}.csv"
    if target.exists():
        raise FileExistsError(f"Today's CSV already exists and was left unchanged: {target}")

    # Keep the CSV in a temporary directory until all validation checks pass.
    with TemporaryDirectory(dir=folder) as temp:
        partial = Path(temp) / "records.part"
        offset = 0
        last_id = None
        fields = None
        with partial.open("w", newline="", encoding="utf-8") as stream:
            while offset < total:
                # Request only the remaining records on the last page.
                page = query(session, outFields="*", returnGeometry="false",
                             orderByFields="OBJECTID", resultOffset=offset,
                             resultRecordCount=min(PAGE_SIZE, total - offset))
                features = page["features"]
                if not features:
                    raise RuntimeError(f"The API returned an empty page after {offset:,} of {total:,} records.")
                for feature in features:
                    row = feature["attributes"]
                    if fields is None:
                        fields = list(row)
                        if not REQUIRED.issubset(fields):
                            missing = ", ".join(sorted(REQUIRED.difference(fields)))
                            raise RuntimeError(f"Missing required fields: {missing}")
                        writer = csv.DictWriter(stream, fieldnames=fields)
                        writer.writeheader()
                    if row.keys() != set(fields):
                        raise RuntimeError("The API response fields changed during the download.")
                    oid = row["OBJECTID"]
                    if not isinstance(oid, int) or (last_id is not None and oid <= last_id):
                        raise RuntimeError("An OBJECTID is invalid, duplicated or out of order. Try again later.")
                    last_id = oid
                    writer.writerow(row)
                    offset += 1
                print(f"Downloaded {offset:,} of {total:,} records.", flush=True)

        # Check whether the source count changed during the download.
        if offset != total or query(session, returnCountOnly="true")["count"] != total:
            raise RuntimeError("The downloaded record count differs from the API count. Try again later.")
        # A hard link prevents overwriting a file created by another process.
        target.hardlink_to(partial)
    print(f"Download complete. All {offset:,} records have unique OBJECTID values.")
    print(f"CSV saved to {target}")
    return target


if __name__ == "__main__":
    root = Path.cwd()
    if not (root / "data" / "raw").is_dir() and Path(__file__).resolve().parent.name == "src":
        root = Path(__file__).resolve().parents[1]

    try:
        with requests.Session() as session:
            download(session, root / "data" / "raw")
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        sys.exit(f"Download stopped. No existing files were overwritten.\n{exc}")
