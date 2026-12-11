"""Download and verify the public training WAV files listed in the exam."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from time import sleep


ROOT = Path(__file__).resolve().parent


def valid_audio(data, size):
    return len(data) == size and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def download(row, output):
    name = row["file"]
    size = int(row["bytes"])
    dest = output / name[0] / name
    if dest.is_file() and valid_audio(dest.read_bytes(), size):
        return None
    url = "https://drive.google.com/uc?" + urlencode({"export": "download", "id": row["id"]})
    for delay in (0, 1, 3):
        sleep(delay)
        try:
            with urlopen(url, timeout=25) as response:
                data = response.read()
            if not valid_audio(data, size):
                raise ValueError(f"Expected {size} WAV bytes; received {len(data)} bytes")
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_suffix(".part")
            partial.write_bytes(data)
            partial.replace(dest)
            return None
        except (OSError, ValueError) as error:
            failure = f"{name}: {error}"
    return failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "train")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    with (ROOT / "drive_manifest.csv").open(newline="", encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, error in enumerate(executor.map(lambda row: download(row, args.output), rows), 1):
            if error:
                failures.append(error)
            if index % 100 == 0:
                print(f"{index}/{len(rows)} checked", flush=True)
    for error in failures:
        print(error)
    print(f"{len(rows) - len(failures)}/{len(rows)} verified: {args.output}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
