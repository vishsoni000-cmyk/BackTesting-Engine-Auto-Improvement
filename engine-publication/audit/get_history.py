"""Download and verify monthly Binance spot candle archives for the audit."""
from pathlib import Path
from urllib.request import urlopen
import hashlib

DATA = Path(__file__).resolve().parent / "data"
SYMBOLS = ("BTCUSDT", "ETHUSDT")
MONTHS = tuple(f"2025-{m:02d}" for m in range(5,12))


def download(minutes=15):
    DATA.mkdir(exist_ok=True)
    for sym in SYMBOLS:
        for month in MONTHS:
            name = f"{sym}-{minutes}m-{month}.zip"
            url = f"https://data.binance.vision/data/spot/monthly/klines/{sym}/{minutes}m/{name}"
            dest = DATA/name
            with urlopen(url+".CHECKSUM", timeout=30) as response:
                checksum = response.read().decode().split()[0]
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==checksum:
                continue
            with urlopen(url,timeout=30) as response:
                blob=response.read()
            if hashlib.sha256(blob).hexdigest()!=checksum:
                raise ValueError(f"Checksum mismatch for {name}")
            dest.write_bytes(blob)
            print(name,flush=True)


if __name__=="__main__":
    download()
