import hashlib, io, urllib.request, zipfile, pathlib

BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
SYM, TF = "BTCUSDT", "1h"
months = [f"2024-{m:02d}" for m in (12,)]
months += [f"2025-{m:02d}" for m in range(1, 13)]
months += [f"2026-{m:02d}" for m in range(1, 12)]

out = pathlib.Path("klines")
out.mkdir(exist_ok=True)
for ym in months:
    name = f"{SYM}-{TF}-{ym}"
    url = f"{BASE}/{SYM}/{TF}/{name}.zip"
    try:
        z = urllib.request.urlopen(url).read()
        want = urllib.request.urlopen(url + ".CHECKSUM").read().decode().split()[0]
    except Exception as e:
        print("MISSING", name, e)
        continue
    if hashlib.sha256(z).hexdigest() != want:
        raise SystemExit(f"checksum mismatch {name}")
    zipfile.ZipFile(io.BytesIO(z)).extractall(out)
    print("ok", name)