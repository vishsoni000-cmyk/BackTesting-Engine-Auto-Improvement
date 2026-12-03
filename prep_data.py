import glob, os
import pandas as pd
from autobacktest.klines import convert_klines

os.makedirs("klines_std", exist_ok=True)
parts = []
for f in sorted(glob.glob("klines/BTCUSDT-1h-*.csv")):
    lines = open(f).read().splitlines()
    first = lines[0].split(",")[0].strip()
    if not first.isdigit():
        first = lines[1].split(",")[0].strip()
    unit = {13: "ms", 16: "us"}.get(len(first))
    if unit is None:
        raise SystemExit(f"{f}: unexpected timestamp length {len(first)}")
    tmp = os.path.join("klines_std", os.path.basename(f))
    convert_klines(f, tmp, unit)
    parts.append(pd.read_csv(tmp))
df = pd.concat(parts).sort_values("timestamp").drop_duplicates("timestamp")
df.to_csv("btc_1h.csv", index=False)
print(len(df), "bars", df.timestamp.iloc[0], "->", df.timestamp.iloc[-1])