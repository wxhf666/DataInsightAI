"""下载 NYC Taxi + Olist 巴西电商数据集到 data/"""
import sys
from pathlib import Path
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)
HEADERS = {"User-Agent": "DataInsight/1.0"}

FILES = {
    # NYC Taxi — 296 万行 Yellow Taxi 2024-01
    "nyc_yellow_taxi_2024_01.parquet":
        "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet",
    # Olist 巴西电商 — 9 张关联表
    "olist_orders.csv":
        "https://raw.githubusercontent.com/olist/work-at-olist-data/master/olist_orders_dataset.csv",
    "olist_order_items.csv":
        "https://raw.githubusercontent.com/olist/work-at-olist-data/master/olist_order_items_dataset.csv",
    "olist_products.csv":
        "https://raw.githubusercontent.com/olist/work-at-olist-data/master/olist_products_dataset.csv",
    "olist_customers.csv":
        "https://raw.githubusercontent.com/olist/work-at-olist-data/master/olist_customers_dataset.csv",
    "olist_sellers.csv":
        "https://raw.githubusercontent.com/olist/work-at-olist-data/master/olist_sellers_dataset.csv",
    "olist_order_payments.csv":
        "https://raw.githubusercontent.com/olist/work-at-olist-data/master/olist_order_payments_dataset.csv",
    "olist_order_reviews.csv":
        "https://raw.githubusercontent.com/olist/work-at-olist-data/master/olist_order_reviews_dataset.csv",
    "olist_geolocation.csv":
        "https://raw.githubusercontent.com/olist/work-at-olist-data/master/olist_geolocation_dataset.csv",
    "olist_product_category_translation.csv":
        "https://raw.githubusercontent.com/olist/work-at-olist-data/master/product_category_name_translation.csv",
}

def download(name, url):
    dest = DATA / name
    if dest.exists():
        size_mb = dest.stat().st_size / 1024 / 1024
        print(f"  [SKIP] {name} ({size_mb:.1f} MB)")
        return
    print(f"  [DOWN] {name} ...", end=" ", flush=True)
    try:
        r = requests.get(url, headers=HEADERS, timeout=300, stream=True)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        chunks = []
        for chunk in r.iter_content(chunk_size=8192):
            chunks.append(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100
                if int(pct) % 20 == 0 and int(pct) > 0:
                    print(f"{int(pct)}%...", end=" ", flush=True)
        dest.write_bytes(b"".join(chunks))
        size_mb = dest.stat().st_size / 1024 / 1024
        print(f"OK ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"FAIL: {e}")

print("=" * 55)
print("  Downloading NYC Taxi + Olist E-commerce")
print("=" * 55)
for name, url in FILES.items():
    download(name, url)

# 验证
import pandas as pd
print("\n" + "=" * 55)
print("  Verification")
print("=" * 55)
for name in FILES:
    f = DATA / name
    if f.exists():
        try:
            if f.suffix == ".parquet":
                df = pd.read_parquet(f)
            else:
                df = pd.read_csv(f, nrows=5)
            size_mb = f.stat().st_size / 1024 / 1024
            print(f"  {name:45s} {size_mb:8.1f} MB  {len(df.columns):3d} cols")
        except Exception as e:
            print(f"  {name:45s} ERROR: {e}")
    else:
        print(f"  {name:45s} MISSING")
