"""
DataInsight AI — 数据集下载 & 生成工具

运行方式:
    python scripts/fetch_datasets.py              # 下载远程数据集
    python scripts/fetch_datasets.py --generate    # 生成合成数据集
    python scripts/fetch_datasets.py --all         # 全部执行

所有数据存入 data/ 目录。
"""

import argparse
import io
import os
import zipfile
import sys
from pathlib import Path

import requests
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

HEADERS = {"User-Agent": "DataInsight-AI/1.0"}


def download(url: str, filename: str, timeout: int = 60) -> Path:
    """下载文件到 data/ 目录，支持 zip 自动解压"""
    dest = DATA_DIR / filename
    if dest.exists():
        print(f"  [SKIP] {filename} 已存在")
        return dest

    print(f"  [DOWNLOAD] {filename} ...")
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        dest.write_bytes(r.content)
        print(f"  [OK] {filename} ({len(r.content) / 1024:.0f} KB)")
        return dest
    except Exception as e:
        print(f"  [FAIL] {filename}: {e}")
        return None


def load_csv_from_url(url: str, filename: str, **kwargs) -> pd.DataFrame | None:
    """直接加载远程 CSV 为 DataFrame 并保存本地"""
    dest = DATA_DIR / filename
    if dest.exists():
        print(f"  [SKIP] {filename} 已存在")
        return pd.read_csv(dest, **kwargs)
    try:
        print(f"  [FETCH] {filename} ...")
        df = pd.read_csv(url, **kwargs)
        df.to_csv(dest, index=False)
        print(f"  [OK] {filename} ({len(df)} rows x {len(df.columns)} cols)")
        return df
    except Exception as e:
        print(f"  [FAIL] {filename}: {e}")
        return None


# ══════════════════════════════════════════════
#  一、UCI Machine Learning Repository
# ══════════════════════════════════════════════

def fetch_uci_adult():
    """Adult Income (Census) — 48842x15，分类/回归"""
    urls = [
        ("https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
         "uci_adult.csv"),
        ("https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
         "uci_adult_test.csv"),
    ]
    for url, name in urls:
        df = load_csv_from_url(
            url, name, header=None,
            names=["age","workclass","fnlwgt","education","education_num",
                   "marital_status","occupation","relationship","race","sex",
                   "capital_gain","capital_loss","hours_per_week","native_country","income"]
        )


def fetch_uci_wine():
    """Wine Quality — 4898x12 + 1599x12"""
    for color, name in [("white", "uci_winequality_white.csv"),
                         ("red", "uci_winequality_red.csv")]:
        url = f"https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-{color}.csv"
        load_csv_from_url(url, name, sep=";")


def fetch_uci_bike():
    """Bike Sharing — 17379x17"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip"
    dest = download(url, "uci_bike_sharing.zip")
    if dest and dest.exists():
        with zipfile.ZipFile(dest, "r") as z:
            for fname in z.namelist():
                if fname.endswith("-day.csv") or fname.endswith("-hour.csv"):
                    out_name = "uci_" + fname.split("/")[-1]
                    out_path = DATA_DIR / out_name
                    if not out_path.exists():
                        out_path.write_bytes(z.read(fname))
                        print(f"  [EXTRACT] {out_name}")


def fetch_uci_online_retail():
    """Online Retail — 541909x8，电商交易"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
    dest = DATA_DIR / "uci_online_retail.xlsx"
    if not dest.exists():
        try:
            print("  [FETCH] uci_online_retail.xlsx ...")
            r = requests.get(url, headers=HEADERS, timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            df = pd.read_excel(dest)
            print(f"  [OK] uci_online_retail.xlsx ({len(df)} rows x {len(df.columns)} cols)")
        except Exception as e:
            print(f"  [FAIL] uci_online_retail.xlsx: {e}")


# ══════════════════════════════════════════════
#  二、Kaggle 公开数据集 (kagglehub, 无需 API key)
#    pip install kagglehub
# ══════════════════════════════════════════════

def fetch_kaggle_datasets():
    """使用 kagglehub 下载热门数据集"""
    try:
        import kagglehub
    except ImportError:
        print("  [SKIP] kagglehub 未安装，请执行: pip install kagglehub")
        return

    datasets = {
        "imdb_top_1000": "harshitshankhdhar/imdb-dataset-of-top-1000-movies-and-tv-shows",
        "amazon_sales": "karkavelrajaj/amazon-sales-dataset",
        "world_population": "iamsouravbanerjee/world-population-dataset",
        "netflix_titles": "shivamb/netflix-shows",
        "spotify_top": "tomasmantero/spotify-dataset-19212020-160k-tracks",
    }

    for name, path in datasets.items():
        try:
            print(f"  [FETCH] Kaggle: {name} ...")
            kagglehub.dataset_download(path, path=str(DATA_DIR / f"kaggle_{name}"))
            print(f"  [OK] kaggle_{name}")
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")


# ══════════════════════════════════════════════
#  三、合成复杂数据集 (faker + numpy)
# ══════════════════════════════════════════════

def generate_ecommerce(n: int = 2000):
    """电商销售数据 — 含多维度、时间序列、促销标记"""
    path = DATA_DIR / "synth_ecommerce.csv"
    if path.exists():
        print(f"  [SKIP] synth_ecommerce.csv 已存在")
        return

    print(f"  [GEN] synth_ecommerce.csv ({n} rows) ...")
    rng = np.random.default_rng(42)

    dates = pd.date_range("2024-01-01", "2024-12-31", periods=n)
    categories = rng.choice(["电子产品","服装","食品","家居","运动","美妆","图书","母婴"], size=n,
                             p=[0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.05, 0.05])
    platforms = rng.choice(["天猫","京东","拼多多","抖音","线下","美团"], size=n)
    cities = rng.choice(["北京","上海","广州","深圳","杭州","成都","武汉","南京","西安","重庆"], size=n)

    df = pd.DataFrame({
        "order_id": [f"ORD{100000 + i}" for i in range(n)],
        "date": dates,
        "category": categories,
        "platform": platforms,
        "city": cities,
        "unit_price": np.round(rng.lognormal(mean=np.log(80), sigma=0.8, size=n), 2),
        "quantity": rng.poisson(lam=2, size=n) + 1,
        "is_promotion": rng.choice([0, 1], size=n, p=[0.65, 0.35]),
        "is_member": rng.choice([0, 1], size=n, p=[0.4, 0.6]),
        "rating": np.round(np.clip(rng.normal(loc=4.2, scale=0.6, size=n), 1, 5), 1),
    })
    df["revenue"] = np.round(df["unit_price"] * df["quantity"] * (0.8 if False else 1.0), 2)
    df.loc[df["is_promotion"] == 1, "revenue"] *= 0.8
    df["cost"] = np.round(df["unit_price"] * df["quantity"] * rng.uniform(0.4, 0.7, size=n), 2)
    df["profit"] = np.round(df["revenue"] - df["cost"], 2)
    df.to_csv(path, index=False)
    print(f"  [OK] synth_ecommerce.csv ({n} rows x {len(df.columns)} cols)")


def generate_user_analytics(n: int = 3000):
    """用户行为数据 — 含留存、分群特征"""
    path = DATA_DIR / "synth_user_analytics.csv"
    if path.exists():
        print(f"  [SKIP] synth_user_analytics.csv 已存在")
        return

    print(f"  [GEN] synth_user_analytics.csv ({n} rows) ...")
    rng = np.random.default_rng(42)

    register_date = pd.date_range("2024-01-01", "2024-11-30", periods=n)
    channels = rng.choice(["搜索引擎","社交媒体","付费广告","直接访问","邮件营销","推荐链接"], size=n)
    tiers = rng.choice(["免费","基础会员","高级会员","企业版"], size=n, p=[0.45, 0.30, 0.18, 0.07])

    df = pd.DataFrame({
        "user_id": [f"U{100000 + i}" for i in range(n)],
        "register_date": register_date,
        "channel": channels,
        "tier": tiers,
        "age_group": rng.choice(["18-24","25-34","35-44","45-54","55+"], size=n, p=[0.20,0.35,0.25,0.15,0.05]),
        "gender": rng.choice(["男","女"], size=n),
        "city_tier": rng.choice(["一线","新一线","二线","三线","四线及以下"], size=n, p=[0.20,0.25,0.30,0.15,0.10]),
        "session_count": rng.poisson(lam=12, size=n),
        "total_duration_min": np.round(rng.lognormal(mean=np.log(180), sigma=0.7, size=n), 0),
        "feature_click_count": rng.poisson(lam=25, size=n),
        "purchase_count": rng.poisson(lam=1.5, size=n),
        "total_spend": np.round(rng.lognormal(mean=np.log(200), sigma=1.2, size=n), 2),
        "days_retained": np.clip(rng.poisson(lam=30, size=n), 1, 365),
        "churned_30d": rng.choice([0, 1], size=n, p=[0.75, 0.25]),
    })

    df["arpu"] = np.round(
        np.where(df["purchase_count"] > 0,
                 df["total_spend"] / df["purchase_count"],
                 0), 2)
    df["engagement_score"] = np.round(
        np.clip(
            (df["session_count"] / 30 * 0.3 +
             df["total_duration_min"] / 600 * 0.3 +
             df["feature_click_count"] / 60 * 0.4) * 100,
            0, 100), 1)

    df.to_csv(path, index=False)
    print(f"  [OK] synth_user_analytics.csv ({n} rows x {len(df.columns)} cols)")


def generate_finance(n: int = 1500):
    """财务/股票数据 — 含多维度金融指标"""
    path = DATA_DIR / "synth_finance.csv"
    if path.exists():
        print(f"  [SKIP] synth_finance.csv 已存在")
        return

    print(f"  [GEN] synth_finance.csv ({n} rows) ...")
    rng = np.random.default_rng(42)

    dates = pd.date_range("2020-01-01", "2025-12-31", periods=n)
    sectors = rng.choice(["科技","金融","医疗","消费","能源","制造","房地产","通信"], size=n)
    companies = [f"{s}{i}" for s, i in zip(sectors, rng.integers(1, 50, size=n))]

    df = pd.DataFrame({
        "date": dates,
        "company": companies,
        "sector": sectors,
        "open_price": np.round(rng.lognormal(mean=np.log(100), sigma=0.8, size=n), 2),
        "high_price": np.round(rng.lognormal(mean=np.log(105), sigma=0.8, size=n), 2),
        "low_price": np.round(rng.lognormal(mean=np.log(95), sigma=0.8, size=n), 2),
        "close_price": np.round(rng.lognormal(mean=np.log(100), sigma=0.8, size=n), 2),
        "volume": rng.integers(10000, 50000000, size=n),
        "market_cap_b": np.round(rng.lognormal(mean=np.log(50), sigma=1.5, size=n), 1),
        "pe_ratio": np.round(np.clip(rng.normal(loc=20, scale=15, size=n), 2, 200), 1),
        "dividend_yield": np.round(np.clip(rng.normal(loc=2.0, scale=1.2, size=n), 0, 10), 2),
        "eps": np.round(rng.lognormal(mean=np.log(3), sigma=0.6, size=n), 2),
        "revenue_growth_pct": np.round(rng.normal(loc=8, scale=15, size=n), 1),
    })

    df["daily_return_pct"] = np.round((df["close_price"] - df["open_price"]) / df["open_price"] * 100, 2)
    df["volatility"] = np.round(np.abs(df["high_price"] - df["low_price"]) / df["open_price"] * 100, 2)
    df["is_dividend_stock"] = (df["dividend_yield"] > 1.5).astype(int)

    df.to_csv(path, index=False)
    print(f"  [OK] synth_finance.csv ({n} rows x {len(df.columns)} cols)")


def generate_hr(n: int = 1200):
    """人力资源数据 — 含薪资、绩效、离职"""
    path = DATA_DIR / "synth_hr.csv"
    if path.exists():
        print(f"  [SKIP] synth_hr.csv 已存在")
        return

    print(f"  [GEN] synth_hr.csv ({n} rows) ...")
    rng = np.random.default_rng(42)

    departments = rng.choice(["技术","产品","运营","市场","销售","财务","人事","法务"], size=n,
                              p=[0.30,0.15,0.15,0.12,0.10,0.08,0.05,0.05])
    levels = rng.choice(["P1","P2","P3","P4","P5","M1","M2","M3"], size=n,
                         p=[0.10,0.18,0.25,0.22,0.12,0.07,0.04,0.02])

    df = pd.DataFrame({
        "employee_id": [f"E{10000 + i}" for i in range(n)],
        "department": departments,
        "level": levels,
        "age": rng.integers(22, 55, size=n),
        "tenure_years": np.round(rng.lognormal(mean=np.log(4), sigma=0.7, size=n), 1),
        "education": rng.choice(["本科","硕士","博士","大专"], size=n, p=[0.45,0.30,0.08,0.17]),
        "salary_monthly": np.round(rng.lognormal(mean=np.log(18000), sigma=0.5, size=n), 0),
        "bonus_annual": np.round(rng.lognormal(mean=np.log(30000), sigma=0.8, size=n), 0),
        "performance_score": np.round(np.clip(rng.normal(loc=3.5, scale=0.9, size=n), 1, 5), 1),
        "overtime_hours_monthly": np.round(np.clip(rng.poisson(lam=20, size=n), 0, 120), 0),
        "training_hours": np.round(rng.poisson(lam=40, size=n), 0),
        "projects_completed": rng.poisson(lam=8, size=n),
        "satisfaction_score": np.round(np.clip(rng.normal(loc=3.7, scale=0.8, size=n), 1, 5), 1),
        "attrition": rng.choice([0, 1], size=n, p=[0.82, 0.18]),
    })

    df["total_compensation"] = np.round(
        df["salary_monthly"] * (12 + df["bonus_annual"] / df["salary_monthly"]), 0)
    df["cost_per_hour"] = np.round(
        df["total_compensation"] / (2080 + df["overtime_hours_monthly"] * 12), 2)

    df.to_csv(path, index=False)
    print(f"  [OK] synth_hr.csv ({n} rows x {len(df.columns)} cols)")


def generate_supply_chain(n: int = 1800):
    """供应链数据 — 含物流、库存、供应商"""
    path = DATA_DIR / "synth_supply_chain.csv"
    if path.exists():
        print(f"  [SKIP] synth_supply_chain.csv 已存在")
        return

    print(f"  [GEN] synth_supply_chain.csv ({n} rows) ...")
    rng = np.random.default_rng(42)

    dates = pd.date_range("2024-01-01", "2024-12-31", periods=n)
    regions = rng.choice(["华北","华东","华南","华中","西南","西北","东北"], size=n)
    product_types = rng.choice(["原材料","半成品","成品","包装材料"], size=n, p=[0.25,0.30,0.35,0.10])

    df = pd.DataFrame({
        "shipment_id": [f"SH{200000 + i}" for i in range(n)],
        "date": dates,
        "region": regions,
        "product_type": product_types,
        "supplier_id": [f"SUP{rng.integers(100, 200)}" for _ in range(n)],
        "warehouse_id": [f"WH{rng.integers(1, 20):02d}" for _ in range(n)],
        "quantity": rng.integers(10, 5000, size=n),
        "unit_cost": np.round(rng.lognormal(mean=np.log(50), sigma=0.8, size=n), 2),
        "lead_time_days": np.round(np.clip(rng.normal(loc=7, scale=3, size=n), 1, 30), 0),
        "actual_delivery_days": np.round(np.clip(rng.normal(loc=9, scale=4, size=n), 1, 35), 0),
        "defect_rate_pct": np.round(np.clip(rng.exponential(scale=1.5, size=n), 0, 10), 2),
        "transport_mode": rng.choice(["公路","铁路","海运","空运"], size=n, p=[0.45,0.25,0.20,0.10]),
        "inventory_level": rng.integers(0, 10000, size=n),
        "reorder_point": rng.integers(100, 3000, size=n),
    })

    df["total_cost"] = np.round(df["quantity"] * df["unit_cost"], 2)
    df["delivery_delay"] = np.round(df["actual_delivery_days"] - df["lead_time_days"], 0)
    df["is_on_time"] = (df["delivery_delay"] <= 0).astype(int)
    df["needs_restock"] = (df["inventory_level"] < df["reorder_point"]).astype(int)
    df["defect_cost"] = np.round(df["total_cost"] * df["defect_rate_pct"] / 100, 2)

    df.to_csv(path, index=False)
    print(f"  [OK] synth_supply_chain.csv ({n} rows x {len(df.columns)} cols)")


def generate_marketing(n: int = 2500):
    """营销活动数据 — 含多渠道、转化漏斗"""
    path = DATA_DIR / "synth_marketing.csv"
    if path.exists():
        print(f"  [SKIP] synth_marketing.csv 已存在")
        return

    print(f"  [GEN] synth_marketing.csv ({n} rows) ...")
    rng = np.random.default_rng(42)

    dates = pd.date_range("2024-01-01", "2024-12-31", periods=n)

    df = pd.DataFrame({
        "campaign_id": [f"C{rng.integers(1000, 2000)}" for _ in range(n)],
        "date": dates,
        "channel": rng.choice(["信息流","SEM","SEO","社交媒体","KOL","EDM","短信","线下活动","PR"], size=n,
                               p=[0.20,0.18,0.10,0.15,0.12,0.08,0.07,0.05,0.05]),
        "region": rng.choice(["华北","华东","华南","华中","西南","全国"], size=n),
        "target_audience": rng.choice(["18-24","25-34","35-44","45-54","55+","全年龄"], size=n),
        "budget": np.round(rng.lognormal(mean=np.log(50000), sigma=0.9, size=n), 0),
        "impressions": rng.integers(1000, 5000000, size=n),
        "clicks": rng.integers(50, 200000, size=n),
        "leads": rng.integers(5, 10000, size=n),
        "conversions": rng.integers(0, 2000, size=n),
        "campaign_type": rng.choice(["品牌推广","促销活动","新品发布","用户拉新","用户召回"], size=n),
        "creative_type": rng.choice(["图片","视频","文字","轮播","互动"], size=n, p=[0.35,0.25,0.20,0.12,0.08]),
    })

    df["ctr_pct"] = np.round(df["clicks"] / df["impressions"].replace(0, 1) * 100, 2)
    df["cvr_pct"] = np.round(df["conversions"] / df["clicks"].replace(0, 1) * 100, 2)
    df["cpc"] = np.round(
        np.where(df["clicks"] > 0, df["budget"] / df["clicks"], 0), 2)
    df["cpa"] = np.round(
        np.where(df["conversions"] > 0, df["budget"] / df["conversions"], 0), 2)
    df["roi"] = np.round(rng.uniform(0.5, 8.0, size=n), 2)

    df.to_csv(path, index=False)
    print(f"  [OK] synth_marketing.csv ({n} rows x {len(df.columns)} cols)")


# ══════════════════════════════════════════════
#  四、GitHub 公开数据集
# ══════════════════════════════════════════════

def fetch_github_open_datasets():
    """从 GitHub raw 直接抓知名数据集"""
    repos = {
        "airbnb_nyc": "https://raw.githubusercontent.com/nytimes/covid-19-data/master/us-counties-recent.csv",
    }
    for name, url in repos.items():
        load_csv_from_url(url, f"github_{name}.csv")


# ══════════════════════════════════════════════
#  三-b、NYC Taxi 大规模模拟数据
# ══════════════════════════════════════════════

def generate_nyc_taxi(n: int = 500000):
    """NYC Yellow Taxi 模拟 — 高保真字段、费用结构、支付行为"""
    path = DATA_DIR / "nyc_yellow_taxi.csv"
    if path.exists():
        print(f"  [SKIP] nyc_yellow_taxi.csv 已存在")
        return

    print(f"  [GEN] nyc_yellow_taxi.csv ({n:,} rows) ...")
    rng = np.random.default_rng(42)

    base = pd.Timestamp("2024-01-01")
    pickup_ts = base + pd.to_timedelta(rng.uniform(0, 31 * 86400, n), unit="s")
    pickup_ts = pd.to_datetime(np.sort(pickup_ts))

    pickup_hour = pickup_ts.hour
    pickup_dow = pickup_ts.dayofweek  # 0=Mon

    vendor_id = rng.choice([1, 2], n, p=[0.55, 0.45])
    passenger_count = rng.choice([1, 1, 1, 2, 3, 4, 5, 6], n,
                                  p=[0.15, 0.25, 0.18, 0.17, 0.10, 0.08, 0.05, 0.02])

    base_trip_distance = np.exp(rng.normal(loc=1.2, scale=0.7, size=n))
    base_trip_distance[base_trip_distance < 0.1] = 0.1
    base_trip_distance[base_trip_distance > 50] = 50

    dow_factor = np.ones(n)
    dow_factor[(pickup_dow >= 5)] = rng.uniform(0.7, 1.0, n)[(pickup_dow >= 5)]
    dow_factor[(pickup_dow < 5) & ((pickup_hour >= 7) & (pickup_hour <= 9))] = rng.uniform(0.6, 0.9, n)[(pickup_dow < 5) & ((pickup_hour >= 7) & (pickup_hour <= 9))]
    dow_factor[(pickup_dow < 5) & ((pickup_hour >= 17) & (pickup_hour <= 19))] = rng.uniform(0.7, 1.0, n)[(pickup_dow < 5) & ((pickup_hour >= 17) & (pickup_hour <= 19))]
    dow_factor[(pickup_dow >= 5) & ((pickup_hour >= 22) | (pickup_hour <= 2))] = rng.uniform(1.5, 3.5, n)[(pickup_dow >= 5) & ((pickup_hour >= 22) | (pickup_hour <= 2))]

    trip_distance = np.round(base_trip_distance * dow_factor, 2)
    trip_duration_sec = np.round(trip_distance / np.clip(rng.normal(loc=12, scale=3, size=n), 3, 25) * 3600 * 0.9, 0)
    trip_duration_sec = np.clip(trip_duration_sec, 60, 14400)

    fare_amount = np.round(trip_distance * 2.50 + 3.30 + rng.uniform(-2, 2, n), 2)
    fare_amount = np.clip(fare_amount, 4.0, 200)

    mta_tax = np.where(trip_distance > 0.5, 0.50, 0)
    improvement_surcharge = np.where(vendor_id == 1, 0.30, 0)
    tolls = np.where(rng.random(n) < 0.05, np.round(rng.uniform(2.5, 15.0), 2), 0)

    late_night = (pickup_hour >= 20) | (pickup_hour < 6)
    congestion = ((pickup_hour >= 7) & (pickup_hour <= 9)) | ((pickup_hour >= 16) & (pickup_hour <= 19))
    tip_pct = np.where(late_night & (pickup_dow >= 5),
                       rng.uniform(0.10, 0.30, n),
                       np.where(congestion,
                                rng.uniform(0.08, 0.22, n),
                                rng.uniform(0.05, 0.20, n)))

    payment_type = rng.choice([1, 1, 1, 2, 2, 3], n, p=[0.35, 0.25, 0.10, 0.12, 0.08, 0.10])

    tip_pct[payment_type == 3] = 0
    tip_pct[payment_type == 2] *= 1.2

    tip_amount = np.round(fare_amount * tip_pct, 2)
    total_amount = np.round(fare_amount + mta_tax + improvement_surcharge + tolls + tip_amount, 2)

    rate_code = rng.choice([1, 1, 2, 3, 4, 5, 6], n, p=[0.70, 0.10, 0.08, 0.05, 0.03, 0.02, 0.02])

    puloc = rng.integers(1, 266, n)
    doloc = np.where(rng.random(n) < 0.8, puloc + rng.integers(-20, 20, n), rng.integers(1, 266, n))
    doloc = np.clip(doloc, 1, 265)

    df = pd.DataFrame({
        "VendorID": vendor_id,
        "tpep_pickup_datetime": pickup_ts,
        "tpep_dropoff_datetime": pickup_ts + pd.to_timedelta(trip_duration_sec, unit="s"),
        "passenger_count": passenger_count,
        "trip_distance": trip_distance,
        "RatecodeID": rate_code,
        "store_and_fwd_flag": rng.choice(["N", "Y"], n, p=[0.98, 0.02]),
        "PULocationID": puloc,
        "DOLocationID": doloc,
        "payment_type": payment_type,
        "fare_amount": fare_amount,
        "extra": np.round(np.where(rng.random(n) < 0.1, rng.uniform(0.5, 3.0, n), 0), 2),
        "mta_tax": mta_tax,
        "tip_amount": tip_amount,
        "tolls_amount": tolls,
        "improvement_surcharge": improvement_surcharge,
        "total_amount": total_amount,
        "congestion_surcharge": np.where(np.isin(rate_code, [2, 4, 5, 6]), 0, 2.75),
        "Airport_fee": np.where(rng.random(n) < 0.03, 1.75, 0.0),
    })

    df["pickup_hour"] = pickup_hour
    df["pickup_dow"] = pickup_dow
    df["is_weekend"] = (pickup_dow >= 5).astype(int)
    df["time_of_day"] = pd.cut(pickup_hour, bins=[0, 6, 10, 16, 20, 24],
                                labels=["深夜","早高峰","上午","下午","晚高峰"], right=False)
    df["trip_duration_min"] = np.round(trip_duration_sec / 60, 1)

    df.to_csv(path, index=False)
    print(f"  [OK] nyc_yellow_taxi.csv ({n:,} rows x {len(df.columns)} cols)")


def generate_olist_ecommerce():
    """Olist 巴西电商模拟 — 9张关联表"""
    base = DATA_DIR / "olist"
    base.mkdir(exist_ok=True)

    all_exist = all((base / f"olist_{t}.csv").exists() for t in
                    ["orders","order_items","products","customers","sellers",
                     "order_payments","order_reviews","geolocation","product_translation"])
    if all_exist:
        print(f"  [SKIP] olist/*.csv 全部已存在")
        return

    rng = np.random.default_rng(42)
    n_orders = 100000
    n_customers = 50000
    n_products = 12000
    n_sellers = 1500

    order_dates = pd.date_range("2017-01-01", "2018-09-01", periods=n_orders)
    order_dates = pd.to_datetime(np.sort(order_dates))
    approved_dt = order_dates + pd.to_timedelta(rng.uniform(1, 72, n_orders) * 3600, unit="s")
    delivered_carrier = approved_dt + pd.to_timedelta(rng.uniform(12, 120, n_orders) * 3600, unit="s")
    delivered_dt = delivered_carrier + pd.to_timedelta(rng.uniform(1, 72, n_orders) * 3600, unit="s")

    order_status = rng.choice(["delivered","shipped","canceled","unavailable","invoiced",
                               "processing","approved","created"], n_orders,
                               p=[0.88, 0.02, 0.005, 0.005, 0.02, 0.02, 0.03, 0.02])

    orders = pd.DataFrame({
        "order_id": [f"e827ea{i:07x}" for i in range(n_orders)],
        "customer_id": [f"0c9b{rng.integers(1, n_customers+1):08x}" for _ in range(n_orders)],
        "order_status": order_status,
        "order_purchase_timestamp": order_dates,
        "order_approved_at": approved_dt,
        "order_delivered_carrier_date": delivered_carrier,
        "order_delivered_customer_date": delivered_dt,
        "order_estimated_delivery_date": order_dates + pd.to_timedelta(rng.uniform(7, 45, n_orders), unit="D"),
    })
    orders.to_csv(base / "olist_orders.csv", index=False)
    print(f"  [OK] olist_orders.csv ({len(orders):,} rows)")

    states = ["SP","RJ","MG","RS","PR","SC","BA","PE","CE","DF","GO","PA","AM","ES","MT","MA","PB","RN","AL","MS"]
    cities = [f"{s}_city_{i:02d}" for s in states for i in range(1, 6)]
    customers = pd.DataFrame({
        "customer_id": [f"0c9b{i:08x}" for i in range(1, n_customers + 1)],
        "customer_unique_id": [f"u{i:010x}" for i in range(1, n_customers + 1)],
        "customer_zip_code_prefix": rng.integers(10000, 99999, n_customers),
        "customer_city": rng.choice(cities, n_customers),
        "customer_state": [c.split("_")[0] for c in rng.choice(cities, n_customers)],
    })
    customers.to_csv(base / "olist_customers.csv", index=False)
    print(f"  [OK] olist_customers.csv ({len(customers):,} rows)")

    categories = {
        "beleza_saude": "美妆健康", "informatica_acessorios": "电脑配件",
        "moveis_decoracao": "家具装饰", "esporte_lazer": "运动休闲",
        "cama_mesa_banho": "床上用品", "relogios_presentes": "钟表礼品",
        "utilidades_domesticas": "家居用品", "brinquedos": "玩具",
        "telefonia": "电话", "papelaria": "文具",
        "ferramentas_jardim": "园艺工具", "automotivo": "汽车用品",
        "pet_shop": "宠物", "livros_tecnicos": "技术书籍",
        "cool_stuff": "潮物", "eletrodomesticos": "家电",
        "moda_esport": "运动时尚", "alimentos": "食品",
        "bebes": "母婴", "livros_interesse_geral": "一般书籍",
        "eletronicos": "电子产品", "moda_infanto_juvenil": "童装",
        "construcao_ferramentas": "建筑工具", "musica": "音乐",
        "artes": "艺术", "climatizacao": "空调",
        "malas_acessorios": "箱包配饰", "perfumaria": "香水",
        "instrumentos_musicais": "乐器", "fashion_bolsas_e_acessorios": "时尚包配",
    }
    cat_keys = list(categories.keys())
    cat_weights = np.array([6,5,5,4,4,3,3,3,3,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1])
    cat_weights = cat_weights / cat_weights.sum()

    products = pd.DataFrame({
        "product_id": [f"p{i:08x}" for i in range(1, n_products + 1)],
        "product_category_name": rng.choice(cat_keys, n_products, p=cat_weights),
        "product_name_lenght": rng.integers(20, 100, n_products),
        "product_description_lenght": rng.integers(200, 4000, n_products),
        "product_photos_qty": rng.poisson(lam=3, size=n_products) + 1,
        "product_weight_g": np.round(rng.lognormal(mean=np.log(1000), sigma=0.9, size=n_products), 0),
        "product_length_cm": np.round(rng.lognormal(mean=np.log(30), sigma=0.6, size=n_products), 1),
        "product_height_cm": np.round(rng.lognormal(mean=np.log(15), sigma=0.6, size=n_products), 1),
        "product_width_cm": np.round(rng.lognormal(mean=np.log(20), sigma=0.6, size=n_products), 1),
    })
    products.to_csv(base / "olist_products.csv", index=False)
    print(f"  [OK] olist_products.csv ({len(products):,} rows)")

    products_cn = pd.DataFrame({
        "product_category_name": cat_keys,
        "product_category_name_english": cat_keys,
    })
    products_cn.to_csv(base / "olist_product_translation.csv", index=False)

    sellers = pd.DataFrame({
        "seller_id": [f"s{i:010x}" for i in range(1, n_sellers + 1)],
        "seller_zip_code_prefix": rng.integers(10000, 99999, n_sellers),
        "seller_city": rng.choice(cities, n_sellers),
        "seller_state": [c.split("_")[0] for c in rng.choice(cities, n_sellers)],
    })
    sellers.to_csv(base / "olist_sellers.csv", index=False)
    print(f"  [OK] olist_sellers.csv ({len(sellers):,} rows)")

    n_items = int(n_orders * rng.uniform(1.2, 2.5))
    items = pd.DataFrame({
        "order_id": rng.choice(orders["order_id"], n_items),
        "order_item_id": None,
        "product_id": rng.choice(products["product_id"], n_items),
        "seller_id": rng.choice(sellers["seller_id"], n_items),
        "shipping_limit_date": None,
        "price": np.round(rng.lognormal(mean=np.log(120), sigma=0.8, size=n_items), 2),
        "freight_value": np.round(rng.lognormal(mean=np.log(25), sigma=0.7, size=n_items), 2),
    })
    items["order_item_id"] = items.groupby("order_id").cumcount() + 1
    items["shipping_limit_date"] = pd.to_datetime(
        items["order_id"].map(
            dict(zip(orders["order_id"],
                     orders["order_purchase_timestamp"] + pd.to_timedelta(rng.uniform(3, 20, n_orders), unit="D")))
        )
    )
    items.to_csv(base / "olist_order_items.csv", index=False)
    print(f"  [OK] olist_order_items.csv ({len(items):,} rows)")

    n_payments = int(n_orders * rng.uniform(1.0, 1.5))
    payments = pd.DataFrame({
        "order_id": rng.choice(orders["order_id"], n_payments),
        "payment_sequential": None,
        "payment_type": rng.choice(["credit_card","boleto","voucher","debit_card"], n_payments,
                                    p=[0.70, 0.15, 0.08, 0.07]),
        "payment_installments": rng.choice([1, 1, 1, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15], n_payments,
                                            p=[0.25, 0.15, 0.10, 0.05, 0.08, 0.08, 0.07, 0.05, 0.05, 0.04, 0.04, 0.03, 0.01]),
        "payment_value": None,
    })
    payments["payment_sequential"] = payments.groupby("order_id").cumcount() + 1
    payments["payment_value"] = np.round(
        payments["order_id"].map(items.groupby("order_id")["price"].sum().to_dict()).fillna(0)
        + rng.uniform(0, 20, n_payments), 2)
    payments["payment_value"] = np.clip(payments["payment_value"], 5, 10000)
    payments.to_csv(base / "olist_order_payments.csv", index=False)
    print(f"  [OK] olist_order_payments.csv ({len(payments):,} rows)")

    delivered_orders = orders[orders["order_status"] == "delivered"]["order_id"]
    n_reviews = len(delivered_orders)
    reviews = pd.DataFrame({
        "review_id": [f"r{i:010x}" for i in range(n_reviews)],
        "order_id": delivered_orders.values,
        "review_score": rng.choice([1, 2, 3, 4, 5], n_reviews, p=[0.08, 0.05, 0.10, 0.30, 0.47]),
        "review_comment_title": [f"Review title {i}" for i in range(n_reviews)],
        "review_comment_message": [f"Review message {i}" for i in range(n_reviews)],
        "review_creation_date": pd.to_datetime(
            delivered_orders.map(dict(zip(orders["order_id"], orders["order_delivered_customer_date"])))
            + pd.to_timedelta(rng.uniform(1, 30, n_reviews), unit="D")
        ),
        "review_answer_timestamp": None,
    })
    reviews["review_answer_timestamp"] = reviews["review_creation_date"] + pd.to_timedelta(rng.uniform(1, 7, n_reviews), unit="D")
    reviews.to_csv(base / "olist_order_reviews.csv", index=False)
    print(f"  [OK] olist_order_reviews.csv ({len(reviews):,} rows)")

    n_geo = 2000
    geolocation = pd.DataFrame({
        "geolocation_zip_code_prefix": rng.integers(10000, 99999, n_geo),
        "geolocation_lat": np.round(rng.uniform(-33, 5, n_geo), 6),
        "geolocation_lng": np.round(rng.uniform(-74, -34, n_geo), 6),
        "geolocation_city": rng.choice(cities, n_geo),
        "geolocation_state": [c.split("_")[0] for c in rng.choice(cities, n_geo)],
    })
    geolocation.to_csv(base / "olist_geolocation.csv", index=False)
    print(f"  [OK] olist_geolocation.csv ({len(geolocation):,} rows)")

    print(f"  [DONE] olist/ 9张关联表生成完毕")


# ══════════════════════════════════════════════
#  入口
# ══════════════════════════════════════════════

GENERATORS = {
    "ecommerce": generate_ecommerce,
    "user_analytics": generate_user_analytics,
    "finance": generate_finance,
    "hr": generate_hr,
    "supply_chain": generate_supply_chain,
    "marketing": generate_marketing,
    "nyc_taxi": generate_nyc_taxi,
    "olist": generate_olist_ecommerce,
}


UCI_FETCHERS = {
    "adult": fetch_uci_adult,
    "wine": fetch_uci_wine,
    "bike": fetch_uci_bike,
    "retail": fetch_uci_online_retail,
}

KAGGLE_FETCHERS = {
    "kaggle": fetch_kaggle_datasets,
}


def main():
    parser = argparse.ArgumentParser(description="DataInsight AI 数据集工具")
    parser.add_argument("--generate", action="store_true", help="生成合成数据集")
    parser.add_argument("--uci", action="store_true", help="下载 UCI 数据集")
    parser.add_argument("--kaggle", action="store_true", help="下载 Kaggle 数据集")
    parser.add_argument("--all", action="store_true", help="执行全部")
    args = parser.parse_args()

    do_all = args.all or (not args.generate and not args.uci and not args.kaggle)
    if do_all:
        args.generate = args.uci = args.kaggle = True

    print("=" * 55)
    print("  DataInsight AI — 数据集获取")
    print("=" * 55)
    print(f"  输出目录: {DATA_DIR}")
    print()

    if args.generate:
        print("[1/3] 生成合成数据集")
        print("-" * 40)
        for key, fn in GENERATORS.items():
            fn()
        print()

    if args.uci:
        print("[2/3] 下载 UCI 数据集")
        print("-" * 40)
        for key, fn in UCI_FETCHERS.items():
            fn()
        print()

    if args.kaggle:
        print("[3/3] 下载 Kaggle 数据集")
        print("-" * 40)
        fn = list(KAGGLE_FETCHERS.values())[0]
        fn()
        print()

    files = sorted(DATA_DIR.glob("*.csv")) + sorted(DATA_DIR.glob("*.xlsx"))
    print("=" * 55)
    print(f"  Done. {len(files)} 个数据集就绪:")
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        try:
            df = pd.read_csv(f, nrows=0) if f.suffix == ".csv" else pd.read_excel(f, nrows=0)
            ncols = len(df.columns)
        except Exception:
            ncols = "?"
        print(f"    {f.name:50s} {size_mb:6.1f} MB  {ncols} cols")


if __name__ == "__main__":
    main()
