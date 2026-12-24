"""Dự báo nhiệt độ hoặc điện tiêu thụ từ file CSV có hai cột: ds (thời gian) và y (giá trị).

python notebooks/du_bao.py                                    # nhiệt độ Hà Nội, 30 ngày tới
python notebooks/du_bao.py --loai dien --csv dien.csv         # điện, dữ liệu của bạn
"""
import argparse
import logging
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from prophet import Prophet
from prophet.diagnostics import cross_validation

ROOT = Path(__file__).resolve().parents[1]


def make_model(kind):
    if kind == "nhiet-do":
        # Thời tiết không theo thứ trong tuần; giữ xu hướng dài hạn thay đổi chậm.
        return Prophet(weekly_seasonality=False, changepoint_prior_scale=0.01)
    # Điện: thường tăng giảm theo tỉ lệ, theo thứ trong tuần và ngày lễ.
    m = Prophet(seasonality_mode="multiplicative")
    m.add_country_holidays("VN")
    return m


def seasonal_average(history, dates):
    """Mốc so sánh: trung bình các năm trước, trong khoảng +-7 ngày quanh cùng ngày trong năm."""
    doy = history.ds.dt.dayofyear.to_numpy()
    y = history.y.to_numpy()
    out = []
    for d in pd.DatetimeIndex(dates).dayofyear:
        gap = np.abs(doy - d)
        out.append(y[np.minimum(gap, 365 - gap) <= 7].mean())
    return np.array(out)


def backtest(m, df, horizon):
    span = df.ds.max() - df.ds.min()
    if span < pd.Timedelta(days=3 * 365) + horizon:
        print("Bỏ qua kiểm chứng: cần hơn 3 năm dữ liệu.")
        return
    last = df.ds.max() - horizon
    # 12 mốc cách nhau 61 ngày: trải đều các mùa trong 2 năm gần nhất.
    cutoffs = [last - pd.Timedelta(days=61 * i) for i in range(12)]
    cutoffs = sorted(c for c in cutoffs if c - df.ds.min() > pd.Timedelta(days=2 * 365))
    cv = cross_validation(m, horizon=horizon, cutoffs=cutoffs, disable_tqdm=True)
    base = np.concatenate([
        seasonal_average(df[df.ds <= c], g.ds) for c, g in cv.groupby("cutoff")
    ])
    truth = cv.sort_values(["cutoff", "ds"], kind="stable")
    inside = truth.y.between(truth.yhat_lower, truth.yhat_upper).mean()
    print(f"\nKiểm chứng trên {len(cutoffs)} giai đoạn quá khứ ({len(cv)} điểm):")
    print(f"  Prophet sai trung bình              {(truth.y - truth.yhat).abs().mean():.2f}")
    print(f"  Trung bình các năm trước sai        {np.abs(truth.y.to_numpy() - base).mean():.2f}")
    print(f"  Thực tế nằm trong khoảng 80%        {inside:.0%}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loai", choices=["nhiet-do", "dien"], default="nhiet-do")
    p.add_argument("--csv", type=Path)
    p.add_argument("--ngay", type=int, default=30, help="số ngày cần dự báo")
    p.add_argument("--out", type=Path, default=Path("ket_qua"))
    a = p.parse_args()
    if a.csv is None:
        if a.loai == "dien":
            p.error("dự báo điện cần --csv trỏ tới dữ liệu của bạn")
        a.csv = ROOT / "examples" / "hanoi_temperature.csv"

    df = pd.read_csv(a.csv)
    if not {"ds", "y"} <= set(df.columns):
        p.error(f"file cần có cột ds và y, hiện có: {list(df.columns)}")
    df = df[["ds", "y"]].assign(ds=pd.to_datetime(df.ds)).dropna().sort_values("ds")
    step = df.ds.diff().median()
    horizon = pd.Timedelta(days=a.ngay)

    m = make_model(a.loai).fit(df)
    fc = m.predict(m.make_future_dataframe(int(horizon / step), freq=step))
    if a.loai == "dien":
        cols = ["yhat", "yhat_lower", "yhat_upper"]
        fc[cols] = fc[cols].clip(lower=0)
    new = fc.loc[fc.ds > df.ds.max(), ["ds", "yhat", "yhat_lower", "yhat_upper"]]
    print(f"Dữ liệu: {len(df)} điểm, {df.ds.min()} đến {df.ds.max()}, mỗi {step}")
    print(new.round(1).to_string(index=False, max_rows=40))
    backtest(m, df, horizon)

    a.out.mkdir(parents=True, exist_ok=True)
    new.to_csv(a.out / f"{a.loai}.csv", index=False)
    fig = m.plot(fc, xlabel="Ngày", ylabel="°C" if a.loai == "nhiet-do" else "Điện tiêu thụ")
    fig.gca().set_xlim(df.ds.max() - pd.Timedelta(days=365), fc.ds.max())
    fig.savefig(a.out / f"{a.loai}.png", dpi=120)
    m.plot_components(fc).savefig(a.out / f"{a.loai}_thanh_phan.png", dpi=120)
    print(f"\nĐã lưu vào {a.out.resolve()}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    logging.getLogger("prophet").setLevel(logging.ERROR)
    main()
