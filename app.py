"""Web demo dự báo chuỗi thời gian bằng Prophet.

Chạy từ thư mục gốc của dự án:
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""
import csv
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from prophet import Prophet

logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

DU_LIEU = Path(__file__).resolve().parent / "examples"
XANH, XAM = "#257de0", "#666666"
THU = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
SO_DONG_TOI_THIEU, SO_DONG_TOI_DA = 30, 50_000
BUOC_NHAY_DIEN = pd.Timestamp("2014-01-01")

DIEN, HA_NOI, TAI_LEN = "Điện tiêu thụ ở Đức", "Nhiệt độ Hà Nội", "Tải lên file CSV"


# ---------- Dữ liệu ----------

@st.cache_data
def doc_du_lieu_mau(ten):
    if ten == DIEN:
        df = pd.read_csv(DU_LIEU / "opsd_germany_daily.csv")
        df = df.rename(columns={"Date": "ds", "Consumption": "y"})
    else:
        df = pd.read_csv(DU_LIEU / "hanoi_temperature.csv")
    return df[["ds", "y"]].assign(ds=pd.to_datetime(df["ds"]))


def doc_ngay(cot):
    """Đọc cột ngày. Ưu tiên YYYY-MM-DD, nếu không được thì hiểu là ngày/tháng/năm."""
    cot = cot.astype(str).str.strip()
    ngay = pd.to_datetime(cot, format="ISO8601", errors="coerce", utc=True)
    if ngay.isna().mean() > 0.5:
        ngay = pd.to_datetime(cot, format="mixed", dayfirst=True, errors="coerce", utc=True)
    return ngay.dt.tz_localize(None)


def lam_sach(bang, cot_ngay, cot_gia_tri):
    """Trả về (dữ liệu sạch, danh sách ghi chú về những gì đã bỏ hoặc gộp)."""
    df = pd.DataFrame({
        "ds": doc_ngay(bang[cot_ngay]),
        "y": pd.to_numeric(bang[cot_gia_tri], errors="coerce").replace([np.inf, -np.inf], np.nan),
    })
    ghi_chu = []
    hong = int(df.isna().any(axis=1).sum())
    if hong:
        ghi_chu.append(f"Đã bỏ {hong} dòng có ngày hoặc giá trị không đọc được.")
    df = df.dropna()
    trung = int(df["ds"].duplicated().sum())
    if trung:
        ghi_chu.append(f"Có {trung} dòng trùng thời điểm, đã lấy trung bình.")
    return df.groupby("ds", as_index=False)["y"].mean(), ghi_chu


def tan_suat(ds):
    """Đoán khoảng cách giữa hai điểm dữ liệu liên tiếp. Trả về (freq của pandas, tên đơn vị)."""
    buoc = ds.diff().median()
    freq = pd.infer_freq(ds)
    if pd.Timedelta(days=28) <= buoc <= pd.Timedelta(days=31):
        return freq or "MS", "tháng"
    if buoc == pd.Timedelta(days=1):
        return "D", "ngày"
    return freq or buoc, "kỳ"


def ngay_tuong_lai(ds, so_ky, freq):
    cuoi = ds.max()
    ngay = pd.date_range(cuoi, periods=so_ky + 2, freq=freq)
    return ngay[ngay > cuoi][:so_ky]


# ---------- Mô hình ----------

def ngay_sat_le():
    """Những ngày quanh Giáng sinh và năm mới, giống notebook du_bao_dien_duc.ipynb."""
    dong = []
    for nam in range(2006, 2020):
        dong += [("dem_giang_sinh", f"{nam}-12-24"), ("giao_thua", f"{nam}-12-31")]
        dong += [("giua_giang_sinh_va_nam_moi", f"{nam}-12-{d}") for d in range(27, 31)]
        dong += [("dau_nam", f"{nam}-01-0{d}") for d in range(2, 6)]
    bang = pd.DataFrame(dong, columns=["holiday", "ds"])
    return bang.assign(ds=pd.to_datetime(bang["ds"]))


def du_bao(lich_su, ngay, bo, tuy_chon, do_rong=0.8):
    """Khớp mô hình trên lich_su, trả về dự báo cho các ngày trong ngay."""
    lich_su, can_du_bao = lich_su.copy(), pd.DataFrame({"ds": pd.to_datetime(np.asarray(ngay))})
    if bo == DIEN:
        # Cấu hình được chọn bằng kiểm định chéo trong notebook
        m = Prophet(holidays=ngay_sat_le(), changepoint_prior_scale=0.001, interval_width=do_rong)
        m.add_country_holidays("DE")
        m.add_regressor("sau_2014", standardize=False)
        for bang in (lich_su, can_du_bao):
            bang["sau_2014"] = (bang["ds"] >= BUOC_NHAY_DIEN).astype(float)
    elif bo == HA_NOI:
        # Thời tiết không theo thứ trong tuần; xu hướng dài hạn thay đổi chậm
        m = Prophet(weekly_seasonality=False, changepoint_prior_scale=0.01, interval_width=do_rong)
    else:
        m = Prophet(seasonality_mode=tuy_chon["kieu_mua_vu"], interval_width=do_rong)
        if tuy_chon["ngay_le"]:
            m.add_country_holidays(tuy_chon["ngay_le"])
    np.random.seed(0)  # để khoảng dự báo không đổi giữa các lần chạy
    return m.fit(lich_su).predict(can_du_bao)


@st.cache_data(show_spinner="Đang huấn luyện mô hình…", max_entries=20)
def du_bao_ca_lich_su(df, bo, tuy_chon, so_ky, freq, do_rong):
    ngay = df["ds"].tolist() + list(ngay_tuong_lai(df["ds"], so_ky, freq))
    return du_bao(df, ngay, bo, tuy_chon, do_rong)


# ---------- Kiểm chứng ----------

def doan_don_gian(lich_su, ngay, bo):
    """Mốc so sánh, chỉ dùng dữ liệu trong lich_su."""
    ngay = pd.DatetimeIndex(ngay)
    y = lich_su["y"].to_numpy()
    if bo == HA_NOI:
        # Trung bình các năm trước, trong khoảng ±7 ngày quanh cùng ngày trong năm
        trong_nam = lich_su["ds"].dt.day_of_year.to_numpy()
        cach = np.abs(trong_nam[None, :] - ngay.day_of_year.to_numpy()[:, None])
        gan = np.minimum(cach, 365 - cach) <= 7
        return (gan * y).sum(axis=1) / gan.sum(axis=1)
    # Giá trị 52 tuần trước (cùng thứ trong tuần), lùi thêm nếu ngày đó chưa có trong lịch sử
    lui = pd.Timedelta(days=364)
    so_lan = np.maximum(np.ceil((ngay - lich_su["ds"].max()) / lui), 1)
    vi_tri = pd.DatetimeIndex(lich_su["ds"]).get_indexer(ngay - so_lan * lui, method="nearest")
    return y[vi_tri]


@st.cache_data(show_spinner="Đang kiểm chứng trên dữ liệu quá khứ…", max_entries=20)
def kiem_chung(df, bo, tuy_chon, so_ky, so_lan=6):
    """Giả vờ đứng ở nhiều thời điểm trong quá khứ rồi dự báo so_ky điểm tiếp theo."""
    dau = df["ds"].min() + pd.Timedelta(days=2 * 365)
    ket_qua = []
    for i in range(so_lan):
        # Các mốc cách nhau khoảng 2 tháng để trải đều các mùa
        han = df["ds"].max() - pd.Timedelta(days=61 * i)
        doan = df[df["ds"] <= han]
        lich_su, thuc_te = doan.iloc[:-so_ky], doan.iloc[-so_ky:]
        if len(lich_su) < SO_DONG_TOI_THIEU or lich_su["ds"].max() < dau:
            break
        fc = du_bao(lich_su, thuc_te["ds"], bo, tuy_chon)
        ket_qua.append(pd.DataFrame({
            "Mốc dự báo": lich_su["ds"].max(), "ds": thuc_te["ds"].to_numpy(), "y": thuc_te["y"].to_numpy(),
            "prophet": fc["yhat"].to_numpy(), "don_gian": doan_don_gian(lich_su, thuc_te["ds"], bo),
            "trong_khoang": thuc_te["y"].between(
                fc["yhat_lower"].set_axis(thuc_te.index), fc["yhat_upper"].set_axis(thuc_te.index)).to_numpy(),
        }))
    return pd.concat(ket_qua, ignore_index=True) if ket_qua else None


# ---------- Biểu đồ ----------

def dinh_dang(fig, don_vi, cao=420):
    fig.update_layout(
        height=cao, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified", separators=",.",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), yaxis_title=don_vi)
    return fig


def ve_du_bao(df, fc, don_vi, do_rong):
    cuoi = df["ds"].max()
    moi = fc[fc["ds"] > cuoi]
    fig = go.Figure()
    fig.add_scatter(x=moi["ds"], y=moi["yhat_upper"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(
        x=moi["ds"], y=moi["yhat_lower"], line=dict(width=0), fill="tonexty", fillcolor="rgba(37,125,224,0.15)",
        name=f"Khoảng dự báo {do_rong:.0%}", customdata=moi["yhat_upper"],
        hovertemplate="%{y:,.1f} – %{customdata:,.1f}")
    fig.add_scatter(x=df["ds"], y=df["y"], line=dict(color=XAM, width=1.5), name="Thực tế", hovertemplate="%{y:,.1f}")
    fig.add_scatter(x=moi["ds"], y=moi["yhat"], line=dict(color=XANH, width=2), name="Dự báo", hovertemplate="%{y:,.1f}")
    # Mặc định phóng vào đoạn cuối; bấm đúp vào biểu đồ để xem toàn bộ
    dai = max((moi["ds"].max() - cuoi) * 3, pd.Timedelta(days=90))
    tu = max(cuoi - dai, df["ds"].min())
    thay = pd.concat([df.loc[df["ds"] >= tu, "y"], moi["yhat_lower"], moi["yhat_upper"]])
    le = (thay.max() - thay.min()) * 0.05
    fig.update_xaxes(range=[tu, moi["ds"].max()], tickformat="%d/%m\n%Y", hoverformat="%d/%m/%Y")
    fig.update_yaxes(range=[thay.min() - le, thay.max() + le])
    return dinh_dang(fig, don_vi)


def ve_duong(x, y, don_vi, dang_x=None):
    fig = go.Figure(go.Scatter(x=x, y=y, line=dict(color=XANH, width=2), hovertemplate="%{y:,.1f}<extra></extra>"))
    fig.update_xaxes(tickformat=dang_x, hoverformat=dang_x)
    return dinh_dang(fig, don_vi, cao=280)


# ---------- Giao diện ----------

def so(x, le=1):
    """Viết số kiểu Việt Nam: 1.234,5"""
    return f"{x:,.{le}f}".translate(str.maketrans(",.", ".,"))


def chon_du_lieu():
    """Thanh bên: trả về (tên bộ dữ liệu, dữ liệu, đơn vị, tùy chọn mô hình)."""
    bo = st.sidebar.radio("Dữ liệu", [DIEN, HA_NOI, TAI_LEN])
    if bo != TAI_LEN:
        return bo, doc_du_lieu_mau(bo), "GWh/ngày" if bo == DIEN else "°C", {}

    tep = st.sidebar.file_uploader("File CSV có một cột ngày và một cột số", type="csv")
    if tep is None:
        st.info("Tải lên một file CSV ở thanh bên trái để bắt đầu. Ví dụ nội dung file:")
        st.code("ds,y\n2024-01-01,120\n2024-01-02,135\n2024-01-03,128", language=None)
        st.stop()
    try:
        bang = pd.read_csv(tep, sep=None, engine="python", encoding="utf-8-sig")
    except (ValueError, csv.Error):  # gồm cả file rỗng và sai bảng mã
        st.error("Không đọc được file này. Hãy kiểm tra đây là file CSV, lưu dạng UTF-8 và không rỗng.")
        st.stop()
    cot = list(bang.columns)
    if len(cot) < 2:
        st.error("File cần ít nhất hai cột: một cột ngày và một cột giá trị.")
        st.stop()
    cot_ngay = st.sidebar.selectbox("Cột ngày", cot, index=cot.index("ds") if "ds" in cot else 0)
    con_lai = [c for c in cot if c != cot_ngay]
    cot_y = st.sidebar.selectbox("Cột giá trị", con_lai, index=con_lai.index("y") if "y" in con_lai else 0)
    kieu = st.sidebar.selectbox(
        "Kiểu mùa vụ", ["additive", "multiplicative"],
        format_func={"additive": "Cộng (biên độ không đổi)", "multiplicative": "Nhân (biên độ tăng theo xu hướng)"}.get)
    le = st.sidebar.selectbox(
        "Ngày lễ", [None, "VN", "US", "DE"],
        format_func={None: "Không dùng", "VN": "Việt Nam", "US": "Mỹ", "DE": "Đức"}.get)

    df, ghi_chu = lam_sach(bang, cot_ngay, cot_y)
    for dong in ghi_chu:
        st.warning(dong)
    if not SO_DONG_TOI_THIEU <= len(df) <= SO_DONG_TOI_DA:
        st.error(f"Cần từ {SO_DONG_TOI_THIEU} đến {so(SO_DONG_TOI_DA, 0)} dòng hợp lệ, file này có {so(len(df), 0)}. "
                 "Hãy kiểm tra lại cột ngày và cột giá trị đã chọn.")
        st.stop()
    return bo, df, str(cot_y), {"kieu_mua_vu": kieu, "ngay_le": le}


def tab_du_bao(df, fc, don_vi, do_rong):
    moi = fc[fc["ds"] > df["ds"].max()]
    cot = st.columns(3)
    cot[0].metric(f"Trung bình dự báo ({don_vi})", so(moi["yhat"].mean()))
    for o, ten, i in [(cot[1], "Cao nhất", moi["yhat"].idxmax()), (cot[2], "Thấp nhất", moi["yhat"].idxmin())]:
        o.metric(f"{ten} ({moi.loc[i, 'ds']:%d/%m/%Y})", so(moi.loc[i, "yhat"]))
    st.plotly_chart(ve_du_bao(df, fc, don_vi, do_rong), width="stretch")
    st.caption("Kéo chuột để phóng to, bấm đúp để xem toàn bộ dữ liệu.")

    bang = moi[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    st.download_button("Tải dự báo (CSV)", bang.to_csv(index=False).encode("utf-8-sig"), "du_bao.csv", "text/csv")
    with st.expander("Xem bảng số liệu"):
        st.dataframe(
            bang.rename(columns={"ds": "Thời gian", "yhat": "Dự báo", "yhat_lower": "Cận dưới", "yhat_upper": "Cận trên"}).round(1),
            hide_index=True, width="stretch")


def tab_thanh_phan(fc, don_vi):
    kieu_nhan = "multiplicative_terms" in fc and fc["multiplicative_terms"].abs().max() > 0
    he_so, dv = (100, "% so với xu hướng") if kieu_nhan else (1, f"{don_vi} so với xu hướng")

    st.subheader("Xu hướng")
    xu_huong = fc["trend"] + (fc["sau_2014"] if "sau_2014" in fc else 0)
    st.plotly_chart(ve_duong(fc["ds"], xu_huong, don_vi), width="stretch")
    if "sau_2014" in fc:
        st.caption("Bước nhảy đầu năm 2014 có trong dữ liệu gốc và được khai báo riêng cho mô hình.")
    if "yearly" in fc:
        st.subheader("Theo thời điểm trong năm")
        nam = fc.groupby(fc["ds"].dt.day_of_year)["yearly"].mean() * he_so
        ngay = pd.Timestamp("2023-12-31") + pd.to_timedelta(nam.index, unit="D")
        st.plotly_chart(ve_duong(ngay, nam, dv, "%d/%m"), width="stretch")
    if "weekly" in fc:
        st.subheader("Theo thứ trong tuần")
        tuan = fc.groupby(fc["ds"].dt.dayofweek)["weekly"].mean() * he_so
        fig = go.Figure(go.Bar(
            x=[THU[i] for i in tuan.index], y=tuan, marker_color=XANH, width=0.5,
            text=[so(v) for v in tuan], textposition="outside", cliponaxis=False,
            hovertemplate="%{y:,.1f}<extra></extra>"))
        st.plotly_chart(dinh_dang(fig, dv, cao=300), width="stretch")
    if not {"weekly", "yearly"} & set(fc.columns):
        st.info("Dữ liệu chưa đủ dài để tách được mùa vụ.")


def tab_do_chinh_xac(df, bo, tuy_chon, so_ky, don_vi, ten_ky):
    kq = kiem_chung(df, bo, tuy_chon, so_ky)
    if kq is None:
        st.info("Cần hơn 2 năm dữ liệu trước giai đoạn kiểm chứng. Hãy giảm số kỳ dự báo hoặc dùng dữ liệu dài hơn.")
        return
    sai_p, sai_d = (kq["prophet"] - kq["y"]).abs(), (kq["don_gian"] - kq["y"]).abs()
    so_moc = kq["Mốc dự báo"].nunique()
    st.write(f"Mô hình được thử tại **{so_moc} thời điểm trong quá khứ**. Mỗi lần, nó chỉ thấy dữ liệu trước "
             f"thời điểm đó và phải dự báo {so_ky} {ten_ky} tiếp theo.")
    cot = st.columns(3)
    cot[0].metric(f"Prophet sai trung bình ({don_vi})", so(sai_p.mean()))
    cot[1].metric(f"Đoán đơn giản sai trung bình ({don_vi})", so(sai_d.mean()))
    cot[2].metric("Thực tế nằm trong khoảng 80%", f"{kq['trong_khoang'].mean():.0%}")

    hon = (1 - sai_p.mean() / sai_d.mean()) * 100 if sai_d.mean() else 0
    if hon > 0:
        st.success(f"Trên các giai đoạn này, Prophet sai ít hơn cách đoán đơn giản {so(hon, 0)}%.")
    else:
        st.warning("Trên các giai đoạn này, Prophet **không** tốt hơn cách đoán đơn giản. Nên thận trọng khi dùng dự báo.")
    st.caption("Đoán đơn giản: " + ("trung bình nhiệt độ các năm trước quanh cùng ngày trong năm."
                                    if bo == HA_NOI else "lấy giá trị của 52 tuần trước."))
    theo_moc = pd.DataFrame({"Mốc dự báo": kq["Mốc dự báo"].dt.strftime("%d/%m/%Y"), "Prophet": sai_p, "Đoán đơn giản": sai_d})
    st.dataframe(theo_moc.groupby("Mốc dự báo", sort=False).mean().round(2), width="stretch")


def main():
    st.set_page_config(page_title="Dự báo bằng Prophet", page_icon="📈", layout="wide")
    st.title("Dự báo chuỗi thời gian bằng Prophet")

    bo, df, don_vi, tuy_chon = chon_du_lieu()
    freq, ten_ky = tan_suat(df["ds"])
    toi_da = min(365, len(df) // 2)
    so_ky = st.sidebar.slider(f"Số {ten_ky} cần dự báo", 7, toi_da, min(12 if ten_ky == "tháng" else 30, toi_da), key=f"so_ky_{bo}_{ten_ky}")
    do_rong = st.sidebar.select_slider("Khoảng dự báo", [0.5, 0.8, 0.9, 0.95], 0.8, format_func="{:.0%}".format)

    st.write(f"**{bo}**: {so(len(df), 0)} điểm dữ liệu, từ {df['ds'].min():%d/%m/%Y} đến {df['ds'].max():%d/%m/%Y}. "
             f"Dự báo {so_ky} {ten_ky} tiếp theo.")
    try:
        fc = du_bao_ca_lich_su(df, bo, tuy_chon, so_ky, freq, do_rong)
    except (ValueError, RuntimeError) as loi:
        st.error(f"Không huấn luyện được mô hình với dữ liệu này: {loi}")
        st.stop()

    t1, t2, t3 = st.tabs(["Dự báo", "Thành phần", "Độ chính xác"])
    with t1:
        tab_du_bao(df, fc, don_vi, do_rong)
    with t2:
        tab_thanh_phan(fc, don_vi)
    with t3:
        tab_do_chinh_xac(df, bo, tuy_chon, so_ky, don_vi, ten_ky)


if __name__ == "__main__":
    main()
