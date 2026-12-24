import pandas as pd
from prophet import Prophet

df = pd.read_csv("examples/example_wp_log_peyton_manning.csv")  # cần cột ds và y
m = Prophet()
m.fit(df)
forecast = m.predict(m.make_future_dataframe(periods=365))
print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail())
m.plot(forecast).savefig("forecast.png")