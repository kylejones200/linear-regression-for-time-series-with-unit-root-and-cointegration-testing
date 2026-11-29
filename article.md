# Linear Regression for Time Series with Unit Root and Cointegration Testing

Time series data often break the assumptions of traditional linear regression. Non-stationarity is a common issue, where statistical properties change over time. This occurs when a series has a unit root, indicating random walk behavior. This tutorial explains how to check if linear regression is suitable for two time series by testing for unit roots and cointegration.

[Full code with examples in GitHub](https://github.com/kylejones200/linear-regression-for-time-series-with-unit-root-and-cointegration-testing)

**Unit Roots and When Linear Regression Fails**

A unit root means the time series is non-stationary. Its mean and variance change over time. This can lead to misleading regression results, where high R² values appear even when the variables are unrelated.

If neither time series has a unit root, both are stationary, and linear regression is appropriate. If one series has a unit root, linear regression is unreliable and should not be used. If both series have unit roots but are cointegrated, linear regression is valid because the residuals are stationary. If they are not cointegrated, linear regression will produce spurious results.

**Testing for Unit Roots**

Use the Augmented Dickey-Fuller (ADF) test to check for unit roots. The null hypothesis is that the series has a unit root and is non-stationary. If the p-value is above 0.05, the series is non-stationary. If it is below 0.05, the series is stationary.

**Cointegration and When to Use Linear Regression**

Cointegration occurs when two non-stationary series move together over time, maintaining a stable long-term relationship. In this case, linear regression can be used because the residuals of the model are stationary.

To test for cointegration, use the Engle-Granger two-step method. First, regress one series on the other to get residuals. Then, test these residuals for stationarity with the ADF test. If the residuals are stationary, the series are cointegrated.

**Practical Example with Python**

First, simulate time series data. Create one stationary series and two non-stationary series with unit roots:

```kotlin
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)
n = 200
t = np.arange(n)

y1 = np.cumsum(np.random.normal(size=n))
y2 = 0.5 * np.cumsum(np.random.normal(size=n)) + 10
y3 = np.sin(t / 10) + np.random.normal(scale=0.5, size=n)

data = pd.DataFrame({"y1": y1, "y2": y2, "y3": y3})
data.plot(subplots=True, figsize=(10, 8), title="Simulated Time Series")
plt.show()
```

Next, test each series for unit roots using the ADF test:

```python
from statsmodels.tsa.stattools import adfuller

def adf_test(series, name):
    result = adfuller(series)
    print(f"ADF Test for {name}:")
    print(f"Test Statistic: {result[0]:.4f}")
    print(f"P-Value: {result[1]:.4f}")
    if result[1] > 0.05:
        print(f"{name} has a unit root (non-stationary).\n")
    else:
        print(f"{name} is stationary.\n")

adf_test(data["y1"], "y1")
adf_test(data["y2"], "y2")
adf_test(data["y3"], "y3")
```

Then, test for cointegration between the two non-stationary series using the Engle-Granger method:

```python
from statsmodels.api import OLS
from statsmodels.tsa.stattools import coint

model = OLS(data["y1"], data["y2"]).fit()
residuals = model.resid
adf_test(residuals, "Residuals of y1 ~ y2")
coint_stat, p_value, critical_values = coint(data["y1"], data["y2"])
print("Engle-Granger Cointegration Test:")
print(f"Test Statistic: {coint_stat:.4f}")
print(f"P-Value: {p_value:.4f}")
print(f"Critical Values: {critical_values}")
if p_value < 0.05:
    print("y1 and y2 are cointegrated.\n")
else:
    print("y1 and y2 are not cointegrated.\n")
```

Finally, visualize the residuals to see if they are stationary:

```scss
plt.figure(figsize=(10, 6))
plt.plot(residuals, label="Residuals", color="blue")
plt.axhline(0, linestyle="--", color="red", label="Zero Line")
plt.title("Residuals of Linear Regression (y1 ~ y2)")
plt.xlabel("Time")
plt.ylabel("Residual Value")
plt.legend()
plt.grid()
plt.show()
```

**When to Use Linear Regression**

Use linear regression if both series are stationary or if they are non-stationary but cointegrated. If one series is non-stationary and the other is stationary, or if both are non-stationary and not cointegrated, do not use linear regression. The results will be misleading.

**Applications**

In stock market analysis, cointegration can test if stock prices move together, useful for pairs trading. In macroeconomic modeling, it can analyze relationships between GDP growth and interest rates. In energy markets, it helps study connections between oil prices and renewable energy stocks.

Always test for stationarity before using linear regression with time series data. If both series are non-stationary, check for cointegration. Proper testing avoids spurious results and ensures accurate, reliable models.

[Full code with examples in GitHub](https://github.com/kylejones200/linear-regression-for-time-series-with-unit-root-and-cointegration-testing)
