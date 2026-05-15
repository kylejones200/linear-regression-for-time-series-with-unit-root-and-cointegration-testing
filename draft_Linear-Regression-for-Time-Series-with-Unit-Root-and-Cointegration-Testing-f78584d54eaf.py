# Description: Short example for Linear Regression for Time Series with Unit Root and Cointegration Testing.


import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.api import OLS
from statsmodels.tsa.stattools import adfuller, coint

np.random.seed(42)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


n = 200
t = np.arange(n)

y1 = np.cumsum(np.random.normal(size=n))
y2 = 0.5 * np.cumsum(np.random.normal(size=n)) + 10
y3 = np.sin(t / 10) + np.random.normal(scale=0.5, size=n)

data = pd.DataFrame({"y1": y1, "y2": y2, "y3": y3})
data.plot(subplots=True, figsize=(10, 8), title="Simulated Time Series")
plt.show()


def adf_test(series, name):
    result = adfuller(series)
    logger.info(f"ADF Test for {name}:")
    logger.info(f"Test Statistic: {result[0]:.4f}")
    logger.info(f"P-Value: {result[1]:.4f}")
    if result[1] > 0.05:
        logger.info(f"{name} has a unit root (non-stationary).\n")
    else:
        logger.info(f"{name} is stationary.\n")



def main():
    adf_test(data["y1"], "y1")
    adf_test(data["y2"], "y2")
    adf_test(data["y3"], "y3")


    model = OLS(data["y1"], data["y2"]).fit()
    residuals = model.resid

    adf_test(residuals, "Residuals of y1 ~ y2")

    coint_stat, p_value, critical_values = coint(data["y1"], data["y2"])
    logger.info("Engle-Granger Cointegration Test:")
    logger.info(f"Test Statistic: {coint_stat:.4f}")
    logger.info(f"P-Value: {p_value:.4f}")
    logger.info(f"Critical Values: {critical_values}")
    if p_value < 0.05:
        logger.info("y1 and y2 are cointegrated.\n")
    else:
        logger.info("y1 and y2 are not cointegrated.\n")

    plt.figure(figsize=(10, 6))
    plt.plot(residuals, label="Residuals", color="blue")
    plt.axhline(0, linestyle="--", color="red", label="Zero Line")
    plt.title("Residuals of Linear Regression (y1 ~ y2)")
    plt.xlabel("Time")
    plt.ylabel("Residual Value")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
