# Linear Regression for Time Series with Unit Root and Cointegration Testing Time series data often break the assumptions of traditional linear
regression. Non-stationarity is a common issue, where statistical...

### Linear Regression for Time Series with Unit Root and Cointegration Testing
Time series data often break the assumptions of traditional linear
regression. Non-stationarity is a common issue, where statistical
properties change over time. This occurs when a series has a unit root,
indicating random walk behavior. This chapter explains how to check if
linear regression is suitable for two time series by testing for unit
roots and cointegration.

Unit Roots and When Linear Regression Fails

A unit root means the time series is non-stationary. Its mean and
variance change over time. This can lead to misleading regression
results, where high R² values appear even when the variables are
unrelated.

If neither time series has a unit root, both are stationary, and linear
regression is appropriate. If one series has a unit root, linear
regression is unreliable and should not be used. If both series have
unit roots but are cointegrated, linear regression is valid because the
residuals are stationary. If they are not cointegrated, linear
regression will produce spurious results.

Testing for Unit Roots

Use the Augmented Dickey-Fuller (ADF) test to check for unit roots. The
null hypothesis is that the series has a unit root and is
non-stationary. If the p-value is above 0.05, the series is
non-stationary. If it is below 0.05, the series is stationary.

Cointegration and When to Use Linear Regression

Cointegration occurs when two non-stationary series move together over
time, maintaining a stable long-term relationship. In this case, linear
regression can be used because the residuals of the model are
stationary.

To test for cointegration, use the Engle-Granger two-step method. First,
regress one series on the other to get residuals. Then, test these
residuals for stationarity with the ADF test. If the residuals are
stationary, the series are cointegrated.

Practical Example with Python

First, simulate time series data. Create one stationary series and two
non-stationary series with unit roots:





Next, test each series for unit roots using the ADF test:




Then, test for cointegration between the two non-stationary series using
the Engle-Granger method:





Finally, visualize the residuals to see if they are stationary:


When to Use Linear Regression

Use linear regression if both series are stationary or if they are
non-stationary but cointegrated. If one series is non-stationary and the
other is stationary, or if both are non-stationary and not cointegrated,
do not use linear regression. The results will be misleading.

Applications

In stock market analysis, cointegration can test if stock prices move
together, useful for pairs trading. In macroeconomic modeling, it can
analyze relationships between GDP growth and interest rates. In energy
markets, it helps study connections between oil prices and renewable
energy stocks.

Key Takeaways

Always test for stationarity before using linear regression with time
series data. If both series are non-stationary, check for cointegration.
Proper testing avoids spurious results and ensures accurate, reliable
models.
::::::::[View original.](https://medium.com/p/f78584d54eaf)
