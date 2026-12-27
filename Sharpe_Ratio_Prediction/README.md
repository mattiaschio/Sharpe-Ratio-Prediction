# Sharpe Ratio Prediction and Quantitative Portfolio Allocation for Swiss Investors

## Research question
Can machine learning forecast the future risk-adjusted performance of quantitative investment strategies and improve portfolio allocation for Swiss investors?

The project predicts future 12-month Sharpe Ratios and compares forecast-based portfolios with traditional benchmarks.

## Repository structure
- `Raw_Data/`: original AQR, Fama-French and USD/CHF data.
- `Processed_Data/`: cleaned data, features, predictions and portfolio results.
- `Code/`: notebooks for data preparation, EDA, feature engineering, modelling and portfolio optimization.
- `Code/helpers.py`: shared functions.

## Main findings
- The tuned Random Forest reduces test RMSE by 27.0% for future Sharpe and 25.5% for future returns versus historical baselines, although both test R² values are negative.
- Sharpe Forecast Optimization achieves the highest backtest Sharpe in both portfolios: 0.135 for A and 0.121 for B.
- Results cover eight annual rebalances and are therefore exploratory.

## Reproducing the analysis
Run from the repository root:

1. Create a Python environment (Python 3.10 or later).
2. Install dependencies: `pip install -r requirements.txt`.
3. Run the seven notebooks in the documented order, from `Code/01_Dataset/` to `Code/05_Portfolio_Optimization/`.

Raw data are included; no API key or external download is required. The complete workflow takes approximately **4 minutes**, depending on hardware.

## Data sources and limitations
Monthly data (January 1985–May 2026) come from:
- **AQR Capital Management**: BAB, QMJ and TSMOM factors ([data](https://www.aqr.com/Insights/Datasets)).
- **Kenneth French Data Library**: Value, Size and Momentum factors ([data](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)).
- **FRED**: USD/CHF exchange rate, series DEXSZUS ([data](https://fred.stlouisfed.org/series/DEXSZUS)).

These are research factor or excess-return series, not live fund returns. The CHF conversion assumes common USD exposure across strategies, including multi-asset momentum. Portfolios are long-only, fully invested and rebalanced annually; weights drift between rebalances. Baseline results exclude transaction costs.

Negative test R² values indicate limited predictive power despite lower RMSE than the historical baselines. Portfolio results should not be interpreted as evidence of persistent outperformance.

## Code attribution
ChatGPT (OpenAI) assisted with code generation, debugging and explanations of selected Python functions. Generated code was reviewed and adapted by the author, who is responsible for all analytical decisions and interpretations.