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
- Results cover eight annual rebalances and should therefore be interpreted as exploratory.

## Reproducing the analysis
Run all commands from the repository root.

1. Create a Python environment (Python 3.10 or later).
2. Install dependencies: `pip install -r requirements.txt`.
3. Run the notebooks in this order:
   1. `Code/01_Dataset/01_build_dataset.ipynb`
   2. `Code/02_EDA/02_EDA.ipynb`
   3. `Code/03_Features/03_features.ipynb`
   4. `Code/04_Models/04_model_comparison.ipynb`
   5. `Code/04_Models/04.1_final_model_selection.ipynb`
   6. `Code/05_Portfolio_Optimization/05_portfolio_construction_and_benchmarks.ipynb`
   7. `Code/05_Portfolio_Optimization/05.1_portfolio_robustness_and_chf.ipynb`

The notebooks generate processed datasets, model results, portfolio analyses and figures. Raw data are included; no API key or external download is required. The complete workflow takes approximately **4 minutes**, depending on hardware. No additional computing resources beyond a standard Python environment are required.

## Data sources and limitations
Monthly data (January 1985–May 2026) come from:
- **AQR Capital Management**: BAB, QMJ and TSMOM factors ([data](https://www.aqr.com/Insights/Datasets)).
- **Kenneth French Data Library**: Value, Size and Momentum factors ([data](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)).
- **FRED**: USD/CHF exchange rate, series DEXSZUS ([data](https://fred.stlouisfed.org/series/DEXSZUS)).

These are research factor or excess-return series, not live fund returns. The CHF conversion assumes common USD exposure across strategies, including multi-asset momentum. Portfolios are long-only, fully invested and rebalanced annually, with weights drifting between rebalances. Baseline results exclude transaction costs.

Negative test R² values indicate limited predictive power despite lower RMSE than the historical baselines. Portfolio results should not be interpreted as evidence of persistent outperformance.

## Code attribution
ChatGPT (OpenAI) assisted with code generation, debugging, refactoring shared functions and explaining selected Python code. Generated code was reviewed and adapted by the author, who is responsible for all analytical decisions and interpretations.
