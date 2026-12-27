"""Shared project utilities and portfolio functions.

Code assistance: ChatGPT (OpenAI) assisted with drafting and refactoring selected
utility and portfolio functions; the project author reviewed and remains responsible.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor


def find_project_root(required_paths=("Processed_Data/cleaned_strategy_returns.csv",)):
    """Find the repository root by checking for required relative paths."""
    current = Path.cwd().resolve()
    for candidate in (current, *current.parents):
        if all((candidate / item).exists() for item in required_paths):
            return candidate
    expected = ", ".join(required_paths)
    raise FileNotFoundError(f"Project root not found. Expected: {expected}")


def build_future_return_targets(returns_df, features_df, strategies):
    """Build compounded 12-month forward-return targets for each strategy."""
    rows = []
    for strategy in strategies:
        returns = returns_df[strategy]
        target = (
            (1 + returns.shift(-1))
            .rolling(12, min_periods=12)
            .apply(np.prod, raw=True)
            .shift(-11) - 1
        )
        rows.append(pd.DataFrame({
            "Date": returns_df["Date"],
            "Strategy": strategy,
            "Future_Return_12M": target,
        }))
    target_df = pd.concat(rows, ignore_index=True)
    return (
        features_df.drop(columns=["Future_Sharpe_12M"], errors="ignore")
        .merge(target_df, on=["Date", "Strategy"], validate="one_to_one")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .sort_values(["Date", "Strategy"])
        .reset_index(drop=True)
    )


def make_return_model(numeric_features, random_state=42):
    """Create the tuned random-forest pipeline for future-return prediction."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, ["Strategy"]),
    ])
    forest = RandomForestRegressor(
        n_estimators=300,
        max_features=0.7,
        min_samples_leaf=10,
        max_depth=5,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline([("prep", preprocessing), ("rf", forest)])


def forecast_returns(
    rebalance_date, model_data, features_df, strategies,
    input_columns, numeric_features, random_state=42,
):
    """Fit only on matured targets and forecast each strategy's next-year return."""
    cutoff = rebalance_date - pd.DateOffset(months=12)
    train = model_data[model_data["Date"] <= cutoff]
    current = (
        features_df[features_df["Date"] == rebalance_date]
        .set_index("Strategy")
        .reindex(strategies)
        .reset_index()
    )
    if train["Date"].nunique() < 60 or current[input_columns].isna().any().any():
        raise ValueError(f"Insufficient training/current features at {rebalance_date}")
    model = make_return_model(numeric_features, random_state)
    model.fit(train[input_columns], train["Future_Return_12M"])
    predictions = model.predict(current[input_columns])
    return pd.Series(predictions, index=strategies), model


def get_rebalance_dates(returns_df, features_df, start=pd.Timestamp("2017-12-31")):
    """Return annual rebalance dates for which a full forward target is available."""
    last_possible = returns_df["Date"].iloc[-13]
    dates = sorted(features_df.loc[
        (features_df["Date"] >= start) & (features_df["Date"] <= last_possible),
        "Date",
    ].unique())
    return [pd.Timestamp(date) for date in dates if pd.Timestamp(date).month == start.month]


def optimize_sharpe(mu, cov, cap=0.40):
    """Long-only, fully invested maximum-Sharpe allocation with a weight cap."""
    n = len(mu)
    if n * cap < 1 - 1e-10:
        raise ValueError("Maximum weight is infeasible for this number of strategies")
    initial = np.repeat(1 / n, n)

    def objective(weights):
        volatility = np.sqrt(max(float(weights @ cov @ weights), 1e-12))
        return -float(weights @ mu) / volatility

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0, cap)] * n,
        constraints=[{"type": "eq", "fun": lambda weights: weights.sum() - 1}],
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def simulate_monthly_path(
    monthly_returns, target_weights, rebalance_at_start=True, cost_bps=0
):
    """Apply target weights once, allowing holdings to drift between rebalances."""
    weights = np.asarray(target_weights, dtype=float).copy()
    values = []
    turnover = 0.0
    for row_index, row in enumerate(np.asarray(monthly_returns)):
        if row_index == 0 and rebalance_at_start:
            pass
        portfolio_return = float(weights @ row)
        values.append(portfolio_return)
        denominator = 1 + portfolio_return
        if denominator <= 0:
            raise ValueError("Portfolio wealth became non-positive")
        weights = weights * (1 + row) / denominator
    return np.asarray(values), weights, turnover
