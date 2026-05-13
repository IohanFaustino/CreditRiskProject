import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.preprocessing import OrdinalEncoder


def replace_null_values_with_a_value(
    df: pd.DataFrame, columns: list[str], value: object
) -> pd.DataFrame:
    """Fill nulls in the given columns with *value*."""
    for column in columns:
        df[column] = df[column].fillna(value)
    return df


def unique_values_each_column(df: pd.DataFrame) -> None:
    """Print the number of unique values per column."""
    for col in df.columns:
        print(col, ":", df[col].nunique())


def drop_columns(df: pd.DataFrame, columns_to_drop: list[str]) -> pd.DataFrame:
    """Drop the specified columns in-place and return the DataFrame."""
    for column in columns_to_drop:
        df.drop(column, axis=1, inplace=True)
    return df


def Feature_Distributions_Histogram(df: pd.DataFrame) -> None:
    """Plot an interactive histogram for each column (requires plotly)."""
    import plotly.express as px

    for c in df.columns:
        fig = px.histogram(df, x=c, hover_data=df.columns)
        fig.show()


def correlation_heatmap(train: pd.DataFrame) -> None:
    """Display a Spearman correlation heatmap (requires seaborn/matplotlib)."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    correlations = train.corr(method="spearman", numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(
        correlations,
        vmax=1.0,
        center=0,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        annot=True,
        cbar_kws={"shrink": 0.70},
        ax=ax,
    )
    plt.show()


def plot_pairwise_scatter(df: pd.DataFrame) -> None:
    """Plot pairwise scatter plots for numeric features (requires seaborn)."""
    import seaborn as sns

    features = df.select_dtypes(include="number").columns
    sns.pairplot(df[features])


def fix_skewness(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Apply log transform to features with |skew| > 3 (requires plotly)."""
    import plotly.express as px

    for f in features:
        sk = df[f].skew()
        print(f"Initial skewness in feature: {f} is: {sk}")
        if sk > 3 or sk < -3:
            log_values = df[f].map(lambda i: np.log(i) if i > 0 else 0)
            df[f] = log_values
            print(f"Final skewness in feature: {f} is: {log_values.skew()}")
            fig = px.histogram(log_values, x=f)
            fig.show()
    return df


def perform_ordinal_encoding(
    data: pd.DataFrame,
    ordinal_features: list[str],
    custom_mapping: list[list],
) -> pd.DataFrame:
    """Ordinal-encode *ordinal_features* using the provided *custom_mapping*."""
    encoder = OrdinalEncoder(categories=custom_mapping)
    data[ordinal_features] = encoder.fit_transform(data[ordinal_features])
    return data


def fix_imbalance_using_oversamping(
    dataframe: pd.DataFrame, target_column: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Resample the minority class with RandomOverSampler."""
    X = dataframe.drop(target_column, axis=1)
    y = dataframe[target_column]
    oversampler = RandomOverSampler(random_state=42)
    X, y = oversampler.fit_resample(X, y)
    return X, y
