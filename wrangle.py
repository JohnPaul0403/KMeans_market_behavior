import pandas as pd

def wrangle(file_path, top_features):

    # Load the dataset
    df = pd.read_csv(file_path, parse_dates=['Date'], index_col='Date')

    # Select only the top features
    df_top_features = df[top_features]

    # Handle missing values by forward filling
    df_top_features = df_top_features.ffill().bfill()

    return df_top_features