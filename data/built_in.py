import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine, load_iris

def load_builtin_dataset(name: str) -> pd.DataFrame:
    if name == "Breast Cancer Wisconsin":
        data = load_breast_cancer(as_frame=True)
        df = data.frame
        df = df.rename(columns={'target': 'outcome'})
        return df
    elif name == "Wine":
        data = load_wine(as_frame=True)
        df = data.frame
        df = df.rename(columns={'target': 'outcome'})
        return df
    elif name == "Iris":
        data = load_iris(as_frame=True)
        df = data.frame
        df = df.rename(columns={'target': 'outcome'})
        return df
    else:
        raise ValueError(f"Unknown dataset: {name}")

BUILTIN_DATASETS = ["Breast Cancer Wisconsin", "Wine", "Iris"]
