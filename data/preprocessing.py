import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

class DataPreprocessor:
    def __init__(self, 
                 test_size: float = 0.2, 
                 random_state: int = 42,
                 scaling_method: str = "StandardScaler",
                 imputation_method: str = "Median Imputation"):
        self.test_size = test_size
        self.random_state = random_state
        self.scaling_method = scaling_method
        self.imputation_method = imputation_method
        self.pipeline = None
        self.label_encoder = None
        self.feature_names = []
        
    def fit_transform(self, df: pd.DataFrame, target_col: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # 1. Train-test split (stratified if classification)
        # Attempt stratify, fallback to random if target is continuous or too few samples per class
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state
            )
            
        # 2. Encode labels
        self.label_encoder = LabelEncoder()
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        # 3. Identify column types
        numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
        self.feature_names = numeric_features + categorical_features
        
        # 4. Build pipeline for numeric features
        imputer_strategy = 'median' if self.imputation_method == 'Median Imputation' else 'mean'
        if self.imputation_method == 'Constant (0)':
            imputer = SimpleImputer(strategy='constant', fill_value=0)
        else:
            imputer = SimpleImputer(strategy=imputer_strategy)
            
        if self.scaling_method == 'StandardScaler':
            scaler = StandardScaler()
        elif self.scaling_method == 'MinMaxScaler':
            scaler = MinMaxScaler()
        elif self.scaling_method == 'RobustScaler':
            scaler = RobustScaler()
        else:
            scaler = 'passthrough'
            
        numeric_transformer = Pipeline(steps=[
            ('imputer', imputer),
            ('scaler', scaler)
        ])
        
        from sklearn.preprocessing import OrdinalEncoder
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
            
        self.pipeline = preprocessor
        
        # 5. Fit and transform
        X_train_processed = self.pipeline.fit_transform(X_train)
        X_test_processed = self.pipeline.transform(X_test)
        
        return X_train_processed, X_test_processed, y_train_encoded, y_test_encoded
