import pandas as pd
import numpy as np

class DatasetValidator:
    def __init__(self, df: pd.DataFrame, target_col: str):
        self.df = df
        self.target_col = target_col
        self.errors = []
        self.warnings = []
        self.health_report = {}
        
    def validate(self) -> bool:
        df = self.df
        target = self.target_col
        
        self.health_report = {
            "Rows": len(df),
            "Features (incl target)": len(df.columns),
            "Target Column": target,
        }

        # 1. Target existence
        if target not in df.columns:
            self.errors.append(f"Target column '{target}' not found in dataset.")
            return False
            
        # 2. Row count
        if len(df) < 100:
            self.errors.append(f"Dataset too small ({len(df)} rows). Minimum is 100.")
        elif len(df) > 100000:
            self.errors.append(f"Dataset too large ({len(df)} rows). Maximum is 100,000.")
            
        # 3. Column count (excluding target)
        n_features = len(df.columns) - 1
        if n_features < 2:
            self.errors.append(f"Too few features ({n_features}). Minimum is 2.")
        elif n_features > 100:
            self.errors.append(f"Too many features ({n_features}). Maximum is 100.")
            
        # 4. Target cardinality and classification task
        if df[target].dtype == 'object' or str(df[target].dtype) == 'category':
            num_classes = df[target].nunique()
        else:
            num_classes = df[target].nunique()
            
        if num_classes < 2:
            self.errors.append("Target has less than 2 classes. This must be a classification task.")
        elif num_classes > 10:
            self.errors.append(f"Target has {num_classes} classes. Maximum supported is 10.")
            
        self.health_report["Classes"] = num_classes
        self.health_report["Class Distribution"] = df[target].value_counts().to_dict()
        
        # 5. Class imbalance warning
        class_counts = df[target].value_counts()
        min_class = class_counts.min()
        max_class = class_counts.max()
        if min_class > 0 and (max_class / min_class > 10):
            self.warnings.append("Severe class imbalance detected (>10:1 ratio).")
            
        # 6. Missing values
        missing_count = int(df.isnull().sum().sum())
        self.health_report["Missing Values"] = missing_count
        if missing_count > 0:
            self.warnings.append(f"Dataset contains {missing_count} missing values.")
            
        # 7. Duplicate rows
        duplicate_count = int(df.duplicated().sum())
        self.health_report["Duplicate Rows"] = duplicate_count
        if duplicate_count > 0:
            self.warnings.append(f"Dataset contains {duplicate_count} duplicate rows.")
            
        # 8. Numerical feature compatibility & unsupported data types
        features_df = df.drop(columns=[target])
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = features_df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        self.health_report["Numerical Features"] = len(numeric_cols)
        self.health_report["Non-Numerical/Ignored Features"] = non_numeric_cols
        
        if len(numeric_cols) == 0:
            self.errors.append("Dataset must contain at least one numerical feature for adversarial experiments.")
        
        if len(non_numeric_cols) > 0:
            self.warnings.append(f"Dataset contains non-numerical features which will be ignored or require encoding: {', '.join(non_numeric_cols)}")
            
        # 9. Infinite values
        if len(numeric_cols) > 0:
            inf_count = int(np.isinf(features_df[numeric_cols]).sum().sum())
            if inf_count > 0:
                self.errors.append(f"Dataset contains {inf_count} infinite values.")
                
        # 10. Empty columns & Constant columns
        empty_cols = [col for col in features_df.columns if features_df[col].isnull().all()]
        if empty_cols:
            self.errors.append(f"Dataset contains empty columns: {', '.join(empty_cols)}")
            
        constant_cols = [col for col in features_df.columns if features_df[col].nunique() <= 1]
        if constant_cols:
            self.warnings.append(f"Dataset contains constant columns (no variance): {', '.join(constant_cols)}")

        return len(self.errors) == 0
