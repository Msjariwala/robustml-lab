import numpy as np
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class InputSanitizationDefense:
    def __init__(self, clip_min: float = -3.0, clip_max: float = 3.0):
        self.clip_min = clip_min
        self.clip_max = clip_max
        
    def apply(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.clip_min, self.clip_max)

class RobustScalingDefense:
    def __init__(self):
        from sklearn.preprocessing import RobustScaler
        self.scaler = RobustScaler()
        self.is_fitted = False
        
    def fit(self, X: np.ndarray):
        self.scaler.fit(X)
        self.is_fitted = True
        
    def apply(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            self.fit(X)
        return self.scaler.transform(X)

class IsolationForestDefense:
    def __init__(self, contamination: float = 0.05, random_seed: int = 42):
        from sklearn.ensemble import IsolationForest
        self.detector = IsolationForest(contamination=contamination, random_state=random_seed)
        self.is_fitted = False
        
    def fit(self, X: np.ndarray):
        self.detector.fit(X)
        self.is_fitted = True
        
    def apply(self, X: np.ndarray, y: np.ndarray = None):
        if not self.is_fitted:
            self.fit(X)
        preds = self.detector.predict(X)
        mask = preds == 1
        X_clean = X[mask]
        if y is not None:
            y_clean = y[mask]
            return X_clean, y_clean, sum(preds == -1)
        return X_clean, sum(preds == -1)

class DuplicateDetectionDefense:
    def apply(self, X: np.ndarray, y: np.ndarray = None):
        import pandas as pd
        if y is not None:
            df = pd.DataFrame(X)
            df['target'] = y
            initial_len = len(df)
            df.drop_duplicates(inplace=True)
            dropped = initial_len - len(df)
            y_clean = df['target'].values
            df.drop('target', axis=1, inplace=True)
            X_clean = df.values
            return X_clean, y_clean, dropped
        else:
            df = pd.DataFrame(X)
            initial_len = len(df)
            df.drop_duplicates(inplace=True)
            dropped = initial_len - len(df)
            return df.values, dropped

def evaluate_defense(model, X_adv, y_test, defense, model_task):
    start_time = time.time()
    
    if isinstance(defense, (IsolationForestDefense, DuplicateDetectionDefense)):
        X_def, y_eval, dropped = defense.apply(X_adv, y_test)
        if len(X_def) == 0:
            raise ValueError("Defense dropped all samples!")
    else:
        X_def = defense.apply(X_adv)
        y_eval = y_test
        dropped = 0
        
    defense_time = time.time() - start_time
    
    if model_task == "Deep Learning":
        import torch
        X_def_t = torch.FloatTensor(X_def)
        model.eval()
        with torch.no_grad():
            outputs = model(X_def_t)
            _, y_pred = torch.max(outputs, 1)
        y_pred = y_pred.numpy()
    elif model_task in ["Classification"]:
        y_pred = model.predict(X_def)
    else:
        labels = model.predict(X_def) if hasattr(model, 'predict') else model.fit_predict(X_def)
        y_pred = labels

    n_classes = len(set(y_eval))
    avg_method = 'binary' if n_classes <= 2 else 'weighted'
    
    metrics = {
        'accuracy': float(accuracy_score(y_eval, y_pred)),
        'precision': float(precision_score(y_eval, y_pred, average=avg_method, zero_division=0)),
        'recall': float(recall_score(y_eval, y_pred, average=avg_method, zero_division=0)),
        'f1': float(f1_score(y_eval, y_pred, average=avg_method, zero_division=0)),
        'confusion_matrix': confusion_matrix(y_eval, y_pred).tolist(),
        'defense_time': defense_time,
        'samples_dropped': dropped
    }
    
    return X_def, y_pred, metrics

class KMeansSanitizationDefense:
    def __init__(self, n_clusters: int = 5, distance_threshold_percentile: float = 95.0, random_seed: int = 42):
        from sklearn.cluster import KMeans
        self.detector = KMeans(n_clusters=n_clusters, random_state=random_seed, n_init='auto')
        self.distance_threshold_percentile = distance_threshold_percentile
        
    def apply(self, X: np.ndarray, y: np.ndarray = None):
        distances = self.detector.fit_transform(X)
        min_distances = np.min(distances, axis=1)
        threshold = np.percentile(min_distances, self.distance_threshold_percentile)
        mask = min_distances <= threshold
        
        X_clean = X[mask]
        dropped = sum(~mask)
        if y is not None:
            return X_clean, y[mask], dropped
        return X_clean, dropped

class DBSCANSanitizationDefense:
    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        from sklearn.cluster import DBSCAN
        self.detector = DBSCAN(eps=eps, min_samples=min_samples)
        
    def apply(self, X: np.ndarray, y: np.ndarray = None):
        preds = self.detector.fit_predict(X)
        mask = preds != -1
        
        X_clean = X[mask]
        dropped = sum(~mask)
        if y is not None:
            return X_clean, y[mask], dropped
        return X_clean, dropped

def evaluate_poisoning_defense(X_train_p, y_train_p, X_test, y_test, defense, model_task, model_name, model_params):
    start_time = time.time()
    
    X_train_def, y_train_def, dropped = defense.apply(X_train_p, y_train_p)
    
    defense_time = time.time() - start_time
    
    if len(X_train_def) == 0:
        raise ValueError("Defense dropped all training samples!")
        
    if model_task == "Classification":
        from models.classifiers import get_classifier, train_and_evaluate_classifier
        p_model = get_classifier(model_name, model_params)
        trained_model, metrics = train_and_evaluate_classifier(p_model, X_train_def, X_test, y_train_def, y_test)
        y_pred = trained_model.predict(X_test)
    elif model_task == "Deep Learning":
        from models.deep_learning import train_and_evaluate_mlp
        trained_model, metrics = train_and_evaluate_mlp(model_params, X_train_def, X_test, y_train_def, y_test)
        import torch
        trained_model.eval()
        with torch.no_grad():
            outputs = trained_model(torch.FloatTensor(X_test))
            _, y_pred = torch.max(outputs, 1)
        y_pred = y_pred.numpy()
        
    metrics['defense_time'] = defense_time
    metrics['samples_dropped'] = dropped
    
    return X_train_def, y_pred, metrics, mask_if_needed(dropped, len(X_train_p), defense, X_train_p)

def mask_if_needed(dropped, total, defense, X):
    if hasattr(defense, 'detector'):
        if hasattr(defense.detector, 'labels_'):
            return defense.detector.labels_ != -1
        else:
            distances = defense.detector.transform(X)
            min_distances = np.min(distances, axis=1)
            threshold = np.percentile(min_distances, defense.distance_threshold_percentile)
            return min_distances <= threshold
    return np.ones(total, dtype=bool)

class NoiseAugmentationDefense:
    def __init__(self, noise_std: float = 0.1, augmentation_ratio: float = 1.0, random_seed: int = 42):
        self.noise_std = noise_std
        self.augmentation_ratio = augmentation_ratio
        np.random.seed(random_seed)
        
    def apply(self, X: np.ndarray, y: np.ndarray):
        num_to_augment = int(len(X) * self.augmentation_ratio)
        indices = np.random.choice(len(X), num_to_augment, replace=True)
        
        X_aug = X[indices]
        y_aug = y[indices]
        
        noise = np.random.normal(0, self.noise_std, size=X_aug.shape)
        X_aug = X_aug + noise
        
        X_def = np.vstack((X, X_aug))
        y_def = np.concatenate((y, y_aug))
        
        return X_def, y_def, 0 

class AdversarialTrainingDefense:
    def __init__(self, attack_name: str, attack_config: dict, model, criterion):
        self.attack_name = attack_name
        self.attack_config = attack_config
        self.model = model
        self.criterion = criterion
        
    def apply(self, X: np.ndarray, y: np.ndarray):
        from attacks.evasion import FGSMAttack, PGDAttack, FeaturePerturbationAttack, GaussianNoiseAttack, FeatureScalingAttack
        
        if self.attack_name == "FGSM":
            attacker = FGSMAttack(epsilon=self.attack_config.get('epsilon', 0.1), model=self.model, criterion=self.criterion)
            X_adv = attacker.generate(X, y)
        elif self.attack_name == "PGD":
            attacker = PGDAttack(
                epsilon=self.attack_config.get('epsilon', 0.1), 
                alpha=self.attack_config.get('alpha', 0.01),
                iterations=self.attack_config.get('iterations', 10),
                model=self.model, criterion=self.criterion
            )
            X_adv = attacker.generate(X, y)
        elif self.attack_name == "Feature Perturbation":
            attacker = FeaturePerturbationAttack(epsilon=self.attack_config.get('epsilon', 0.1))
            X_adv = attacker.generate(X)
        elif self.attack_name == "Gaussian Noise":
            attacker = GaussianNoiseAttack(std_dev=self.attack_config.get('std_dev', 0.1))
            X_adv = attacker.generate(X)
        elif self.attack_name == "Feature Scaling Manipulation":
            attacker = FeatureScalingAttack(scale_factor=self.attack_config.get('scale_factor', 1.5))
            X_adv = attacker.generate(X)
        else:
            raise ValueError(f"Adversarial training not directly mapped for {self.attack_name}")
            
        X_def = np.vstack((X, X_adv))
        y_def = np.concatenate((y, y))
        
        return X_def, y_def, 0

def evaluate_retraining_defense(X_train, y_train, X_adv, y_test, defense, model_task, model_name, model_params):
    start_time = time.time()
    
    X_train_def, y_train_def, _ = defense.apply(X_train, y_train)
    
    if model_task == "Classification":
        from models.classifiers import get_classifier, train_and_evaluate_classifier
        d_model = get_classifier(model_name, model_params)
        trained_model, metrics = train_and_evaluate_classifier(d_model, X_train_def, X_adv, y_train_def, y_test)
        y_pred = trained_model.predict(X_adv)
    elif model_task == "Deep Learning":
        from models.deep_learning import train_and_evaluate_mlp
        trained_model, metrics = train_and_evaluate_mlp(model_params, X_train_def, X_adv, y_train_def, y_test)
        import torch
        trained_model.eval()
        with torch.no_grad():
            outputs = trained_model(torch.FloatTensor(X_adv))
            _, y_pred = torch.max(outputs, 1)
        y_pred = y_pred.numpy()
        
    defense_time = time.time() - start_time
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    n_classes = len(set(y_test))
    avg_method = 'binary' if n_classes <= 2 else 'weighted'
    
    metrics['accuracy'] = float(accuracy_score(y_test, y_pred))
    metrics['precision'] = float(precision_score(y_test, y_pred, average=avg_method, zero_division=0))
    metrics['recall'] = float(recall_score(y_test, y_pred, average=avg_method, zero_division=0))
    metrics['f1'] = float(f1_score(y_test, y_pred, average=avg_method, zero_division=0))
    metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()
    
    metrics['defense_time'] = defense_time
    metrics['samples_dropped'] = 0
    
    return X_train_def, y_pred, metrics
