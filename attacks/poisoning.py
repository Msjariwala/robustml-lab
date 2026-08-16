import numpy as np

class LabelFlippingPoisoner:
    def __init__(self, poison_rate: float, source_class: int, target_class: int, random_seed: int = 42):
        self.poison_rate = poison_rate
        self.source_class = source_class
        self.target_class = target_class
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def poison(self, X_train: np.ndarray, y_train: np.ndarray):
        y_poisoned = np.copy(y_train)
        source_indices = np.where(y_train == self.source_class)[0]
        
        if len(source_indices) == 0:
            return X_train, y_poisoned, 0
            
        num_to_poison = int(self.poison_rate * len(source_indices))
        
        if num_to_poison > 0:
            indices_to_poison = np.random.choice(source_indices, num_to_poison, replace=False)
            y_poisoned[indices_to_poison] = self.target_class
            
        return X_train, y_poisoned, num_to_poison

class FeaturePoisoner:
    def __init__(self, poison_rate: float, noise_multiplier: float = 2.0, random_seed: int = 42):
        self.poison_rate = poison_rate
        self.noise_multiplier = noise_multiplier
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def poison(self, X_train: np.ndarray, y_train: np.ndarray):
        X_poisoned = np.copy(X_train)
        num_to_poison = int(self.poison_rate * len(X_train))
        
        if num_to_poison > 0:
            indices_to_poison = np.random.choice(len(X_train), num_to_poison, replace=False)
            std_devs = np.std(X_train, axis=0)
            noise = np.random.normal(0, std_devs * self.noise_multiplier, size=(num_to_poison, X_train.shape[1]))
            X_poisoned[indices_to_poison] += noise
            
        return X_poisoned, y_train, num_to_poison

class DuplicatePoisoner:
    def __init__(self, poison_rate: float, target_class: int, random_seed: int = 42):
        self.poison_rate = poison_rate
        self.target_class = target_class
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def poison(self, X_train: np.ndarray, y_train: np.ndarray):
        target_indices = np.where(y_train == self.target_class)[0]
        if len(target_indices) == 0:
            return X_train, y_train, 0
            
        num_to_duplicate = int(self.poison_rate * len(X_train))
        
        if num_to_duplicate > 0:
            indices_to_duplicate = np.random.choice(target_indices, num_to_duplicate, replace=True)
            X_duplicates = X_train[indices_to_duplicate]
            y_duplicates = y_train[indices_to_duplicate]
            
            X_poisoned = np.vstack((X_train, X_duplicates))
            y_poisoned = np.concatenate((y_train, y_duplicates))
        else:
            X_poisoned = X_train
            y_poisoned = y_train
            
        return X_poisoned, y_poisoned, num_to_duplicate

class OutlierInjectionPoisoner:
    def __init__(self, poison_rate: float, target_class: int, extreme_value: float = 10.0, random_seed: int = 42):
        self.poison_rate = poison_rate
        self.target_class = target_class
        self.extreme_value = extreme_value
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def poison(self, X_train: np.ndarray, y_train: np.ndarray):
        num_to_inject = int(self.poison_rate * len(X_train))
        
        if num_to_inject > 0:
            X_outliers = np.full((num_to_inject, X_train.shape[1]), self.extreme_value)
            y_outliers = np.full(num_to_inject, self.target_class)
            
            X_poisoned = np.vstack((X_train, X_outliers))
            y_poisoned = np.concatenate((y_train, y_outliers))
        else:
            X_poisoned = X_train
            y_poisoned = y_train
            
        return X_poisoned, y_poisoned, num_to_inject
