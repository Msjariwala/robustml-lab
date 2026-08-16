import numpy as np
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class FeaturePerturbationAttack:
    def __init__(self, epsilon: float = 0.1, random_seed: int = 42):
        self.epsilon = epsilon
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def generate(self, X: np.ndarray) -> np.ndarray:
        noise = np.random.uniform(-self.epsilon, self.epsilon, size=X.shape)
        return X + noise

class GaussianNoiseAttack:
    def __init__(self, std_dev: float = 0.1, random_seed: int = 42):
        self.std_dev = std_dev
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def generate(self, X: np.ndarray) -> np.ndarray:
        noise = np.random.normal(0, self.std_dev, size=X.shape)
        return X + noise

class FeatureScalingAttack:
    def __init__(self, scale_factor: float = 1.1, random_seed: int = 42):
        self.scale_factor = scale_factor
        self.random_seed = random_seed
        
    def generate(self, X: np.ndarray) -> np.ndarray:
        return X * self.scale_factor

class FGSMAttack:
    def __init__(self, epsilon: float = 0.1, model=None, criterion=None):
        self.epsilon = epsilon
        self.model = model
        self.criterion = criterion
        
    def generate(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.model is None or self.criterion is None:
            raise ValueError("FGSM requires a PyTorch model and a loss criterion.")
            
        import torch
        X_tensor = torch.FloatTensor(X).requires_grad_(True)
        y_tensor = torch.LongTensor(y)
        
        self.model.eval()
        outputs = self.model(X_tensor)
        loss = self.criterion(outputs, y_tensor)
        
        self.model.zero_grad()
        loss.backward()
        
        data_grad = X_tensor.grad.data
        sign_data_grad = data_grad.sign()
        
        X_adv = X_tensor + self.epsilon * sign_data_grad
        return X_adv.detach().numpy()

class PGDAttack:
    def __init__(self, epsilon: float = 0.1, alpha: float = 0.01, iterations: int = 10, model=None, criterion=None):
        self.epsilon = epsilon
        self.alpha = alpha
        self.iterations = iterations
        self.model = model
        self.criterion = criterion
        
    def generate(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.model is None or self.criterion is None:
            raise ValueError("PGD requires a PyTorch model and a loss criterion.")
            
        import torch
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.LongTensor(y)
        
        # Start with random perturbation in epsilon ball
        perturbation = torch.empty_like(X_tensor).uniform_(-self.epsilon, self.epsilon)
        X_adv = X_tensor + perturbation
        
        self.model.eval()
        
        for _ in range(self.iterations):
            X_adv.requires_grad_(True)
            outputs = self.model(X_adv)
            loss = self.criterion(outputs, y_tensor)
            
            self.model.zero_grad()
            loss.backward()
            
            with torch.no_grad():
                data_grad = X_adv.grad.data
                X_adv = X_adv + self.alpha * data_grad.sign()
                
                # Project back to L_inf epsilon ball around original X
                eta = torch.clamp(X_adv - X_tensor, min=-self.epsilon, max=self.epsilon)
                X_adv = X_tensor + eta
                
        return X_adv.detach().numpy()

def evaluate_attack(model, X_test, y_test, attack_generator, model_task):
    start_time = time.time()
    
    if isinstance(attack_generator, (FGSMAttack, PGDAttack)):
        X_adv = attack_generator.generate(X_test, y_test)
    else:
        X_adv = attack_generator.generate(X_test)
        
    generation_time = time.time() - start_time
    
    if model_task == "Deep Learning":
        import torch
        X_adv_t = torch.FloatTensor(X_adv)
        model.eval()
        with torch.no_grad():
            outputs = model(X_adv_t)
            _, y_pred = torch.max(outputs, 1)
        y_pred = y_pred.numpy()
    elif model_task in ["Classification"]:
        y_pred = model.predict(X_adv)
    else:
        labels = model.predict(X_adv) if hasattr(model, 'predict') else model.fit_predict(X_adv)
        y_pred = labels

    n_classes = len(set(y_test))
    avg_method = 'binary' if n_classes == 2 else 'weighted'
    
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, average=avg_method, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, average=avg_method, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, average=avg_method, zero_division=0)),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'generation_time': generation_time
    }
    
    return X_adv, y_pred, metrics
