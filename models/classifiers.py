import time
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def get_classifier(model_name: str, params: dict):
    if model_name == "Logistic Regression":
        return LogisticRegression(C=params.get('C', 1.0), max_iter=int(params.get('max_iter', 100)), random_state=42)
    elif model_name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=params.get('max_depth', None), 
                                      min_samples_split=int(params.get('min_samples_split', 2)), 
                                      random_state=42)
    elif model_name == "Random Forest":
        return RandomForestClassifier(n_estimators=int(params.get('n_estimators', 100)),
                                      max_depth=params.get('max_depth', None),
                                      min_samples_split=int(params.get('min_samples_split', 2)),
                                      random_state=42)
    elif model_name == "SVM":
        return SVC(C=params.get('C', 1.0), kernel=params.get('kernel', 'rbf'), gamma=params.get('gamma', 'scale'), random_state=42)
    else:
        raise ValueError(f"Unknown classifier: {model_name}")

def train_and_evaluate_classifier(model, X_train, X_test, y_train, y_test):
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    y_pred = model.predict(X_test)
    
    n_classes = len(set(y_test))
    avg_method = 'binary' if n_classes == 2 else 'weighted'
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average=avg_method, zero_division=0),
        'recall': recall_score(y_test, y_pred, average=avg_method, zero_division=0),
        'f1': f1_score(y_test, y_pred, average=avg_method, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'training_time': train_time
    }
    
    return model, metrics
