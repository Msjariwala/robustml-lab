import time
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score

def get_clustering_model(model_name: str, params: dict):
    if model_name == "K-Means":
        return KMeans(n_clusters=int(params.get('n_clusters', 8)), max_iter=int(params.get('max_iter', 300)), random_state=42)
    elif model_name == "DBSCAN":
        return DBSCAN(eps=params.get('eps', 0.5), min_samples=int(params.get('min_samples', 5)))
    else:
        raise ValueError(f"Unknown clustering model: {model_name}")

def train_and_evaluate_clustering(model, X_train, X_test, y_train, y_test):
    start_time = time.time()
    
    if isinstance(model, KMeans):
        model.fit(X_train)
        train_time = time.time() - start_time
        labels_test = model.predict(X_test)
        
        try:
            sil_score = silhouette_score(X_test, labels_test)
        except ValueError:
            sil_score = 0.0
            
        ari_score = adjusted_rand_score(y_test, labels_test)
        
    elif isinstance(model, DBSCAN):
        labels_train = model.fit_predict(X_train)
        train_time = time.time() - start_time
        
        try:
            sil_score = silhouette_score(X_train, labels_train)
        except ValueError:
            sil_score = 0.0
            
        ari_score = adjusted_rand_score(y_train, labels_train)
        
    else:
        raise ValueError("Unsupported model.")

    metrics = {
        'silhouette_score': float(sil_score),
        'adjusted_rand_index': float(ari_score),
        'training_time': train_time
    }
    
    return model, metrics
