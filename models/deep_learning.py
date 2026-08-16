import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class PyTorchMLP(nn.Module):
    def __init__(self, input_dim, hidden_layers, hidden_units, output_dim):
        super(PyTorchMLP, self).__init__()
        layers = []
        
        in_dim = input_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_units))
            layers.append(nn.ReLU())
            in_dim = hidden_units
            
        layers.append(nn.Linear(in_dim, output_dim))
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)

def train_and_evaluate_mlp(params: dict, X_train, X_test, y_train, y_test):
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test)
    
    dataset = TensorDataset(X_train_t, y_train_t)
    dataloader = DataLoader(dataset, batch_size=int(params.get('batch_size', 32)), shuffle=True)
    
    input_dim = X_train.shape[1]
    n_classes = len(set(y_train))
    
    model = PyTorchMLP(
        input_dim=input_dim,
        hidden_layers=int(params.get('hidden_layers', 1)),
        hidden_units=int(params.get('hidden_units', 64)),
        output_dim=n_classes
    )
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=float(params.get('learning_rate', 0.001)))
    
    epochs = int(params.get('epochs', 50))
    
    start_time = time.time()
    model.train()
    for epoch in range(epochs):
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
    train_time = time.time() - start_time
    
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_t)
        _, y_pred = torch.max(test_outputs, 1)
        
    y_pred_np = y_pred.numpy()
    
    avg_method = 'binary' if n_classes == 2 else 'weighted'
    
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred_np)),
        'precision': float(precision_score(y_test, y_pred_np, average=avg_method, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred_np, average=avg_method, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred_np, average=avg_method, zero_division=0)),
        'confusion_matrix': confusion_matrix(y_test, y_pred_np).tolist(),
        'training_time': train_time
    }
    
    return model, metrics
