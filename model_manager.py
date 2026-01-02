"""
联邦学习系统客户端模型管理模块
负责本地模型的创建、训练和更新
"""
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class PredictionLSTM(nn.Module):
    """预测LSTM模型"""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 128, batch_first=True, num_layers=2)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, output_dim)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        return self.fc(self.dropout(last_output))


class DecisionLSTM(nn.Module):
    """决策LSTM模型"""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 64, batch_first=True, num_layers=1)
        self.fc = nn.Linear(64, output_dim)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        return self.fc(last_output)


class ModelManager:
    """模型管理器，负责模型的创建、训练和权重管理"""
    
    def __init__(self, embedding_dim: int, num_prototypes: int):
        self.embedding_dim = embedding_dim
        self.num_prototypes = num_prototypes
        
        # 初始化预测模型列表（每个原型一个）
        self.prediction_models = [
            PredictionLSTM(embedding_dim, embedding_dim) 
            for _ in range(num_prototypes)
        ]
        
        # 初始化决策模型
        self.decision_model = DecisionLSTM(embedding_dim, num_prototypes)
    
    def train_local_model(self, 
                         model: nn.Module, 
                         train_data: Tuple[np.ndarray, np.ndarray], 
                         epochs: int = 10,
                         learning_rate: float = 0.001) -> Tuple[float, float]:
        """训练本地模型"""
        X, y = train_data
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        model.train()
        total_loss = 0.0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            total_loss += epoch_loss / len(dataloader)
        
        avg_loss = total_loss / epochs
        final_loss = epoch_loss / len(dataloader)
        
        return avg_loss, final_loss
    
    def get_model_weights(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """获取模型权重"""
        return model.state_dict()
    
    def set_model_weights(self, model: nn.Module, weights: Dict[str, torch.Tensor]):
        """设置模型权重"""
        model.load_state_dict(weights)
    
    def aggregate_weights(self, 
                         model: nn.Module, 
                         local_weights: List[Dict[str, torch.Tensor]], 
                         aggregation_weights: List[float]) -> Dict[str, torch.Tensor]:
        """聚合多个本地权重"""
        # 确保聚合权重总和为1
        total_weight = sum(aggregation_weights)
        normalized_weights = [w / total_weight for w in aggregation_weights]
        
        # 获取模型权重结构
        avg_weights = {}
        for key in local_weights[0].keys():
            avg_weights[key] = torch.zeros_like(local_weights[0][key])
            
            for i, weight in enumerate(local_weights):
                avg_weights[key] += normalized_weights[i] * weight[key]
        
        return avg_weights