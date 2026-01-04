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

# 从本地副本导入模型
from federal_common.model.base_models import PredictionLSTM, DecisionLSTM


class ModelManager:
    """模型管理器，负责模型的创建、训练和权重管理"""
    
    def __init__(self, embedding_dim: int, num_prototypes: int, output_dim: int = None, 
                 prediction_hidden_dim: int = 128, decision_hidden_dim: int = 128,
                 prediction_num_layers: int = 2, decision_num_layers: int = 1):
        self.embedding_dim = embedding_dim
        self.num_prototypes = num_prototypes
        # 使用默认的输出维度（通常是动作原型数），除非明确指定
        self.output_dim = output_dim if output_dim is not None else embedding_dim
        
        # 初始化预测模型列表（每个原型一个），输出维度是动作原型数
        self.prediction_models = [
            PredictionLSTM(input_dim=embedding_dim, output_dim=self.output_dim, 
                          hidden_dim=prediction_hidden_dim, num_layers=prediction_num_layers) 
            for _ in range(num_prototypes)
        ]
        
        # 初始化决策模型，输出维度是状态原型数，隐藏层维度可指定
        self.decision_model = DecisionLSTM(input_dim=embedding_dim, output_dim=num_prototypes,
                                         hidden_dim=decision_hidden_dim, num_layers=decision_num_layers)
    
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
    
    def get_model_weights(self, model: nn.Module) -> Dict[str, Any]:
        """获取模型权重并转换为可序列化的格式"""
        state_dict = model.state_dict()
        serializable_dict = {}
        for key, value in state_dict.items():
            # 将张量转换为numpy数组，以便可以序列化
            serializable_dict[key] = value.detach().cpu().numpy()
        return serializable_dict
    
    def set_model_weights(self, model: nn.Module, weights: Dict[str, Any]):
        """设置模型权重，支持numpy数组格式的权重"""
        # 将numpy数组转换为torch张量
        tensor_weights = {}
        for key, value in weights.items():
            if isinstance(value, np.ndarray):
                tensor_weights[key] = torch.from_numpy(value)
            else:
                tensor_weights[key] = value
        model.load_state_dict(tensor_weights)
    
    def aggregate_weights(self, 
                         model: nn.Module, 
                         local_weights: List[Dict[str, Any]], 
                         aggregation_weights: List[float]) -> Dict[str, Any]:
        """聚合多个本地权重，支持numpy数组格式的权重"""
        # 确保聚合权重总和为1
        total_weight = sum(aggregation_weights)
        normalized_weights = [w / total_weight for w in aggregation_weights]
        
        # 获取模型权重结构
        avg_weights = {}
        for key in local_weights[0].keys():
            # 确保第一个权重是numpy数组
            first_weight = local_weights[0][key]
            if isinstance(first_weight, np.ndarray):
                avg_weights[key] = np.zeros_like(first_weight, dtype=np.float32)
            else:
                # 如果不是numpy数组，转换为numpy
                avg_weights[key] = np.zeros_like(np.array(first_weight), dtype=np.float32)
            
            for i, weight in enumerate(local_weights):
                current_weight = weight[key]
                if not isinstance(current_weight, np.ndarray):
                    current_weight = np.array(current_weight)
                avg_weights[key] += normalized_weights[i] * current_weight
        
        return avg_weights