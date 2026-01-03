"""
联邦学习系统通用模型定义
包含决策模型和预测模型的基础LSTM实现
"""
import torch
import torch.nn as nn
from typing import Optional


class PredictionLSTM(nn.Module):
    """预测LSTM模型，用于预测下一个状态"""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.3):
        """
        初始化预测LSTM模型
        
        Args:
            input_dim: 输入维度
            output_dim: 输出维度
            hidden_dim: 隐藏层维度
            num_layers: LSTM层数
            dropout: Dropout概率
        """
        super(PredictionLSTM, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 输出层
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, sequence_length, input_dim)
            
        Returns:
            输出张量，形状为 (batch_size, output_dim)
        """
        # LSTM前向传播
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]
        
        # 应用dropout
        last_output = self.dropout(last_output)
        
        # 通过全连接层得到输出
        output = self.fc(last_output)
        
        return output


class DecisionLSTM(nn.Module):
    """决策LSTM模型，用于决策分类"""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 64, num_layers: int = 1):
        """
        初始化决策LSTM模型
        
        Args:
            input_dim: 输入维度
            output_dim: 输出维度（类别数）
            hidden_dim: 隐藏层维度
            num_layers: LSTM层数
        """
        super(DecisionLSTM, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        # 输出层
        self.fc = nn.Linear(hidden_dim, output_dim)
        
        # Softmax层（可选，根据需要使用）
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, x, apply_softmax: bool = False):
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, sequence_length, input_dim)
            apply_softmax: 是否应用softmax激活函数
            
        Returns:
            输出张量，形状为 (batch_size, output_dim)
        """
        # LSTM前向传播
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]
        
        # 通过全连接层得到输出
        output = self.fc(last_output)
        
        # 可选地应用softmax
        if apply_softmax:
            output = self.softmax(output)
        
        return output


def create_prediction_model(input_dim: int, output_dim: int, **kwargs) -> PredictionLSTM:
    """
    创建预测LSTM模型的便捷函数
    
    Args:
        input_dim: 输入维度
        output_dim: 输出维度
        **kwargs: 其他参数传递给模型构造函数
        
    Returns:
        PredictionLSTM实例
    """
    return PredictionLSTM(input_dim, output_dim, **kwargs)


def create_decision_model(input_dim: int, output_dim: int, **kwargs) -> DecisionLSTM:
    """
    创建决策LSTM模型的便捷函数
    
    Args:
        input_dim: 输入维度
        output_dim: 输出维度
        **kwargs: 其他参数传递给模型构造函数
        
    Returns:
        DecisionLSTM实例
    """
    return DecisionLSTM(input_dim, output_dim, **kwargs)


# 模型工厂类
class ModelFactory:
    """模型工厂类，用于创建不同类型的模型"""
    
    @staticmethod
    def get_model(model_type: str, input_dim: int, output_dim: int, **kwargs):
        """
        根据类型获取模型
        
        Args:
            model_type: 模型类型 ('prediction' 或 'decision')
            input_dim: 输入维度
            output_dim: 输出维度
            **kwargs: 其他参数
            
        Returns:
            模型实例
            
        Raises:
            ValueError: 不支持的模型类型
        """
        if model_type.lower() == 'prediction':
            return create_prediction_model(input_dim, output_dim, **kwargs)
        elif model_type.lower() == 'decision':
            return create_decision_model(input_dim, output_dim, **kwargs)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")