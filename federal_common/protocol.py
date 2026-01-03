"""
联邦学习系统通用数据交互协议定义
定义客户端与服务器之间的统一数据交互格式
"""
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import json
import numpy as np


def convert_numpy_types(obj: Any) -> Any:
    """
    递归转换对象中的NumPy数据类型为Python原生类型
    用于序列化包含NumPy数组的对象
    """
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(convert_numpy_types(item) for item in obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()  # 转换为列表
    else:
        return obj


@dataclass
class BaseMessage:
    """基础消息类"""
    type: str
    client_id: str
    request_id: Optional[str] = None  # 唯一请求ID，用于精确匹配请求与响应
    timestamp: Optional[str] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，处理NumPy类型"""
        raw_dict = asdict(self)
        return convert_numpy_types(raw_dict)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict())


@dataclass
class RegisterMessage:
    """客户端注册消息"""
    type: str = "register_client"
    client_id: str = ""
    data_fingerprint: Optional[str] = None
    embedding_version: Optional[str] = None
    sample_count: Optional[int] = None
    request_id: Optional[str] = None
    timestamp: Optional[str] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，处理NumPy类型"""
        raw_dict = asdict(self)
        return convert_numpy_types(raw_dict)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict())


@dataclass
class StatusUpdateMessage:
    """状态更新消息"""
    type: str = "status_update"
    client_id: str = ""
    status: str = "idle"  # idle, training, finished
    progress: Optional[float] = None
    request_id: Optional[str] = None
    timestamp: Optional[str] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，处理NumPy类型"""
        raw_dict = asdict(self)
        return convert_numpy_types(raw_dict)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict())


@dataclass
class DataSubmissionMessage:
    """数据提交消息"""
    type: str = "submit_data"
    client_id: str = ""
    high_freq_actions: Optional[List[str]] = None
    sample_count: int = 0
    request_id: Optional[str] = None
    timestamp: Optional[str] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，处理NumPy类型"""
        raw_dict = asdict(self)
        return convert_numpy_types(raw_dict)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict())


@dataclass
class ClientPrototypesMessage:
    """客户端原型数据消息"""
    type: str = "send_local_prototypes"
    client_id: str = ""
    state_prototypes: Optional[List[List[float]]] = None  # 状态原型中心列表
    action_prototypes: Optional[List[List[float]]] = None  # 动作原型中心列表
    request_id: Optional[str] = None
    timestamp: Optional[str] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，处理NumPy类型"""
        raw_dict = asdict(self)
        return convert_numpy_types(raw_dict)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict())


@dataclass
class ModelUpdateMessage:
    """模型更新消息"""
    type: str = "model_update"
    client_id: str = ""
    prototype_id: int = -1
    model_weights: Optional[Dict[str, List[float]]] = None  # 模型权重参数
    accuracy: Optional[float] = None
    loss: Optional[float] = None
    request_id: Optional[str] = None
    timestamp: Optional[str] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，处理NumPy类型"""
        raw_dict = asdict(self)
        return convert_numpy_types(raw_dict)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict())


@dataclass
class ReadyConfirmationMessage:
    """客户端就绪确认消息"""
    type: str = "client_ready"
    client_id: str = ""
    timestamp: Optional[str] = None
    request_id: Optional[str] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，处理NumPy类型"""
        raw_dict = asdict(self)
        return convert_numpy_types(raw_dict)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict())
