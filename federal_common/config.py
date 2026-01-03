import os
from typing import Optional
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

class Config:
    """联邦学习系统通用配置管理"""
    
    # 服务器配置
    SERVER_HOST: str = os.getenv("SERVER_HOST", "0.0.0.0")
    SERVER_PORT: int = int(os.getenv("SERVER_PORT", "8000"))
    API_PREFIX: str = os.getenv("API_PREFIX", "/api")
    
    # WebSocket配置
    WS_RECONNECT_INTERVAL: int = int(os.getenv("WS_RECONNECT_INTERVAL", "5"))
    WS_HEARTBEAT_INTERVAL: int = int(os.getenv("WS_HEARTBEAT_INTERVAL", "30"))
    WS_TIMEOUT: int = int(os.getenv("WS_TIMEOUT", "60"))
    
    # 联邦学习配置
    DEFAULT_PROTOTYPES: int = int(os.getenv("DEFAULT_PROTOTYPES", "5"))
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "384"))
    MIN_SAMPLE_COUNT: int = int(os.getenv("MIN_SAMPLE_COUNT", "100"))
    
    # 路径配置
    MODEL_SAVE_PATH: str = os.getenv("MODEL_SAVE_PATH", "./aggregated_models")
    DATA_PATH: str = os.getenv("DATA_PATH", "./data")
    
    # 调试配置
    DEBUG_MODE: bool = os.getenv("DEBUG_MODE", "False").lower() == "true"
    
    @classmethod
    def get_server_url(cls) -> str:
        """获取服务器URL"""
        return f"http://{cls.SERVER_HOST}:{cls.SERVER_PORT}"
    
    @classmethod
    def get_ws_url(cls, client_id: str) -> str:
        """获取WebSocket连接URL"""
        return f"ws://{cls.SERVER_HOST}:{cls.SERVER_PORT}/ws/{client_id}"