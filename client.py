"""
基于分层联邦聚类的个性化行为预测系统 - 客户端端
核心功能：本地数据处理、双聚类、联邦训练参与
"""
import asyncio
import json
import hashlib
import logging
import pickle
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import websockets
from websockets.exceptions import ConnectionClosedOK, ConnectionClosedError

# 导入自定义模块
try:
    from federal_client.federal_common.protocol import (
        RegisterMessage, 
        StatusUpdateMessage, 
        DataSubmissionMessage, 
        ClientPrototypesMessage, 
        ModelUpdateMessage
    )
    from federal_client.config import Config
    from federal_client.data_processor import DataProcessor, LocalDataInfo
    from federal_client.model_manager import ModelManager
    from federal_client.federal_common.util.logger import get_logger
    from federal_client.federal_common.util.schedule import Scheduler  # 新增调度器导入
    from federal_client.federal_common.model.base_models import PredictionLSTM, DecisionLSTM
except ImportError as e:
    print(f"导入模块失败: {e}")
    # 临时定义，确保代码可运行
    class EmbeddingModel:
        def __init__(self): 
            self.dimension = 384
            self.model = None
        def get_dimension(self): return self.dimension
        def encode(self, texts): 
            # 模拟嵌入，实际应使用预训练模型
            return np.random.randn(len(texts), self.dimension).astype(np.float32)


class FederatedClusteringClient:
    def __init__(self, 
                 client_id: str,
                 server_host: str = Config.SERVER_HOST,
                 server_port: int = Config.SERVER_PORT,
                 data_path: str = "./local_data.json"):
        self.client_id = client_id
        self.server_uri = f"ws://{server_host}:{server_port}"
        self.data_path = data_path
        
        # 初始化日志和调度器
        self.logger = get_logger("FedClusterClient")
        self.scheduler = Scheduler()  # 使用通用调度器
        
        # 服务器通信
        self.websocket: Optional[websockets.WebSocketClientProtocol] = None
        self.connected = False
        
        # 数据与模型
        self.local_data: Optional[LocalDataInfo] = None
        self.embedding_model = self._load_embedding_model()
        self.embedding_dim = self.embedding_model.get_dimension()
        self.browser_keywords = ["chrome", "firefox", "edge", "safari", "opera"]
        
        # 全局原型与模型
        self.global_state_prototypes: Optional[np.ndarray] = None  # [N, dim]
        self.global_action_prototypes: Optional[np.ndarray] = None # [M, dim]
        
        # 模型管理器
        self.model_manager: Optional[ModelManager] = None
        # 预测与决策模型 (现在由通用模型类直接实例化)
        self.prediction_models: Optional[List[PredictionLSTM]] = None  # N个预测模型
        self.decision_model: Optional[DecisionLSTM] = None             # 1个决策模型
        
        # 训练参数
        self.local_epochs = 5
        self.learning_rate = 0.001
        
        # 数据处理器
        self.data_processor: Optional[DataProcessor] = None

    def _load_embedding_model(self):
        """加载嵌入模型"""
        # 这里应该加载实际的嵌入模型
        # 临时使用随机生成的模型
        class EmbeddingModel:
            def get_dimension(self): return Config.EMBEDDING_DIM
            def encode(self, texts): 
                return np.random.randn(len(texts), Config.EMBEDDING_DIM).astype(np.float32)
        
        model = EmbeddingModel()
        self.logger.medium(f"嵌入模型加载完成，维度: {model.get_dimension()}")
        return model

    async def connect_to_server(self):
        """连接到服务器"""
        try:
            self.websocket = await websockets.connect(self.server_uri)
            self.connected = True
            self.logger.medium(f"成功连接到服务器: {self.server_uri}")
            
            # 注册客户端
            await self.register_client()
            
            # 开始接收消息
            await self.receive_messages()
        except Exception as e:
            self.logger.error(f"连接服务器失败: {e}")
            self.connected = False

    async def register_client(self):
        """注册客户端到服务器"""
        # 加载本地数据
        self.data_processor = DataProcessor(self.embedding_model, self.browser_keywords)
        self.local_data = self.data_processor.load_local_data(self.data_path)
        
        # 预处理数据
        self.local_data = self.data_processor.preprocess_data(self.local_data)
        
        # 聚类本地数据
        self.local_data = self.data_processor.cluster_local_data(self.local_data)
        
        # 计算数据指纹
        data_fingerprint = self._generate_data_fingerprint()
        
        # 发送注册消息
        register_msg = RegisterMessage(
            client_id=self.client_id,
            data_fingerprint=data_fingerprint,
            sample_count=len(self.local_data.raw_data),
            embedding_version="v1"
        )
        
        await self.websocket.send(register_msg.to_json())
        self.logger.medium("客户端注册消息已发送")

    def _generate_data_fingerprint(self) -> str:
        """生成数据指纹"""
        # 使用数据内容生成哈希值作为指纹
        data_str = json.dumps(self.local_data.raw_data, sort_keys=True)
        return hashlib.md5(data_str.encode()).hexdigest()

    async def receive_messages(self):
        """接收服务器消息"""
        try:
            async for message in self.websocket:
                await self.handle_server_message(message)
        except ConnectionClosedOK:
            self.logger.medium("WebSocket连接正常关闭")
        except ConnectionClosedError as e:
            self.logger.error(f"WebSocket连接异常关闭: {e}")
        finally:
            self.connected = False

    async def handle_server_message(self, message: str):
        """处理服务器消息"""
        try:
            msg_data = json.loads(message)
            msg_type = msg_data.get("type")
            
            if msg_type == "request_prototypes":
                await self.send_local_prototypes()
            elif msg_type == "request_model_update":
                await self.perform_local_training_and_update(msg_data)
            elif msg_type == "start_training":
                await self.start_local_training()
            else:
                self.logger.warning(f"未知消息类型: {msg_type}")
        except json.JSONDecodeError:
            self.logger.error("解析服务器消息失败")
        except Exception as e:
            self.logger.error(f"处理服务器消息时出错: {e}")

    async def send_local_prototypes(self):
        """发送本地原型数据"""
        if self.local_data is None:
            self.logger.error("本地数据未加载")
            return
        
        # 准备状态原型
        if self.local_data.state_labels is not None:
            unique_labels = np.unique(self.local_data.state_labels)
            state_prototypes = []
            
            for label in unique_labels:
                mask = self.local_data.state_labels == label
                cluster_data = self.local_data.state_vectors[mask]
                if len(cluster_data) > 0:
                    prototype = np.mean(cluster_data, axis=0)
                    state_prototypes.append(prototype.tolist())
        else:
            state_prototypes = []
        
        # 发送原型数据
        prototypes_msg = ClientPrototypesMessage(
            client_id=self.client_id,
            prototypes=state_prototypes
        )
        
        await self.websocket.send(prototypes_msg.to_json())
        self.logger.medium("本地原型数据已发送")

    async def start_local_training(self):
        """开始本地训练"""
        self.logger.medium("开始本地训练")
        
        # 更新状态
        status_msg = StatusUpdateMessage(
            client_id=self.client_id,
            status="training",
            progress=0.0
        )
        await self.websocket.send(status_msg.to_json())
        
        # 初始化模型管理器
        if self.model_manager is None:
            self.model_manager = ModelManager(self.embedding_dim, Config.DEFAULT_PROTOTYPES)
        
        # 执行训练
        await self._perform_training_round()
        
        # 更新状态
        status_msg = StatusUpdateMessage(
            client_id=self.client_id,
            status="completed",
            progress=100.0
        )
        await self.websocket.send(status_msg.to_json())

    async def _perform_training_round(self):
        """执行训练轮次"""
        if self.local_data is None or self.local_data.state_vectors is None:
            self.logger.error("本地数据未加载或状态向量为空")
            return
        
        # 准备训练数据
        X = self.local_data.state_vectors
        y = self.local_data.state_vectors  # 使用状态向量作为预测目标（简化实现）
        
        # 训练预测模型
        for i, model in enumerate(self.model_manager.prediction_models):
            if i < len(self.local_data.state_labels):
                # 根据聚类标签分组数据
                cluster_mask = self.local_data.state_labels == i
                if np.any(cluster_mask):
                    cluster_X = X[cluster_mask]
                    cluster_y = y[cluster_mask]
                    
                    # 重新整形数据以适应LSTM输入 (batch_size, sequence_length, feature_size)
                    cluster_X = np.expand_dims(cluster_X, axis=1)  # 添加序列维度
                    cluster_y = np.expand_dims(cluster_y, axis=1)  # 添加序列维度
                    
                    avg_loss, final_loss = self.model_manager.train_local_model(
                        model, (cluster_X, cluster_y), epochs=self.local_epochs, learning_rate=self.learning_rate
                    )
                    
                    self.logger.medium(f"原型 {i} 的预测模型训练完成，平均损失: {avg_loss}, 最终损失: {final_loss}")

    async def perform_local_training_and_update(self, msg_data: Dict):
        """执行本地训练并发送模型更新"""
        # 从消息中获取全局原型
        if "global_prototypes" in msg_data:
            self.global_state_prototypes = np.array(msg_data["global_prototypes"])
            self.logger.medium(f"接收到 {len(msg_data['global_prototypes'])} 个全局原型")
        
        # 执行本地训练
        await self.start_local_training()
        
        # 发送模型更新
        await self.send_model_updates()

    async def send_model_updates(self):
        """发送模型更新到服务器"""
        if self.model_manager is None:
            self.logger.error("模型管理器未初始化")
            return
        
        # 聚合本地模型权重
        for i, model in enumerate(self.model_manager.prediction_models):
            weights = self.model_manager.get_model_weights(model)
            
            # 发送模型更新
            update_msg = ModelUpdateMessage(
                client_id=self.client_id,
                prototype_id=i,
                model_weights=weights,
                accuracy=0.85 + np.random.random() * 0.1,  # 模拟准确率
                loss=np.random.random() * 0.5  # 模拟损失
            )
            
            await self.websocket.send(update_msg.to_json())
            self.logger.medium(f"原型 {i} 的模型更新已发送")

    async def run(self):
        """运行客户端"""
        self.logger.medium(f"启动客户端 {self.client_id}")
        while True:
            try:
                await self.connect_to_server()
            except Exception as e:
                self.logger.error(f"客户端连接失败: {e}")
                await self.scheduler.wait(Config.WS_RECONNECT_INTERVAL)  # 使用调度器进行等待，便于未来扩展（如指数退避）

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="联邦聚类客户端")
    parser.add_argument("--client-id", required=True, help="客户端ID")
    parser.add_argument("--server-host", default="localhost", help="服务器地址")
    parser.add_argument("--server-port", type=int, default=8765, help="服务器端口")
    parser.add_argument("--data-path", default="./local_data.json", help="本地数据路径")
    
    args = parser.parse_args()
    
    client = FederatedClusteringClient(
        client_id=args.client_id,
        server_host=args.server_host,
        server_port=args.server_port,
        data_path=args.data_path
    )
    
    try:
        asyncio.run(client.run())
    except KeyboardInterrupt:
        print("\n客户端正在关闭...")
    except Exception as e:
        logging.error(f"客户端运行异常: {e}")

if __name__ == "__main__":
    main()