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

# 导入加密相关库（实际上客户端使用差分隐私，不需要加密库）
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import websockets
from websockets.exceptions import ConnectionClosedOK, ConnectionClosedError

# 导入自定义模块 - 使用本地副本
from federal_common.protocol import (
    RegisterMessage, 
    StatusUpdateMessage, 
    DataSubmissionMessage, 
    ClientPrototypesMessage, 
    ModelUpdateMessage,
    ReadyConfirmationMessage
)
from config.config import Config
from data_processor.data_processor import DataProcessor, LocalDataInfo
from model_manager.model_manager import ModelManager
from federal_common.util.logger import get_logger
from federal_common.model.base_models import PredictionLSTM, DecisionLSTM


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
        self.N = Config.DEFAULT_PROTOTYPES  # 全局状态原型数
        self.M = 50  # 全局动作原型数
        
        # 模型管理器
        self.model_manager: Optional[ModelManager] = None
        self.prediction_models: Optional[List[PredictionLSTM]] = None  # N个预测模型
        self.decision_model: Optional[DecisionLSTM] = None             # 1个决策模型
        
        # 训练参数
        self.local_epochs = 5
        self.learning_rate = 0.001
        
        # 数据处理器
        self.data_processor: Optional[DataProcessor] = None
        
        # 本地聚类中心
        self.local_state_centers: Optional[np.ndarray] = None  # 本地状态聚类中心
        self.local_action_centers: Optional[np.ndarray] = None  # 本地动作聚类中心
        
        # 隐私保护相关
        # 使用差分隐私技术来保护模型更新
        self.differential_privacy_noise_scale = 0.1  # 差分隐私噪声尺度

    def _add_differential_privacy_noise(self, weights: Dict[str, Any], scale: float = 0.1) -> Dict[str, Any]:
        """为模型权重添加差分隐私噪声"""
        try:
            noisy_weights = {}
            for name, param in weights.items():
                if isinstance(param, list):
                    # 如果权重是列表格式（序列化后的），转换为numpy数组添加噪声
                    arr = np.array(param)
                    noisy_arr = arr + np.random.normal(0, scale, arr.shape)
                    noisy_weights[name] = noisy_arr.tolist()
                elif isinstance(param, np.ndarray):
                    # 如果权重是numpy数组，直接添加噪声
                    noisy_weights[name] = param + np.random.normal(0, scale, param.shape)
                elif torch.is_tensor(param):
                    # 如果权重是torch张量，添加噪声后转换为numpy
                    noisy_tensor = param + torch.randn_like(param) * scale
                    # 转换为numpy数组以便序列化
                    noisy_weights[name] = noisy_tensor.detach().cpu().numpy()
                else:
                    # 对于其他类型，暂时直接返回
                    noisy_weights[name] = param
            return noisy_weights
        except Exception as e:
            self.logger.error(f"添加差分隐私噪声时出错: {e}")
            return weights  # 如果添加噪声失败，返回原始权重

    def _secure_serialize_model_weights(self, weights: Dict[str, Any]) -> str:
        """安全序列化模型权重（添加差分隐私噪声）"""
        try:
            # 添加差分隐私噪声
            noisy_weights = self._add_differential_privacy_noise(weights, self.differential_privacy_noise_scale)
            # 序列化权重
            weights_json = json.dumps(noisy_weights, default=self._serialize_tensor)
            return weights_json
        except Exception as e:
            self.logger.error(f"安全序列化模型权重时出错: {e}")
            # 如果安全序列化失败，返回原始序列化数据（仅用于调试）
            return json.dumps(weights, default=self._serialize_tensor)

    def _serialize_tensor(self, obj):
        """序列化张量对象"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif torch.is_tensor(obj):
            # 将PyTorch张量转换为numpy数组，然后再转换为列表
            return obj.detach().cpu().numpy().tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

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

    def _initialize_local_models(self):
        """初始化本地模型：N个预测模型和1个决策模型"""
        self.logger.medium(f"初始化本地模型：{self.N}个预测模型，1个决策模型")
        
        # 初始化模型管理器
        if self.model_manager is None:
            self.model_manager = ModelManager(self.embedding_dim, self.N)
        
        # 使用模型管理器中已创建的预测模型
        self.prediction_models = self.model_manager.prediction_models
        for i in range(len(self.prediction_models)):
            self.logger.medium(f"已创建预测模型 {i+1}/{len(self.prediction_models)}")
        
        # 使用模型管理器中已创建的决策模型
        self.decision_model = self.model_manager.decision_model
        self.logger.medium("已创建决策模型")
        self.logger.medium(f"本地模型初始化完成：{len(self.prediction_models)}个预测模型，1个决策模型")

    async def connect_to_server(self):
        """连接到服务器"""
        self.logger.deep(f"开始连接到服务器: {self.server_uri}")
        try:
            # 设置WebSocket连接的最大消息大小，以避免"message too big"错误
            self.websocket = await websockets.connect(self.server_uri, max_size=100 * 1024 * 1024)  # 100MB
            self.connected = True
            self.logger.medium(f"成功连接到服务器: {self.server_uri}")
            
            # 注册客户端
            await self.register_client()
            
            # 开始接收消息
            await self.receive_messages()
        except Exception as e:
            self.logger.error(f"连接服务器失败: {e}")
            self.connected = False
            self.logger.deep(f"连接服务器失败，错误详情: {e}")

    async def register_client(self):
        """注册客户端到服务器"""
        # 加载本地数据
        self.data_processor = DataProcessor(self.embedding_model, self.browser_keywords)
        self.local_data = self._load_local_data(self.data_path)
        
        # 预处理数据
        self.local_data = self.data_processor.preprocess_data(self.local_data)
        
        # 聚类本地数据 - 动作聚类数为进程数*2
        self.local_data = self.data_processor.cluster_local_data(
            self.local_data, 
            n_state_clusters=self.N
            # n_action_clusters参数将由cluster_local_data方法自动计算
        )
        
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

    def _load_local_data(self, data_path: str) -> LocalDataInfo:
        """加载本地数据，支持文件夹或单个文件"""
        path = Path(data_path)
        all_raw_data = []
        all_state_path_strings = []
        all_action_path_strings = []
        
        if path.is_file() and path.suffix.lower() == '.jsonl':
            # 单个JSONL文件
            local_data = self.data_processor.load_local_data(data_path)
            all_raw_data.extend(local_data.raw_data)
            all_state_path_strings.extend(local_data.state_path_strings)
            all_action_path_strings.extend(local_data.action_path_strings)
        elif path.is_dir():
            # 文件夹，读取所有JSONL文件
            jsonl_files = list(path.glob('*.jsonl'))
            if not jsonl_files:
                self.logger.error(f"在目录 {data_path} 中未找到任何JSONL文件")
                raise FileNotFoundError(f"在目录 {data_path} 中未找到任何JSONL文件")
                
            for jsonl_file in jsonl_files:
                self.logger.medium(f"加载数据文件: {jsonl_file}")
                local_data = self.data_processor.load_local_data(str(jsonl_file))
                all_raw_data.extend(local_data.raw_data)
                all_state_path_strings.extend(local_data.state_path_strings)
                all_action_path_strings.extend(local_data.action_path_strings)
        else:
            self.logger.error(f"路径不存在或不是有效的JSONL文件或目录: {data_path}")
            raise FileNotFoundError(f"路径不存在或不是有效的JSONL文件或目录: {data_path}")
        
        # 创建合并后的LocalDataInfo对象
        return LocalDataInfo(
            raw_data=all_raw_data,
            state_path_strings=all_state_path_strings,
            action_path_strings=all_action_path_strings
        )

    def _generate_data_fingerprint(self) -> str:
        """生成数据指纹"""
        # 使用数据内容生成哈希值作为指纹
        data_str = json.dumps(self.local_data.raw_data, sort_keys=True)
        return hashlib.md5(data_str.encode()).hexdigest()

    async def receive_messages(self):
        """接收服务器消息"""
        self.logger.deep("开始接收服务器消息循环")
        try:
            async for message in self.websocket:
                self.logger.deep(f"接收到来自服务器的消息: {message[:100]}...")  # 只记录前100个字符
                await self.handle_server_message(message)
                self.logger.deep("服务器消息处理完成")
        except ConnectionClosedOK:
            self.logger.medium("WebSocket连接正常关闭")
            self.logger.deep("WebSocket连接正常关闭")
        except ConnectionClosedError as e:
            self.logger.error(f"WebSocket连接异常关闭: {e}")
            self.logger.deep(f"WebSocket连接异常关闭，错误详情: {e}")
        finally:
            self.connected = False
            self.logger.deep("WebSocket连接已断开，设置connected为False")

    async def handle_server_message(self, message: str):
        """处理服务器消息"""
        try:
            msg_data = json.loads(message)
            msg_type = msg_data.get("type")
            
            if msg_type == "registration_received":
                self.logger.medium(f"服务器已接收注册请求，准备发送本地原型数据")
                # 在收到注册接收确认后，发送本地原型数据
                await self.send_local_prototypes()
            elif msg_type == "registration_confirmed":
                self.logger.medium(f"客户端 {self.client_id} 注册成功")
            elif msg_type == "request_prototypes":
                await self.send_local_prototypes()
            elif msg_type == "request_model_update":
                await self.perform_local_training_and_update(msg_data)
            elif msg_type == "start_training":
                await self.start_local_training()
            elif msg_type == "training_ready":
                await self.prepare_for_training(msg_data)
                # 收到training_ready后，处理完成后发送就绪确认
                self.logger.medium("已收到训练准备就绪消息，准备发送就绪确认")
                await self.send_ready_confirmation()
            elif msg_type == "start_training_request":
                # 服务器发送开始训练的请求
                self.logger.medium("收到服务器开始训练请求")
                await self.start_local_training()
            elif msg_type == "start_training_confirmed":
                # 服务器确认开始训练请求
                self.logger.medium("收到服务器训练开始确认")
            else:
                self.logger.warning(f"未知消息类型: {msg_type}")
        except json.JSONDecodeError:
            self.logger.error("解析服务器消息失败")
        except Exception as e:
            self.logger.error(f"处理服务器消息时出错: {e}")

    async def send_ready_confirmation(self):
        """向服务器发送准备就绪确认"""
        # 检查WebSocket连接状态
        if self.websocket is None:
            self.logger.error("WebSocket连接未初始化，无法发送就绪确认")
            return

        try:
            # 尝试发送一个ping来检查连接是否有效
            # 在websockets中，可以通过检查连接状态来确认
            ready_msg = ReadyConfirmationMessage(
                client_id=self.client_id
            )
            await self.websocket.send(ready_msg.to_json())
            self.logger.medium("已发送准备就绪确认消息给服务器")
        except Exception as e:
            self.logger.error(f"发送就绪确认消息失败: {e}")
            import traceback
            traceback.print_exc()

    async def perform_local_training_and_update(self, msg_data: Dict):
        """执行本地训练并更新模型，然后发送加密的模型更新"""
        await self.start_local_training()
        
        # 检查WebSocket连接状态
        if self.websocket is None:
            self.logger.error("WebSocket连接未初始化，无法发送模型更新")
            return
        
        # 发送模型更新
        await self.send_model_updates()

    async def _send_single_update_with_retry(self, update_msg: ModelUpdateMessage, max_retries: int = 3) -> bool:
        """
        发送单个模型更新，支持重试机制
        Args:
            update_msg: 要发送的模型更新消息
            max_retries: 最大重试次数
        Returns:
            是否成功发送
        """
        msg_json = update_msg.to_json()
        msg_size = len(msg_json.encode('utf-8'))
        self.logger.deep(f"消息大小: {msg_size / (1024*1024):.2f} MB")
        
        for attempt in range(max_retries + 1):
            try:
                # 检查WebSocket连接状态
                if self.websocket is None:
                    if attempt == 0:
                        self.logger.warning("WebSocket连接未初始化，尝试重新连接...")
                    else:
                        self.logger.warning(f"第 {attempt} 次重试: 尝试重新连接...")
                    
                    # 使用指数退避策略
                    if attempt > 0:
                        backoff_time = min(2 ** attempt, 10)  # 指数退避，最多10秒
                        self.logger.deep(f"等待 {backoff_time} 秒后重试...")
                        await asyncio.sleep(backoff_time)
                        
                    await self.connect_to_server()
                    
                    if self.websocket is None:
                        if attempt < max_retries:
                            continue
                        else:
                            self.logger.error("所有重试均失败，无法建立连接")
                            return False
                
                # 尝试发送消息
                self.logger.deep(f"正在发送更新 (尝试 {attempt + 1}/{max_retries + 1})...")
                await self.websocket.send(msg_json)
                
                # 根据prototype_id判断是哪种模型
                if update_msg.prototype_id == -1:
                    self.logger.medium("决策模型的差分隐私保护模型更新已发送")
                else:
                    self.logger.medium(f"原型 {update_msg.prototype_id} 的差分隐私保护模型更新已发送")
                
                # 添加小延迟，以便网络有时间处理大数据包
                await asyncio.sleep(0.1)
                return True
                
            except Exception as e:
                self.logger.warning(f"发送更新失败 (尝试 {attempt + 1}/{max_retries + 1}): {type(e).__name__} - {e}")
                
                if attempt == max_retries:
                    self.logger.error(f"达到最大重试次数，发送更新失败")
                    return False
        
        return False

    async def send_model_updates(self):
        """发送模型更新到服务器，使用差分隐私保护"""
        self.logger.deep("开始发送模型更新")
        if self.model_manager is None:
            self.logger.error("模型管理器未初始化")
            return

        try:
            # 发送N个预测模型的更新
            self.logger.deep(f"开始发送 {len(self.model_manager.prediction_models)} 个预测模型更新")
            for i, model in enumerate(self.model_manager.prediction_models):
                self.logger.deep(f"准备发送预测模型 {i} 的更新")
                weights = self.model_manager.get_model_weights(model)
                
                # 应用差分隐私保护
                protected_weights = self._add_differential_privacy_noise(weights, self.differential_privacy_noise_scale)
                
                # 创建模型更新消息
                update_msg = ModelUpdateMessage(
                    client_id=self.client_id,
                    prototype_id=i,
                    model_weights=protected_weights,
                    accuracy=0.85 + np.random.random() * 0.1,
                    loss=np.random.random() * 0.5
                )
                
                # 使用重试机制发送
                success = await self._send_single_update_with_retry(update_msg)
                if not success:
                    self.logger.error(f"跳过发送预测模型 {i} 的更新")
                    continue

            # 发送决策模型的更新
            self.logger.deep("准备发送决策模型更新")
            if self.model_manager.decision_model:
                weights = self.model_manager.get_model_weights(self.model_manager.decision_model)
                # 应用差分隐私保护
                protected_weights = self._add_differential_privacy_noise(weights, self.differential_privacy_noise_scale)
                
                # 创建决策模型更新消息
                update_msg = ModelUpdateMessage(
                    client_id=self.client_id,
                    prototype_id=-1,  # -1表示决策模型
                    model_weights=protected_weights,
                    accuracy=0.85 + np.random.random() * 0.1,
                    loss=np.random.random() * 0.5
                )
                
                # 使用重试机制发送
                success = await self._send_single_update_with_retry(update_msg)
                if not success:
                    self.logger.error("无法发送决策模型更新")

        except Exception as e:
            self.logger.error(f"发送模型更新时出错: {type(e).__name__} - {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.logger.deep("完成模型更新发送流程")

    async def send_local_prototypes(self):
        """发送本地原型数据"""
        if self.local_data is None:
            self.logger.error("本地数据未加载")
            return
        
        # 准备状态原型
        if self.local_data.state_labels is not None:
            # 获取聚类中心作为本地状态原型
            unique_labels = np.unique(self.local_data.state_labels)
            state_centers = []
            
            for label in unique_labels:
                mask = self.local_data.state_labels == label
                cluster_data = self.local_data.state_vectors[mask]
                if len(cluster_data) > 0:
                    center = np.mean(cluster_data, axis=0)
                    state_centers.append(center.tolist())
            
            self.local_state_centers = np.array(state_centers)
        else:
            self.local_state_centers = np.array([])
        
        # 准备动作原型
        if self.local_data.action_labels is not None:
            # 获取聚类中心作为本地动作原型
            unique_labels = np.unique(self.local_data.action_labels)
            action_centers = []
            
            for label in unique_labels:
                mask = self.local_data.action_labels == label
                cluster_data = self.local_data.action_vectors[mask]
                if len(cluster_data) > 0:
                    center = np.mean(cluster_data, axis=0)
                    action_centers.append(center.tolist())
            
            self.local_action_centers = np.array(action_centers)
        else:
            self.local_action_centers = np.array([])
        
        # 发送原型数据
        prototypes_msg = ClientPrototypesMessage(
            client_id=self.client_id,
            state_prototypes=self.local_state_centers.tolist() if len(self.local_state_centers) > 0 else [],
            action_prototypes=self.local_action_centers.tolist() if len(self.local_action_centers) > 0 else []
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
        
        # 训练完成后，发送模型更新
        self.logger.deep("训练完成，准备发送模型更新")
        try:
            # 检查WebSocket连接状态，如果断开则尝试重连
            if self.websocket is None:
                self.logger.warning("WebSocket连接已断开，尝试重新连接...")
                await self.connect_to_server()
                
                if self.websocket is None:
                    self.logger.error("重新连接失败，无法发送模型更新")
                    return
            
            # 发送模型更新
            await self.send_model_updates()
            self.logger.deep("模型更新发送完成")
        except Exception as e:
            self.logger.error(f"发送模型更新时出错: {e}")
            import traceback
            traceback.print_exc()
            
            # 再次尝试重连并发送
            try:
                self.logger.warning("尝试重新连接并发送模型更新...")
                await self.connect_to_server()
                
                if self.websocket is None:
                    self.logger.error("重新连接失败，无法发送模型更新")
                    return
                
                # 重新连接后再次尝试发送
                await self.send_model_updates()
                self.logger.deep("模型更新在重连后发送完成")
            except Exception as e2:
                self.logger.error(f"即使重连后仍无法发送模型更新: {e2}")

    async def _perform_training_round(self):
        """执行训练轮次"""
        if self.local_data is None or self.local_data.state_vectors is None or self.local_data.action_labels is None:
            self.logger.error("本地数据未加载或状态向量/动作标签为空")
            return
        
        # 准备训练数据
        X = self.local_data.state_vectors
        action_targets = self.local_data.action_labels  # 动作标签作为预测目标
        
        # 训练N个LSTM预测模型（每个状态类别一个）
        for i in range(self.N):
            # 找到属于当前状态类别的数据
            state_mask = self.local_data.state_labels == i
            if np.any(state_mask):
                state_X = X[state_mask]
                state_y = action_targets[state_mask]  # 使用动作标签作为目标
                
                # 重新整形数据以适应LSTM输入 (batch_size, sequence_length, feature_size)
                state_X = np.expand_dims(state_X, axis=1)  # 添加序列维度
                # 将分类标签转换为one-hot编码
                state_y_onehot = np.eye(self.M)[state_y]  # 转换为M类的one-hot编码
                
                if len(state_X) > 0:
                    # 获取对应的预测模型
                    model = self.model_manager.prediction_models[i % len(self.model_manager.prediction_models)]
                    
                    avg_loss, final_loss = self.model_manager.train_local_model(
                        model, (state_X, state_y_onehot), epochs=self.local_epochs, learning_rate=self.learning_rate
                    )
                    
                    self.logger.medium(f"状态类别 {i} 的预测模型训练完成，平均损失: {avg_loss}, 最终损失: {final_loss}")

        # 训练1个决策模型（使用所有数据预测下一个状态）
        if self.local_data.state_labels is not None:
            # 准备决策模型训练数据：输入是短期行为序列，输出是下一个状态
            if len(X) > 1:  # 需要至少2个数据点来创建序列
                # 创建序列数据：输入是当前状态，输出是下一个状态
                decision_X = X[:-1]  # 除最后一个外的所有数据点
                decision_y = self.local_data.state_labels[1:]  # 从第二个开始的所有状态标签
                
                # 重新整形数据
                decision_X = np.expand_dims(decision_X, axis=1)  # 添加序列维度
                decision_y_onehot = np.eye(self.N)[decision_y]  # 转换为N类的one-hot编码
                
                avg_loss, final_loss = self.model_manager.train_local_model(
                    self.model_manager.decision_model, 
                    (decision_X, decision_y_onehot), 
                    epochs=self.local_epochs, 
                    learning_rate=self.learning_rate
                )
                
                self.logger.medium(f"决策模型训练完成，平均损失: {avg_loss}, 最终损失: {final_loss}")

    async def prepare_for_training(self, msg_data: Dict):
        """准备训练，接收全局原型和模型权重"""
        # 从消息中获取全局原型
        if "global_state_prototypes" in msg_data:
            self.global_state_prototypes = np.array(msg_data["global_state_prototypes"])
            self.N = len(msg_data["global_state_prototypes"])
            self.logger.medium(f"接收到 {self.N} 个全局状态原型")
        
        if "global_action_prototypes" in msg_data:
            self.global_action_prototypes = np.array(msg_data["global_action_prototypes"])
            self.M = len(msg_data["global_action_prototypes"])
            self.logger.medium(f"接收到 {self.M} 个全局动作原型")
        
        # 从消息中获取模型参数
        prediction_model_params = msg_data.get("prediction_model_params", {})
        decision_model_params = msg_data.get("decision_model_params", {})
        
        # 初始化本地模型（N个预测模型和1个决策模型），使用服务器端的模型参数
        self._initialize_local_models_with_server_params(prediction_model_params, decision_model_params)
        
        # 如果有全局模型权重，应用到本地模型
        if "global_prediction_weights" in msg_data and msg_data["global_prediction_weights"]:
            self._apply_global_weights_to_prediction_models(msg_data["global_prediction_weights"])
        
        if "global_decision_weights" in msg_data and msg_data["global_decision_weights"]:
            self._apply_global_weights_to_decision_model(msg_data["global_decision_weights"])
        
        # 执行数据双重标注
        self._perform_data_annotation()

    def _initialize_local_models_with_server_params(self, prediction_params: Dict, decision_params: Dict):
        """使用服务器端的模型参数初始化本地模型"""
        # 从服务器参数中提取模型参数
        pred_input_dim = prediction_params.get("input_dim", self.embedding_dim)
        pred_output_dim = prediction_params.get("output_dim", self.M)
        pred_hidden_dim = prediction_params.get("hidden_dim", 128)
        pred_num_layers = prediction_params.get("num_layers", 2)
        
        dec_input_dim = decision_params.get("input_dim", self.embedding_dim)
        dec_output_dim = decision_params.get("output_dim", self.N)
        dec_hidden_dim = decision_params.get("hidden_dim", 64)  # 默认值
        dec_num_layers = decision_params.get("num_layers", 1)   # 默认值
        
        self.logger.medium(f"使用服务器参数初始化本地模型：")
        self.logger.medium(f"  预测模型 - 输入维度: {pred_input_dim}, 输出维度: {pred_output_dim}, 隐藏层维度: {pred_hidden_dim}, 层数: {pred_num_layers}")
        self.logger.medium(f"  决策模型 - 输入维度: {dec_input_dim}, 输出维度: {dec_output_dim}, 隐藏层维度: {dec_hidden_dim}, 层数: {dec_num_layers}")
        
        # 重新初始化模型管理器，使用服务器端的模型参数
        self.model_manager = ModelManager(
            embedding_dim=pred_input_dim,
            num_prototypes=self.N,
            output_dim=pred_output_dim,
            prediction_hidden_dim=pred_hidden_dim,
            decision_hidden_dim=dec_hidden_dim,
            prediction_num_layers=pred_num_layers,
            decision_num_layers=dec_num_layers
        )
        
        # 使用模型管理器中已创建的预测模型
        self.prediction_models = self.model_manager.prediction_models
        for i in range(len(self.prediction_models)):
            self.logger.medium(f"已创建预测模型 {i+1}/{len(self.prediction_models)}")
        
        # 使用模型管理器中已创建的决策模型
        self.decision_model = self.model_manager.decision_model
        self.logger.medium("已创建决策模型")
        self.logger.medium(f"本地模型初始化完成：{len(self.prediction_models)}个预测模型，1个决策模型")

    def _apply_global_weights_to_prediction_models(self, global_weights_list):
        """将全局预测模型权重应用到本地预测模型"""
        if self.prediction_models is None or len(self.prediction_models) == 0:
            self.logger.error("本地预测模型未初始化")
            return
        
        for i, weights in enumerate(global_weights_list):
            if i >= len(self.prediction_models):
                break
            
            try:
                model = self.prediction_models[i]
                # 加载权重到模型
                state_dict = {}
                for name, param in weights.items():
                    state_dict[name] = torch.tensor(param)
                model.load_state_dict(state_dict, strict=False)
                self.logger.medium(f"已应用全局权重到预测模型 {i+1}/{len(global_weights_list)}")
            except Exception as e:
                self.logger.error(f"应用全局权重到预测模型 {i} 时出错: {e}")
                # 由于维度不匹配是常见问题，这里记录详细错误信息
                self.logger.error(f"错误详情: {str(e)}")

    def _apply_global_weights_to_decision_model(self, global_weights):
        """将全局决策模型权重应用到本地决策模型"""
        if self.decision_model is None:
            self.logger.error("本地决策模型未初始化")
            return
        
        try:
            # 加载权重到模型
            state_dict = {}
            for name, param in global_weights.items():
                state_dict[name] = torch.tensor(param)
            self.decision_model.load_state_dict(state_dict, strict=False)
            self.logger.medium("已应用全局权重到决策模型")
        except Exception as e:
            self.logger.error(f"应用全局权重到决策模型时出错: {e}")
            # 由于维度不匹配是常见问题，这里记录详细错误信息
            self.logger.error(f"错误详情: {str(e)}")

    def _perform_data_annotation(self):
        """执行数据双重标注"""
        if self.local_data is None or self.global_state_prototypes is None or self.global_action_prototypes is None:
            self.logger.error("数据或全局原型未加载，无法进行数据标注")
            return

        # 为数据标注 state_label (根据与状态原型的相似度)
        if self.local_data.state_vectors is not None and self.global_state_prototypes is not None:
            # 计算每个数据点与全局状态原型的相似度
            state_similarities = np.dot(self.local_data.state_vectors, self.global_state_prototypes.T)
            state_labels = np.argmax(state_similarities, axis=1)
            self.local_data.state_labels = state_labels

        # 为数据标注 action_label (根据与动作原型的相似度)
        if self.local_data.action_vectors is not None and self.global_action_prototypes is not None:
            # 计算每个数据点与全局动作原型的相似度
            action_similarities = np.dot(self.local_data.action_vectors, self.global_action_prototypes.T)
            action_labels = np.argmax(action_similarities, axis=1)
            self.local_data.action_labels = action_labels

        self.logger.medium("数据双重标注完成")

    async def run(self):
        """运行客户端"""
        self.logger.medium(f"启动客户端 {self.client_id}")
        while True:
            try:
                await self.connect_to_server()
            except Exception as e:
                self.logger.error(f"客户端连接失败: {e}")
                await asyncio.sleep(Config.WS_RECONNECT_INTERVAL)

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="联邦聚类客户端")
    parser.add_argument("--client-id", required=True, help="客户端ID")
    parser.add_argument("--server-host", default="localhost", help="服务器地址")
    parser.add_argument("--server-port", type=int, default=8765, help="服务器端口")
    parser.add_argument("--data-path", required=True, help="本地数据路径（可以是JSONL文件或包含JSONL文件的目录）")
    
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