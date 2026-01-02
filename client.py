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

# 导入自定义模块（需要你实现）
try:
    from models.embedding_model import EmbeddingModel
    from models.lstm_models import PredictionLSTM, DecisionLSTM
    from utils.clustering import adaptive_kmeans, compute_elbow
    from utils.data_processor import (
        load_local_data, 
        preprocess_behavior_string,
        generate_data_fingerprint
    )
except ImportError:
    # 临时定义，确保代码可运行
    class EmbeddingModel:
        def __init__(self): 
            self.dimension = 384
            self.model = None
        def get_dimension(self): return self.dimension
        def encode(self, texts): 
            # 模拟嵌入，实际应使用预训练模型
            return np.random.randn(len(texts), self.dimension).astype(np.float32)
    
    class PredictionLSTM(nn.Module):
        def __init__(self, input_dim, output_dim):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, 128, batch_first=True, num_layers=2)
            self.dropout = nn.Dropout(0.3)
            self.fc = nn.Linear(128, output_dim)
        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            last_output = lstm_out[:, -1, :]
            return self.fc(self.dropout(last_output))
    
    class DecisionLSTM(nn.Module):
        def __init__(self, input_dim, output_dim):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, 64, batch_first=True, num_layers=1)
            self.fc = nn.Linear(64, output_dim)
        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            last_output = lstm_out[:, -1, :]
            return self.fc(last_output)

@dataclass
class LocalDataInfo:
    """本地数据信息"""
    raw_data: List[Tuple[str, str, str]]  # (进程, 窗口, 操作)
    state_path_strings: List[str]         # 进程-窗口 拼接
    action_path_strings: List[str]        # 根据进程类型拼接
    state_vectors: Optional[np.ndarray] = None      # 状态向量 [num_samples, dim]
    action_vectors: Optional[np.ndarray] = None     # 动作向量 [num_samples, dim]
    state_labels: Optional[np.ndarray] = None       # 状态类别标签
    action_labels: Optional[np.ndarray] = None      # 动作类别标签

class FederatedClusteringClient:
    def __init__(self, 
                 client_id: str,
                 server_host: str = "localhost",
                 server_port: int = 8765,
                 data_path: str = "./local_data.json"):
        self.client_id = client_id
        self.server_uri = f"ws://{server_host}:{server_port}"
        self.data_path = data_path
        
        # 服务器通信
        self.websocket: Optional[websockets.WebSocketClientProtocol] = None
        self.connected = False
        
        # 数据与模型
        self.local_data: Optional[LocalDataInfo] = None
        self.embedding_model: Optional[EmbeddingModel] = None
        self.embedding_dim: Optional[int] = None
        self.browser_keywords = ["chrome", "firefox", "edge", "safari", "opera"]
        
        # 全局原型与模型
        self.global_state_prototypes: Optional[np.ndarray] = None  # [N, dim]
        self.global_action_prototypes: Optional[np.ndarray] = None # [M, dim]
        self.N: Optional[int] = None
        self.M: Optional[int] = None
        
        self.prediction_models: Optional[List[PredictionLSTM]] = None    # N个预测模型
        self.decision_model: Optional[DecisionLSTM] = None               # 1个决策模型
        self.model_version = "v0"
        
        # 训练配置
        self.epochs_per_round = 3
        self.batch_size = 32
        self.sequence_length = 20
        self.learning_rate = 0.001
        
        # 本地状态
        self.is_training = False
        self.current_round = 0
        self.data_fingerprint = ""
        
        # 路径管理
        self.checkpoint_dir = Path(f"./checkpoints/{client_id}")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(f"FedClusterClient-{client_id}")
        
        # 心跳相关
        self.heartbeat_interval = 20  # 秒
        self.heartbeat_task: Optional[asyncio.Task] = None

    def _load_or_create_embedding_model(self) -> EmbeddingModel:
        """加载或创建嵌入模型"""
        model_path = self.checkpoint_dir / "embedding_model.pth"
        model = EmbeddingModel()
        
        if model_path.exists():
            try:
                # 加载模型状态（如果有的话）
                pass
            except Exception as e:
                self.logger.warning(f"加载嵌入模型失败: {e}, 使用新模型")
        
        self.embedding_dim = model.get_dimension()
        self.logger.info(f"嵌入模型已加载，维度: {self.embedding_dim}")
        return model

    def _load_local_data(self) -> LocalDataInfo:
        """加载并预处理本地数据"""
        self.logger.info(f"从 {self.data_path} 加载本地数据")
        
        try:
            # 假设数据格式: [{"process": "chrome", "window": "gmail", "action": "key_s"}, ...]
            with open(self.data_path, 'r') as f:
                raw_records = json.load(f)
        except FileNotFoundError:
            self.logger.warning(f"数据文件不存在: {self.data_path}, 生成模拟数据")
            raw_records = self._generate_mock_data()
        
        # 提取原始数据
        raw_data = []
        state_path_strings = []
        action_path_strings = []
        
        for record in raw_records:
            process = record.get("process", "").lower()
            window = record.get("window", "")
            action = record.get("action", "")
            
            if not all([process, window, action]):
                continue
                
            raw_data.append((process, window, action))
            
            # 状态路径：进程-窗口
            primary_window = window.split()[0] if window else "main"  # 简化：取第一个词
            state_path = f"{process}-{primary_window}"
            state_path_strings.append(state_path)
            
            # 动作路径：根据进程类型处理
            if any(keyword in process for keyword in self.browser_keywords):
                # 浏览器：进程-窗口-操作
                action_path = f"{process}-{primary_window}-{action}"
            else:
                # 非浏览器：进程-操作
                action_path = f"{process}-{action}"
            action_path_strings.append(action_path)
        
        self.logger.info(f"加载了 {len(raw_data)} 条有效数据记录")
        return LocalDataInfo(
            raw_data=raw_data,
            state_path_strings=state_path_strings,
            action_path_strings=action_path_strings
        )

    def _generate_mock_data(self, num_samples=1000) -> List[Dict]:
        """生成模拟数据用于测试"""
        mock_data = []
        processes = ["chrome", "vscode", "terminal", "word", "slack"]
        actions = ["key_s", "key_a", "mouse_click", "mouse_scroll", "key_enter"]
        
        for i in range(num_samples):
            process = np.random.choice(processes)
            
            if "chrome" in process:
                windows = ["gmail", "youtube", "github", "chatgpt", "docs"]
                window = np.random.choice(windows)
            else:
                window = "main"
            
            action = np.random.choice(actions)
            
            mock_data.append({
                "process": process,
                "window": window,
                "action": action
            })
        
        # 保存模拟数据
        with open(self.data_path, 'w') as f:
            json.dump(mock_data, f, indent=2)
        
        self.logger.info(f"已生成 {num_samples} 条模拟数据并保存到 {self.data_path}")
        return mock_data

    def _compute_data_fingerprint(self) -> str:
        """计算数据指纹（用于检测数据变化）"""
        if not self.local_data:
            return ""
        
        # 使用所有字符串的哈希
        all_strings = (
            self.local_data.state_path_strings + 
            self.local_data.action_path_strings
        )
        content = "||".join(sorted(all_strings))
        return hashlib.sha256(content.encode()).hexdigest()

    def _perform_local_clustering(self) -> Tuple[np.ndarray, np.ndarray]:
        """执行本地双聚类"""
        if not self.local_data or not self.embedding_model:
            raise ValueError("数据或模型未加载")
        
        # 1. 向量化
        self.logger.info("开始向量化本地数据...")
        self.local_data.state_vectors = self.embedding_model.encode(
            self.local_data.state_path_strings
        )
        self.local_data.action_vectors = self.embedding_model.encode(
            self.local_data.action_path_strings
        )
        
        # 2. 状态聚类（使用肘部法则确定K）
        self.logger.info("执行状态聚类...")
        state_vectors = self.local_data.state_vectors
        
        # 使用肘部法则确定最佳K值（范围2-10）
        if len(state_vectors) > 100:
            k_range = range(2, min(11, len(state_vectors)//10))
            best_k = 5  # 简化：使用固定值，实际应计算肘部
        else:
            best_k = min(3, len(state_vectors))
        
        state_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        state_labels = state_kmeans.fit_predict(state_vectors)
        state_centers = state_kmeans.cluster_centers_
        
        self.local_data.state_labels = state_labels
        
        # 3. 动作聚类（区分浏览器/非浏览器）
        self.logger.info("执行动作聚类...")
        action_vectors = self.local_data.action_vectors
        
        # 分析进程类型
        browser_indices = []
        non_browser_indices = []
        
        for i, (process, _, _) in enumerate(self.local_data.raw_data):
            if any(keyword in process for keyword in self.browser_keywords):
                browser_indices.append(i)
            else:
                non_browser_indices.append(i)
        
        # 对浏览器和非浏览器分别聚类（可选）
        if browser_indices and non_browser_indices:
            # 分别聚类
            browser_vectors = action_vectors[browser_indices]
            non_browser_vectors = action_vectors[non_browser_indices]
            
            # 浏览器聚类
            if len(browser_vectors) > 10:
                browser_k = min(10, len(browser_vectors)//5)
                browser_kmeans = KMeans(n_clusters=browser_k, random_state=42)
                browser_labels = browser_kmeans.fit_predict(browser_vectors)
                browser_centers = browser_kmeans.cluster_centers_
            else:
                browser_centers = browser_vectors
            
            # 非浏览器聚类
            if len(non_browser_vectors) > 5:
                non_browser_k = min(5, len(non_browser_vectors)//5)
                non_browser_kmeans = KMeans(n_clusters=non_browser_k, random_state=42)
                non_browser_labels = non_browser_kmeans.fit_predict(non_browser_vectors)
                non_browser_centers = non_browser_kmeans.cluster_centers_
            else:
                non_browser_centers = non_browser_vectors
            
            # 合并中心
            if len(browser_centers) > 0 and len(non_browser_centers) > 0:
                action_centers = np.vstack([browser_centers, non_browser_centers])
            elif len(browser_centers) > 0:
                action_centers = browser_centers
            else:
                action_centers = non_browser_centers
        else:
            # 统一聚类
            k_action = min(10, len(action_vectors)//10)
            k_action = max(2, k_action)
            action_kmeans = KMeans(n_clusters=k_action, random_state=42)
            action_labels = action_kmeans.fit_predict(action_vectors)
            action_centers = action_kmeans.cluster_centers_
        
        self.logger.info(f"本地聚类完成: 状态中心 {len(state_centers)} 个, 动作中心 {len(action_centers)} 个")
        return state_centers, action_centers

    def _assign_labels_by_prototypes(self):
        """使用全局原型为本地数据重新标注"""
        if (not self.global_state_prototypes or 
            not self.global_action_prototypes or
            not self.local_data.state_vectors is not None):
            return
        
        self.logger.info("使用全局原型重新标注数据...")
        
        # 状态标注：找到最近的状态原型
        state_vectors = self.local_data.state_vectors
        state_distances = np.linalg.norm(
            state_vectors[:, np.newaxis] - self.global_state_prototypes[np.newaxis, :], 
            axis=2
        )
        self.local_data.state_labels = np.argmin(state_distances, axis=1)
        
        # 动作标注：找到最近的动作原型
        action_vectors = self.local_data.action_vectors
        action_distances = np.linalg.norm(
            action_vectors[:, np.newaxis] - self.global_action_prototypes[np.newaxis, :], 
            axis=2
        )
        self.local_data.action_labels = np.argmin(action_distances, axis=1)
        
        # 统计每个状态类别的数据量
        self.state_data_counts = [
            np.sum(self.local_data.state_labels == i) 
            for i in range(self.N)
        ]
        
        self.logger.info(f"数据标注完成，状态分布: {self.state_data_counts}")

    def _prepare_training_data(self) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        """为每个状态类别准备训练数据"""
        if (self.local_data.state_labels is None or 
            self.local_data.action_labels is None):
            raise ValueError("数据未标注")
        
        training_data = {}
        
        # 为每个状态类别准备序列数据
        for state_id in range(self.N):
            # 获取属于该状态的所有数据索引
            state_indices = np.where(self.local_data.state_labels == state_id)[0]
            
            if len(state_indices) < self.sequence_length * 2:
                continue  # 数据太少
            
            # 按时间顺序排序（假设数据是按时间顺序的）
            state_indices = sorted(state_indices)
            
            sequences = []
            labels = []
            
            # 创建滑动窗口序列
            for i in range(len(state_indices) - self.sequence_length):
                seq_indices = state_indices[i:i + self.sequence_length]
                
                # 构建输入序列：状态向量 + 动作向量 的拼接
                seq_vectors = []
                for idx in seq_indices:
                    state_vec = self.local_data.state_vectors[idx]
                    action_vec = self.local_data.action_vectors[idx]
                    combined = np.concatenate([state_vec, action_vec])
                    seq_vectors.append(combined)
                
                sequences.append(seq_vectors)
                
                # 标签：下一个动作
                next_idx = state_indices[i + self.sequence_length]
                labels.append(self.local_data.action_labels[next_idx])
            
            if sequences:
                sequences_tensor = torch.tensor(sequences, dtype=torch.float32)
                labels_tensor = torch.tensor(labels, dtype=torch.long)
                training_data[state_id] = (sequences_tensor, labels_tensor)
                
                self.logger.debug(f"状态 {state_id}: {len(sequences)} 个序列")
        
        return training_data

    def _prepare_decision_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """为决策模型准备训练数据"""
        if (self.local_data.state_labels is None or 
            len(self.local_data.state_vectors) < self.sequence_length * 2):
            return None, None
        
        # 使用所有数据训练决策模型
        all_indices = list(range(len(self.local_data.state_labels)))
        
        sequences = []
        labels = []
        
        for i in range(len(all_indices) - self.sequence_length):
            seq_indices = all_indices[i:i + self.sequence_length]
            
            # 输入：状态向量序列
            seq_vectors = self.local_data.state_vectors[seq_indices]
            sequences.append(seq_vectors)
            
            # 标签：下一个状态
            next_idx = all_indices[i + self.sequence_length]
            labels.append(self.local_data.state_labels[next_idx])
        
        if sequences:
            sequences_tensor = torch.tensor(sequences, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.long)
            return sequences_tensor, labels_tensor
        
        return None, None

    def _train_local_models(self, training_data: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
                          decision_data: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, Any]:
        """训练本地模型"""
        self.logger.info("开始本地模型训练...")
        
        updates = {}
        
        # 1. 训练每个状态的预测模型
        for state_id, (sequences, labels) in training_data.items():
            if state_id >= len(self.prediction_models):
                continue
                
            model = self.prediction_models[state_id]
            model.train()
            
            # 保存初始权重
            initial_state = {
                k: v.clone().detach()
                for k, v in model.state_dict().items()
            }
            
            # 训练
            optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
            criterion = nn.CrossEntropyLoss()
            
            dataset = TensorDataset(sequences, labels)
            dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            
            for epoch in range(self.epochs_per_round):
                total_loss = 0
                for batch_seq, batch_labels in dataloader:
                    optimizer.zero_grad()
                    outputs = model(batch_seq)
                    loss = criterion(outputs, batch_labels)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                
                self.logger.debug(f"状态模型 {state_id}, Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")
            
            # 计算权重更新（本地权重 - 初始权重）
            final_state = model.state_dict()
            state_updates = {}
            for key in initial_state:
                state_updates[key] = (final_state[key] - initial_state[key]).cpu().numpy()
            
            updates[f"state_{state_id}"] = state_updates
        
        # 2. 训练决策模型
        if decision_data[0] is not None:
            sequences, labels = decision_data
            
            self.decision_model.train()
            initial_state = {
                k: v.clone().detach()
                for k, v in self.decision_model.state_dict().items()
            }
            
            optimizer = optim.Adam(self.decision_model.parameters(), lr=self.learning_rate)
            criterion = nn.CrossEntropyLoss()
            
            dataset = TensorDataset(sequences, labels)
            dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            
            for epoch in range(self.epochs_per_round):
                total_loss = 0
                for batch_seq, batch_labels in dataloader:
                    optimizer.zero_grad()
                    outputs = self.decision_model(batch_seq)
                    loss = criterion(outputs, batch_labels)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                
                self.logger.debug(f"决策模型, Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")
            
            # 计算权重更新
            final_state = self.decision_model.state_dict()
            decision_updates = {}
            for key in initial_state:
                decision_updates[key] = (final_state[key] - initial_state[key]).cpu().numpy()
            
            updates["decision"] = decision_updates
        
        self.logger.info("本地训练完成")
        return updates

    async def send_heartbeat(self):
        """定期发送心跳"""
        while self.connected and self.websocket:
            try:
                await asyncio.sleep(self.heartbeat_interval)
                await self.websocket.send(json.dumps({
                    "type": "heartbeat",
                    "client_id": self.client_id,
                    "timestamp": datetime.now().isoformat()
                }))
            except Exception as e:
                self.logger.error(f"发送心跳失败: {e}")
                break

    async def connect_to_server(self):
        """连接到服务器"""
        self.logger.info(f"连接到服务器 {self.server_uri}")
        
        try:
            self.websocket = await websockets.connect(
                self.server_uri,
                ping_interval=20,
                ping_timeout=40
            )
            self.connected = True
            
            # 启动心跳任务
            self.heartbeat_task = asyncio.create_task(self.send_heartbeat())
            
            return True
        except Exception as e:
            self.logger.error(f"连接服务器失败: {e}")
            return False

    async def register_with_server(self):
        """向服务器注册"""
        if not self.connected or not self.websocket:
            raise ConnectionError("未连接到服务器")
        
        # 加载本地数据
        self.local_data = self._load_local_data()
        self.data_fingerprint = self._compute_data_fingerprint()
        
        # 加载嵌入模型
        self.embedding_model = self._load_or_create_embedding_model()
        
        # 发送注册请求
        registration_msg = {
            "type": "registration",
            "client_id": self.client_id,
            "data_fingerprint": self.data_fingerprint
        }
        
        await self.websocket.send(json.dumps(registration_msg))
        
        # 等待响应
        response = await self.websocket.recv()
        response_data = json.loads(response)
        
        if response_data.get("type") == "registration_response":
            self.logger.info("客户端注册成功")
            
            # 检查嵌入模型是否需要更新
            server_model_hash = response_data.get("embedding_model_hash")
            # 这里应比较哈希并下载新模型（简化实现）
            
            return True
        else:
            self.logger.error("注册失败")
            return False

    async def perform_local_clustering_and_upload(self):
        """执行本地聚类并上传中心"""
        self.logger.info("开始本地聚类...")
        
        # 执行双聚类
        state_centers, action_centers = self._perform_local_clustering()
        
        # 上传聚类中心
        upload_msg = {
            "type": "cluster_upload",
            "client_id": self.client_id,
            "state_centers": state_centers.tolist(),
            "action_centers": action_centers.tolist()
        }
        
        await self.websocket.send(json.dumps(upload_msg))
        
        # 等待确认
        response = await self.websocket.recv()
        response_data = json.loads(response)
        
        if response_data.get("type") == "cluster_upload_response":
            self.logger.info("聚类中心上传成功")
            return True
        else:
            self.logger.error("聚类中心上传失败")
            return False

    async def handle_training_ready(self, message: Dict):
        """处理训练就绪指令"""
        self.logger.info("收到训练就绪指令")
        
        # 解析全局原型
        self.global_state_prototypes = np.array(message.get("state_prototypes", []))
        self.global_action_prototypes = np.array(message.get("action_prototypes", []))
        self.N = message.get("N", 5)
        self.M = message.get("M", 50)
        self.model_version = message.get("model_version", "v0")
        self.current_round = message.get("round", 0)
        
        self.logger.info(f"全局原型: {self.N} 个状态, {self.M} 个动作")
        
        # 初始化模型
        input_dim = message.get("embedding_dim", 384) * 2  # 状态+动作拼接
        self.prediction_models = [
            PredictionLSTM(input_dim=input_dim, output_dim=self.M)
            for _ in range(self.N)
        ]
        
        decision_input_dim = message.get("embedding_dim", 384)
        self.decision_model = DecisionLSTM(
            input_dim=decision_input_dim, 
            output_dim=self.N
        )
        
        # 检查模型哈希（应下载新模型）
        server_prediction_hashes = message.get("prediction_model_hashes", [])
        server_decision_hash = message.get("decision_model_hash", "")
        
        # 这里应比较哈希并下载模型（简化实现）
        
        # 使用全局原型重新标注数据
        self._assign_labels_by_prototypes()

    async def handle_model_distribution(self, message: Dict):
        """处理模型分发指令"""
        self.logger.info(f"收到模型分发指令，第 {message.get('round')} 轮")
        
        # 实际应下载模型权重（这里简化）
        self.current_round = message.get("round", 0)
        self.is_training = True
        
        # 准备训练数据
        training_data = self._prepare_training_data()
        decision_data = self._prepare_decision_data()
        
        if not training_data:
            self.logger.warning("没有足够的训练数据")
            return
        
        # 训练本地模型
        updates = self._train_local_models(training_data, decision_data)
        
        # 上传模型更新
        update_msg = {
            "type": "model_update",
            "client_id": self.client_id,
            "round": self.current_round,
            "updates": {k: {k2: v2.tolist() for k2, v2 in v.items()} 
                       for k, v in updates.items()},  # 转换为可JSON序列化
            "data_counts": self.state_data_counts if hasattr(self, 'state_data_counts') else []
        }
        
        await self.websocket.send(json.dumps(update_msg))
        
        # 等待确认
        response = await self.websocket.recv()
        response_data = json.loads(response)
        
        if response_data.get("type") == "update_received":
            self.logger.info(f"第 {self.current_round} 轮模型更新上传成功")
            self.is_training = False

    async def handle_training_complete(self, message: Dict):
        """处理训练完成指令"""
        self.logger.info(f"联邦训练完成: {message.get('message')}")
        self.logger.info(f"总轮次: {message.get('total_rounds')}, 最终版本: {message.get('final_version')}")
        
        # 保存最终模型
        self._save_models()
        
    def _save_models(self):
        """保存模型到本地"""
        save_dir = self.checkpoint_dir / self.model_version
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存预测模型
        for i, model in enumerate(self.prediction_models):
            torch.save(model.state_dict(), save_dir / f"prediction_model_{i}.pth")
        
        # 保存决策模型
        torch.save(self.decision_model.state_dict(), save_dir / f"decision_model.pth")
        
        # 保存原型
        np.save(save_dir / "state_prototypes.npy", self.global_state_prototypes)
        np.save(save_dir / "action_prototypes.npy", self.global_action_prototypes)
        
        self.logger.info(f"模型已保存到 {save_dir}")

    async def listen_to_server(self):
        """监听服务器消息"""
        try:
            async for message in self.websocket:
                try:
                    data = json.loads(message)
                    msg_type = data.get("type")
                    
                    handlers = {
                        "training_ready": self.handle_training_ready,
                        "model_distribution": self.handle_model_distribution,
                        "training_complete": self.handle_training_complete,
                        "heartbeat_response": lambda msg: None,  # 忽略心跳响应
                    }
                    
                    if msg_type in handlers:
                        await handlers[msg_type](data)
                    else:
                        self.logger.warning(f"未知的消息类型: {msg_type}")
                        
                except json.JSONDecodeError:
                    self.logger.error("收到无效的JSON消息")
                except Exception as e:
                    self.logger.error(f"处理消息时出错: {e}", exc_info=True)
                    
        except ConnectionClosedOK:
            self.logger.info("连接正常关闭")
        except ConnectionClosedError as e:
            self.logger.error(f"连接异常关闭: {e}")
        finally:
            self.connected = False
            if self.heartbeat_task:
                self.heartbeat_task.cancel()

    async def run(self):
        """运行客户端"""
        self.logger.info(f"启动联邦聚类客户端 {self.client_id}")
        
        # 连接到服务器
        if not await self.connect_to_server():
            return
        
        # 注册到服务器
        if not await self.register_with_server():
            return
        
        # 执行本地聚类并上传
        if not await self.perform_local_clustering_and_upload():
            return
        
        self.logger.info("客户端初始化完成，等待服务器指令...")
        
        # 监听服务器消息
        await self.listen_to_server()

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