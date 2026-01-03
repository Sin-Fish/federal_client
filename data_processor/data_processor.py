"""
联邦学习系统客户端数据处理模块
负责本地数据的加载、预处理和特征提取
"""
import json
import pickle
import os
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler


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


class DataProcessor:
    """数据处理类，负责数据加载、预处理和特征提取"""
    
    def __init__(self, embedding_model, browser_keywords: List[str] = None):
        self.embedding_model = embedding_model
        self.browser_keywords = browser_keywords or ["chrome", "firefox", "edge", "safari", "opera"]
    
    def load_local_data(self, data_path: str) -> LocalDataInfo:
        """加载本地数据"""
        raw_data = []
        state_path_strings = []
        action_path_strings = []
        
        # 读取JSONL格式的数据
        with open(data_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue  # 跳过空行
                
                try:
                    record = json.loads(line)
                    
                    # 跳过元数据行
                    if record.get("type") == "metadata":
                        continue
                    
                    # 提取环境信息
                    environment = record.get("environment", {})
                    process = environment.get("process_name", "unknown")
                    window = environment.get("window_title", "unknown")
                    
                    # 提取事件类型作为操作
                    event_type = record.get("event_type", "unknown")
                    
                    # 如果是键盘事件，包含按键信息
                    if "keyboard_event" in record and record["keyboard_event"]:
                        key_info = record["keyboard_event"].get("key", "")
                        if key_info:
                            action = f"{event_type}_{key_info}"
                        else:
                            action = event_type
                    # 如果是鼠标事件，包含按钮信息
                    elif "mouse_event" in record and record["mouse_event"]:
                        button_info = record["mouse_event"].get("button", "")
                        if button_info:
                            action = f"{event_type}_{button_info}"
                        else:
                            action = event_type
                    else:
                        action = event_type
                    
                    # 添加到原始数据
                    raw_data.append((process, window, action))
                    
                    # 构建状态路径字符串（进程-窗口）
                    state_path = f"{process}_{window}"
                    state_path_strings.append(state_path)
                    
                    # 根据进程类型构建动作路径字符串
                    if any(keyword in process.lower() for keyword in self.browser_keywords):
                        # 浏览器相关动作: 进程-一级窗口-操作
                        action_path = f"{process}_{window}_{action}"
                    else:
                        # 非浏览器动作: 进程-操作
                        action_path = f"{process}_{action}"
                    action_path_strings.append(action_path)
                    
                except json.JSONDecodeError:
                    print(f"警告: 第 {line_num} 行不是有效的JSON格式，已跳过")
                    continue
                except Exception as e:
                    print(f"警告: 处理第 {line_num} 行时出错: {e}，已跳过")
                    continue
        
        return LocalDataInfo(
            raw_data=raw_data,
            state_path_strings=state_path_strings,
            action_path_strings=action_path_strings
        )
    
    def preprocess_data(self, local_data: LocalDataInfo) -> LocalDataInfo:
        """预处理数据，生成嵌入向量"""
        # 生成状态向量
        state_vectors = self.embedding_model.encode(local_data.state_path_strings)
        local_data.state_vectors = state_vectors
        
        # 生成动作向量
        action_vectors = self.embedding_model.encode(local_data.action_path_strings)
        local_data.action_vectors = action_vectors
        
        return local_data
    
    def cluster_local_data(self, local_data: LocalDataInfo, n_state_clusters: int = 5, n_action_clusters: Optional[int] = None) -> LocalDataInfo:
        """对本地数据进行聚类"""
        # 获取唯一的进程数来计算动作聚类数
        unique_processes = set()
        for process, _, _ in local_data.raw_data:
            unique_processes.add(process)
        
        # 如果没有指定动作聚类数，则使用进程数*2
        if n_action_clusters is None:
            n_action_clusters = len(unique_processes) * 2
        
        # 对状态向量进行聚类
        if local_data.state_vectors is not None:
            n_clusters = min(n_state_clusters, len(local_data.state_vectors))
            if n_clusters > 0:
                kmeans_states = KMeans(n_clusters=n_clusters, random_state=42)
                state_labels = kmeans_states.fit_predict(local_data.state_vectors)
                local_data.state_labels = state_labels
        
        # 对动作向量进行聚类
        if local_data.action_vectors is not None:
            n_clusters = min(n_action_clusters, len(local_data.action_vectors))
            if n_clusters > 0:
                kmeans_actions = KMeans(n_clusters=n_clusters, random_state=42)
                action_labels = kmeans_actions.fit_predict(local_data.action_vectors)
                local_data.action_labels = action_labels
        
        return local_data