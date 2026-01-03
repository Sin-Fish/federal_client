# 联邦学习客户端

基于分层联邦聚类的个性化行为预测系统 - 客户端

## 功能
- 本地数据处理与特征提取
- 本地双聚类（状态聚类+动作聚类）
- 个性化LSTM模型训练
- 与服务器端通信
- 模型更新上传

## 启动方法

### 基本启动
```bash
cd federal_client
python client.py --client-id <client_id> --data-path <data_path>
```

### 参数说明
- `--client-id`：必需，客户端唯一标识符
- `--server-host`：可选，服务器地址，默认为localhost
- `--server-port`：可选，服务器端口，默认为8765
- `--data-path`：必需，本地数据路径

### 数据路径说明
- 指向单个 `.jsonl` 文件：加载该文件作为训练数据
- 指向目录：自动读取目录下所有 `.jsonl` 文件并合并为统一数据集

### 示例
```bash
# 使用单个JSONL文件
python client.py --client-id client1 --data-path /path/to/your/data.jsonl

# 使用包含JSONL文件的目录
python client.py --client-id client2 --data-path /path/to/your/data/directory

# 指定服务器地址和端口
python client.py --client-id client1 --server-host 192.168.1.100 --server-port 9000 --data-path /path/to/data
```

## 数据格式
支持JSONL格式数据，每行一个JSON对象，包含：
- `environment.process_name`：进程名称
- `environment.window_title`：窗口标题
- `event_type`：事件类型（mouse_click, key_press等）
- 事件详细信息（如`keyboard_event.key`或`mouse_event.button`）

## 工作流程
1. 连接到服务器并发送数据指纹
2. 执行本地双聚类（状态和动作）
3. 接收全局原型并进行双重标注
4. 训练N个预测模型和1个决策模型
5. 上传模型更新到服务器