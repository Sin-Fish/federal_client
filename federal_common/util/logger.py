import logging
import os
from enum import Enum
from typing import Any, Dict, Optional


class LogLevel(Enum):
    """日志级别枚举"""
    RELEASE = 1  # 最少的日志输出，仅关键信息
    SHALLOW = 2  # 基本操作日志
    MEDIUM = 3   # 详细流程日志
    DEEP = 4     # 最详细的调试日志，包括内部状态等


class LoggerManager:
    """日志管理器，支持不同级别的日志输出"""
    
    def __init__(self, name: str, log_level: Optional[LogLevel] = None):
        self.name = name
        self.logger = logging.getLogger(name)
        
        # 设置默认处理器
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.DEBUG)
        
        # 确定日志级别
        if log_level is None:
            level_name = os.getenv("LOG_LEVEL", "MEDIUM").upper()
            self.log_level = LogLevel[level_name]
        else:
            self.log_level = log_level
    
    def _should_log(self, level: LogLevel) -> bool:
        """判断是否应该记录指定级别的日志"""
        return self.log_level.value >= level.value
    
    def release(self, message: str, *args, **kwargs) -> None:
        """发布级别日志 - 仅记录关键信息"""
        if self._should_log(LogLevel.RELEASE):
            self.logger.info(message, *args, **kwargs)
    
    def shallow(self, message: str, *args, **kwargs) -> None:
        """浅层级别日志 - 记录基本操作"""
        if self._should_log(LogLevel.SHALLOW):
            self.logger.info(message, *args, **kwargs)
    
    def medium(self, message: str, *args, **kwargs) -> None:
        """中等级别日志 - 记录详细流程"""
        if self._should_log(LogLevel.MEDIUM):
            self.logger.info(message, *args, **kwargs)
    
    def deep(self, message: str, *args, **kwargs) -> None:
        """深度级别日志 - 记录详细调试信息"""
        if self._should_log(LogLevel.DEEP):
            self.logger.debug(message, *args, **kwargs)
    
    def warning(self, message: str, *args, **kwargs) -> None:
        """警告级别日志 - 总是记录警告信息"""
        self.logger.warning(message, *args, **kwargs)
    
    def error(self, message: str, *args, **kwargs) -> None:
        """错误级别日志 - 总是记录错误信息"""
        self.logger.error(message, *args, **kwargs)
    
    def critical(self, message: str, *args, **kwargs) -> None:
        """严重错误级别日志 - 总是记录严重错误"""
        self.logger.critical(message, *args, **kwargs)


# 创建默认日志管理器
def get_logger(name: str, log_level: Optional[LogLevel] = None) -> LoggerManager:
    """获取日志管理器实例"""
    return LoggerManager(name, log_level)


# 示例使用
if __name__ == "__main__":
    # 设置环境变量示例
    os.environ["LOG_LEVEL"] = "DEEP"
    
    # 创建日志管理器
    log = get_logger("test_logger")
    
    # 测试不同级别的日志
    log.release("这是发布级别的日志")
    log.shallow("这是浅层级别的日志")
    log.medium("这是中等级别的日志")
    log.deep("这是深度级别的日志")
    log.warning("这是警告信息")
    log.error("这是错误信息")