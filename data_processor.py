"""
数据处理模块
处理pt格式的特征数据，支持批量加载和内存优化
"""

import os
import gc
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Iterator
import logging

import numpy as np
import torch
import tqdm

logger = logging.getLogger(__name__)


class DataProcessor:
    """数据处理器，负责加载和预处理pt格式的特征数据"""
    
    def __init__(self, config):
        self.config = config
        self.data_dir = Path(config['data_dir'])
        self.batch_size = config.get('data_batch_size', 10000)  # 批处理大小
        self.max_memory_gb = config.get('max_memory_gb', 16)  # 最大内存使用(GB)
        
        # 检查数据目录
        if not self.data_dir.exists():
            raise FileNotFoundError(f"数据目录不存在: {self.data_dir}")
            
    def find_pt_files(self) -> List[Path]:
        """查找所有pt文件"""
        pt_files = list(self.data_dir.glob("*.pt"))
        if not pt_files:
            raise FileNotFoundError(f"在目录 {self.data_dir} 中未找到pt文件")
            
        logger.info(f"找到 {len(pt_files)} 个pt文件")
        return sorted(pt_files)
        
    def load_single_pt_file(self, pt_file: Path) -> Tuple[np.ndarray, List[str]]:
        """加载单个pt文件"""
        try:
            data = torch.load(pt_file, map_location='cpu')
            
            if not isinstance(data, dict):
                raise ValueError(f"pt文件格式错误，期望dict类型，得到 {type(data)}")
                
            # 提取图像路径和特征向量
            image_paths = list(data.keys())
            features = []
            
            for path in image_paths:
                feature = data[path]
                if isinstance(feature, torch.Tensor):
                    feature = feature.cpu().numpy()
                elif not isinstance(feature, np.ndarray):
                    feature = np.array(feature)
                    
                # 确保是1D向量
                if feature.ndim > 1:
                    feature = feature.flatten()
                    
                features.append(feature)
                
            features = np.array(features, dtype=np.float32)
            
            logger.info(f"加载文件 {pt_file.name}: {len(image_paths)} 个样本，特征维度: {features.shape[1]}")
            return features, image_paths
            
        except Exception as e:
            logger.error(f"加载文件 {pt_file} 时出错: {e}")
            raise
            
    def estimate_memory_usage(self, total_samples: int, feature_dim: int) -> float:
        """估算内存使用量(GB)"""
        # 特征数据：float32 = 4 bytes
        feature_memory = total_samples * feature_dim * 4
        
        # 额外开销（中间变量、梯度等）
        overhead_factor = 2.0
        
        total_memory = feature_memory * overhead_factor / (1024**3)  # 转换为GB
        return total_memory
        
    def load_all_features(self) -> Tuple[np.ndarray, List[str]]:
        """加载所有特征数据"""
        pt_files = self.find_pt_files()
        
        # 首先统计总样本数和特征维度
        total_samples = 0
        feature_dim = None
        
        logger.info("统计数据规模...")
        for pt_file in tqdm.tqdm(pt_files, desc="统计数据"):
            data = torch.load(pt_file, map_location='cpu', weights_only=False)
            if feature_dim is None:
                # 获取特征维度
                first_key = next(iter(data.keys()))
                first_feature = data[first_key]
                if isinstance(first_feature, torch.Tensor):
                    first_feature = first_feature.cpu().numpy()
                if first_feature.ndim > 1:
                    first_feature = first_feature.flatten()
                feature_dim = len(first_feature)
                
            total_samples += len(data)
            del data  # 释放内存
            gc.collect()
            
        logger.info(f"数据统计完成: 总样本数 {total_samples}, 特征维度 {feature_dim}")
        
        # 估算内存使用
        estimated_memory = self.estimate_memory_usage(total_samples, feature_dim)
        logger.info(f"估算内存使用: {estimated_memory:.2f} GB")
        
        if estimated_memory > self.max_memory_gb:
            logger.warning(f"估算内存使用({estimated_memory:.2f} GB)超过限制({self.max_memory_gb} GB)")
            logger.info("将使用批量处理模式")
            return self.load_features_in_batches(pt_files, total_samples, feature_dim)
        else:
            return self.load_features_all_at_once(pt_files, total_samples, feature_dim)
            
    def load_features_all_at_once(self, pt_files: List[Path], total_samples: int, 
                                 feature_dim: int) -> Tuple[np.ndarray, List[str]]:
        """一次性加载所有特征"""
        logger.info("使用一次性加载模式")
        
        # 预分配数组
        all_features = np.empty((total_samples, feature_dim), dtype=np.float32)
        all_paths = []
        
        current_idx = 0
        for pt_file in tqdm.tqdm(pt_files, desc="加载数据"):
            features, paths = self.load_single_pt_file(pt_file)
            
            # 存储数据
            end_idx = current_idx + len(features)
            all_features[current_idx:end_idx] = features
            all_paths.extend(paths)
            
            current_idx = end_idx
            
        return all_features, all_paths
        
    def load_features_in_batches(self, pt_files: List[Path], total_samples: int, 
                               feature_dim: int) -> Tuple[np.ndarray, List[str]]:
        """批量加载特征（内存优化版本）"""
        logger.info("使用批量加载模式")
        
        # 创建内存映射文件来存储特征
        temp_dir = Path(self.config.get('temp_dir', './temp'))
        temp_dir.mkdir(exist_ok=True)
        
        feature_file = temp_dir / "features.npy"
        paths_file = temp_dir / "paths.txt"
        
        # 使用内存映射数组
        all_features = np.memmap(
            feature_file, dtype=np.float32, mode='w+', 
            shape=(total_samples, feature_dim)
        )
        
        all_paths = []
        current_idx = 0
        
        for pt_file in tqdm.tqdm(pt_files, desc="批量加载"):
            features, paths = self.load_single_pt_file(pt_file)
            
            # 存储到内存映射数组
            end_idx = current_idx + len(features)
            all_features[current_idx:end_idx] = features
            all_paths.extend(paths)
            
            current_idx = end_idx
            
            # 强制刷新到磁盘
            all_features.flush()
            
            # 清理内存
            del features
            gc.collect()
            
        # 保存路径信息
        with open(paths_file, 'w', encoding='utf-8') as f:
            for path in all_paths:
                f.write(f"{path}\n")
                
        logger.info(f"特征数据已保存至内存映射文件: {feature_file}")
        logger.info(f"路径信息已保存至: {paths_file}")
        
        return all_features, all_paths
        
    def create_data_iterator(self) -> Iterator[Tuple[np.ndarray, List[str]]]:
        """创建数据迭代器，用于流式处理大数据集"""
        pt_files = self.find_pt_files()
        
        for pt_file in pt_files:
            logger.info(f"处理文件: {pt_file.name}")
            yield self.load_single_pt_file(pt_file)
            
    def validate_data_format(self, sample_file: Path = None) -> bool:
        """验证数据格式"""
        pt_files = self.find_pt_files()
        
        # 如果未指定样本文件，使用第一个文件
        if sample_file is None:
            sample_file = pt_files[0]
            
        try:
            data = torch.load(sample_file, map_location='cpu')
            
            # 检查是否为字典
            if not isinstance(data, dict):
                logger.error(f"数据格式错误：期望dict，得到 {type(data)}")
                return False
                
            # 检查键值对
            if len(data) == 0:
                logger.error("数据为空")
                return False
                
            # 检查第一个样本的格式
            first_key = next(iter(data.keys()))
            first_value = data[first_key]
            
            # 检查键（图像路径）
            if not isinstance(first_key, str):
                logger.error(f"图像路径格式错误：期望str，得到 {type(first_key)}")
                return False
                
            # 检查值（特征向量）
            if isinstance(first_value, torch.Tensor):
                first_value = first_value.cpu().numpy()
            elif not isinstance(first_value, np.ndarray):
                first_value = np.array(first_value)
                
            if first_value.ndim == 0:
                logger.error("特征向量不能为标量")
                return False
                
            feature_dim = first_value.flatten().shape[0]
            logger.info(f"检测到特征维度: {feature_dim}")
            
            # 检查所有特征的维度一致性
            inconsistent_count = 0
            for key, value in data.items():
                if isinstance(value, torch.Tensor):
                    value = value.cpu().numpy()
                elif not isinstance(value, np.ndarray):
                    value = np.array(value)
                    
                current_dim = value.flatten().shape[0]
                if current_dim != feature_dim:
                    inconsistent_count += 1
                    if inconsistent_count <= 5:  # 只显示前5个错误
                        logger.warning(f"维度不一致: {key} -> {current_dim} (期望 {feature_dim})")
                        
            if inconsistent_count > 0:
                logger.error(f"发现 {inconsistent_count} 个维度不一致的样本")
                return False
                
            logger.info(f"数据格式验证通过: {len(data)} 个样本，特征维度 {feature_dim}")
            return True
            
        except Exception as e:
            logger.error(f"验证数据格式时出错: {e}")
            return False
            
    def get_data_statistics(self) -> Dict[str, any]:
        """获取数据集统计信息"""
        pt_files = self.find_pt_files()
        
        total_samples = 0
        total_files = len(pt_files)
        feature_dims = []
        file_sizes = []
        
        for pt_file in tqdm.tqdm(pt_files, desc="统计信息"):
            try:
                data = torch.load(pt_file, map_location='cpu')
                file_sample_count = len(data)
                total_samples += file_sample_count
                
                # 获取特征维度
                if data:
                    first_key = next(iter(data.keys()))
                    first_feature = data[first_key]
                    if isinstance(first_feature, torch.Tensor):
                        first_feature = first_feature.cpu().numpy()
                    feature_dim = first_feature.flatten().shape[0]
                    feature_dims.append(feature_dim)
                    
                # 获取文件大小
                file_size_mb = pt_file.stat().st_size / (1024 * 1024)
                file_sizes.append(file_size_mb)
                
                del data
                gc.collect()
                
            except Exception as e:
                logger.warning(f"统计文件 {pt_file} 时出错: {e}")
                
        statistics = {
            "total_files": total_files,
            "total_samples": total_samples,
            "avg_samples_per_file": total_samples / total_files if total_files > 0 else 0,
            "feature_dimension": feature_dims[0] if feature_dims and len(set(feature_dims)) == 1 else "不一致",
            "total_size_mb": sum(file_sizes),
            "avg_file_size_mb": np.mean(file_sizes) if file_sizes else 0,
            "estimated_memory_gb": self.estimate_memory_usage(total_samples, feature_dims[0]) if feature_dims else 0
        }
        
        return statistics
        
    def cleanup_temp_files(self):
        """清理临时文件"""
        temp_dir = Path(self.config.get('temp_dir', './temp'))
        if temp_dir.exists():
            for temp_file in temp_dir.glob("*"):
                try:
                    temp_file.unlink()
                    logger.info(f"已删除临时文件: {temp_file}")
                except Exception as e:
                    logger.warning(f"删除临时文件 {temp_file} 时出错: {e}")


if __name__ == "__main__":
    # 测试数据处理器
    config = {
        "data_dir": "./test_data",
        "data_batch_size": 1000,
        "max_memory_gb": 8,
        "temp_dir": "./temp"
    }
    
    processor = DataProcessor(config)
    
    # 验证数据格式
    if processor.validate_data_format():
        print("数据格式验证通过")
        
        # 获取统计信息
        stats = processor.get_data_statistics()
        print("数据统计信息:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    else:
        print("数据格式验证失败")
