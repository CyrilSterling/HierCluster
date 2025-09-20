"""
Data processing module
Processes pt format feature data with support for batch loading and memory optimization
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
    """Data processor responsible for loading and preprocessing pt format feature data"""
    
    def __init__(self, config):
        self.config = config
        self.data_dir = Path(config['data_dir'])
        self.batch_size = config.get('data_batch_size', 10000)  # Batch processing size
        self.max_memory_gb = config.get('max_memory_gb', 16)  # Maximum memory usage (GB)
        
        # Check data directory
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory does not exist: {self.data_dir}")
            
    def find_pt_files(self) -> List[Path]:
        """Find all pt files"""
        pt_files = list(self.data_dir.glob("*.pt"))
        if not pt_files:
            raise FileNotFoundError(f"No pt files found in directory {self.data_dir}")
            
        logger.info(f"Found {len(pt_files)} pt files")
        return sorted(pt_files)
        
    def load_single_pt_file(self, pt_file: Path) -> Tuple[np.ndarray, List[str]]:
        """Load a single pt file"""
        try:
            data = torch.load(pt_file, map_location='cpu')
            
            if not isinstance(data, dict):
                raise ValueError(f"Incorrect pt file format, expected dict type, got {type(data)}")
                
            # Extract image paths and feature vectors
            image_paths = list(data.keys())
            features = []
            
            for path in image_paths:
                feature = data[path]
                if isinstance(feature, torch.Tensor):
                    feature = feature.cpu().numpy()
                elif not isinstance(feature, np.ndarray):
                    feature = np.array(feature)
                    
                # Ensure it's a 1D vector
                if feature.ndim > 1:
                    feature = feature.flatten()
                    
                features.append(feature)
                
            features = np.array(features, dtype=np.float32)
            
            logger.info(f"Loaded file {pt_file.name}: {len(image_paths)} samples, feature dimension: {features.shape[1]}")
            return features, image_paths
            
        except Exception as e:
            logger.error(f"Error loading file {pt_file}: {e}")
            raise
            
    def estimate_memory_usage(self, total_samples: int, feature_dim: int) -> float:
        """Estimate memory usage (GB)"""
        # Feature data: float32 = 4 bytes
        feature_memory = total_samples * feature_dim * 4
        
        # Additional overhead (intermediate variables, gradients, etc.)
        overhead_factor = 2.0
        
        total_memory = feature_memory * overhead_factor / (1024**3)  # Convert to GB
        return total_memory
        
    def load_all_features(self) -> Tuple[np.ndarray, List[str]]:
        """Load all feature data"""
        pt_files = self.find_pt_files()
        
        # First count total samples and feature dimensions
        total_samples = 0
        feature_dim = None
        
        logger.info("Counting data scale...")
        for pt_file in tqdm.tqdm(pt_files, desc="Counting data"):
            data = torch.load(pt_file, map_location='cpu', weights_only=False)
            if feature_dim is None:
                # Get feature dimension
                first_key = next(iter(data.keys()))
                first_feature = data[first_key]
                if isinstance(first_feature, torch.Tensor):
                    first_feature = first_feature.cpu().numpy()
                if first_feature.ndim > 1:
                    first_feature = first_feature.flatten()
                feature_dim = len(first_feature)
                
            total_samples += len(data)
            del data  # Release memory
            gc.collect()
            
        logger.info(f"Data counting completed: total samples {total_samples}, feature dimension {feature_dim}")
        
        # Estimate memory usage
        estimated_memory = self.estimate_memory_usage(total_samples, feature_dim)
        logger.info(f"Estimated memory usage: {estimated_memory:.2f} GB")
        
        if estimated_memory > self.max_memory_gb:
            logger.warning(f"Estimated memory usage ({estimated_memory:.2f} GB) exceeds limit ({self.max_memory_gb} GB)")
            logger.info("Will use batch processing mode")
            return self.load_features_in_batches(pt_files, total_samples, feature_dim)
        else:
            return self.load_features_all_at_once(pt_files, total_samples, feature_dim)
            
    def load_features_all_at_once(self, pt_files: List[Path], total_samples: int, 
                                 feature_dim: int) -> Tuple[np.ndarray, List[str]]:
        """Load all features at once"""
        logger.info("Using all-at-once loading mode")
        
        # Pre-allocate arrays
        all_features = np.empty((total_samples, feature_dim), dtype=np.float32)
        all_paths = []
        
        current_idx = 0
        for pt_file in tqdm.tqdm(pt_files, desc="Loading data"):
            features, paths = self.load_single_pt_file(pt_file)
            
            # Store data
            end_idx = current_idx + len(features)
            all_features[current_idx:end_idx] = features
            all_paths.extend(paths)
            
            current_idx = end_idx
            
        return all_features, all_paths
        
    def load_features_in_batches(self, pt_files: List[Path], total_samples: int, 
                               feature_dim: int) -> Tuple[np.ndarray, List[str]]:
        """Load features in batches (memory optimized version)"""
        logger.info("Using batch loading mode")
        
        # Create memory-mapped file to store features
        temp_dir = Path(self.config.get('temp_dir', './temp'))
        temp_dir.mkdir(exist_ok=True)
        
        feature_file = temp_dir / "features.npy"
        paths_file = temp_dir / "paths.txt"
        
        # Use memory-mapped array
        all_features = np.memmap(
            feature_file, dtype=np.float32, mode='w+', 
            shape=(total_samples, feature_dim)
        )
        
        all_paths = []
        current_idx = 0
        
        for pt_file in tqdm.tqdm(pt_files, desc="Batch loading"):
            features, paths = self.load_single_pt_file(pt_file)
            
            # Store to memory-mapped array
            end_idx = current_idx + len(features)
            all_features[current_idx:end_idx] = features
            all_paths.extend(paths)
            
            current_idx = end_idx
            
            # Force flush to disk
            all_features.flush()
            
            # Clean memory
            del features
            gc.collect()
            
        # Save path information
        with open(paths_file, 'w', encoding='utf-8') as f:
            for path in all_paths:
                f.write(f"{path}\n")
                
        logger.info(f"Feature data saved to memory-mapped file: {feature_file}")
        logger.info(f"Path information saved to: {paths_file}")
        
        return all_features, all_paths
        
    def create_data_iterator(self) -> Iterator[Tuple[np.ndarray, List[str]]]:
        """Create data iterator for streaming processing of large datasets"""
        pt_files = self.find_pt_files()
        
        for pt_file in pt_files:
            logger.info(f"Processing file: {pt_file.name}")
            yield self.load_single_pt_file(pt_file)
            
    def validate_data_format(self, sample_file: Path = None) -> bool:
        """Validate data format"""
        pt_files = self.find_pt_files()
        
        # If no sample file specified, use the first file
        if sample_file is None:
            sample_file = pt_files[0]
            
        try:
            data = torch.load(sample_file, map_location='cpu')
            
            # Check if it's a dictionary
            if not isinstance(data, dict):
                logger.error(f"Data format error: expected dict, got {type(data)}")
                return False
                
            # Check key-value pairs
            if len(data) == 0:
                logger.error("Data is empty")
                return False
                
            # Check format of first sample
            first_key = next(iter(data.keys()))
            first_value = data[first_key]
            
            # Check key (image path)
            if not isinstance(first_key, str):
                logger.error(f"Image path format error: expected str, got {type(first_key)}")
                return False
                
            # Check value (feature vector)
            if isinstance(first_value, torch.Tensor):
                first_value = first_value.cpu().numpy()
            elif not isinstance(first_value, np.ndarray):
                first_value = np.array(first_value)
                
            if first_value.ndim == 0:
                logger.error("Feature vector cannot be scalar")
                return False
                
            feature_dim = first_value.flatten().shape[0]
            logger.info(f"Detected feature dimension: {feature_dim}")
            
            # Check consistency of all feature dimensions
            inconsistent_count = 0
            for key, value in data.items():
                if isinstance(value, torch.Tensor):
                    value = value.cpu().numpy()
                elif not isinstance(value, np.ndarray):
                    value = np.array(value)
                    
                current_dim = value.flatten().shape[0]
                if current_dim != feature_dim:
                    inconsistent_count += 1
                    if inconsistent_count <= 5:  # Only show first 5 errors
                        logger.warning(f"Dimension inconsistent: {key} -> {current_dim} (expected {feature_dim})")
                        
            if inconsistent_count > 0:
                logger.error(f"Found {inconsistent_count} samples with inconsistent dimensions")
                return False
                
            logger.info(f"Data format validation passed: {len(data)} samples, feature dimension {feature_dim}")
            return True
            
        except Exception as e:
            logger.error(f"Error validating data format: {e}")
            return False
            
    def get_data_statistics(self) -> Dict[str, any]:
        """Get dataset statistics"""
        pt_files = self.find_pt_files()
        
        total_samples = 0
        total_files = len(pt_files)
        feature_dims = []
        file_sizes = []
        
        for pt_file in tqdm.tqdm(pt_files, desc="Statistics"):
            try:
                data = torch.load(pt_file, map_location='cpu')
                file_sample_count = len(data)
                total_samples += file_sample_count
                
                # Get feature dimension
                if data:
                    first_key = next(iter(data.keys()))
                    first_feature = data[first_key]
                    if isinstance(first_feature, torch.Tensor):
                        first_feature = first_feature.cpu().numpy()
                    feature_dim = first_feature.flatten().shape[0]
                    feature_dims.append(feature_dim)
                    
                # Get file size
                file_size_mb = pt_file.stat().st_size / (1024 * 1024)
                file_sizes.append(file_size_mb)
                
                del data
                gc.collect()
                
            except Exception as e:
                logger.warning(f"Error getting statistics for file {pt_file}: {e}")
                
        statistics = {
            "total_files": total_files,
            "total_samples": total_samples,
            "avg_samples_per_file": total_samples / total_files if total_files > 0 else 0,
            "feature_dimension": feature_dims[0] if feature_dims and len(set(feature_dims)) == 1 else "inconsistent",
            "total_size_mb": sum(file_sizes),
            "avg_file_size_mb": np.mean(file_sizes) if file_sizes else 0,
            "estimated_memory_gb": self.estimate_memory_usage(total_samples, feature_dims[0]) if feature_dims else 0
        }
        
        return statistics
        
    def cleanup_temp_files(self):
        """Clean up temporary files"""
        temp_dir = Path(self.config.get('temp_dir', './temp'))
        if temp_dir.exists():
            for temp_file in temp_dir.glob("*"):
                try:
                    temp_file.unlink()
                    logger.info(f"Deleted temporary file: {temp_file}")
                except Exception as e:
                    logger.warning(f"Error deleting temporary file {temp_file}: {e}")


if __name__ == "__main__":
    # Test data processor
    config = {
        "data_dir": "./test_data",
        "data_batch_size": 1000,
        "max_memory_gb": 8,
        "temp_dir": "./temp"
    }
    
    processor = DataProcessor(config)
    
    # Validate data format
    if processor.validate_data_format():
        print("Data format validation passed")
        
        # Get statistics
        stats = processor.get_data_statistics()
        print("Data statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    else:
        print("Data format validation failed")
