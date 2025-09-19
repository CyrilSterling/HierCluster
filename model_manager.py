"""
Model Management Module
Responsible for saving and loading PCA models, K-Means models, intermediate results, etc.
"""

import os
import pickle
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np

logger = logging.getLogger(__name__)


class ModelManager:
    """Model and Results Manager"""
    
    def __init__(self, config):
        self.config = config
        self.output_dir = Path(config['output_dir'])
        self.models_dir = self.output_dir / "models"
        self.results_dir = self.output_dir / "results"
        self.features_dir = self.output_dir / "features"
        
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Finish ModelManager Loading, output directory: {self.output_dir}")

    def save_pca_model(self, pca_model) -> str:
        model_path = self.models_dir / "pca_model.pkl"
        
        try:
            with open(model_path, 'wb') as f:
                pickle.dump(pca_model, f)
                
            logger.info(f"PCA Model is saved at: {model_path}")
            
            pca_info = {
                "n_components": pca_model.n_components_,
                "explained_variance_ratio": pca_model.explained_variance_ratio_.tolist(),
                "total_explained_variance": float(pca_model.explained_variance_ratio_.sum()),
                "n_features_in": getattr(pca_model, 'n_features_in_', 'unknown')
            }
            
            info_path = self.models_dir / "pca_info.json"
            with open(info_path, 'w', encoding='utf-8') as f:
                json.dump(pca_info, f, ensure_ascii=False, indent=2)
                
            return str(model_path)
            
        except Exception as e:
            logger.error(f"Error occurred when saving PCA model: {e}")
            raise
            
    def load_pca_model(self):
        model_path = self.models_dir / "pca_model.pkl"
        
        if not model_path.exists():
            logger.info("No PCA model found")
            return None
            
        try:
            with open(model_path, 'rb') as f:
                pca_model = pickle.load(f)
                
            logger.info(f"PCA model loaded from {model_path}")
            return pca_model
            
        except Exception as e:
            logger.error(f"Error occurred when loading PCA model: {e}")
            return None
            
    def save_scaler(self, scaler) -> str:
        """Save scaler"""
        scaler_path = self.models_dir / "scaler.pkl"
        
        try:
            with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
                
            logger.info(f"Scaler saved to: {scaler_path}")
            return str(scaler_path)
            
        except Exception as e:
            logger.error(f"Error occurred when saving scaler: {e}")
            raise
            
    def load_scaler(self):
        """Load scaler"""
        scaler_path = self.models_dir / "scaler.pkl"
        
        if not scaler_path.exists():
            logger.info("No saved scaler found")
            return None
            
        try:
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
                
            logger.info(f"Scaler loaded from {scaler_path}")
            return scaler
            
        except Exception as e:
            logger.error(f"Error occurred when loading scaler: {e}")
            return None
            
    def save_kmeans_model(self, kmeans_model, model_name: str) -> str:
        """Save K-means model"""
        model_path = self.models_dir / f"{model_name}.pkl"
        
        try:
            # For faiss K-means model, we need to save key information
            if hasattr(kmeans_model, 'centroids'):
                # faiss K-means model
                kmeans_data = {
                    'centroids': kmeans_model.centroids.copy(),
                    'k': kmeans_model.k,
                    'd': kmeans_model.d,
                    'niter': getattr(kmeans_model, 'niter', 20),
                    'model_type': 'faiss'
                }
            else:
                # sklearn K-means model
                kmeans_data = {
                    'cluster_centers_': kmeans_model.cluster_centers_,
                    'labels_': getattr(kmeans_model, 'labels_', None),
                    'inertia_': getattr(kmeans_model, 'inertia_', None),
                    'n_iter_': getattr(kmeans_model, 'n_iter_', None),
                    'model_type': 'sklearn'
                }
                
            with open(model_path, 'wb') as f:
                pickle.dump(kmeans_data, f)
                
            logger.info(f"K-means model '{model_name}' saved to: {model_path}")
            return str(model_path)
            
        except Exception as e:
            logger.error(f"Error occurred when saving K-means model '{model_name}': {e}")
            raise
            
    def load_kmeans_model(self, model_name: str):
        """Load K-means model"""
        model_path = self.models_dir / f"{model_name}.pkl"
        
        if not model_path.exists():
            logger.info(f"K-means model not found: {model_name}")
            return None
            
        try:
            with open(model_path, 'rb') as f:
                kmeans_data = pickle.load(f)
                
            logger.info(f"K-means model '{model_name}' loaded from {model_path}")
            return kmeans_data
            
        except Exception as e:
            logger.error(f"Error occurred when loading K-means model '{model_name}': {e}")
            return None
            
    def save_clustering_results(self, labels: np.ndarray, result_name: str) -> str:
        """Save clustering results"""
        result_path = self.results_dir / f"{result_name}.npy"
        
        try:
            np.save(result_path, labels)
            logger.info(f"Clustering results '{result_name}' saved to: {result_path}")
            
            # Save statistical information
            stats = {
                "total_samples": len(labels),
                "n_clusters": len(np.unique(labels)),
                "cluster_sizes": np.bincount(labels).tolist(),
                "min_cluster_size": int(np.min(np.bincount(labels))),
                "max_cluster_size": int(np.max(np.bincount(labels))),
                "avg_cluster_size": float(np.mean(np.bincount(labels)))
            }
            
            stats_path = self.results_dir / f"{result_name}_stats.json"
            with open(stats_path, 'w', encoding='utf-8') as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
                
            return str(result_path)
            
        except Exception as e:
            logger.error(f"Error occurred when saving clustering results '{result_name}': {e}")
            raise
            
    def load_clustering_results(self, result_name: str) -> Optional[np.ndarray]:
        """Load clustering results"""
        result_path = self.results_dir / f"{result_name}.npy"
        
        if not result_path.exists():
            logger.info(f"Clustering results not found: {result_name}")
            return None
            
        try:
            labels = np.load(result_path)
            logger.info(f"Clustering results '{result_name}' loaded from {result_path}")
            return labels
            
        except Exception as e:
            logger.error(f"Error occurred when loading clustering results '{result_name}': {e}")
            return None
            
    def save_features(self, features: np.ndarray, feature_name: str) -> str:
        """Save feature data"""
        feature_path = self.features_dir / f"{feature_name}.npy"
        
        try:
            np.save(feature_path, features)
            logger.info(f"Feature data '{feature_name}' saved to: {feature_path}")
            
            # Save feature information
            feature_info = {
                "shape": features.shape,
                "dtype": str(features.dtype),
                "size_mb": features.nbytes / (1024 * 1024),
                "min_value": float(np.min(features)),
                "max_value": float(np.max(features)),
                "mean_value": float(np.mean(features)),
                "std_value": float(np.std(features))
            }
            
            info_path = self.features_dir / f"{feature_name}_info.json"
            with open(info_path, 'w', encoding='utf-8') as f:
                json.dump(feature_info, f, ensure_ascii=False, indent=2)
                
            return str(feature_path)
            
        except Exception as e:
            logger.error(f"Error occurred when saving feature data '{feature_name}': {e}")
            raise
            
    def load_features(self, feature_name: str) -> Optional[np.ndarray]:
        """Load feature data"""
        feature_path = self.features_dir / f"{feature_name}.npy"
        
        if not feature_path.exists():
            logger.info(f"Feature data not found: {feature_name}")
            return None
            
        try:
            features = np.load(feature_path)
            logger.info(f"Feature data '{feature_name}' loaded from {feature_path}")
            return features
            
        except Exception as e:
            logger.error(f"Error occurred when loading feature data '{feature_name}': {e}")
            return None
            
    def save_config(self, config: Dict[str, Any]) -> str:
        """Save configuration information"""
        config_path = self.output_dir / "config.json"
        
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
                
            logger.info(f"Configuration information saved to: {config_path}")
            return str(config_path)
            
        except Exception as e:
            logger.error(f"Error occurred when saving configuration information: {e}")
            raise
            
    def load_config(self) -> Optional[Dict[str, Any]]:
        """Load configuration information"""
        config_path = self.output_dir / "config.json"
        
        if not config_path.exists():
            logger.info("No saved configuration information found")
            return None
            
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
                
            logger.info(f"Configuration information loaded from {config_path}")
            return config
            
        except Exception as e:
            logger.error(f"Error occurred when loading configuration information: {e}")
            return None
