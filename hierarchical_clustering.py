#!/usr/bin/env python3

"""
Hierarchical clustering script for large-scale datasets
Supports faiss-gpu multi-card training, processing hundreds of millions of samples
"""

import os
import sys
import json
import pickle
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import logging

import numpy as np
import torch
import faiss
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import tqdm

from data_processor import DataProcessor
from sample_selector import SampleSelector
from model_manager import ModelManager

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class HierarchicalClustering:
    """
    Hierarchical clustering class
    Implements two-layer clustering: first cluster into coarse_clusters coarse clusters, then cluster within each coarse cluster into fine_clusters fine clusters
    """
    
    def __init__(self, config):
        self.config = config
        self.data_processor = DataProcessor(config)
        self.sample_selector = SampleSelector(config)
        self.model_manager = ModelManager(config)
        
        # Initialize faiss GPU resources
        self.setup_faiss_gpu()
        
        # Clustering parameters
        self.coarse_clusters = config.get('coarse_clusters', 100)
        self.fine_clusters = config.get('fine_clusters', 100) 
        self.total_clusters = self.coarse_clusters * self.fine_clusters
        
        logger.info(f"Initialize hierarchical clustering: {self.coarse_clusters} -> {self.fine_clusters} = {self.total_clusters} total clusters")
        
    def setup_faiss_gpu(self):
        """Setup faiss GPU resources"""
        if not faiss.get_num_gpus():
            logger.warning("No GPU detected, will use CPU for clustering")
            self.gpu_resources = None
            return
            
        # Get number of available GPUs
        num_gpus = min(faiss.get_num_gpus(), self.config.get('max_gpus', 8))
        logger.info(f"Detected {faiss.get_num_gpus()} GPUs, will use {num_gpus} of them")
        
        # Simplify GPU resource management, let faiss handle automatically
        self.gpu_resources = list(range(num_gpus))
        
        # Set faiss GPU memory
        for i in range(num_gpus):
            try:
                res = faiss.StandardGpuResources()
                mem_size = self.config.get('gpu_temp_memory', 1024 * 1024 * 1024)  # 1GB
                res.setTempMemory(mem_size)
            except Exception as e:
                logger.warning(f"Warning when setting GPU {i} resources: {e}")
        
        logger.info("GPU resource setup completed")
        
    def load_and_preprocess_data(self) -> Tuple[np.ndarray, List[str]]:
        """Load and preprocess data"""
        logger.info("Starting to load data...")
        
        # Load all feature data
        features, image_paths = self.data_processor.load_all_features()
        logger.info(f"Loading completed, total {len(features)} samples, feature dimension: {features.shape[1]}")
        
        # PCA dimensionality reduction (optional)
        if self.config.get('use_pca', False):
            logger.info("Starting PCA dimensionality reduction...")
            features = self.apply_pca(features)
            
        # Normalization
        if self.config.get('normalize_features', True):
            logger.info("Starting feature normalization...")
            features = self.normalize_features(features)
            
        return features, image_paths
        
    def apply_pca(self, features: np.ndarray) -> np.ndarray:
        """Apply PCA dimensionality reduction"""
        pca_dim = self.config.get('pca_dim', 512)
        
        # If PCA model exists, load it directly
        pca_model = self.model_manager.load_pca_model()
        
        if pca_model is None:
            logger.info(f"Training PCA model, reducing to {pca_dim} dimensions...")
            pca_model = PCA(n_components=pca_dim, random_state=42)
            
            # For large datasets, use incremental PCA
            if len(features) > self.config.get('pca_batch_size', 100000):
                from sklearn.decomposition import IncrementalPCA
                pca_model = IncrementalPCA(n_components=pca_dim, batch_size=self.config.get('pca_batch_size', 10000))
                
                # Train PCA in batches
                batch_size = self.config.get('pca_batch_size', 10000)
                for i in tqdm.tqdm(range(0, len(features), batch_size), desc="Training PCA"):
                    batch = features[i:i+batch_size]
                    pca_model.partial_fit(batch)
            else:
                pca_model.fit(features)
                
            # Save PCA model
            self.model_manager.save_pca_model(pca_model)
            
        # Apply PCA transformation
        logger.info("Applying PCA transformation...")
        features_pca = pca_model.transform(features)
        
        # Save PCA features
        self.model_manager.save_features(features_pca, "pca_features")
        
        logger.info(f"PCA completed, retained variance ratio: {pca_model.explained_variance_ratio_.sum():.4f}")
        return features_pca.astype(np.float32)
        
    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Normalize features"""
        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(features).astype(np.float32)
        
        # Save normalization model
        self.model_manager.save_scaler(scaler)
        
        return features_normalized
        
    def perform_coarse_clustering(self, features: np.ndarray) -> np.ndarray:
        """Perform coarse clustering"""
        logger.info(f"Starting coarse clustering, target cluster count: {self.coarse_clusters}")
        
        # Check if coarse clustering results already exist
        coarse_labels = self.model_manager.load_clustering_results("coarse_labels")
        if coarse_labels is not None:
            logger.info("Found saved coarse clustering results, loading directly")
            return coarse_labels
            
        # Create K-means clusterer
        kmeans_coarse = self.create_kmeans_clusterer(self.coarse_clusters, features.shape[1])
        
        # Train clusterer
        logger.info("Starting to train coarse clusterer...")
        start_time = time.time()
        kmeans_coarse.train(features)
        train_time = time.time() - start_time
        logger.info(f"Coarse clustering training completed, time taken: {train_time:.2f}s")
        
        # Get clustering results - use assign method instead of search
        coarse_labels = kmeans_coarse.assign(features)[1]  # assign returns (distances, labels)
        
        # Save model and results
        self.model_manager.save_kmeans_model(kmeans_coarse, "coarse_kmeans")
        self.model_manager.save_clustering_results(coarse_labels, "coarse_labels")
        
        logger.info(f"Coarse clustering completed, cluster distribution: {np.bincount(coarse_labels)}")
        return coarse_labels
        
    def perform_fine_clustering(self, features: np.ndarray, coarse_labels: np.ndarray) -> np.ndarray:
        """Perform fine clustering within each coarse cluster"""
        logger.info(f"Starting fine clustering, target cluster count per coarse cluster: {self.fine_clusters}")
        
        # Check if fine clustering results already exist
        fine_labels = self.model_manager.load_clustering_results("fine_labels")
        if fine_labels is not None:
            logger.info("Found saved fine clustering results, loading directly")
            return fine_labels
            
        fine_labels = np.zeros_like(coarse_labels)
        
        for coarse_id in tqdm.tqdm(range(self.coarse_clusters), desc="Fine clustering progress"):
            # Get samples from current coarse cluster
            mask = coarse_labels == coarse_id
            cluster_features = features[mask]
            
            if len(cluster_features) < self.fine_clusters:
                # If sample count is less than target cluster count, assign different labels directly
                fine_labels[mask] = np.arange(len(cluster_features))
                continue
                
            # Create K-means for current coarse cluster
            kmeans_fine = self.create_kmeans_clusterer(
                min(self.fine_clusters, len(cluster_features)), 
                cluster_features.shape[1]
            )
            
            # Train fine clusterer
            kmeans_fine.train(cluster_features)
            
            # Get clustering results - use assign method
            labels = kmeans_fine.assign(cluster_features)[1]  # assign returns (distances, labels)
            
            # Assign global labels
            global_labels = coarse_id * self.fine_clusters + labels
            fine_labels[mask] = global_labels
            
            # Save fine clustering model
            self.model_manager.save_kmeans_model(kmeans_fine, f"fine_kmeans_{coarse_id}")
            
        # Save fine clustering results
        self.model_manager.save_clustering_results(fine_labels, "fine_labels")
        
        logger.info(f"Fine clustering completed, total cluster count: {len(np.unique(fine_labels))}")
        return fine_labels
        
    def create_kmeans_clusterer(self, n_clusters: int, feature_dim: int):
        """Create K-means clusterer"""
        # Create K-means clusterer with correct parameters for new version of faiss
        kmeans = faiss.Kmeans(
            d=feature_dim,
            k=n_clusters,
            niter=self.config.get('kmeans_niter', 20),
            verbose=True,
            spherical=False,
            gpu=self.gpu_resources is not None
        )
        
        # If using GPU, set GPU resources
        if self.gpu_resources is not None:
            if len(self.gpu_resources) > 1:
                # Multi-GPU version
                logger.info(f"Using {len(self.gpu_resources)} GPUs for K-means clustering")
                # For multi-GPU, faiss handles automatically
            else:
                # Single GPU version
                logger.info("Using single GPU for K-means clustering")
        else:
            logger.info("Using CPU for K-means clustering")
        
        return kmeans
        
    def generate_cluster_results(self, image_paths: List[str], labels: np.ndarray) -> Dict[str, List[str]]:
        """Generate clustering results dictionary"""
        logger.info("Generating clustering results dictionary...")
        
        cluster_results = {}
        unique_labels = np.unique(labels)

        for label in tqdm.tqdm(unique_labels, desc="Generating clustering results progress"):
            mask = labels == label
            cluster_paths = [image_paths[i] for i in np.where(mask)[0]]
            cluster_results[str(label)] = cluster_paths
            
        logger.info(f"Clustering results generation completed, total {len(cluster_results)} clusters")
        return cluster_results
        
    def select_representative_samples(self, features: np.ndarray, labels: np.ndarray, 
                                    image_paths: List[str]) -> Dict[str, List[str]]:
        """Select representative samples from each cluster"""
        logger.info("Starting to select representative samples...")
        
        samples_per_cluster = self.config.get('samples_per_cluster', 10)
        representative_samples = {}
        
        unique_labels = np.unique(labels)
        for label in tqdm.tqdm(unique_labels, desc="Selecting representative samples"):
            mask = labels == label
            cluster_features = features[mask]
            cluster_paths = [image_paths[i] for i in np.where(mask)[0]]
            
            if len(cluster_paths) <= samples_per_cluster:
                selected_paths = cluster_paths
            else:
                # Use SampleSelector to select samples with maximum distances
                selected_indices = self.sample_selector.select_diverse_samples(
                    cluster_features, samples_per_cluster
                )
                selected_paths = [cluster_paths[i] for i in selected_indices]
                
            representative_samples[str(label)] = selected_paths
            
        return representative_samples
        
    def run_clustering(self):
        """Run complete clustering pipeline"""
        logger.info("Starting hierarchical clustering pipeline...")
        
        # 1. Load and preprocess data
        features, image_paths = self.load_and_preprocess_data()
        
        # 2. Coarse clustering
        coarse_labels = self.perform_coarse_clustering(features)
        
        # 3. Fine clustering
        fine_labels = self.perform_fine_clustering(features, coarse_labels)
        
        # 4. Generate clustering results
        cluster_results = self.generate_cluster_results(image_paths, fine_labels)
        
        # 5. Select representative samples
        representative_samples = self.select_representative_samples(
            features, fine_labels, image_paths
        )
        
        # 6. Save results
        self.save_final_results(cluster_results, representative_samples)
        
        logger.info("Hierarchical clustering pipeline completed!")
        
    def save_final_results(self, cluster_results: Dict[str, List[str]], 
                          representative_samples: Dict[str, List[str]]):
        """Save final results"""
        output_dir = Path(self.config['output_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save complete clustering results
        cluster_results_path = output_dir / "cluster_results.json"
        with open(cluster_results_path, 'w', encoding='utf-8') as f:
            json.dump(cluster_results, f, ensure_ascii=False, indent=2)
        logger.info(f"Clustering results saved to: {cluster_results_path}")
        
        # Save representative samples
        representative_path = output_dir / "representative_samples.json"
        with open(representative_path, 'w', encoding='utf-8') as f:
            json.dump(representative_samples, f, ensure_ascii=False, indent=2)
        logger.info(f"Representative samples saved to: {representative_path}")
        
        # Save representative sample paths to txt file
        txt_path = output_dir / "representative_samples.txt"
        with open(txt_path, 'w', encoding='utf-8') as f:
            for cluster_id, paths in representative_samples.items():
                for path in paths:
                    f.write(f"{cluster_id}\t{path}\n")
        logger.info(f"Representative sample paths saved to: {txt_path}")
        
        # Save statistics
        stats = {
            "total_samples": sum(len(paths) for paths in cluster_results.values()),
            "total_clusters": len(cluster_results),
            "coarse_clusters": self.coarse_clusters,
            "fine_clusters": self.fine_clusters,
            "representative_samples_per_cluster": self.config.get('samples_per_cluster', 10)
        }
        
        stats_path = output_dir / "clustering_stats.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        logger.info(f"Statistics saved to: {stats_path}")


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Hierarchical clustering for large-scale datasets")
    parser.add_argument('--config', type=str, required=True, help='Configuration file path')
    parser.add_argument('--resume', action='store_true', help='Resume from intermediate results')
    
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config


def main():
    """Main function"""
    args = parse_arguments()
    
    # Load configuration
    config = load_config(args.config)
    
    config['resume'] = args.resume
    
    # Create clusterer and run
    clusterer = HierarchicalClustering(config)
    clusterer.run_clustering()


if __name__ == "__main__":
    main()
