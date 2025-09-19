"""
Sample Selection Module
Select representative samples with maximum distance from clusters, considering efficiency optimization
"""

import logging
from typing import List, Tuple
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.cluster import KMeans as SKKMeans
import random

logger = logging.getLogger(__name__)


class SampleSelector:
    """Sample selector for selecting representative samples from clusters"""
    
    def __init__(self, config):
        self.config = config
        self.selection_method = config.get('sample_selection_method', 'farthest_first')
        
    def select_diverse_samples(self, features: np.ndarray, n_samples: int) -> List[int]:
        """
        Select diverse samples from features
        
        Args:
            features: Feature matrix [n_points, n_features]
            n_samples: Number of samples to select
            
        Returns:
            List of indices of selected samples
        """
        n_points = len(features)
        
        # If not enough samples, return all samples
        if n_points <= n_samples:
            return list(range(n_points))
            
        method = self.selection_method.lower()
        
        if method == 'farthest_first':
            return self._farthest_first_selection(features, n_samples)
        elif method == 'kmeans_centers':
            return self._kmeans_centers_selection(features, n_samples)
        elif method == 'hierarchical_diverse':
            return self._hierarchical_diverse_selection(features, n_samples)
        elif method == 'random':
            return self._random_selection(n_points, n_samples)
        else:
            logger.warning(f"Unknown selection method: {method}, using default farthest_first")
            return self._farthest_first_selection(features, n_samples)
            
    def _farthest_first_selection(self, features: np.ndarray, n_samples: int) -> List[int]:
        """
        Farthest first selection algorithm
        Greedily select points that are farthest from already selected samples
        """
        n_points = len(features)
        selected_indices = []
        
        # Randomly select the first point
        first_idx = random.randint(0, n_points - 1)
        selected_indices.append(first_idx)
        
        # Calculate distances from all points to the first point
        distances = euclidean_distances(
            features, features[first_idx:first_idx+1]
        ).flatten()
        
        for _ in range(n_samples - 1):
            # Select the point with maximum distance
            farthest_idx = np.argmax(distances)
            selected_indices.append(farthest_idx)
            
            # Update distances: take minimum distance from each point to selected set
            new_distances = euclidean_distances(
                features, features[farthest_idx:farthest_idx+1]
            ).flatten()
            
            distances = np.minimum(distances, new_distances)
            
        return selected_indices
        
    def _kmeans_centers_selection(self, features: np.ndarray, n_samples: int) -> List[int]:
        """
        K-means cluster centers based selection
        First perform K-means clustering, then select samples closest to each cluster center
        """
        # Use sklearn's K-means for clustering
        kmeans = SKKMeans(n_clusters=n_samples, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(features)
        centers = kmeans.cluster_centers_
        
        selected_indices = []
        
        for i in range(n_samples):
            # Find all samples belonging to current cluster
            cluster_mask = cluster_labels == i
            cluster_features = features[cluster_mask]
            
            if len(cluster_features) == 0:
                continue
                
            # Calculate distances from all samples in cluster to cluster center
            distances_to_center = euclidean_distances(
                cluster_features, centers[i:i+1]
            ).flatten()
            
            # Select the sample closest to cluster center
            closest_in_cluster = np.argmin(distances_to_center)
            
            # Convert cluster-local index to global index
            cluster_indices = np.where(cluster_mask)[0]
            selected_indices.append(cluster_indices[closest_in_cluster])
            
        return selected_indices
        
    def _hierarchical_diverse_selection(self, features: np.ndarray, n_samples: int) -> List[int]:
        """
        Hierarchical diverse selection
        Combine density and distance information for selection
        """
        n_points = len(features)
        
        # Calculate local density for each point (k-nearest neighbor density)
        k = min(20, n_points // 4)  # Adaptive k value
        distances_matrix = euclidean_distances(features)
        
        # Calculate average k-nearest neighbor distance for each point (reciprocal of density)
        densities = []
        for i in range(n_points):
            # Exclude self, take k nearest neighbors
            distances_to_others = distances_matrix[i]
            knn_distances = np.partition(distances_to_others, k)[:k]
            avg_knn_distance = np.mean(knn_distances)
            densities.append(avg_knn_distance)
            
        densities = np.array(densities)
        
        # Selection strategy: balance density and distance
        selected_indices = []
        
        # First select points with moderate density as starting points
        density_percentiles = np.percentile(densities, [25, 75])
        moderate_density_mask = (densities >= density_percentiles[0]) & (densities <= density_percentiles[1])
        moderate_indices = np.where(moderate_density_mask)[0]
        
        if len(moderate_indices) > 0:
            first_idx = moderate_indices[random.randint(0, len(moderate_indices) - 1)]
        else:
            first_idx = random.randint(0, n_points - 1)
            
        selected_indices.append(first_idx)
        
        # Remaining point selection considers both distance and density
        for _ in range(n_samples - 1):
            scores = np.zeros(n_points)
            
            for i in range(n_points):
                if i in selected_indices:
                    scores[i] = -np.inf
                    continue
                    
                # Calculate minimum distance to selected points
                min_distance = min(distances_matrix[i][j] for j in selected_indices)
                
                # Combine distance and density to calculate score
                # Farther distance is better, moderate density is better
                distance_score = min_distance
                density_score = 1.0 / (1.0 + abs(densities[i] - np.median(densities)))
                
                scores[i] = distance_score * density_score
                
            # Select the point with highest score
            next_idx = np.argmax(scores)
            selected_indices.append(next_idx)
            
        return selected_indices
        
    def _random_selection(self, n_points: int, n_samples: int) -> List[int]:
        """Randomly select samples"""
        return random.sample(range(n_points), n_samples)
