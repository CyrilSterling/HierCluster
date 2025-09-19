# Large-scale Dataset Hierarchical Clustering Tool

This is a hierarchical clustering tool specifically designed for large-scale image feature data, capable of processing hundreds of millions of samples using faiss-gpu for efficient K-Means clustering.

## Features

- **Hierarchical Clustering**: Uses a two-level clustering strategy with coarse clustering followed by fine clustering, effectively handling large-scale data
- **GPU Acceleration**: Supports faiss-gpu multi-GPU parallel training, significantly improving clustering speed
- **PCA Dimensionality Reduction**: Optional PCA preprocessing to reduce computational complexity
- **Representative Sample Selection**: Multiple algorithms for selecting representative samples from clusters
- **Intermediate Result Saving**: Complete model and result saving mechanism with support for resumption from checkpoints

## Requirements

### Python Version
- Python 3.7+

### Required Dependencies
```bash
pip install numpy
pip install torch torchvision
pip install faiss-gpu  # or faiss-cpu (if no GPU available)
pip install scikit-learn
pip install tqdm
```

## Quick Start

### 1. Prepare Data

Ensure your data format is:
- Multiple `.pt` files stored in the same directory
- Each `.pt` file contains a dictionary: `{"image_path1": feature_vector1, "image_path2": feature_vector2, ...}`

### 2. Configure Parameters

Edit the `config.json` file:

```json
{
  "data_dir": "/path/to/your/pt/files",
  "output_dir": "./clustering_output",
  "feature_dim": 1024,
  "coarse_clusters": 100,
  "fine_clusters": 100,
  "use_pca": true,
  "pca_dim": 512,
  "samples_per_cluster": 10
}
```

### 3. Run Clustering

```bash
bash run_clusterling.sh config_20M_example.json
```

## Detailed Configuration

### Data Configuration
- `data_dir`: Directory path containing pt files
- `feature_dim`: Feature vector dimension (default 1024)
- `data_batch_size`: Data loading batch size
- `max_memory_gb`: Maximum memory usage limit (GB)
- `temp_dir`: Temporary file storage directory

### Clustering Parameters
- `coarse_clusters`: Number of coarse clusters (recommended 100-1000)
- `fine_clusters`: Number of fine clusters within each coarse cluster (recommended 50-200)
- `kmeans_niter`: Number of K-means iterations
- `max_gpus`: Maximum number of GPUs to use

### PCA Configuration
- `use_pca`: Whether to use PCA dimensionality reduction
- `pca_dim`: Dimension after PCA reduction
- `pca_batch_size`: PCA training batch size

### Sample Selection
- `samples_per_cluster`: Number of representative samples to select per cluster
- `sample_selection_method`: Sample selection method
  - `farthest_first`: Farthest-first selection (recommended)
  - `kmeans_centers`: K-means center-based selection
  - `hierarchical_diverse`: Hierarchical diversity selection
  - `random`: Random selection

## Output Results

After clustering completion, the following will be generated in the output directory:

### Main Results
- `cluster_results.json`: Complete clustering results dictionary
- `representative_samples.json`: Representative samples for each cluster
- `representative_samples.txt`: Representative sample paths text file
- `clustering_stats.json`: Clustering statistics

### Model Files
- `models/pca_model.pkl`: PCA model
- `models/coarse_kmeans.pkl`: Coarse clustering model
- `models/fine_kmeans_*.pkl`: Fine clustering models
- `models/scaler.pkl`: Standardization model

### Intermediate Results
- `results/coarse_labels.npy`: Coarse clustering labels
- `results/fine_labels.npy`: Fine clustering labels
- `features/pca_features.npy`: PCA-reduced features

## Performance Optimization Recommendations

### 1. Data Scale Configuration
- **Small datasets (< 1 million samples)**: 
  - Can set larger `data_batch_size`
  - Don't use PCA or use higher-dimensional PCA
  
- **Medium datasets (1-10 million samples)**: 
  - Recommend using PCA to reduce to 256-512 dimensions
  - Set appropriate memory limits
  
- **Large datasets (> 10 million samples)**: 
  - Strongly recommend using PCA dimensionality reduction
  - Use memory mapping mode
  - Increase number of coarse clusters in hierarchical clustering

### 2. GPU Configuration
- Ensure sufficient GPU memory
- For multi-GPU, at least 4GB memory per GPU
- Adjust `gpu_temp_memory` parameter to avoid memory shortage

### 3. Clustering Parameter Tuning
- Total clusters = coarse_clusters × fine_clusters
- For 10,000 target clusters, can set coarse_clusters=100, fine_clusters=100
- Or coarse_clusters=200, fine_clusters=50

### 4. Memory Management
- Set reasonable `max_memory_gb` limits
- For large datasets, use temporary directories to store intermediate results
- Regularly clean up temporary files

## Important Notes

1. **Data Consistency**: Ensure all pt files have consistent feature dimensions
2. **Storage Space**: Reserve sufficient storage space for intermediate results
3. **Computational Resources**: Large-scale clustering requires considerable time, recommend running on servers
4. **Backup Strategy**: Backup important results promptly to avoid accidental loss
