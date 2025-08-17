import os
import numpy as np
import torch
import librosa
import matplotlib.pyplot as plt
import umap
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import silhouette_score, silhouette_samples

def extract_speaker_embeddings(pipeline, audio_file):
    """
    Extract speaker embeddings from an audio file using the pipeline
    
    Args:
        pipeline: Pyannote speaker diarization pipeline
        audio_file: Path to the audio file
    
    Returns:
        tuple: (embeddings, labels)
    """
    try:
        # Run diarization to get speaker segments
        diarization = pipeline(audio_file)
        
        # Extract embeddings
        embeddings = []
        labels = []
        
        # Attempt to use pipeline's embedding method
        embedding_model = getattr(pipeline, 'embedding', None)
        
        if embedding_model is None:
            print("Warning: No embedding model found in pipeline")
            return [], []
        
        # Load audio
        waveform, sample_rate = librosa.load(audio_file, sr=None)
        
        # Convert to torch tensor
        waveform = torch.from_numpy(waveform).float().unsqueeze(0)
        
        for segment, track, speaker in diarization.itertracks(yield_label=True):
            # Extract segment boundaries
            start = int(segment.start * sample_rate)
            end = int(segment.end * sample_rate)
            
            # Extract segment from waveform
            segment_audio = waveform[:, start:end]
            
            try:
                # Extract embedding for the segment
                embedding = embedding_model(segment_audio)
                
                # Convert to numpy and flatten if needed
                embedding_np = embedding.detach().numpy().flatten()
                
                embeddings.append(embedding_np)
                labels.append(speaker)
            
            except Exception as emb_err:
                print(f"Error extracting embedding for {speaker}: {emb_err}")
        
        return np.array(embeddings), np.array(labels)
    
    except Exception as e:
        print(f"Error in extract_speaker_embeddings: {e}")
        import traceback
        traceback.print_exc()
        return [], []

def visualize_clustering(embeddings, labels, output_dir):
    """
    Create multiple clustering visualizations
    
    Args:
        embeddings (np.array): Speaker embeddings
        labels (np.array): Speaker labels
        output_dir (str): Directory to save visualizations
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Standardize embeddings
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    # 1. UMAP Visualization
    umap_plot(embeddings_scaled, labels, os.path.join(output_dir, 'umap_visualization.png'))
    
    # 2. Hierarchical Clustering Dendrogram
    hierarchical_dendrogram(embeddings_scaled, labels, os.path.join(output_dir, 'hierarchical_dendrogram.png'))
    
    # 3. Scatter Plot with Clustering
    scatter_clustering(embeddings_scaled, labels, os.path.join(output_dir, 'scatter_clustering.png'))
    
    # 4. Silhouette Plot
    silhouette_plot(embeddings_scaled, labels, os.path.join(output_dir, 'silhouette_plot.png'))

def umap_plot(embeddings, labels, output_path):
    """Create UMAP visualization"""
    plt.figure(figsize=(12, 8))
    reducer = umap.UMAP(n_components=2, random_state=42)
    embeddings_2d = reducer.fit_transform(embeddings)
    
    unique_speakers = np.unique(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_speakers)))
    
    for i, speaker in enumerate(unique_speakers):
        mask = labels == speaker
        plt.scatter(
            embeddings_2d[mask, 0], 
            embeddings_2d[mask, 1], 
            label=f'Speaker {speaker}',
            color=colors[i],
            alpha=0.7
        )
    
    plt.title('UMAP Visualization of Speaker Embeddings')
    plt.xlabel('UMAP Component 1')
    plt.ylabel('UMAP Component 2')
    plt.legend(title='Speakers', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()

def hierarchical_dendrogram(embeddings, labels, output_path):
    """Create Hierarchical Clustering Dendrogram"""
    plt.figure(figsize=(12, 8))
    
    # Perform hierarchical clustering
    linkage_matrix = linkage(embeddings, method='ward')
    
    # Plot dendrogram
    dendrogram(
        linkage_matrix,
        labels=labels,
        leaf_rotation=90,
        leaf_font_size=8
    )
    
    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Sample Index')
    plt.ylabel('Distance')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def scatter_clustering(embeddings, labels, output_path):
    """Create Scatter Plot with Clustering"""
    # Perform clustering
    clustering = AgglomerativeClustering(n_clusters=len(np.unique(labels)))
    cluster_labels = clustering.fit_predict(embeddings)
    
    plt.figure(figsize=(12, 8))
    
    # Reduce dimensionality for visualization
    reducer = umap.UMAP(n_components=2, random_state=42)
    embeddings_2d = reducer.fit_transform(embeddings)
    
    # Plot with different colors for each cluster
    unique_clusters = np.unique(cluster_labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_clusters)))
    
    for i, cluster in enumerate(unique_clusters):
        mask = cluster_labels == cluster
        plt.scatter(
            embeddings_2d[mask, 0], 
            embeddings_2d[mask, 1], 
            label=f'Cluster {cluster}',
            color=colors[i],
            alpha=0.7
        )
    
    plt.title('Clustering Visualization')
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.legend(title='Clusters', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()

def silhouette_plot(embeddings, labels, output_path):
    """Create Silhouette Plot"""
    plt.figure(figsize=(12, 8))
    
    # Perform clustering
    n_clusters = len(np.unique(labels))
    clustering = AgglomerativeClustering(n_clusters=n_clusters)
    cluster_labels = clustering.fit_predict(embeddings)
    
    # Compute silhouette scores
    silhouette_avg = silhouette_score(embeddings, cluster_labels)
    sample_silhouette_values = silhouette_samples(embeddings, cluster_labels)
    
    y_lower = 10
    for i in range(n_clusters):
        # Aggregate the silhouette scores for samples belonging to
        # cluster i, and sort them
        ith_cluster_silhouette_values = sample_silhouette_values[cluster_labels == i]
        ith_cluster_silhouette_values.sort()

        size_cluster_i = ith_cluster_silhouette_values.shape[0]
        y_upper = y_lower + size_cluster_i

        color = plt.cm.rainbow(i / n_clusters)
        plt.fill_betweenx(np.arange(y_lower, y_upper),
                          0, ith_cluster_silhouette_values,
                          facecolor=color, edgecolor=color, alpha=0.7)

        # Label the silhouette plots with their cluster numbers at the middle
        plt.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))

        # Compute the new y_lower for next plot
        y_lower = y_upper + 10  # 10 for the bottom margin
    
    plt.title('Silhouette Plot')
    plt.xlabel('Silhouette Coefficient')
    plt.ylabel('Cluster Label')
    plt.axvline(x=silhouette_avg, color="red", linestyle="--")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print(f"Average silhouette score: {silhouette_avg}")

def extract_clustering_info(pipeline, audio_file):
    """
    Extract detailed clustering information from speaker embeddings
    
    Args:
        pipeline: Speaker diarization pipeline
        audio_file: Path to audio file
    
    Returns:
        dict: Clustering analysis results
    """
    try:
        # Extract embeddings
        embeddings, labels = extract_speaker_embeddings(pipeline, audio_file)
        
        # If no embeddings extracted
        if len(embeddings) == 0:
            return {}
        
        # Standardize embeddings
        scaler = StandardScaler()
        embeddings_scaled = scaler.fit_transform(embeddings)
        
        # Perform clustering
        n_clusters = len(np.unique(labels))
        clustering = AgglomerativeClustering(n_clusters=n_clusters)
        cluster_labels = clustering.fit_predict(embeddings_scaled)
        
        # Compute clustering metrics
        silhouette_avg = silhouette_score(embeddings_scaled, cluster_labels)
        
        # Detailed cluster analysis
        cluster_info = {}
        for cluster in range(n_clusters):
            cluster_mask = cluster_labels == cluster
            cluster_segments = [
                {
                    'speaker': labels[cluster_mask][i],
                    'embedding': embeddings_scaled[cluster_mask][i]
                } 
                for i in range(np.sum(cluster_mask))
            ]
            
            cluster_info[cluster] = {
                'size': len(cluster_segments),
                'speakers': list(set(seg['speaker'] for seg in cluster_segments)),
                'mean_embedding': np.mean([seg['embedding'] for seg in cluster_segments], axis=0).tolist()
            }
        
        # Prepare final results
        results = {
            'num_clusters': n_clusters,
            'silhouette_score': float(silhouette_avg),
            'cluster_details': cluster_info,
            'total_segments': len(embeddings)
        }
        
        return results
    
    except Exception as e:
        print(f"Error in extract_clustering_info: {e}")
        import traceback
        traceback.print_exc()
        return {}