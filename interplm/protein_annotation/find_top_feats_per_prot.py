import argparse
import os
from pathlib import Path
import pandas as pd
from Bio import SeqIO
import gzip
import numpy as np
from typing import List, Dict, Tuple, Optional
from interplm.esm.embed import embed_list_of_prot_seqs
from interplm.sae.inference import load_sae_from_hf
from tqdm import trange
import torch

# set huggingface cache dir to $SCRATCH/huggingface_cache
os.environ["HF_HOME"] = os.environ["SCRATCH"] + "/huggingface_cache"
os.environ["HF_HUB_CACHE"] = os.environ["SCRATCH"] + "/huggingface_cache"

def load_proteins_from_fasta_gz(fasta_path: str, min_length: int = 100, 
                               pdb_dir: Optional[str] = None) -> Dict[str, str]:
    """
    Load protein sequences from a gzipped FASTA file.
    
    Args:
        fasta_path: Path to the gzipped FASTA file
        min_length: Minimum sequence length to include
        pdb_dir: If provided, only include proteins with corresponding PDB files in this directory
        
    Returns:
        Dictionary mapping protein IDs to their sequences
    """
    sequences = {}
    with gzip.open(fasta_path, 'rt') as handle:
        for record in SeqIO.parse(handle, 'fasta'):
            # Filter by sequence length
            if len(record.seq) < min_length:
                continue
                
            # Filter by PDB existence if directory is specified
            if pdb_dir and not os.path.exists(f"{pdb_dir}/{record.id}.pdb"):
                continue
                
            sequences[record.id] = str(record.seq)
            
    return sequences


def process_protein_chunk(protein_seqs: List[str], esm_model_name: str = 'esm2_t33_650M_UR50D', 
                         layer: int = 18, top_k: int = 5, sae_model_name: str = 'esm2-650m') -> pd.DataFrame:
    """
    Process a chunk of protein sequences through ESM->SAE pipeline and extract top features.
    
    Args:
        protein_seqs: List of protein sequences to process
        esm_model_name: Name of the ESM model to use
        layer: Which ESM layer to extract embeddings from
        top_k: Number of top features to extract
        
    Returns:
        DataFrame containing the top k features by average and max for each protein,
        along with the positions of maximum activation, ranks, and max values for each feature
    """
    # Step 1: Get ESM embeddings
    esm_embds = embed_list_of_prot_seqs(
        protein_seq_list=protein_seqs, 
        esm_model_name=esm_model_name, 
        layer=layer
    )
    
    # Step 2: Load SAE model and get SAE features
    sae = load_sae_from_hf(plm_model=sae_model_name, plm_layer=layer)
    with torch.no_grad():
        sae_feats = [sae.encode(embd) for embd in esm_embds]

    
    # Step 3: Find top k features and their positions for each sequence
    top_k_feats_by_avg = []
    top_k_feats_by_max = []
    max_positions = []
    feat_ranks_by_avg = []
    feat_ranks_by_max = []
    max_feat_values = []  # Store max values for each feature
    
    for sae_feat in sae_feats:
        # Convert to numpy and calculate statistics
        feat_np = sae_feat.cpu().numpy()
        mean_feat_act = feat_np.mean(axis=0)
        max_feat_act = feat_np.max(axis=0)
        
        # Get indices and ranks of top k features
        avg_ranks = len(mean_feat_act) - np.argsort(np.argsort(mean_feat_act))
        max_ranks = len(max_feat_act) - np.argsort(np.argsort(max_feat_act))
        
        top_k_avg_idx = np.argsort(mean_feat_act)[-top_k:]
        top_k_max_idx = np.argsort(max_feat_act)[-top_k:]
        
        # Store features and their ranks
        top_k_feats_by_avg.append(top_k_avg_idx.tolist())
        top_k_feats_by_max.append(top_k_max_idx.tolist())
        
        # Create dictionaries mapping feature indices to their ranks
        avg_rank_dict = {int(idx): int(avg_ranks[idx]) for idx in top_k_avg_idx}
        max_rank_dict = {int(idx): int(max_ranks[idx]) for idx in top_k_max_idx}
        
        feat_ranks_by_avg.append(avg_rank_dict)
        feat_ranks_by_max.append(max_rank_dict)
        
        # Find positions and max values of maximum activation for each feature
        feat_positions = {}
        feat_max_values = {}
        for feat_idx in set(top_k_avg_idx) | set(top_k_max_idx):
            feat_idx = int(feat_idx)
            feat_positions[feat_idx] = int(np.argmax(feat_np[:, feat_idx]))
            feat_max_values[feat_idx] = float(max_feat_act[feat_idx])
            
        max_positions.append(feat_positions)
        max_feat_values.append(feat_max_values)
    
    # Create a DataFrame with results
    results = pd.DataFrame({
        'top_features_by_avg': top_k_feats_by_avg,
        'top_features_by_max': top_k_feats_by_max,
        'max_activation_positions': max_positions,
        'feature_ranks_by_avg': feat_ranks_by_avg,
        'feature_ranks_by_max': feat_ranks_by_max,
        'max_feature_values': max_feat_values
    })
    
    return results


def main(fasta_path: str, output_path: str, chunk_size: int = 10, 
         min_length: int = 100, pdb_dir: Optional[str] = None,
         esm_model_name: str = 'esm2_t33_650M_UR50D', layer: int = 18, 
         top_k: int = 5, sae_model_name: str = 'esm2-650m', debug_mode: bool = False):
    """
    Main function to process a FASTA file in chunks and save results.
    
    Args:
        fasta_path: Path to the gzipped FASTA file
        output_path: Path to save the results DataFrame
        chunk_size: Number of proteins to process at once
        min_length: Minimum sequence length to include
        pdb_dir: If provided, only include proteins with corresponding PDB files in this directory
        esm_model_name: Name of the ESM model to use
        layer: Which ESM layer to extract embeddings from
        top_k: Number of top features to extract
    """
    print(f"Loading protein sequences from {fasta_path}...")
    sequences = load_proteins_from_fasta_gz(fasta_path, min_length, pdb_dir)

    if debug_mode:
        sequences = {k: v for k, v in sequences.items() if k in list(sequences.keys())[:10]}

    print(f"Loaded {len(sequences)} protein sequences.")
    
    # Convert the dictionary to lists for easier chunking
    protein_ids = list(sequences.keys())
    protein_seqs = list(sequences.values())
    
    # Initialize empty results
    all_results = []
    
    # Process in chunks
    for i in trange(0, len(protein_seqs), chunk_size):
        chunk_start = i
        chunk_end = min(i + chunk_size, len(protein_seqs))
        
        print(f"Processing chunk {chunk_start//chunk_size + 1}/{(len(protein_seqs) + chunk_size - 1)//chunk_size}: "
              f"proteins {chunk_start+1}-{chunk_end}")
        
        # Extract the current chunk
        chunk_seqs = protein_seqs[chunk_start:chunk_end]
        chunk_ids = protein_ids[chunk_start:chunk_end]
        
        # Process the chunk
        chunk_results = process_protein_chunk(
            chunk_seqs, 
            esm_model_name=esm_model_name, 
            layer=layer, 
            top_k=top_k,
            sae_model_name=sae_model_name,
        )
        
        # Add protein IDs to the results
        chunk_results['protein_id'] = chunk_ids
        
        # Save the chunk results
        all_results.append(chunk_results)
    
    # Combine all chunks
    final_results = pd.concat(all_results, ignore_index=True).set_index('protein_id')
    final_results.to_csv(output_path, index=True)

    print(f"Saving results to {output_path}...")
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--metagenome_dir', type=str, default='../../metagenome')
    parser.add_argument('--chunk_size', type=int, default=500)
    parser.add_argument('--min_length', type=int, default=100)
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--esm_model_name', type=str, default='esm2_t33_650M_UR50D')
    parser.add_argument('--layer', type=int, default=18)
    parser.add_argument('--sae_model_name', type=str, default='esm2-650m')
    parser.add_argument('--debug_mode', type=bool, default=False)

    args = parser.parse_args()
    
    metagenome_dir = Path(args.metagenome_dir)

    # make sure metagenome_dir exists and has consensus_all.fasta.gz and pdb directory
    if not metagenome_dir.exists():
        raise FileNotFoundError(f"Metagenome directory {metagenome_dir} does not exist")
    if not (metagenome_dir / 'consensus_all.fasta.gz').exists():
        raise FileNotFoundError(f"Consensus all fasta file {metagenome_dir / 'consensus_all.fasta.gz'} does not exist")
    if not (metagenome_dir / 'pdb').exists():
        raise FileNotFoundError(f"PDB directory {metagenome_dir / 'pdb'} does not exist")

    main(
        fasta_path=metagenome_dir / 'consensus_all.fasta.gz',
        output_path=metagenome_dir / 'protein_top_features.csv',
        chunk_size=args.chunk_size,
        min_length=args.min_length,
        pdb_dir=metagenome_dir / 'pdb',
        top_k=args.top_k,
        esm_model_name=args.esm_model_name,
        layer=args.layer,
        sae_model_name=args.sae_model_name,
        debug_mode=args.debug_mode,
    )