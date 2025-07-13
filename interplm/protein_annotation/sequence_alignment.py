#!/usr/bin/env python3

from Bio import SeqIO, pairwise2
from Bio.Seq import Seq
import numpy as np
import pandas as pd
from itertools import combinations
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

def calculate_identity(seq1, seq2):
    """
    Calculate sequence identity between two sequences using Biopython.
    
    Args:
        seq1: First sequence string
        seq2: Second sequence string
        
    Returns:
        Sequence identity as a float between 0 and 1
    """
    # Use Biopython's pairwise2 for global alignment with BLOSUM62
    # This is similar to Needleman-Wunsch but implemented in Biopython
    alignments = pairwise2.align.globalds(
        seq1, 
        seq2,
        pairwise2.substitution_matrices.load("BLOSUM62"),
        -10,  # gap open penalty
        -0.5,  # gap extension penalty
        one_alignment_only=True
    )
    
    if not alignments:
        return 0.0
    
    # Get the best alignment
    alignment = alignments[0]
    
    # Calculate matches
    seq1_aligned, seq2_aligned = alignment.seqA, alignment.seqB
    matches = sum(a == b for a, b in zip(seq1_aligned, seq2_aligned))
    
    # Calculate identity (matches / length of alignment)
    identity = matches / max(len(seq1), len(seq2))
    
    return identity

def calculate_identity_batch(pair):
    """Helper function for parallel processing"""
    i, j, seq1, seq2, name1, name2 = pair
    identity = calculate_identity(seq1, seq2)
    return (name1, name2, identity)

def align_batch_of_seqs(sequences, names=None, use_parallel=False, max_workers=None):
    """
    Process a batch of sequences and calculate all pairwise identities.
    
    Args:
        sequences: List of sequence strings
        names: Optional list of sequence names
        use_parallel: Whether to use parallel processing
        max_workers: Maximum number of worker processes
        
    Returns:
        DataFrame containing pairwise identities
    """
    # Use provided names or generate generic ones
    if names is None:
        names = [f"Seq_{i+1}" for i in range(len(sequences))]
    
    # Initialize results dictionary
    results = {name: {name: 1.0} for name in names}  # Self-comparisons = 1.0
    
    if use_parallel and len(sequences) > 5:  # Only worth parallelizing for larger batches
        # Prepare all pairs for parallel execution
        pairs = []
        for (i, seq1), (j, seq2) in combinations(enumerate(sequences), 2):
            name1, name2 = names[i], names[j]
            pairs.append((i, j, seq1, seq2, name1, name2))
        
        # Use ProcessPoolExecutor for parallel computation
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for name1, name2, identity in executor.map(calculate_identity_batch, pairs):
                results[name1][name2] = identity
                results[name2][name1] = identity
    else:
        # Sequential processing
        for (i, seq1), (j, seq2) in combinations(enumerate(sequences), 2):
            name1, name2 = names[i], names[j]
            identity = calculate_identity(seq1, seq2)
            
            # Store in both directions for symmetric matrix
            if name1 not in results:
                results[name1] = {name1: 1.0}  # Self-identity = 1.0
            if name2 not in results:
                results[name2] = {name2: 1.0}  # Self-identity = 1.0
                
            results[name1][name2] = identity
            results[name2][name1] = identity
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    return df

def visualize_identity_matrix(identity_df, output_file=None):
    """
    Create a heatmap visualization of the identity matrix.
    
    Args:
        identity_df: DataFrame with the identity matrix
        output_file: Optional path to save the visualization
    """
    plt.figure(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(identity_df, annot=True, cmap="YlGnBu", 
                vmin=0, vmax=1, fmt=".2f", linewidths=0.5)
    
    plt.title("Pairwise Sequence Identity Matrix")
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        print(f"Heatmap saved to {output_file}")
    else:
        plt.show()

def process_fasta_file(file_path):
    """
    Read sequences from a FASTA file.
    
    Args:
        file_path: Path to FASTA file
        
    Returns:
        Tuple of (sequences, names)
    """
    sequences = []
    names = []
    
    for record in SeqIO.parse(file_path, "fasta"):
        sequences.append(str(record.seq))
        names.append(record.id)
        
    return sequences, names

def main():
    parser = argparse.ArgumentParser(description="Calculate pairwise sequence identities")
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("-f", "--fasta", help="Input FASTA file")
    input_group.add_argument("-s", "--sequences", nargs="+", help="List of sequences")
    
    # Output options
    parser.add_argument("-o", "--output", help="Output CSV file for identity matrix")
    parser.add_argument("-v", "--visualize", action="store_true", help="Create heatmap visualization")
    parser.add_argument("--plot-output", help="Output file for heatmap (requires -v)")
    
    # Performance options
    parser.add_argument("-p", "--parallel", action="store_true", help="Use parallel processing")
    parser.add_argument("-w", "--workers", type=int, help="Number of worker processes for parallel mode")
    
    args = parser.parse_args()
    
    # Get sequences from input
    if args.fasta:
        sequences, names = process_fasta_file(args.fasta)
    else:
        sequences = args.sequences
        names = [f"Seq_{i+1}" for i in range(len(sequences))]
    
    print(f"Processing {len(sequences)} sequences...")
    start_time = time.time()
    
    # Calculate identity matrix
    identity_df = align_batch_of_seqs(
        sequences, 
        names, 
        use_parallel=args.parallel, 
        max_workers=args.workers
    )
    
    elapsed = time.time() - start_time
    print(f"Calculation completed in {elapsed:.2f} seconds")
    
    # Save matrix if requested
    if args.output:
        identity_df.to_csv(args.output)
        print(f"Identity matrix saved to {args.output}")
    else:
        print("\nIdentity Matrix:")
        print(identity_df)
    
    # Visualize if requested
    if args.visualize:
        visualize_identity_matrix(identity_df, args.plot_output)

if __name__ == "__main__":
    main()