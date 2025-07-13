import pandas as pd
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import argparse
import os




def subsample_by_activation(df, sample_sizes_dict, min_top_samples=2, min_total_samples=60):
    """
    Subsample a DataFrame based on values in 'Maximum activation value' column
    with additional constraints on minimum samples.
    
    Parameters:
    df (pd.DataFrame): Input DataFrame with 'Maximum activation value' column
    sample_sizes_dict (dict): Dictionary mapping activation values to desired sample sizes
    min_top_samples (int): Minimum required samples for activation value 1.0
    min_total_samples (int): Minimum required total samples across all values
    
    Returns:
    pd.DataFrame or None: Subsampled DataFrame or None if constraints aren't met
    """
    # Check condition 1: minimum samples for activation value 1.0
    top_samples = df[df['Maximum activation value in protein'] > 0.8]
    if len(top_samples) < min_top_samples:
        print("Not enough examples, ", len(top_samples))
        return None
    
    # Initialize list to store sampled DataFrames
    sampled_dfs = []
    already_sampled_indices = set()
    total_desired_samples = sum(sample_sizes_dict.values())

    # Get the type of maximum activation value
    act_value_dtype = df["Maximum activation value in protein"].dtype.type
    
    # First pass: sample according to the dictionary
    for activation_value, sample_size in sample_sizes_dict.items():
        subset = df[df['Maximum activation value in protein'] == act_value_dtype(activation_value)]
        actual_sample_size = min(len(subset), sample_size)
        
        if actual_sample_size > 0:
            sampled = subset.sample(n=actual_sample_size, random_state=42)
            sampled_dfs.append(sampled)
            already_sampled_indices.update(sampled.index)
    
    # Combine initial samples
    result = pd.concat(sampled_dfs, axis=0, ignore_index=False)
    
    # Check if we need additional samples
    if len(result) < min_total_samples:
        # Get remaining samples needed
        additional_samples_needed = min_total_samples - len(result)
        
        # Get available samples with activation value > 0.0 that haven't been sampled yet
        available_df = df[
            (df.index.isin(already_sampled_indices) == False) & 
            (df['Maximum activation value in protein'] > 0.0)
        ]
        
        if len(available_df) > 0:
            # Sample randomly from remaining rows
            sample_size = min(additional_samples_needed, len(available_df))
            additional_samples = available_df.sample(n=sample_size, random_state=42)
            result = pd.concat([result, additional_samples], axis=0)

    # Reset index for final result
    result = result.reset_index(drop=True)

    orig_cols = result.columns
    result = result.dropna(axis=1, how='all')

    return result

def create_train_test_split(df):
    """
    Split DataFrame into train and test sets ensuring even distribution of activation values.
    
    Parameters:
    df (pd.DataFrame): Input DataFrame
    
    Returns:
    tuple: (train_df, test_df)
    """
    sorted_df = df.sort_values('Maximum activation value in protein')
    test_indices = sorted_df.index[::2]
    train_indices = sorted_df.index[1::2]
    
    train_df = sorted_df.loc[train_indices].reset_index(drop=True)
    test_df = sorted_df.loc[test_indices].reset_index(drop=True)
    
    return train_df, test_df


def save_split_datasets(train_df, train_deduped_df, test_df, base_dir, feature_dir):
    """
    Save train and test datasets in specific formats and locations.
    
    Parameters:
    train_df (pd.DataFrame): Training data
    test_df (pd.DataFrame): Test data
    feature_dir (Path): Base directory for the feature
    """
    # Create directories if they don't exist
    train_dir = Path(f"{base_dir_string}/feature_{feature_dir}") / "train"
    train_deduped_dir = Path(f"{base_dir_string}/feature_{feature_dir}") / "train_deduped"
    test_dir = Path(f"{base_dir_string}/feature_{feature_dir}") / "test"
    train_dir.mkdir(exist_ok=True)
    train_deduped_dir.mkdir(exist_ok=True)
    test_dir.mkdir(exist_ok=True)
    
    # Save train data
    train_df.to_csv(train_dir / "full.csv", index=False)
    train_deduped_df.to_csv(train_deduped_dir / "full.csv",index=False)
    # Save test data in different formats
    # 1. no_labels.csv - Entry and empty Maximum activation value column
    test_df.to_csv(Path(f"{base_dir_string}/feature_{feature_dir}") / "test" / "full.csv",index=False)
    test_df = pd.read_csv(Path(f"{base_dir_string}/feature_{feature_dir}") / "test" / "full.csv")
    no_labels_df = test_df[["uniprot_entry_id"]].copy()
    no_labels_df["Maximum activation value in protein"] = ""  # Empty column
    no_labels_df.to_csv(
        test_dir / "no_labels.csv", 
        index=False
    )
    
    # 2. metadata_only.csv - all columns except specified ones
    exclude_columns = [
        "Amino acids of highest activated positions in protein",
        "Indices and activation values of all activated positions",
        "Highest activated indices in protein",
        "Maximum activation value in protein"
    ]
    metadata_columns = [col for col in test_df.columns if col not in exclude_columns]
    test_df[metadata_columns].to_csv(
        test_dir / "metadata_only.csv", 
        index=False
    )
    
    # 3. labels_only.csv - uniprot_entry_id and Maximum activation value
    test_df[["uniprot_entry_id", "Maximum activation value in protein"]].to_csv(
        test_dir / "labels_only.csv", 
        index=False
    )


if __name__ == "__main__":

    base_dir_string = "features/"
    working_dir = Path("features")
    features_dir = working_dir 
    file_names = os.listdir(features_dir)
    #file_names = sorted([int(feat.split("_")[1]) for feat in file_names])
    # Load sample sizes from json
    with open("train_set_sizes.json") as f:
       test_set_sizes = json.load(f)

    # Initialize counters
    total_features = 0
    not_enough_examples_count = 0

    # Iterate over all feature folders
    for feature_dir in [str(elem) for elem in range(0,1000)]:
        #if feature_dir.is_dir():  # Make sure it's a directory
            total_features += 1
            print(f"Processing {feature_dir}")
            
            # Check if protein_activations.csv exists
            protein_activations_file = Path(f"{base_dir_string}/feature_{feature_dir}/protein_activations.csv")
            print(protein_activations_file)
            if not protein_activations_file.exists():
                print(f"Skipping {feature_dir} - no protein_activations.csv found")
                continue
                
            #try:
                # Load data
            data_to_subsample = pd.read_csv(protein_activations_file)

            # Gene deduplication!!

            data_to_subsample["Gene name"] = data_to_subsample["Entry Name"].str.split("_").str[0]
            train_subsample, test_subsample = create_train_test_split(data_to_subsample)            
            train_subsample_deduped = train_subsample.drop_duplicates("Gene name",keep="last").reset_index(drop=True)
            test_subsample_deduped = test_subsample.drop_duplicates("Gene name",keep="last")
            train_after_sampling = subsample_by_activation(train_subsample, test_set_sizes)
            train_deduped_after_sampling = subsample_by_activation(train_subsample_deduped, test_set_sizes)
            test_deduped_after_sampling = subsample_by_activation(test_subsample_deduped, test_set_sizes)

            # Try to subsample
            fail = 0
            for this in [train_after_sampling,train_deduped_after_sampling,test_deduped_after_sampling]:            
                if this is None:
                    fail = 1
            if fail==1:
                not_enough_examples_count += 1
                print(f"{feature_dir}: Not enough examples - creating not_enough_examples.txt")
                (Path(f"{base_dir_string}/feature_{feature_dir}") / "not_enough_examples.txt").touch()
            else:
                # Split into train and test sets

                
                # Save all the split datasets
                save_split_datasets(train_after_sampling, train_deduped_after_sampling, test_deduped_after_sampling, base_dir_string, feature_dir)
                #    print(f"{feature_dir.name}: Successfully saved all datasets")
                    
            #except Exception as e:
            #    print(f"Error processing {feature_dir}: {str(e)}")
            #    continue

    # Print final statistics
    print("\nProcessing complete!")
    print(f"Total features processed: {total_features}")
    print(f"Features with not enough examples: {not_enough_examples_count}")
    print(f"Success rate: {((total_features - not_enough_examples_count) / total_features * 100):.1f}%")