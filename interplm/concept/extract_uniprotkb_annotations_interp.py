"""
Script for processing UniProtKB protein data into a format suitable for machine learning.
This script:
1. Filters and shards UniProtKB annotation data
2. Expands protein features to amino acid level
3. Converts data into sparse matrix format for efficient storage

Usage:
    python extract_uniprotkb_annotations.py \
        --input_uniprot_path ../../data/uniprotkb.tsv.gz \
        --output_dir ../../data/processed/ \
        --n_shards 5
"""

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm

import numpy as np
import pandas as pd
from scipy import sparse
from tap import tapify

from interplm.concept.uniprotkb_concept_constants import (
    aa_map,
    binary_meta_cols,
    categorical_concepts,
    paired_binary_cols,
)
from interplm.concept.uniprotkb_parsing_utils_jake import (
    analyze_categorical_features,
    process_binary_feature,
    process_categorical_feature,
    process_interaction_feature,
)

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
import os
import io

import sys, errno, re, json, ssl

import sys, errno, re, json, ssl
from urllib import request
from urllib.error import HTTPError
from time import sleep

import pandas as pd
from sklearn.metrics import f1_score

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

base_url = "https://www.ebi.ac.uk/interpro/wwwapi//entry/all/protein/reviewed/<uniprot_id>/"

base_url = "https://www.ebi.ac.uk/interpro/wwwapi//entry/all/protein/reviewed/<uniprot_id>/"

def parse_items(items):
    if isinstance(items, list):
        return ",".join(items)
    return ""

def parse_member_databases(dbs):
    if isinstance(dbs, dict):
        return ";".join([f"{db}:{','.join(dbs[db])}" for db in dbs.keys()])
    return ""

def parse_go_terms(gos):
    if isinstance(gos, list):
        return ",".join([go["identifier"] for go in gos])
    return ""

def parse_locations(locations):
    if isinstance(locations, list):
        return ",".join(
            [
                ",".join([
                    f"{fragment['start']}..{fragment['end']}"
                    for fragment in location["fragments"]
                ])
                for location in locations
            ]
        )
    return ""

def parse_column(value, selector):
    """Selectively parse a given value based on the selector string."""
    if value is None:
        return ""
    elif "member_databases" in selector:
        return parse_member_databases(value)
    elif "go_terms" in selector:
        return parse_go_terms(value)
    elif "children" in selector:
        return parse_items(value)
    elif "locations" in selector:
        return parse_locations(value)
    return str(value)

def interpro_tsv(uniprot_id):
    """
    Returns all InterPro match data for B1KDN0 as a TSV string.
    """
    context = ssl._create_unverified_context()
    next_url = base_url.replace("<uniprot_id>", uniprot_id)
    attempts = 0

    # We'll collect all lines into this list and return them as one string.
    tsv_lines = []
    wrote_header = False

    while next_url:
        try:
            req = request.Request(next_url, headers={"Accept": "application/json"})
            res = request.urlopen(req, context=context)

            if res.status == 408:
                sleep(61)
                continue
            elif res.status == 204:
                break

            payload = json.loads(res.read().decode())
            next_url = payload["next"]
            attempts = 0

        except HTTPError as e:
            if e.code == 408:
                sleep(61)
                continue
            else:
                if attempts < 3:
                    attempts += 1
                    sleep(61)
                    continue
                else:
                    sys.stderr.write("LAST URL: " + next_url)
                    raise e

        # Write header line only once.
        if not wrote_header:
            header = [
                "accession",
                "name",
                "source_database",
                "type",
                "integrated",
                "member_databases",
                "go_terms",
                "protein_accession",
                "protein_length",
                "entry_protein_locations",
            ]
            tsv_lines.append("\t".join(header))
            wrote_header = True

        # Process each item in the current payload
        for item in payload["results"]:
            row = []
            row.append(parse_column(item["metadata"]["accession"], 'metadata.accession'))
            row.append(parse_column(item["metadata"]["name"], 'metadata.name'))
            row.append(parse_column(item["metadata"]["source_database"], 'metadata.source_database'))
            row.append(parse_column(item["metadata"]["type"], 'metadata.type'))
            row.append(parse_column(item["metadata"]["integrated"], 'metadata.integrated'))
            row.append(parse_column(item["metadata"]["member_databases"], 'metadata.member_databases'))
            row.append(parse_column(item["metadata"]["go_terms"], 'metadata.go_terms'))
            row.append(parse_column(item["proteins"][0]["accession"], 'proteins[0].accession'))
            row.append(parse_column(item["proteins"][0]["protein_length"], 'proteins[0].protein_length'))
            row.append(parse_column(item["proteins"][0]["entry_protein_locations"], 'proteins[0].entry_protein_locations'))
            tsv_lines.append("\t".join(row))

        # Pause briefly to avoid hitting API rate limits
        if next_url:
            sleep(1)

    # Return all lines as one TSV string (with newlines)
    return "\n".join(tsv_lines)


def add_sequence_features(row: pd.Series) -> pd.Series:
    """Add amino acid and position features to a protein sequence row."""
    split_sequence = list(row["Sequence"])
    row["amino_acid"] = split_sequence
    row["local_index"] = list(range(len(split_sequence)))
    return row


def expand_features(
    df: pd.DataFrame,
    categorical_column_options: Dict[str, List[str]],
    binary_cols: List[str],
    interaction_cols: List[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Expand all protein features to amino acid level.
    """
    new_columns = defaultdict(list)

    # Process categorical features
    for col, category_options in categorical_column_options.items():
        # Initialize current index for each category
        current_index = {cat: 1 for cat in category_options}
        #logger.info(f"Processing categorical column: {col}")

        # Handle case where this shard has no data for this column
        if df[col].isnull().all():
            for category_option in category_options:
                new_columns[f"{col}_{category_option}"] = df["Length"].apply(
                    lambda x: [False] * x
                )

        else:
            # Each column has a short name separator (e.g. ACT_SITE for Active Site column)
            try:
                col_name = df[col].dropna().iloc[0].split(" ")[0]
            except:
                continue

            # For each row, extract all sub-categories and instead of just using 0,1 to indicate
            # presence, use a counter to keep track of the number of times a sub-category appears
            # and every amino acid within one occurance gets the same index so that later, if a
            # concept appears multiple times, we can distinguish the various instances / domains.
            for _, row in df.iterrows():
                results, current_index = process_categorical_feature(
                    row[col], col_name, category_options, row["Length"], current_index
                )
                for category_option, result in zip(category_options, results):
                    new_columns[f"{col}_{category_option}"].append(result)

    # Process binary features
    for col in binary_cols:
        current_index = 1
        #logger.info(f"Processing binary column: {col}")

        try:
            col_name = df[col].dropna().iloc[0].split(" ")[0]
        except:
            continue
        for _, row in df.iterrows():
            result, current_index = process_binary_feature(
                row[col], col_name, row["Length"], current_index
            )
            new_columns[f"{col}_binary"].append(result)

    # Process interaction features
    for col in interaction_cols:
        #logger.info(f"Processing interaction column: {col}")

        col_name = df[col].dropna().iloc[0].split(" ")[0]
        for _, row in df.iterrows():
            indices, _ = process_interaction_feature(row[col], col_name, row["Length"])
            new_columns[f"{col}_binary"].append(indices)

    #logger.info("Combining expanded features...")
    return pd.concat([df, pd.DataFrame(new_columns)], axis=1), list(new_columns.keys())


def one_hot_encode(
    df: pd.DataFrame, column: str, mapping: Dict[str, str], include_other: bool = True
) -> pd.DataFrame:
    """
    Efficiently one-hot encode a column with an optional 'Other' category.
    """
    categories = list(mapping.keys())
    if include_other:
        categories.append("Other")

    encoding_series = pd.Categorical(
        df[column].apply(lambda x: x if x in mapping else "Other"),
        categories=categories,
    )

    return pd.concat([df, pd.get_dummies(encoding_series, prefix=column)], axis=1)


def preprocess_proteins(
    df: pd.DataFrame,
    min_protein_length: int,
) -> pd.DataFrame:
    """Clean and filter protein dataset.

    - Shuffles data
    - Removes proteins without AlphaFoldDB structures
    - Removes proteins longer than min_protein_length
    - Removes duplicate sequences
    """
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df = df[df["Length"] <= min_protein_length]
    df = df[df["AlphaFoldDB"].notnull()]
    df = df.drop_duplicates(subset=["Sequence"], keep="first")
    return df


def enumerate_protein_subcategories(
    df: pd.DataFrame,
    min_required_instances: int = 100,
) -> Dict[str, List[str]]:
    """Analyze which subcategories appear enough times to be useful for ML."""
    categorical_options = {}
    for col_name, col_shortname, col_separator in categorical_concepts:
        if col_name in df.columns:
            _, _, _, notes = analyze_categorical_features(
                df, col_name, col_shortname, col_separator
            )
            notes = notes[notes >= min_required_instances]
            categorical_options[col_name] = [c for c in notes.keys() if c != ""] + ["any"]
    return categorical_options


def shard_protein_data(
    df: pd.DataFrame,
    output_dir: Path,
    n_shards: int,
) -> None:
    """Split preprocessed data into shards for parallel processing."""
    shard_size = len(df) // n_shards
    for i in range(0, len(df), shard_size):
        shard_id = i // shard_size
        df_shard = df.iloc[i : min(i + shard_size, len(df))].reset_index(drop=True)

        shard_dir = output_dir / f"shard_{shard_id}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        df_shard.to_csv(shard_dir / "protein_data.tsv", sep="\t", index=False)


def get_uniprot_features(
    df,
    output_dir: Path,
    categorical_options: Dict[str, List[str]],
    binary_cols: List[str],
    interaction_cols: List[str],
    overwrite: bool = False,
):
    """
    Process a single shard of UniProt data and converts a protein-level tsv into
    an amino acid-level sparse matrix with labels for each concept type.
    """
    #df = pd.read_csv(input_path, sep="\t")

    # Add sequence features
    df = df.apply(add_sequence_features, axis=1)

    # Expand features
    df, new_cols = expand_features(
        df=df,
        categorical_column_options=categorical_options,
        binary_cols=binary_cols,
        interaction_cols=interaction_cols,
    )

    # Explode to amino acid level
    cols_to_expand = ["amino_acid", "local_index"] + new_cols
    #print(cols_to_expand)
    df = df[["uniprot_entry_id"] + cols_to_expand].reset_index(drop=True)

    # Clean up some of the concept names to make them more readable
    df.columns = [re.sub(r"_binary", "", col) for col in df.columns]
    df.columns = [re.sub(r" \[FT\]", "", col) for col in df.columns]

    # One-hot encode amino acids
    #df = one_hot_encode(df, "amino_acid", aa_map, include_other=True)

    # Save metadata (Entry, amino acid, local index)
    #metadata = df.iloc[:, :3]
    #metadata.to_csv(output_metadata, index=False)

    # Save concept columns if they don't exist yet
    #concept_col_file = output_dir / "uniprotkb_aa_concepts_columns.txt"
    #if not concept_col_file.exists():
        #columns = df.columns[3:]  # Skip metadata columns
        #concept_col_file.write_text("\n".join(columns))

    # Convert features to sparse matrix
    #feature_matrix = sparse.csr_matrix(df.iloc[:, 3:].astype(np.uint32))
    #df.to_csv(output_full)
    ignore_cols = ['uniprot_entry_id', 'amino_acid', 'local_index']

    df['Uniprot Features'] = df.apply(lambda row: row.drop(ignore_cols).index[row.drop(ignore_cols).astype(bool)].tolist(), axis=1)
    return df['Uniprot Features']


def main(
    input_uniprot_path: Path,
    output_dir: Path = Path("../../data/processed/"),
    n_shards: int = 5,
    min_required_instances: int = 100,
    min_protein_length: int = 1022,
    overwrite: bool = False
):
    """
    Process UniProt protein data into a machine learning-ready format.

    Args:
        input_uniprot_path: Path to input UniProt TSV file
        output_dir: Directory to save processed data
        n_shards: Number of shards to split data into
        min_required_instances: Minimum number of instances required for a
            concept sub-type to be included.
    """
    logger.info("Starting UniProt data processing...")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Preprocess data
    df = pd.read_csv(input_uniprot_path, sep="\t")
    df = preprocess_proteins(df, min_protein_length)
    #shard_protein_data(df, output_dir, n_shards)

    # Dynamically determine which sub-categories are abundant enough to include
    categorical_options = enumerate_protein_subcategories(df, min_required_instances)

    # Process each shard
    for shard in range(n_shards):
        convert_shard_to_amino_acid_features(
            shard_id=shard,
            input_path=output_dir / f"shard_{shard}" / "protein_data.tsv",
            output_dir=output_dir,
            categorical_options=categorical_options,
            binary_cols=binary_meta_cols,
            interaction_cols=paired_binary_cols,
            overwrite=overwrite,
        )

    logger.info("UniProt data processing complete!")


if __name__ == "__main__":
    df = pd.read_csv("/oak/stanford/groups/jamesz/jes/interp-agents/uniprotkb/proteins.tsv.gz", sep="\t")
    df = preprocess_proteins(df, 1022)
    categorical_options = enumerate_protein_subcategories(df, 10)
    output_dir = Path("/oak/stanford/groups/jamesz/jes/interp-agents/uniprotkb/annotations")
    n_shards = 1000

    #shard_protein_data(df, output_dir, n_shards)

    # Dynamically determine which sub-categories are abundant enough to include
    categorical_options = enumerate_protein_subcategories(df, 10)
    for shard in sorted(os.listdir("/oak/stanford/groups/jamesz/jes/interp-agents/uniprotkb/annotations")):
        input_path = Path("/oak/stanford/groups/jamesz/jes/interp-agents/uniprotkb/annotations")
        output_dir = Path("/oak/stanford/groups/jamesz/jes/interp-agents/uniprotkb/annotations")

        convert_shard_to_amino_acid_features(
            shard_id=int(shard.split("_")[1]),
            input_path=output_dir / f"{shard}" / "protein_data.tsv",
            output_dir=output_dir,
            categorical_options=categorical_options,
            binary_cols=binary_meta_cols,
            interaction_cols=paired_binary_cols,
            overwrite=False,
        )
