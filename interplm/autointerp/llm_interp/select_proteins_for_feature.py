import torch
import numpy as np
import pandas as pd
import os
import pickle
import time
from scipy import sparse
from interplm.constants import DASHBOARD_CACHE_DIR, TRAINED_MODELS_DIR
from concurrent.futures import ThreadPoolExecutor, as_completed
import pickle

from tqdm import trange, tqdm
from interplm.feature_vis.track_activation_per_protein import (
    PerProteinActivationTracker,
)
from interplm.sae.inference import load_sae, get_sae_feats_in_batches, get_sae_feats_in_batches_alt, encode_subset_of_feats 
from interplm.esm.embed import embed_list_of_prot_seqs

from pathlib import Path
from collections import defaultdict
import json


def get_map_from_embd_idx_to_uniprot_id(uniprot_metadata_path):
    uniprot_id_metadata = pd.read_csv(uniprot_metadata_path, sep="\t")[["Entry", "Sequence"]]
    uniprot_id_metadata["Sequence"] = uniprot_id_metadata["Sequence"].apply(list)
    return uniprot_id_metadata.explode(column="Sequence")["Entry"].reset_index(drop=True)


def organize_proteins_by_activation_level_across_uniprot(sae,
                                feats_to_scan: list[int],
                                uniprot_esm_embds_dir: Path,
                                uniprot_metadata_dir: Path, # /scratch/users/epsimon/uniprotkb
                                n_shards:int = 10,
                                lower_quantile_thresholds = [(0.0, 0.0),(0.0,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.4),(0.4,0.5),(0.5,0.6),(0.6,0.7),(0.7,0.8),(0.8,0.9),(0.9,1.0)],
                                device="cuda",
                                feat_start: int = 0,
                                feat_end: int = 10001):
    """ For each feature, finds uniprot IDs for proteins that maximally activate in each qualtile
    """
    print("Starting protein tracker")

    total_features = sae.dict_size
    tracker = PerProteinActivationTracker(total_features, n_top = 10, lower_quantile_thresholds=lower_quantile_thresholds)

    for shard in trange(n_shards):
        esm_acts = torch.load(uniprot_esm_embds_dir / f"shard_{shard}.pt", map_location=device)
        tensor_length = esm_acts.shape[0]


        uniprot_id_per_aa = get_map_from_embd_idx_to_uniprot_id(uniprot_metadata_dir / f"shard_{shard}" / "protein_data.tsv")

        # Get SAE features for all AA in the current shard
        sae_feats = get_sae_feats_in_batches(sae=sae,
                            device=device,
                            esm_embds=esm_acts,
                            chunk_size=10000,
                            feat_list=feats_to_scan).numpy()

            # Create a mapping from uniprot ID to indices in the SAE featuers
        prot_id_to_idx = defaultdict(list)
        for i, uniprot_entry_id in enumerate(uniprot_id_per_aa):
            prot_id_to_idx[uniprot_entry_id].append(i)

        # Iterate through each protein (and all their respective AAs) and update the tracker for all specified features
        for uniprot_entry_id, prot_idx in prot_id_to_idx.items():
            tracker.update(sae_feats[prot_idx], protein_id=uniprot_entry_id, feature_ids=feats_to_scan)
        del sae_feats
    with open(f'tracker_{str(feat_start)}_{str(feat_end)}.pkl', 'wb') as f:
        pickle.dump(tracker, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("pickled")
    return tracker

    

def select_prots_maximally_activating_in_each_quantile(sae_path,
                                                        uniprot_esm_embds_dir: Path,
                                                        uniprot_metadata_dir: Path, 
                                                        feat_start: int,
                                                        feat_end: int,
                                                        #input_feat_list_path: Path,
                                                        uniprotkb_metadata_path: Path,
                                                        output_dir: Path,
                                                        esm_model_name: str = "esm2_t33_650M_UR50D",
                                                        esm_layer: int = 18,
                                                        n_shards: int = 100,
                                                        lower_quantile_thresholds = [(0.0, 0.0),(0.0,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.4),(0.4,0.5),(0.5,0.6),(0.6,0.7),(0.7,0.8),(0.8,0.9),(0.9,1.0)],
                                                        max_entries_per_quantile = 100,
                                                        overwrite: bool = False,
                                                        start_feature_idx: int | None = None,
                                                        end_feature_idx: int | None = None,
                                                        ):
    """ For each feature, finds uniprot IDs for proteins that maximally activate in each qualtile
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sae = load_sae(model_path=sae_path, device=device)


    feats_to_scan = range(feat_start,feat_end+1)
    if os.path.exists(f"interp-agents/tracker_{feat_start}_{feat_end}.pkl"):
        with open(f"interp-agents/tracker_{feat_start}_{feat_end}.pkl", 'rb') as f:
            protein_tracker = pickle.load(f)
        print("tracker loaded")
    else:
        print("have to make tracker")
        protein_tracker = organize_proteins_by_activation_level_across_uniprot(sae=sae,
                                    feats_to_scan=feats_to_scan,
                                    uniprot_esm_embds_dir=uniprot_esm_embds_dir,
                                    uniprot_metadata_dir=uniprot_metadata_dir,
                                    n_shards=n_shards,
                                    lower_quantile_thresholds=lower_quantile_thresholds,
                                    device=device,
                                    feat_start = feat_start,
                                    feat_end = feat_end)
        print("tracker made")

    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    for feat, quantile_lists in enumerate(protein_tracker.lower_quantile_lists):
        if feat in feats_to_scan:
            
            # Create feature-specific directory
            feat_dir = output_dir / f"feature_{feat}"

            if not overwrite and feat_dir.exists():
                print(f"Skipping feature_{feat}, directory already exists")
                continue

            feat_dir.mkdir(exist_ok=True)
            
            # Prepare data for CSV
            protein_data = []
            for quantile, quantile_res in quantile_lists.items():
                quantile_res = list(quantile_res)
                if len(quantile_res) > max_entries_per_quantile:
                    quantile_res = np.random.choice(quantile_res, max_entries_per_quantile, replace=False).tolist()
                
                # Add each protein with its quantile range
                for uniprot_entry_id in quantile_res:
                    protein_data.append({
                        'uniprot_entry_id': uniprot_entry_id,
                        'max_activation_range': f"{quantile[0]}-{quantile[1]}"
                    })
            
            # Only prepare and save CSV if sufficient features are identified
            # TODO: add more threshold than len > 0 
            if len(protein_data) > 0:
                df = pd.DataFrame(protein_data)
                uniprotkb_df = pd.read_csv(uniprotkb_metadata_path) #compression="gzip", sep="\t")
                df = add_uniprot_metadata_to_proteins(df, uniprotkb_df)
                print("start")
                feats_for_uniprot_seqs = get_single_feat_val_across_proteins(
                    sae=sae,
                    esm_name=esm_model_name,
                    esm_layer=esm_layer,
                    sequence_list=df["Sequence"].tolist(),
                    feature_id=feat,
                    device=device,
                )
                print("stop")


                # Add activation information
                df['Highest activated indices in protein'] = None
                df['Max activation value in protein'] = None
                df['Amino acids of highest activated positions in protein'] = None
                df['Indices and activation values of all activated positions'] = None

                for row, feat in zip(df.itertuples(), feats_for_uniprot_seqs):
                    start, end = row.max_activation_range.split("-")
                    start, end = float(start), float(end)
                    mask = (feat > start) & (feat <= end)
                    indices = [(x+1) for x in np.where(mask)[0]]
                    df.at[row.Index, 'Highest activated indices in protein'] = indices
                    df.at[row.Index, 'Maximum activation value in protein'] = end
                    df.at[row.Index, 'Amino acids of highest activated positions in protein'] = \
                        "".join(np.array(list(row.Sequence))[mask])
                    df.at[row.Index, 'Indices and activation values of all activated positions'] = {i+1: round((np.ceil(v * 10) / 10), 1) for i, v in enumerate(feat) if v > 0}


                # Re-order columns
                cols = list(df.columns)
                for col in ['Maximum activation value in protein', 'Highest activated indices in protein',
                            'Amino acids of highest activated positions in protein', 'Indices and activation values of all activated positions']:
                    cols.insert(1, cols.pop(cols.index(col)))
                cols.remove('max_activation_range')

                df = df[cols]

                # Save full file
                csv_path = feat_dir / "protein_activations.csv"
                df.to_csv(csv_path, index=False)

def get_single_feat_val_across_proteins(sae,
                                        esm_name,
                                        esm_layer,
                                        sequence_list,
                                        feature_id,
                                        device):

    embeddings = embed_list_of_prot_seqs(sequence_list, esm_name, esm_layer)
    print(len(embeddings))
    features = []
    for single_prot_embedding in embeddings:
        feat =  encode_subset_of_feats(sae,
                                        single_prot_embedding.to(device),
                                        [feature_id]).cpu().numpy().flatten()
        features.append(feat)

    return features

 
def add_uniprot_metadata_to_proteins(protein_df, uniprotkb_metadata_df):
    return protein_df.merge(uniprotkb_metadata_df, left_on="uniprot_entry_id", right_on="Entry").drop(columns=["Entry"])

def dedup_sequences(protein_df):
    
    return protein_df.drop_duplicates(subset="Sequence")

if __name__ == "__main__":
    from tap import tapify
    # tapify(add_uniprot_metadata_to_proteins)
    tapify(select_prots_maximally_activating_in_each_quantile)