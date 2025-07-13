import argparse
import pickle
import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from collections import defaultdict

from interplm.data_processing.utils import fetch_uniprot_sequence
from interplm.sae.inference import encode_subset_of_feats
from interplm.esm.embed import embed_single_sequence

def visualize_protein_feature(
    feature_acts,
    sequence,
    metadata,
    characteristic_to_plot="Amino Acids",
    ss_to_full_name=None,
    ax=None
):
    """
    Plots the per-residue feature activations (feature_acts) for the given sequence
    on the given axis (ax), with the bars extending upward from y=0.
    """
    # If feature_acts is a PyTorch tensor, convert to NumPy
    if hasattr(feature_acts, "detach"):
        feature_acts = feature_acts.detach().cpu().numpy()

    # Default color map for amino acids
    aa_to_color = metadata.get("aa_to_color", {})
    colors = [aa_to_color.get(aa, (0.78, 0.78, 0.78, 1)) for aa in sequence]  # default gray

    # Plot vertical lines (or bars) for each residue
    for j, (aa, feat) in enumerate(zip(sequence, feature_acts)):
        ax.plot([j, j], [0, feat], color="black", linewidth=0.5, zorder=1)

    # Text labels for each residue on top of each bar
    for j, (aa, feat) in enumerate(zip(sequence, feature_acts)):
        ax.text(
            j, feat, aa,
            fontsize=12, ha='center', va='bottom',
            color='black',  # or use the color for the amino acid if desired
            zorder=2
        )

def _get_custom_proteins(uniprot_ids: list[str]) -> pd.DataFrame:
    """Get protein data for custom Uniprot IDs"""
    metadata = []
    for uniprot_id in uniprot_ids:
        protein_metadata = fetch_uniprot_sequence(uniprot_id)
        if protein_metadata:
            metadata.append(protein_metadata)
    return pd.DataFrame(metadata)

def main():
    # Argument parser
    parser = argparse.ArgumentParser(description="Process feature number and protein ID.")
    parser.add_argument("-f", "--feature", type=int, required=True, help="Feature number (integer).")
    parser.add_argument("-p", "--protein", type=str, required=True, help="Protein ID (string).")

    args = parser.parse_args()
    feature_number = args.feature
    protein_id = args.protein
    protein_id_list = [protein_id]

    # Load the cached data
    with open("/oak/stanford/groups/jamesz/jes/interp-agents/data/dashboard_cache/dashboard_cache_650M.pkl", "rb") as f:
        data = pickle.load(f)
    data = data[18]  # picking a specific record for demonstration

    # Fetch protein info
    protein_df = _get_custom_proteins(protein_id_list)
    if protein_df.empty:
        print(f"No protein data found for {protein_id}. Exiting.")
        return

    protein = protein_df.iloc[0]
    sequence = protein["Sequence"]

    # Print debug info
    print(protein)
    print(data.keys())

    # 1) Embed the protein sequence
    embeddings = embed_single_sequence(
        sequence=sequence,
        model_name=data["ESM_metadata"]["esm_model_name"],
        layer=data["ESM_metadata"]["layer"],
        device="cpu"
    )

    # 2) Get the per-residue feature activation from the SAE
    feature_activations = encode_subset_of_feats(data["SAE"], embeddings, [feature_number])
    feature_activations = feature_activations.cpu().numpy().flatten()

    # 3) Create a single figure and axis
    fig, ax = plt.subplots(figsize=(12, 6))

    # 4) Plot the feature activations near y=0
    visualize_protein_feature(
        feature_acts=feature_activations,
        sequence=sequence,
        metadata=protein,
        characteristic_to_plot="Amino Acids",
        ax=ax
    )

    # 5) Retrieve UniProt annotations
    annotation_url = (
        f"https://rest.uniprot.org/uniprotkb/{protein_id}.json"
        "?fields=ft_var_seq%2Cft_variant%2Cft_non_cons%2Cft_non_std%2Cft_non_ter%2Cft_conflict%2Cft_unsure"
        "%2Cft_act_site%2Cft_binding%2Cft_dna_bind%2Cft_site%2Cft_mutagen%2Cft_intramem%2Cft_topo_dom"
        "%2Cft_transmem%2Cft_chain%2Cft_crosslnk%2Cft_disulfid%2Cft_carbohyd%2Cft_init_met%2Cft_lipid"
        "%2Cft_mod_res%2Cft_peptide%2Cft_propep%2Cft_signal%2Cft_transit%2Cft_strand%2Cft_helix%2Cft_turn"
        "%2Cft_coiled%2Cft_compbias%2Cft_domain%2Cft_motif%2Cft_region%2Cft_repeat%2Cft_zn_fing"
    )
    response = requests.get(annotation_url)
    if response.status_code == 200:
        annotation_data = response.json()
        ann_features = annotation_data.get("features", [])
    else:
        print(f"Could not retrieve UniProt annotations for {protein_id}.")
        ann_features = []

    # 6) Group annotations by feature type
    features_by_type = defaultdict(list)
    for fdict in ann_features:
        ftype = fdict.get("type", "")
        features_by_type[ftype].append(fdict)

    # Colors for particular known feature types
    type_colors = {
        "Chain":              "gray",
        "Topological domain": "cornflowerblue",
        "Transmembrane":      "darkgreen",
        "Natural variant":    "red",
        # Add or adjust as you like...
    }

    # Sort feature types so they appear in a deterministic order
    sorted_feature_types = sorted(features_by_type.keys())

    # 7) We want the domains ABOVE the feature activations
    #    So let's find the highest point of the feature activations
    if len(feature_activations) > 0:
        max_feat = max(feature_activations)
    else:
        max_feat = 1.0

    # For each feature type, we'll place them on a distinct horizontal line
    # above (max_feat). For example, if we have N types, they will be at:
    # row_y = max_feat + 1, max_feat + 2, ...
    type_to_row = {}
    for i, ftype in enumerate(sorted_feature_types):
        # i=0 => y = max_feat + 1
        # i=1 => y = max_feat + 2, etc.
        type_to_row[ftype] = max_feat + 1 + i

    # 8) Plot each feature annotation as a rectangle or line on its row
    for ftype, fdicts in features_by_type.items():
        row_y = type_to_row[ftype]
        color = type_colors.get(ftype, "black")

        for fdict in fdicts:
            start = fdict["location"]["start"]["value"]
            end_  = fdict["location"]["end"]["value"]
            desc  = fdict.get("description", ftype)

            if start == end_:
                # Single-residue feature: small vertical line
                ax.plot([start, start], [row_y + 0.3, row_y + 0.7],
                        lw=2, color=color, alpha=0.8)
                ax.text(start + 0.3, row_y + 0.5, desc,
                        ha="left", va="center", fontsize=8,
                        color=color, alpha=0.9)
            else:
                # Multi-residue feature: rectangle
                width = end_ - start + 1
                rect = patches.Rectangle(
                    (start, row_y + 0.25),
                    width, 0.5,
                    edgecolor=color,
                    facecolor=color,
                    alpha=0.3
                )
                ax.add_patch(rect)
                # Label near center
                ax.text(start + width/2, row_y + 0.5, desc,
                        ha="center", va="center", fontsize=8,
                        color=color, alpha=0.9)

    # 9) Create a legend for the known feature types
    legend_patches = []
    for t, c in type_colors.items():
        legend_patches.append(patches.Patch(color=c, label=t, alpha=0.3))
    if legend_patches:
        ax.legend(handles=legend_patches, loc="upper left",
                  facecolor='white', edgecolor='black', fontsize=8)

    # 10) Final axis limits
    # x-limit: number of residues
    ax.set_xlim(-0.5, len(sequence) - 0.5)

    # y-limit: from 0 up to the highest domain line, plus a bit of buffer
    max_row_y = max(type_to_row.values()) if type_to_row else max_feat
    ax.set_ylim(0, max_row_y + 2)  # a bit of headroom above the top annotation

    # Labels and title
    ax.set_xlabel("Sequence Position", fontsize=12, color='black')
    ax.set_ylabel("Feature Activation", fontsize=12, color='black')
    ax.set_title(
        f"Feature {feature_number} Activations + UniProt Annotations Above\n{protein_id}",
        fontsize=14, color='black'
    )

    # Make the axes and spines black for aesthetics
    ax.tick_params(colors='black')
    for spine in ax.spines.values():
        spine.set_color('black')

    plt.tight_layout()
    plt.savefig("fig_domains_above.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    main()
