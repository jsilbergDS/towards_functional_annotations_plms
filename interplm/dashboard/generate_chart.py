import argparse
import pickle
#from interplm.dashboard.feature_activation_vis import *
from interplm.data_processing.utils import fetch_uniprot_sequence
import pandas as pd
from interplm.sae.inference import encode_subset_of_feats
from interplm.esm.embed import embed_single_sequence

import matplotlib.pyplot as plt
import numpy as np

def visualize_protein_feature(
    feature_acts, sequence, metadata, characteristic_to_plot="Amino Acids", ss_to_full_name=None
):
    # If feature_acts is a PyTorch tensor, convert it to a NumPy array
    if hasattr(feature_acts, "detach"):
        feature_acts = feature_acts.detach().cpu().numpy()
    
    # Precompute colors
    aa_to_color = metadata.get("aa_to_color", {})  # Replace with appropriate color map
    colors = [aa_to_color.get(aa, (0.78, 0.78, 0.78, 1)) for aa in sequence]  # Default to gray
    color_rgba = [(c[0], c[1], c[2], c[3]) for c in colors]

    # Create the figure
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Plot the vertical lines for each sequence position
    for j, (aa, feat) in enumerate(zip(sequence, feature_acts)):
        ax.plot([j, j], [0, feat], color="lightgray", linewidth=0.5, zorder=1)

    # Plot the text annotations for each sequence position
    for j, (aa, feat) in enumerate(zip(sequence, feature_acts)):
        ax.text(
            j, feat, aa,
            fontsize=12,
            ha='center', va='bottom',
            color=(color_rgba[j][0], color_rgba[j][1], color_rgba[j][2]),
            zorder=2
        )

    # Configure plot aesthetics
    ax.set_title("Protein Feature Visualization", fontsize=14, color='white')
    ax.set_xlabel("Sequence Position", fontsize=12, color='white')
    ax.set_ylabel("Feature Activation", fontsize=12, color='white')
    ax.set_xlim(-0.5, len(sequence) - 0.5)
    ax.set_ylim(0, max(feature_acts) * 1.1)
    
    ax.tick_params(colors='white')
    ax.spines['top'].set_color('white')
    ax.spines['bottom'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')
    
    ax.grid(False)
    ax.set_facecolor("black")
    fig.patch.set_facecolor("black")
    
    # Adjust layout for better visualization
    plt.tight_layout()


def _get_custom_proteins(uniprot_ids: list[str]) -> pd.DataFrame:
    """Get protein data for custom Uniprot IDs"""
    metadata = []
    for uniprot_id in uniprot_ids:
        protein_metadata = fetch_uniprot_sequence(uniprot_id)
        if protein_metadata:
            metadata.append(protein_metadata)
    return pd.DataFrame(metadata)

def main():
    # Initialize the argument parser
    parser = argparse.ArgumentParser(description="Process feature number and protein ID.")

    # Add arguments for feature number and protein ID
    parser.add_argument(
        "-f", "--feature",
        type=int,
        required=True,
        help="Feature number (integer) to process."
    )
    parser.add_argument(
        "-p", "--protein",
        type=str,
        required=True,
        help="Protein ID (string) to process."
    )

    # Parse the command-line arguments
    args = parser.parse_args()

    # Access the arguments
    feature_number = args.feature
    protein_id = args.protein
    protein_id = [protein_id]

    with open("/oak/stanford/groups/jamesz/jes/interp-agents/interplm/data/dashboard_cache.pkl","rb") as f:
        data = pickle.load(f)
    data = data[4]
    protein = _get_custom_proteins(protein_id).iloc[0]
    print(protein)
    print(data.keys())

    embeddings = embed_single_sequence(
    sequence=protein["Sequence"],
    model_name=data["ESM_metadata"]["esm_model_name"],
    layer=data["ESM_metadata"]["layer"],
    device="cpu")
    features = encode_subset_of_feats(data["SAE"], embeddings, [
                                    feature_number]).cpu().numpy().flatten()

    fig = visualize_protein_feature(features, protein["Sequence"], protein, "Amino Acids")
    plt.savefig("fig.png")

    url = f"https://rest.uniprot.org/uniprotkb/{protein_id}.json?fields=ft_var_seq%2Cft_variant%2Cft_non_cons%2Cft_non_std%2Cft_non_ter%2Cft_conflict%2Cft_unsure%2Cft_act_site%2Cft_binding%2Cft_dna_bind%2Cft_site%2Cft_mutagen%2Cft_intramem%2Cft_topo_dom%2Cft_transmem%2Cft_chain%2Cft_crosslnk%2Cft_disulfid%2Cft_carbohyd%2Cft_init_met%2Cft_lipid%2Cft_mod_res%2Cft_peptide%2Cft_propep%2Cft_signal%2Cft_transit%2Cft_strand%2Cft_helix%2Cft_turn%2Cft_coiled%2Cft_compbias%2Cft_domain%2Cft_motif%2Cft_region%2Cft_repeat%2Cft_zn_fing"

    fig, ax = plt.subplots(figsize=(12, 6))

    features = uniprot_data["features"]

    sequence_length = None
    for feature in features:
        if feature["type"] == "Chain":
            sequence_length = feature["location"]["end"]["value"]
            break

    if sequence_length is None:
        sequence_length = max(f["location"]["end"]["value"] for f in features)
    num_features = len(features)

    # Define the axis ranges
    ax.set_xlim(0, sequence_length + 1)
    # Leave a little padding on top and bottom
    ax.set_ylim(-1, num_features + 1)
    ax.set_yticks([])  # hide the y-axis

    # Add a title (optional)
    ax.set_title(f"Feature visualization for UniProtKB accession {uniprot_data['primaryAccession']}")

    # -----------------------------------------
    # 5) Plot each feature, each on its own "row"
    #    row_index 0 at the bottom, up to num_features-1 at the top
    # -----------------------------------------
    for i, f in enumerate(features):
        feature_type = f["type"]
        start = f["location"]["start"]["value"]
        end   = f["location"]["end"]["value"]
        color = type_colors.get(feature_type, "black")  # default black if unknown

        # We'll assign each feature to row 'i'
        row = i

        # If start == end, it's a single position (e.g. natural variant)
        if start == end:
            ax.plot([start, start], [row + 0.3, row + 0.7],
                    color=color, lw=2)
            # Label to the right of the line (horizontal text)
            label = f.get("description", feature_type)
            ax.text(start + 0.3, row + 0.5, label,
                    ha="left", va="center", fontsize=8)
        else:
            # Multi-residue feature: draw a rectangle
            width = end - start + 1
            rect = patches.Rectangle((start, row + 0.25),
                                    width, 0.5,
                                    edgecolor=color,
                                    facecolor=color,
                                    alpha=0.3)
            ax.add_patch(rect)
            # Add feature type (or description) as a horizontal label
            label = f.get("description", feature_type)
            ax.text(start + width/2, row + 0.5, label,
                    ha="center", va="center", fontsize=8)

    # -----------------------------------------
    # 6) Add a legend (optional)
    # -----------------------------------------
    legend_patches = [
        patches.Patch(color=c, label=t, alpha=0.3)
        for t, c in type_colors.items()
    ]
    ax.legend(handles=legend_patches, loc="upper center",
            bbox_to_anchor=(0.5, -0.05),
            fancybox=True, shadow=False, ncol=2)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()

