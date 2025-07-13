import argparse
import pickle
import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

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
    Plots the per-residue feature activations (feature_acts) for the given sequence,
    optionally using a provided axis (ax). If no ax is given, creates its own figure.
    """
    # If feature_acts is a PyTorch tensor, convert to NumPy
    if hasattr(feature_acts, "detach"):
        feature_acts = feature_acts.detach().cpu().numpy()

    # Default color map for amino acids
    aa_to_color = metadata.get("aa_to_color", {})
    colors = [aa_to_color.get(aa, (0.78, 0.78, 0.78, 1)) for aa in sequence]  # default gray
    color_rgba = [(c[0], c[1], c[2], c[3]) for c in colors]

    # If no axis is passed, create a new figure/axis
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))

    # Plot vertical lines for each residue
    for j, (aa, feat) in enumerate(zip(sequence, feature_acts)):
        ax.plot([j, j], [0, feat], color="black", linewidth=0.5, zorder=1)

    # Plot text annotations for each residue
    for j, (aa, feat) in enumerate(zip(sequence, feature_acts)):
        ax.text(
            j, feat, aa,
            fontsize=12, ha='center', va='bottom',
            color=(color_rgba[j][0], color_rgba[j][1], color_rgba[j][2]),
            zorder=2
        )

    # Configure plot appearance
    ax.set_title("Protein Feature Visualization", fontsize=14, color='black')
    ax.set_xlabel("Sequence Position", fontsize=12, color='black')
    ax.set_ylabel("Feature Activation", fontsize=12, color='black')
    ax.set_xlim(-0.5, len(sequence) - 0.5)
    ax.set_ylim(0, max(feature_acts) * 1.1 if len(feature_acts) > 0 else 1)

    ax.tick_params(colors='black')
    ax.spines['top'].set_color('black')
    ax.spines['bottom'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.spines['right'].set_color('black')

    ax.grid(False)
 #   ax.set_facecolor("black")

    # If we created a figure in this function, set that figure's background
 #   if ax.figure:
 #       ax.figure.patch.set_facecolor("black")

    return ax  # Return the axis in case we need further customization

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

    # Extract user inputs
    feature_number = args.feature
    protein_id = args.protein
    protein_id_list = [protein_id]  # for fetch_uniprot_sequence

    # Load data
    with open("/oak/stanford/groups/jamesz/jes/interp-agents/data/dashboard_cache/dashboard_cache_650M.pkl", "rb") as f:
        data = pickle.load(f)
    data = data[18]  # picking a specific record

    # Fetch the protein information
    protein_df = _get_custom_proteins(protein_id_list)
    if protein_df.empty:
        print(f"No protein data found for {protein_id}. Exiting.")
        return
    protein = protein_df.iloc[0]
    sequence = protein["Sequence"]

    # Print debug info
    print(protein)
    print(data.keys())

    # Embed sequence
    embeddings = embed_single_sequence(
        sequence=sequence,
        model_name=data["ESM_metadata"]["esm_model_name"],
        layer=data["ESM_metadata"]["layer"],
        device="cpu"
    )

    # Get the per-residue feature activation from the SAE
    feature_activations = encode_subset_of_feats(data["SAE"], embeddings, [feature_number])
    feature_activations = feature_activations.cpu().numpy().flatten()

    # ----------------------------------------------------------------------
    # 1) Create a single figure with two subplots stacked vertically
    #    We share the x-axis to keep them aligned.
    # ----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(12, 10), sharex=True)

    # ----------------------------------------------------------------------
    # 2) Top subplot: visualize the per-residue feature activation
    # ----------------------------------------------------------------------
    visualize_protein_feature(
        feature_acts=feature_activations,
        sequence=sequence,
        metadata=protein,
        characteristic_to_plot="Amino Acids",
        ax=ax1
    )

    # ----------------------------------------------------------------------
    # 3) Bottom subplot: visualize UniProt feature annotations
    #    We request the JSON from UniProt's REST API, parse it, and plot
    # ----------------------------------------------------------------------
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

    # Colors for each feature type
    type_colors = {
        "Chain":              "gray",
        "Topological domain": "cornflowerblue",
        "Transmembrane":      "darkgreen",
        "Natural variant":    "red",
        # Add others as needed...
    }

    # For determining how tall the bottom subplot should be
    num_ann_features = len(ann_features)
    ax2.set_ylim(-1, num_ann_features + 1)

    # Hide the y-axis ticks on the bottom subplot
    ax2.set_yticks([])

    # Give a title
    ax2.set_title(f"UniProt Feature Annotations for {protein_id}", fontsize=14, color='black')

    # Make the bottom axis also black to match styling
    #ax2.set_facecolor("black")
    ax2.tick_params(colors='black')
    for spine_color in ax2.spines.values():
        spine_color.set_color('black')

    # We know the top x-limit from the number of residues:
    ax2.set_xlim(-0.5, len(sequence) - 0.5)

    # Plot each feature in its own "row"
    for i, fdict in enumerate(ann_features):
        ftype = fdict.get("type", "")
        start = fdict["location"]["start"]["value"]
        end_  = fdict["location"]["end"]["value"]

        row = i  # each feature on its own row
        if start == end_:
            # Single-residue feature
            ax2.plot([start, start], [row + 0.3, row + 0.7], lw=2)
            label = fdict.get("description", ftype)
            ax2.text(start + 0.3, row + 0.5, label, ha="left", va="center",
                     fontsize=8, color='black')
        else:
            # Multi-residue feature
            width = end_ - start + 1
            rect = patches.Rectangle(
                (start, row + 0.25),
                width, 0.5,
                edgecolor="black",
                facecolor="black",
                alpha=0.3
            )
            ax2.add_patch(rect)
            label = fdict.get("description", ftype)
            ax2.text(start + width/2, row + 0.5, label,
                     ha="center", va="center", fontsize=8, color='black')

    # Legend (optional)
    legend_patches = [
        patches.Patch(color=c, label=t, alpha=0.3)
        for t, c in type_colors.items()
    ]
    ax2.legend(handles=legend_patches, loc="upper left", facecolor='white', edgecolor='black', fontsize=8)

    # Tight layout for both 
    plt.tight_layout()

    # Save or show
    plt.savefig("fig.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    main()