import pandas as pd
from pathlib import Path
import pickle
import numpy as np
import ast
import re
import os
import argparse
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
import subprocess
import sys

from tqdm import tqdm

# Import CEAligner; require Biopython >=1.86
from Bio.PDB import PDBParser, cealign, PDBIO
from Bio.PDB.cealign import CEAligner
from Bio.PDB import PDBParser
from Bio.PDB import PDBParser, cealign
from Bio.Align import PairwiseAligner
from Bio.Align import substitution_matrices

from Bio import SeqIO
from Bio.Seq import Seq
from itertools import combinations
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
np.seterr(all='ignore')


blosum = substitution_matrices.load("BLOSUM62")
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
    aligner = PairwiseAligner()
    aligner.mode = "local"
    global blosum
    aligner.substitution_matrix = blosum


    # align two sequences
    alignments = aligner.align(seq1, seq2)
    
    alignment = next(iter(alignments), None)
    if alignment is None:
        return 0.0
    
    # Calculate matches
    seq1_aligned, seq2_aligned = alignment[0], alignment[1]
    matches = sum(a == b for a, b in zip(seq1_aligned, seq2_aligned))
    
    # Calculate identity (matches / length of alignment)
    identity = matches / len(seq2)
    num_correspondences = sum((a != '-' and b != '-') for a, b in zip(seq1_aligned, seq2_aligned))


    return identity, alignment.score, num_correspondences, num_correspondences/len(seq1), num_correspondences/len(seq2)



def run_cealign(pdb1: str, pdb2: str,window_size: int = 8, max_gap: int = 30):
    parser = PDBParser(QUIET=True)
    struct1 = parser.get_structure("s1", pdb1)
    struct2 = parser.get_structure("s2", pdb2)
    model1 = struct1[0]
    model2 = struct2[0]

    aligner = cealign.CEAligner(window_size=window_size, max_gap=max_gap)
    aligner.set_reference(model1)
    alignment, rmsd = aligner.align(model2,transform=True)
    if rmsd is None:
        return np.inf, alignment
    return float(rmsd), alignment,model1,model2

def subset_pdb_by_residue_range(pdb_path: str, out_path: str, start: int, end: int):
    """
    Write a subset PDB containing only ATOM lines with residue numbers in [start, end].
    """
    with open(pdb_path, 'r') as fin, open(out_path, 'w') as fout:
        for line in fin:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                try:
                    resnum = int(line[22:26].strip())
                except ValueError:
                    continue
                if start <= resnum <= end:
                    fout.write(line)
            else:
                # preserve headers if needed
                fout.write(line)

def string_to_dict(s: str) -> dict[int, float]:
    """
    Convert a string like
      "37: np.float32(0.1), 43: np.float32(0.4), …"
    into a dict {37: 0.1, 43: 0.4, …}.
    """
    s_clean = re.sub(
        r'np\.float32\(\s*([0-9.+\-eE]+)\s*\)',
        r'\1',
        s
    )
    s_clean = s_clean.strip()
    if not s_clean.startswith('{'):
        s_clean = '{' + s_clean + '}'
    return ast.literal_eval(s_clean)

def download_structure(uid: str, out_dir: str) -> str:
    """
    Download AlphaFold PDB for a given UniProt ID if not already present.
    Returns the local file path.
    """
    pdb_path = os.path.join(out_dir, f"{uid}.pdb")
    if not os.path.exists(pdb_path):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_v4.pdb"
        subprocess.run(["wget", "-q", "-O", pdb_path, url], check=True)
    
    # Verify the file exists and has content
    if os.path.exists(pdb_path) and os.path.getsize(pdb_path) > 0:
        return pdb_path
    else:
        return None

def check_pdb_file(pdb_path: str) -> bool:
    if not pdb_path or not os.path.exists(pdb_path):
        return False
    with open(pdb_path, 'r') as f:
        return any(line.startswith("ATOM") for line in f)

df = pd.read_csv(TOP_FEATURES_DIR) # csv of top features per protein
df['max_feature_values'] = df['max_feature_values'].apply(ast.literal_eval)

records = []
for protein, feats,positions in zip(df['protein_id'], df['max_feature_values'],df["max_activation_positions"]):
    for feature, value in feats.items():
        records.append({
            'protein_id': protein,
            'feature':      feature,
            'max_value':    value,
            'max_activation_positions': positions
        })
exploded = pd.DataFrame.from_records(records)

base_dir = "features"
pattern = re.compile(r"^feature_(\d+)$")

# 1. List & filter directories matching feature_XX
dirs = []
for name in os.listdir(base_dir):
    full = os.path.join(base_dir, name)
    if os.path.isdir(full):
        m = pattern.match(name)
        if m:
            num = int(m.group(1))
            dirs.append((num, full))

# 2. Sort by the extracted number
dirs.sort(key=lambda x: x[0])

threshold = 0.7

# 3. Loop over them
global_label = []

global_uni_median_rmsd = []
global_uni_median_L = []

global_uni_identity = []
global_uni_score = []
global_uni_length = []
global_uni_sim = []

global_inter_median_rmsd = []

global_good_inter_rmsds = []
global_good_inter_proteins = []

global_inter_L = []

global_inter_identity = []
global_inter_score = []
global_inter_length = []

median_activation_for_metas = []
max_activation_for_metas = []


feats_to_run = range(0,10240)
for num in tqdm(feats_to_run):
        try:
            this_exploded = exploded.loc[exploded["feature"]==num]

            if not os.path.exists(f"uniprot_only/feature_{num}/alignment_length.csv"):

                feature = num
                comparison_proteins = pd.read_csv(os.path.join(base_dir,f"feature_{num}/protein_activations.csv"))
                comparison_proteins = comparison_proteins.loc[comparison_proteins["Maximum activation value in protein"]>threshold]
                print("original ",len(comparison_proteins))
                comparison_proteins = comparison_proteins.sort_values(by="Maximum activation value in protein",ascending=False)
                comparison_proteins["Gene name"] = comparison_proteins["Entry Name"].str.split("_").str[0]
                if len(comparison_proteins)<20:
                    print(num,"not enough structures")
                    continue
                comparison_proteins = comparison_proteins.drop_duplicates(subset="Gene name", keep="first")
                print("after dedup",len(comparison_proteins))
                comparison_proteins = comparison_proteins.sample(n=20,random_state=42).reset_index(drop=True)
                this_exploded = exploded.loc[exploded["feature"]==num]
                if len(this_exploded)!=0:
                    #continue

                    this_exploded = this_exploded.sort_values(by="max_value",ascending=False)
                    if len(this_exploded)>20:
                        this_exploded = this_exploded.sample(n=20,random_state=42)

                activation_raw = {}
                lengths = {}
                protein_names = {}
                comparison_sequences = {}
                for _, row in comparison_proteins.iterrows():
                    uid = row['uniprot_entry_id']
                    comparison_sequences[uid] = row["Sequence"]
                    act_str = row.get('Indices and activation values of all activated positions', '')
                    if isinstance(act_str, str):
                        act_dict = string_to_dict(act_str)
                        activation_raw[uid] = act_dict
                    else:
                        activation_raw[uid] = {}
                    lengths[uid] = len(row["Sequence"])

                # determine subsets per protein

                if len(this_exploded)!=0:

                    meta_subset_ranges = {}
                    meta_structures = {}
                    meta_sequences = {}
                    for idx, row in this_exploded.iterrows():
                        uid = row["protein_id"]
                        this_sequence = SeqIO.read(f"nmpfamsdb/sequences/{row['protein_id']}.fasta", "fasta").seq
                        meta_sequences[uid] = this_sequence

                        pdb_full = os.path.join("nmpfamsdb/pdb",f"{row['protein_id']}.pdb")

                        meta_structures[uid] = pdb_full

                    

                comparison_subset_ranges = {}
                for uid, act_dict in activation_raw.items():
                    if not act_dict:
                        continue
                    # segment1: 100 aa around highest activation
                    max_idx = max(act_dict, key=lambda k: act_dict[k])
                    half_w = 50
                    start = max(1, max_idx - half_w)
                    end = max_idx + half_w - 1
                    if start==1:
                        end=100
                    if end>lengths[uid]:
                        start = lengths[uid] - 100
                        end = lengths[uid]+1
                    comparison_subset_ranges[uid] = (start, end)
                    comparison_sequences[uid] = comparison_sequences[uid][start:end]


                comparison_structures = {}
                for uid in activation_raw:
                    if not os.path.exists(os.path.join(base_dir,f"feature_{num}","structures")):
                        os.mkdir(os.path.join(base_dir,f"feature_{num}","structures"))
                    pdb_full = download_structure(uid, os.path.join(base_dir,f"feature_{num}","structures"))
                    if pdb_full and check_pdb_file(pdb_full):
                        start, end = comparison_subset_ranges.get(uid, (None, None))
                        if start and end:
                            pdb_sub = os.path.join(os.path.join(base_dir,f"feature_{num}","structures"), f"{uid}_subset.pdb")

                            subset_pdb_by_residue_range(pdb_full, pdb_sub, start, end)
                            comparison_structures[uid] = pdb_sub
                        else: 
                            comparison_structures[uid] = pdb_full
                if len(this_exploded)!=0:

                    all_structures = {**meta_structures,**comparison_structures}
                    all_sequences = {**meta_sequences,**comparison_sequences}

                    meta_uids = list(meta_structures.keys())
                else:
                    all_structures = {**comparison_structures}
                    all_sequences = {**comparison_sequences}

                    meta_uids = []               
                num_metas = len(meta_uids)

                comp_uids = list(comparison_structures.keys())
                all_uids = meta_uids + comp_uids
                n = len(all_uids)    
                rmsd_comps = []
                rmsd_inters = []
                rmsd_metas = []

                sim = np.ones((n, n), dtype=float)*100
                struct_lengths = np.zeros((n, n), dtype=int)

                sequence_score = np.ones((n,n),dtype=float)
                alignment_length = np.zeros((n,n),dtype=int)
                seq_length_1 = np.zeros((n,n),dtype=float)
                seq_length_2 = np.zeros((n,n),dtype=float)

                comp_type = np.zeros((n, n), dtype=int)

                inter_counter = 0
                uni_counter = 0

                import itertools
                from pathlib import Path
                from concurrent.futures import ProcessPoolExecutor, as_completed

                n = len(all_uids)
                sequence_identity = np.full((n, n), np.nan, dtype=float)

                out_root = "nmpfamsdb/5_19_all_features"

                def process_pair(pair):
                    i, j = pair
                    ui, uj = all_uids[i], all_uids[j]
                    p1, p2 = all_structures[ui], all_structures[uj]

                    # skip missing or empty
                    if (
                        not p1 or not p2
                        or not Path(p1).is_file() or not Path(p2).is_file()
                        or Path(p1).stat().st_size == 0 or Path(p2).stat().st_size == 0
                    ):
                        return None

                    rmsd, alignment, model1, model2 = run_cealign(p1, p2)
                    L = len(alignment.path[0])
                    if L == 0:
                        return None

                    rmsd = rmsd / (1 + np.log(np.sqrt(L/100)))
                    #rmsd *= np.sqrt(100 / L)
                    identity, seq_score, alignment_length, seq1_sim, seq2_sim = calculate_identity(all_sequences[ui], all_sequences[uj])

                    # determine type + thresholds
                    if ui in comp_uids and uj in comp_uids:
                        ct, threshold, subdir = 1, 5.0, "uni_alignments"
                    elif ui in meta_uids and uj in meta_uids:
                        ct, threshold, subdir = 2, None, None  # no saving for metas
                    else:
                        ct, threshold, subdir = 3, 5.0, "inter_alignments"

                    # save structures if they pass threshold
                    if threshold is not None and rmsd < threshold:
                        save_dir = Path(out_root) / subdir / f"feature_{feature}"
                        save_dir.mkdir(parents=True, exist_ok=True)
                        for suffix, model in [(2, model2), (1, model1)]:
                            out_path = save_dir / f"{ui}_{uj}_{suffix}_{rmsd:.2f}.pdb"
                            io = PDBIO()
                            io.set_structure(model)
                            io.save(str(out_path))
                        

                    return i, j, rmsd, identity, ct, L, seq_score, alignment_length, seq1_sim, seq2_sim

                # ─── parallel execution ───────────────────────────────────────────────────────
                pairs   = list(itertools.combinations(range(n), 2))
                results = []

                with ProcessPoolExecutor(max_workers=1) as exe:
                    for out in exe.map(process_pair, pairs):
                        if out is not None:
                            results.append(out)


                # ─── fill the matrices ────────────────────────────────────────────────────────
                for i, j, rmsd, identity, ct, L, seq_score, alength, seq1_sim, seq2_sim  in results:
                    sim[i, j]               = sim[j, i]               = rmsd
                    sequence_identity[i, j] = sequence_identity[j, i] = identity
                    comp_type[i, j]         = comp_type[j, i]         = ct
                    struct_lengths[i, j]    = struct_lengths[j, i]         = L
                    sequence_score[i, j]    = sequence_score[j, i]         = seq_score
                    alignment_length[i, j] = alignment_length[j,i] = alength
                    seq_length_1[i,j] = seq_length_1[j,i] = seq1_sim
                    seq_length_2[i,j] = seq_length_2[j,i] = seq2_sim

                # ─── choose folder & save ─────────────────────────────────────────────────────
                status = "uniprot_only"
                save_dir = Path(out_root) / status / f"feature_{feature}"
                save_dir.mkdir(parents=True, exist_ok=True)

                # CSV dumps
                pd.DataFrame(sim,              index=all_uids, columns=all_uids).to_csv(save_dir / "rmsds.csv")
                pd.DataFrame(comp_type,        index=all_uids, columns=all_uids).to_csv(save_dir / "comp_types.csv")
                pd.DataFrame(sequence_identity,index=all_uids, columns=all_uids).to_csv(save_dir / "sequence_identities.csv")

                pd.DataFrame(sim[num_metas:,num_metas:],              index=all_uids[num_metas:], columns=all_uids[num_metas:]).to_csv(save_dir / "rmsds_uniprot.csv")
                pd.DataFrame(comp_type[num_metas:,num_metas:],        index=all_uids[num_metas:], columns=all_uids[num_metas:]).to_csv(save_dir / "comp_types_uniprot.csv")
                pd.DataFrame(sequence_identity[num_metas:,num_metas:],index=all_uids[num_metas:], columns=all_uids[num_metas:]).to_csv(save_dir / "sequence_identities_uniprot.csv")

                pd.DataFrame(struct_lengths,      index=all_uids, columns=all_uids).to_csv(save_dir / "struct_lengths.csv")
                pd.DataFrame(sequence_score,      index=all_uids, columns=all_uids).to_csv(save_dir / "sequence_score.csv")
                pd.DataFrame(alignment_length,    index=all_uids, columns=all_uids).to_csv(save_dir / "alignment_length.csv")
                pd.DataFrame(seq_length_1,        index=all_uids, columns=all_uids).to_csv(save_dir / "seq_length_1.csv")
                pd.DataFrame(seq_length_2,        index=all_uids, columns=all_uids).to_csv(save_dir / "seq_length_2.csv")

                pd.DataFrame(struct_lengths[num_metas:,num_metas:],   index=all_uids[num_metas:], columns=all_uids[num_metas:]).to_csv(save_dir / "struct_lengths_uniprot.csv")
                pd.DataFrame(sequence_score[num_metas:,num_metas:],   index=all_uids[num_metas:], columns=all_uids[num_metas:]).to_csv(save_dir / "sequence_score_uniprot.csv")
                pd.DataFrame(alignment_length[num_metas:,num_metas:], index=all_uids[num_metas:], columns=all_uids[num_metas:]).to_csv(save_dir / "alignment_length_uniprot.csv")
                pd.DataFrame(seq_length_1[num_metas:,num_metas:],     index=all_uids[num_metas:], columns=all_uids[num_metas:]).to_csv(save_dir / "seq_length_1_uniprot.csv")
                pd.DataFrame(seq_length_2[num_metas:,num_metas:],     index=all_uids[num_metas:], columns=all_uids[num_metas:]).to_csv(save_dir / "seq_length_2_uniprot.csv")

                # histogram
                plt.figure()
                for ct_val, label in zip([1, 2, 3], ["unis", "metas", "inters"]):
                    idx = np.where(ct_vals == ct_val)
                    plt.hist(r_vals[idx], label = label,alpha=.5)
                plt.xlabel("RMSD")
                plt.ylabel("Frequency")
                plt.title("RMSD")
                plt.legend()
                plt.savefig(save_dir / "rmsd_histogram.png", dpi=300, bbox_inches="tight")
                plt.close()

                plt.figure()
                for ct_val, label in zip([1, 2, 3], ["unis", "metas", "inters"]):
                    idx = np.where(ct_vals == ct_val)
                    plt.scatter(id_vals[idx], r_vals[idx], label=label,alpha=0.5)
                plt.xlabel("Sequence Identity")
                plt.ylabel("RMSD")
                plt.title("Sequence to RMSD")
                plt.legend()
                plt.savefig(save_dir / "sequence_rmsd_scatter.png", dpi=300, bbox_inches="tight")
                plt.close()

            else:
                results = []
                rmsd_df = pd.read_csv(f"nmpfamsdb/5_19_all_features/uniprot_only/feature_{num}/rmsds.csv",index_col=0)
                identity_df = pd.read_csv(f"nmpfamsdb/5_19_all_features/uniprot_only/feature_{num}/sequence_identities.csv",index_col=0)
                ct_df = pd.read_csv(f"nmpfamsdb/5_19_all_features/uniprot_only/feature_{num}/comp_types.csv",index_col=0)
                L_df = pd.read_csv(f"nmpfamsdb/5_19_all_features/uniprot_only/feature_{num}/struct_lengths.csv",index_col=0)
                score_df = pd.read_csv(f"nmpfamsdb/5_19_all_features/uniprot_only/feature_{num}/sequence_score.csv",index_col=0)
                align_df = pd.read_csv(f"nmpfamsdb/5_19_all_features/uniprot_only/feature_{num}/alignment_length.csv",index_col=0)
                sim_1 = pd.read_csv(f"nmpfamsdb/5_19_all_features/uniprot_only/feature_{num}/seq_length_1.csv",index_col=0)
                sim_2 = pd.read_csv(f"nmpfamsdb/5_19_all_features/uniprot_only/feature_{num}/seq_length_2.csv",index_col=0)

                for i in range(0,len(rmsd_df.columns)):
                    for j in range(i+1,len(rmsd_df.columns)):
                        name_i = rmsd_df.columns[i]
                        name_j = rmsd_df.columns[j]
                        #print(name_i,name_j)
                        if L_df.loc[name_i,name_j]>20:

                            this_result = []
                            this_result.append(name_i)
                            this_result.append(name_j)

                            for this_df in [rmsd_df,identity_df,ct_df,L_df,score_df,align_df,sim_1,sim_2]:
                                this_result.append(this_df.loc[name_i,name_j])
                            results.append(this_result)


            uni_median   = np.median(list(r for _, _, r, _, ct , _, _, _, _, _ in results if ct == 1))

            uni_L = np.median(list(l for _, _, _, _, ct , l, _, _, _, _ in results if ct == 1))

            uni_identity   = np.median(list(i for _, _, _, i, ct , _, _, _, _, _ in results if ct == 1))
            uni_score = np.median(list(s for _, _, _, _, ct , _, s, _, _, _ in results if ct == 1))
            uni_length = np.median(list(l for _, _, _, _, ct , _, _, l, _, _ in results if ct == 1))

            uni_sim = np.median(list(s2 for _, _, _, _, ct , _, _,_ , _, s2 in results if ct == 1))


            inter_median = np.median(list(r for _, _, r, _, ct , _, _, _, _, _ in results if ct == 3))

            good_inters = list((i, r) for i, _, r, _, ct , _, _, _, _, _ in results if ct == 3 and r<5 )
            good_inter_rmsds = [r for i, r in good_inters]
            good_inter_proteins = [i for i, r in good_inters]

            inter_L = np.median(list(l for _, _, _, _, ct , l, _, _, _, _ in results if ct == 3))

            inter_identity   = np.median(list(i for _, _, _, i, ct , _, _, _, _, _ in results if ct == 3))
            inter_score = np.median(list(s for _, _, _, _, ct , _, s, _, _, _ in results if ct == 3))
            inter_alignment_length = np.median(list(l for _, _, _, _, ct , _, _, l, _, _ in results if ct == 3))

            global_label.append(num)

            global_uni_median_rmsd.append(uni_median)

            global_uni_median_L.append(uni_L)

            global_uni_identity.append(uni_identity)
            global_uni_score.append(uni_score)
            global_uni_length.append(uni_length)
            global_uni_sim.append(uni_sim)

            global_inter_median_rmsd.append(inter_median)

            global_good_inter_rmsds.extend(good_inter_rmsds)
            global_good_inter_proteins.extend(good_inter_proteins)


            global_inter_score.append(inter_score)
            global_inter_length.append(inter_alignment_length)

            median_activation_for_metas.append(np.median(this_exploded["max_value"]))
            max_activation_for_metas.append(np.max(this_exploded["max_value"]))

        except Exception as e:
            print(e)
            continue


out_dir = "nmpfamsdb/5_19_all_features"
os.makedirs(out_dir, exist_ok=True)


# Pickle all lists

lists_to_pickle = {
    "global_label":                 global_label,
    "global_uni_median_rmsd":       global_uni_median_rmsd,
    "global_uni_median_L":          global_uni_median_L,
    "global_uni_identity":          global_uni_identity,
    "global_uni_score":             global_uni_score,
    "global_uni_length":            global_uni_length,
    "global_uni_sim":              global_uni_sim,
    "global_inter_median_rmsd":     global_inter_median_rmsd,
    "global_inter_score":           global_inter_score,
    "global_inter_length":          global_inter_length,
    "median_activation_for_metas":  median_activation_for_metas,
    "max_activation_for_metas":     max_activation_for_metas,
    "global_good_inter_rmsds":      global_good_inter_rmsds,
    "global_good_inter_proteins":   global_good_inter_proteins
}

print("pickled!")

for name, data in lists_to_pickle.items():
    filepath = os.path.join(out_dir, f"{name}.pkl")
    with open(filepath, "wb") as f:
        pickle.dump(data, f)


def annotated_scatter(x, y, colors, labels, xlabel, ylabel, title, fname,high=False):
    # compute 95th percentile of x
    if high==True:
        thresh = np.percentile(x, 90)
        top_idxs = [i for i, xv in enumerate(x) if xv >= thresh]

    else: 
        thresh = np.percentile(x, 10)
    # find indices of the top 5% by x-value
        top_idxs = [i for i, xv in enumerate(x) if xv <= thresh]

    plt.figure()
    sc = plt.scatter(x, y, c=colors, edgecolor='k')
    cbar = plt.colorbar(sc)
    cbar.set_label('color value')
    for i in top_idxs:
        plt.annotate(labels[i], (x[i], y[i]),
                     textcoords="offset points", xytext=(5,5), ha="left", fontsize=8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, fname))
    plt.close()
