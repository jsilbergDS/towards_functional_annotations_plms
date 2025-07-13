from pyspark.sql import SparkSession
from pyspark.sql.functions import col
import os
import io
import ast
import math
import sys, errno, re, json, ssl

import sys, errno, re, json, ssl
from urllib import request
from urllib.error import HTTPError
from time import sleep

import pandas as pd
from sklearn.metrics import f1_score

import numpy as np

from typing import Dict, List, Optional, Set, Tuple


from interplm.concept.uniprotkb_concept_constants import (
    aa_map,
    binary_meta_cols,
    categorical_concepts,
    paired_binary_cols,
)

from interplm.concept.extract_uniprotkb_annotations_jake2 import get_uniprot_features, enumerate_protein_subcategories

# Initialize a SparkSession



#dir_name = "/oak/stanford/groups/jamesz/jes/interp-agents/new_650M/sampled_proteins_for_each_feat/"
#file_names = os.listdir(dir_name)
#file_names = sorted([int(feat.split("_")[1]) for feat in file_names])

import os
import pandas as pd

print("Start")

cdd_df = pd.read_csv("/oak/stanford/groups/jamesz/jes/family_superfamily_links",sep="\t",header=None,names=["cdd","other","cd_sup","other_other"])
#cdd_df = cdd_df.loc[cdd_df["cdd"].str.contains("cd")]
cdd_df = cdd_df[["cdd","cd_sup"]]
cdd_df = cdd_df.set_index("cdd")
pfam_df = pd.read_csv("/oak/stanford/groups/jamesz/jes/Pfam-A.clans.tsv.gz",sep="\t",compression="gzip",header=None,names=["pfam","clan","clan_desc","pfam_desc","pfam_long_desc"])
pfam_df = pfam_df[["pfam","clan"]]
pfam_df = pfam_df.set_index("pfam")

# Directory paths
#annotations_dir = "/oak/stanford/groups/jamesz/jes/interp-agents/uniprotkb/annotations"
features_base_dir = "/oak/stanford/groups/jamesz/jes/final_650M/features"

import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Process a start index.")
    parser.add_argument(
        '--start',
        type=int,
        default=0,
        help='Starting index (default: 0)'
    )
    return parser.parse_args()

def evaluate_codes(codes_list, code, col):
    if isinstance(codes_list, float) and math.isnan(codes_list):
        return 0
    elif col in ["Uniprot Features","Pfam clans","cdd superfamilies","CATH families"]:
        return 1 if code in codes_list else 0
    else:
        codes_list = [elem for elem in codes_list.split(";") if elem != ""]
        #if code == "3.30.450.20":
        #    if any(cath in codes_list for cath in ["3.30.450.20","3.90.550.50"]):
        #        return 1
        #    else:
        #        return 0
    #print(codes_list)
        return 1 if code in codes_list else 0

def ensure_list(value):
    """
    Ensure that the input is a list.

    Args:
        value: The value to check.

    Returns:
        The original value if it is a list; otherwise, an empty list.
    """
    if isinstance(value, list):
        return value
    elif isinstance(value, float):
        return []
    elif isinstance(value, str):
        # Attempt to evaluate the string to a list literal.
        try:
            evaluated = ast.literal_eval(value)
            if isinstance(evaluated, list):
                return evaluated
        except (ValueError, SyntaxError):
            pass
    return []

# Process each feature
#file_names = range(0,5000)
"""
file_names = [
        22, 96, 101, 103, 136, 138, 153, 161, 177, 181,
    199, 201, 265, 277, 294, 318, 333, 348, 368, 371,
    405, 461, 473, 487, 528, 536, 540, 543, 563, 589,
    592, 609, 617, 657, 683, 691, 717, 719, 749, 756,
    779, 801, 855, 863, 868, 874, 892, 901, 903, 904,
    989, 994, 995, 1005, 1022, 1041, 1046, 1065, 1069, 1075,
    1079, 1088, 1209, 1215, 1258, 1297, 1340, 1380, 1386, 1405,
    1414, 1431, 1433, 1478, 1486, 1511, 1537, 1545, 1550, 1551,
    1562, 1590, 1662, 1719, 1753, 1846, 1847, 1850, 1877, 1910,
    1929, 1949, 1979, 1991, 2037, 2051, 2095, 2117, 2129, 2132,
    2148, 2207, 2213, 2228, 2235, 2260, 2261, 2269, 2289, 2301,
    2317, 2340, 2386, 2413, 2443, 2454, 2490, 2501, 2513, 2521,
    2526, 2532, 2594, 2606, 2607, 2628, 2637, 2639, 2656, 2673,
    2679, 2706, 2723, 2729, 2742, 2809, 2901, 2941, 2958, 2959,
    2961, 3004, 3012, 3031, 3033, 3035, 3061, 3085, 3100, 3101,
    3105, 3118, 3159, 3171, 3174, 3178, 3196, 3209, 3215, 3222,
    3245, 3270, 3271, 3342, 3376, 3414, 3449, 3451, 3484, 3536,
    3581, 3593, 3596, 3598, 3617, 3661, 3673, 3675, 3694, 3700,
    3730, 3749, 3756, 3762, 3773, 3803, 3856, 3898, 3908, 3922,
    3926, 3941, 3951, 3956, 3961, 3962, 3985, 3990, 3999, 4007,
    4038, 4118, 4131, 4200, 4209, 4211, 4230, 4242, 4255, 4282,
    4287, 4308, 4309, 4333, 4358, 4388, 4410, 4420, 4461, 4493,
    4517, 4533, 4554, 4562, 4603, 4618, 4624, 4628, 4632, 4641,
    4655, 4658, 4673, 4674, 4676, 4692, 4703, 4721, 4759, 4770,
    4849, 4863, 4874, 4894, 4896, 4911, 4916, 4950, 4952, 4964,
]
"""

def get_pfam_clan(pfam_list):
    if isinstance(pfam_list, float) and math.isnan(pfam_list):
        return []
    return [pfam_df.loc[elem,"clan"] for elem in pfam_list if elem != '' and elem in pfam_df.index and pfam_df.loc[elem,"clan"] and str(pfam_df.loc[elem,"clan"]) != "nan"]

def get_cdd_superfamily(cdd_list):
    if isinstance(cdd_list, float) and math.isnan(cdd_list):
        return []
    return [cdd_df.loc[elem,"cd_sup"] for elem in cdd_list if elem != '' and elem in cdd_df.index and cdd_df.loc[elem,"cd_sup"] and str(cdd_df.loc[elem,"cd_sup"]) != "nan"]

def get_cath_family(cath_list):
    if isinstance(cath_list, float) and math.isnan(cath_list):
        return []    
    return [".".join(elem.split(".")[0:3]) for elem in cath_list if len(elem.split("."))==4]


args = parse_args()

file_names = range(args.start,0,-1)
#file_names = [3174,691,3961,487,1431,4896,4863,3118]
file_names = [str(file) for file in file_names]
#file_names.reverse()
for feature in file_names:
    print(features_base_dir)
    protein_file = os.path.join(features_base_dir, f"feature_{feature}")#, "/train/full.csv")
    protein_file = os.path.join(protein_file,"protein_activations.csv")

    # Process each shard

    if os.path.exists(protein_file) and not os.path.exists(f"{features_base_dir}/feature_{feature}/hierarchical_full_interestingness_fixed.csv"):
        #try:
            print(f"Processing feature {feature}...")
            protein_df = pd.read_csv(protein_file)
            categorical_options = enumerate_protein_subcategories(protein_df, 1)
            protein_df['Uniprot Features'] = get_uniprot_features(
                protein_df,
                output_dir=None,
                categorical_options=categorical_options,
                binary_cols=binary_meta_cols,
                interaction_cols=paired_binary_cols,
                overwrite=False,
            )
            
            # Merge the protein DataFrame with the combined annotations DataFrame.
            # Assumes protein_df has a column "uniprot_entry_id" and annotations_df has "Entry"
            #merged_df = pd.merge(protein_df, annotations_df, left_on="uniprot_entry_id", right_on="Entry", how="left")
            
            # Save the merged results to a new CSV file
            #output_file = os.path.join(features_base_dir, f"feature_{feature}", "codes.csv")
            #merged_df.to_csv(output_file, index=False)
            #protein_df["active"] = (protein_df["Maximum activation value in protein"] >= 0.6).astype(int)

            protein_df["Pfam clans"] = protein_df["Pfam"].str.split(";").apply(get_pfam_clan)
            protein_df["cdd superfamilies"] = protein_df["CDD"].str.split(";").apply(get_cdd_superfamily)
            protein_df["CATH families"] = protein_df["Gene3D"].str.split(";").apply(get_cath_family)


            #protein_df.to_csv(f"{features_base_dir}/feature_{feature}/protein_activations_with_families.csv",index=False)
            
            #protein_df["CATH families"] = protein_df["Gene3D"].str.split(";").apply(get_cath_family)

            #print(protein_df["Pfam clans"])

            final_results = []  # This will hold the top results for each column

            # Loop through each column in columns_list
            columns_list = [
                "Uniprot Features",
                "CDD",
                "FunFam",
                "Gene3D",
                "HAMAP",
                "PRINTS",
                "PIRSF",
                "PANTHER",
                "NCBIfam",
                "InterPro",
                "SUPFAM",
                "SMART",
                "Pfam",
                "PROSITE",
                'Gene Ontology (biological process)',
                'Gene Ontology (cellular component)', 'Gene Ontology (GO)',
                'Gene Ontology (molecular function)', 'Gene Ontology IDs',
                'Pfam clans',
                'cdd superfamilies',
                "CATH families"
            ]
            #columns_list = ['Pfam']
            for col in columns_list:
                #protein_df[col] = protein_df[col].apply(
                #        ensure_list)
                #print(protein_df[col])
                if col in ["Uniprot Features","Pfam clans","cdd superfamilies","CATH families"]:
                    my_codes = [codes for codes in protein_df[col].values if codes != []]
                    my_codes = [elem for code in my_codes for elem in code]
                else:
                    my_codes = [codes for codes in protein_df[col].str.split(";").values if not (isinstance(codes, float) and math.isnan(codes))]
                #my_codes = [elem for code in codes in protein_df[col].str.split(";").values if not (isinstance(codes, float) and math.isnan(codes)) for ]
                    my_codes = [elem for code in my_codes for elem in code if elem != '']
                #print(my_codes)
                #my_codes = [ast.literal_eval(codes) for codes in my_codes if codes != []]

                column_results = []
                # Get all unique codes present in this column (each cell is assumed to be an iterable of codes)

                unique_codes = set(my_codes)   
                #print(unique_codes)         
                # For each unique code, compute its binary predictions and corresponding F1 score
                for code in unique_codes:
                    predictions = protein_df[col].apply(lambda codes_list: evaluate_codes(codes_list, code, col))
                    if code.strip() == "":
                        # rename predictions so it shows up as a column
                        predictions = predictions.rename("prediction")

                        # concat along axis=1
                        #temp_df = pd.concat([
                        #    protein_df[["uniprot_entry_id", "Maximum activation value in protein", "active"]],
                        #    predictions
                        #], axis=1)
                    f1s = {}
                    for threshold in [.1,.2,.3,.4,.5,.6,.7,.8,.9]:
                        protein_df["active"] = (protein_df["Maximum activation value in protein"] >= threshold).astype(int)
                        f1s[threshold] = f1_score(protein_df["active"], predictions, zero_division=0)
                        #if threshold == .7 and f1s[threshold] <= .4:
                        #    break
                    threshold = max(f1s, key=f1s.get)
                    f1 = f1s[threshold]
                    column_results.append({"code": code, "f1_score": f1, "column": col, 'threshold': threshold})
                # Convert the results for this column into a dataframe and sort by F1 score in descending order
                #print(column_results)
                if column_results != []:
                    column_results_df = pd.DataFrame(column_results).sort_values(by="f1_score", ascending=False)
                
                # Optionally, select only the top 2 codes for this column if more than one exists
                    final_results.append(column_results_df.head(4))

            # Concatenate the top results from each column and sort the final dataframe by F1 score descending
            final_df = pd.concat(final_results).sort_values(by="f1_score", ascending=False)
            final_df.to_csv(f"{features_base_dir}/feature_{feature}/hierarchical_full_interestingness_fixed.csv",index=False)
            winning_code = final_df.iloc[0].code
            print("winner")
            print(winning_code)
            winning_score = final_df.iloc[0].f1_score
            print("score")
            print(winning_score)
            winning_col = final_df.iloc[0].column
            print("database")
            print(winning_col)
            winning_threshold = final_df.iloc[0].threshold
            print("threshold")
            print(winning_threshold)

            #test_file = os.path.join(features_base_dir, f"feature_{feature}")#, "/train/full.csv")
            #test_file = os.path.join(test_file,"split_sampled_by_activation/test/full.csv")
            #protein_df = pd.read_csv(test_file)
            #categorical_options = enumerate_protein_subcategories(protein_df, 1)
            #protein_df['Uniprot Features'] = get_uniprot_features(
            #    protein_df,
            #    output_dir=None,
            #    categorical_options=categorical_options,
            #    binary_cols=binary_meta_cols,
            #    interaction_cols=paired_binary_cols,
            #    overwrite=False,
            #)
            #protein_df["active"] = (protein_df["Maximum activation value in protein"] >= 0.7).astype(int)
            #print(winning_col)
            #f1 = f1_score(protein_df["active"], predictions, zero_division=0)
            #new_predictions = protein_df[winning_col].apply(lambda codes_list: evaluate_codes(codes_list, winning_code, winning_col))
            #test_f1 = f1_score(protein_df["active"], new_predictions, zero_division=0)
            #print(test_f1)
            #test_f1_df = pd.DataFrame({"code":winning_code,"f1":test_f1,"column":winning_col},index=[0])
            #test_f1_df.to_csv(f"{features_base_dir}/feature_{feature}/split_sampled_by_activation/test/best_train_code_on_test.csv",index=False)

        #except:
        #    print(f"{feature} error")
    else:
        print(f"{feature} doesn't exist")


    
    #except FileNotFoundError as e:
    #    print(f"{feature} not found. Bummer!")


