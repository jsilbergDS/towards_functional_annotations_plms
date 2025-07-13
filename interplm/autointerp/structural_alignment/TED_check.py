import pandas as pd
import numpy as np
import os
import requests
import pickle


import matplotlib.pyplot as plt

structures_folder = "nmpfamsdb/5_19_all_features"
thres_rmsd = 4
feats = range(0,10240)
TED_display = []
TED_total_found = []
TED_total_didnt_find = []
global_other_features = []
global_running_proteins = []
global_running_features = []
global_running_code = []
global_running_TED = []
for this_feat in feats:
    try:
        if os.path.exists(f"features/feature_{this_feat}/hierarchical_full_interestingness_fixed.csv"):
            interesting_df = pd.read_csv(f"features/feature_{this_feat}/hierarchical_full_interestingness_fixed.csv")
            cath_df = interesting_df[interesting_df["column"].isin(["CATH families","Gene3D"])].reset_index()
            pfam_df = interesting_df[interesting_df["column"].isin(["Pfam","Pfam clans"])].reset_index()
            #print(cath_df)
            #if interesting_df.loc[0,"f1_score"] <.8 and cath_df.f1_score.values[0] > .6:
            if os.path.exists(f"{structures_folder}/uniprot_only/feature_{this_feat}/rmsds_uniprot.csv"):
                rmsd_df = pd.read_csv(f"{structures_folder}/uniprot_only/feature_{this_feat}/rmsds_uniprot.csv")
                rmsd_arr = np.zeros((len(rmsd_df.columns),len(rmsd_df.columns)))
                rmsd_arr[1:,1:] = np.array(rmsd_df.values[:,1:])
                rmsds_with_code = []
                rmsds_without_code = []
                rmsds_total = []
                if np.median(rmsd_arr[1:,1:])<thres_rmsd and cath_df.f1_score.values[0] > .8:
                    codes_df = pd.read_csv(f"/oak/stanford/groups/jamesz/jes/final_650M/features/feature_{this_feat}/protein_activations_with_families.csv")
                    best_indiv_cath = cath_df[cath_df["column"]=="Gene3D"].reset_index()
                    best_code = best_indiv_cath.loc[0,"code"]
                
                    n = len(rmsd_df.columns)
                    missing_code = []
                    for i in range(1,n-1):
                        for j in range(i+1,n):
                            rmsds_total.append(rmsd_arr[i,j])
                            ui = rmsd_df.columns[i]
                            uj = rmsd_df.columns[j]

                            first_code_bool = (
                                codes_df
                                .loc[codes_df["uniprot_entry_id"] == ui, "Gene3D"].fillna("")
                                .str.contains(best_code, regex=False)
                                .values
                            )                
                            second_code_bool = (
                                codes_df
                                .loc[codes_df["uniprot_entry_id"] == uj, "Gene3D"].fillna("")
                                .str.contains(best_code, regex=False)
                                .values
                            )          

                            if first_code_bool and second_code_bool:
                                rmsds_with_code.append(rmsd_arr[i,j])
                            #else:
                            elif first_code_bool != second_code_bool:
                                rmsds_without_code.append(rmsd_arr[i,j])
                                if rmsd_arr[i,j] < thres_rmsd:
                                    if not first_code_bool:
                                        missing_code.append(ui)
                                        #print(f"{uj} has code, {ui} is missing")
                                    elif not second_code_bool:
                                        missing_code.append(uj)
                                        #print(f"{ui} has code, {uj} is missing")

                    num_missing_codes = len(list(set(missing_code)))
                    other_code_in_family = 0
                    TED_found = 0
                    TED_didnt_run = 0
                    TED_didnt_find = 0
                    for this_prot in list(set(missing_code)):
                        family_code_bool = (
                                codes_df
                                .loc[codes_df["uniprot_entry_id"] == this_prot, "Gene3D"].fillna("")
                                .str.contains(".".join(best_code.split(".")[0:3]), regex=False)
                                .values)
                        if family_code_bool:
                            other_code_in_family +=1
                        else:
                            url = f"https://ted.cathdb.info/api/v1/uniprot/summary/{this_prot}"
                            params = {
                                "skip": 0,
                                "limit": 100
                            }
                            headers = {
                                "accept": "application/json"
                            }

                            try:
                                response = requests.get(url, headers=headers, params=params)
                                response.raise_for_status()  # raise an error on bad status
                                data = response.json()
                                did_TED_find = 0
                                for this_dict in data["data"]:

                                    if ".".join(this_dict["cath_label"].split(".")[0:3]) == ".".join(best_code.split(".")[0:3]):
                                        global_running_TED.append(this_dict["cath_label"])
                                        global_running_code.append(best_code)
                                        global_running_features.append(this_feat)
                                        global_running_proteins.append(this_prot)
                                        TED_found+=1
                                        did_TED_find=1
                                        break
                                if did_TED_find==0:
                                    TED_didnt_find +=1
                                    global_other_features.append(this_feat)
                            except requests.exceptions.RequestException as e:
                                TED_didnt_run+=1
                                print(f"API request failed: {e}")
                    if num_missing_codes >0:
                        print("feature:", this_feat)
                        print("total_missing_code: ", num_missing_codes-other_code_in_family)
                        #print("Had other code in Topology:", other_code_in_family)
                        print("found with TED: ",TED_found)
                        print("TED didn't run: ", TED_didnt_run)
                        print("TED didn't find: ", TED_didnt_find)
                        print("\n".join(list(set(missing_code))))
                        print("")
                        if num_missing_codes-other_code_in_family > 0:
                            TED_display.append(TED_found/(num_missing_codes-other_code_in_family))
                            TED_total_found.append(TED_found)
                            TED_total_didnt_find.append(TED_didnt_find)

    except Exception as e:
        print(e)
        continue
output_path = "TED_display.pkl"

with open(output_path, "wb") as f:
    pickle.dump(TED_display, f)

output_path = f"other_features_at_{str(thres_rmsd)}.pkl"

with open(output_path, "wb") as f:
    pickle.dump(global_other_features, f)

print("other features")
print(len(set(global_other_features)))

output_path = f"TED_total_found_at_{str(thres_rmsd)}.pkl"

with open(output_path, "wb") as f:
    pickle.dump(TED_total_found, f)

output_path = f"TED_total_didnt_find_at_{str(thres_rmsd)}.pkl"

with open(output_path, "wb") as f:
    pickle.dump(TED_total_didnt_find, f)

print(f"TED_display list pickled to {output_path}")

df = pd.DataFrame({
    'CATH_label':      global_running_TED,
    'Best_code':       global_running_code,
    'Feature':         global_running_features,
    'Protein':         global_running_proteins
})

df = df.rename(columns={
    'Best_code': 'Best Code',
    'CATH_label': 'CATH label'
})

# reorder
df = df[['Protein', 'Feature', 'Best Code', 'CATH label']]

df.to_csv(f"ted_check_at_{str(thres_rmsd)}.csv",index=False)

plt.figure()
plt.hist(TED_display)
plt.xlabel('Index')
plt.ylabel('Percentage of Gene3D missing labels found in TED')
plt.title('Histogram of Gene3D missing labels found in TED')
plt.tight_layout()

# save (change path/filename as desired)
plt.savefig('ted_display_scatter_final.png', dpi=300)
plt.close()

