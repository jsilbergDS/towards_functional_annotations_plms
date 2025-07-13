from generate_descriptions import *
from sklearn.metrics import f1_score, precision_score, recall_score
import numpy as np
from io import StringIO
import time
from typing import List


from interplm.concept.uniprotkb_concept_constants import (
    aa_map,
    binary_meta_cols,
    categorical_concepts,
    paired_binary_cols,
)

sources = [
    "AntiFam",
    "CDD",
    "DisProt",
    "FunFam",
    "Gene3D",
    "HAMAP",
    "PRINTS",
    "PIRSF",
    "PANTHER",
    "NCBIfam",
    "InterPro",
    "IDEAL",
    "SUPFAM",
    "SMART",
    "SFLD",
    "Pfam",
    "PROSITE",
    "Additional",
]

activation_positions = [
    "Indices and activation values of all activated positions",
    ]

def drop_cols_safe(df: pd.DataFrame, cols: List[str], inplace: bool = False) -> pd.DataFrame | None:
    cols_to_drop = [col for col in cols if col in df.columns]
    return df.drop(columns=cols_to_drop, inplace=inplace)

from interplm.concept.extract_uniprotkb_annotations_jake2 import get_uniprot_features, enumerate_protein_subcategories


def predict_activations_for_feature(client, feature_id, prompts_path, description, llm_input_dir, overwrite=False,run_path=None,ablation=None,sample_by="activation",resample=""):
    client = anthropic.Anthropic(api_key=API_KEY)

    with open(prompts_path, 'r') as file:
        data = json.load(file)  # Load and parse the JSON file
    if run_path is None:
        if resample != "":
            activations_path = Path(f"{llm_input_dir}/feature_{feature_id}/resample_{resample}/split_sampled_by_{sample_by}/test/predictions.csv")
        else:
            activations_path = Path(f"{llm_input_dir}/feature_{feature_id}/split_sampled_by_{sample_by}/test/predictions.csv")

    else: 
        activations_path = Path(f"{run_path}/feature_{feature_id}/predictions.csv")
    if activations_path.exists() and not overwrite:
        with open(activations_path, "r") as f:
            activations = f.read()
    else:
        if resample != "":
            input_metadata = pd.read_csv(f"{llm_input_dir}/feature_{feature_id}/resample_{resample}/split_sampled_by_{sample_by}/test/metadata_only.csv")
        else:
            input_metadata = pd.read_csv(f"{llm_input_dir}/feature_{feature_id}/split_sampled_by_{sample_by}/test/metadata_only.csv")
        if ablation=="interpro":
            input_metadata = drop_cols_safe(input_metadata,cols=sources) 
        elif ablation=="sequence":
            input_metadata = drop_cols_safe(input_metadata,cols=["Sequence"])   
        elif ablation=="positions":
            input_metadata = drop_cols_safe(input_metadata,cols=activation_positions)      
        if resample != "":
            input_to_fill_out = pd.read_csv(f"{llm_input_dir}/feature_{feature_id}/resample_{resample}/split_sampled_by_{sample_by}/test/no_labels.csv") #.to_csv(index=False)
        else: 
            input_to_fill_out = pd.read_csv(f"{llm_input_dir}/feature_{feature_id}/split_sampled_by_{sample_by}/test/no_labels.csv")
        input_metadata = input_metadata.to_csv(index=False)
        pattern = r'/evidence=""[^"]*""|\{ECO:[^}]*\}'

        input_metadata = re.sub(pattern, '', input_metadata)
        input_to_fill_out = input_to_fill_out.to_csv(index=False)
        if resample != "":
            entry_ids = pd.read_csv(f"{llm_input_dir}/feature_{feature_id}/resample_{resample}/split_sampled_by_{sample_by}/test/no_labels.csv")["uniprot_entry_id"]
        else: 
            entry_ids = pd.read_csv(f"{llm_input_dir}/feature_{feature_id}/split_sampled_by_{sample_by}/test/no_labels.csv")["uniprot_entry_id"]
        predict_activation_prompt = data["predict_activation"]
        filled_out_prompt = predict_activation_prompt.replace("<METADATA>",input_metadata)
        filled_out_prompt = filled_out_prompt.replace("<INPUT_TO_FILL_OUT>", input_to_fill_out)
        filled_out_prompt = filled_out_prompt.replace("<DESCRIPTION>", description)
        message = client.messages.create(
            model="claude-3-5-sonnet-20241022",max_tokens = 1024,
            messages=[
                {"role": "user", "content": filled_out_prompt}
            ],
            temperature=0
        )
        activations = message.content[0].text
        write_dir = f"{llm_input_dir}/feature_{feature_id}/"
        if run_path is not None:
            write_dir = f"{run_path}/feature_{feature_id}/"

        with open(f"{write_dir}/predictions_raw.txt", "w") as f:
            f.write(activations)


        with open(f"{write_dir}/predictions.csv", "w") as f:
            f.write(activations)

    if "Entry" not in activations:
        activations = activations.replace("uniprot_entry_id","Entry")
        #activations = activations.rename(columns={"uniprot_entry_id":"Entry"})
        #return np.nan 
     
    activations = activations[activations.find("Entry"):]

    if resample != "" :
        answers = pd.read_csv(f"{llm_input_dir}/feature_{feature_id}/resample_{resample}/split_sampled_by_{sample_by}/test/labels_only.csv")
    else:
        answers = pd.read_csv(f"{llm_input_dir}/feature_{feature_id}/split_sampled_by_{sample_by}/test/labels_only.csv")
    answers = answers.rename(columns={"uniprot_entry_id":"Entry"})
    activations_split = activations.split('\n')  # Split by line breaks
    columns = [col.strip() for col in activations_split[0].split(',')]  # First row contains column names
    data_rows = [row.split(',') for row in activations_split[1:]]


# Create a pandas DataFrame, using the first row as the column headers
    df = pd.DataFrame(data_rows, columns=columns)
    df = df.rename(columns={"Maximum activation value": "Predicted activation value"})
    df = df.rename(columns={"Maximum activation value in protein": "Predicted activation value"})

    numeric_threshold = .7 #float(numeric_threshold.content[0].text)

    df = df.merge(answers,on="Entry",how="inner")
    df["predicted_then_binarized"] = df["Predicted activation value"].astype(float) >= numeric_threshold
    df["true_binary"] = df["Maximum activation value in protein"].astype(float) >= numeric_threshold

    try:
        f1_post = f1_score(df["predicted_then_binarized"], df["true_binary"],zero_division="warn")
        prec = precision_score(df["true_binary"],df["predicted_then_binarized"],zero_division="warn")
        recall = recall_score(df["true_binary"],df["predicted_then_binarized"],zero_division="warn")
        f1_post = np.nan if f1_post == 0 else f1_post
    except ValueError:
        print(f"{feature_id} f1 error")
        return np.nan    
    print(f"{feature_id} {np.round(f1_post,2)}")
    return f1_post, prec, recall
    