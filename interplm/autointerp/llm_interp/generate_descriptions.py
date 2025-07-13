import pandas as pd
import anthropic
import os
from openai import OpenAI
import time
from pathlib import Path
import re
import numpy as np
import os
import json

import requests
from bs4 import BeautifulSoup

import requests

def fix_np_float32(s):
    pattern = r'np\.float32\(\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*\)'
    # Replace each np.float32(...) with just the captured number
    return re.sub(pattern, r'\1', s)

def get_pfam_description(pfam_id, this_datatype):
    """
    Fetch PFAM descriptions from the InterPro API.
    
    Parameters:
        pfam_id (str): The specific PFAM ID to retrieve (e.g., "PF00001"). If None, fetches multiple entries.
        keyword (str): A keyword to search for (e.g., "kinase"). If None, retrieves all PFAM entries.
        page_size (int): Number of results to return when fetching multiple entries (default is 10).
    
    Returns:
        list: A list of dictionaries containing PFAM ID, Name, and Description.
    """
    base_url = f"https://www.ebi.ac.uk/interpro/api/entry/{this_datatype}/"
    
    # Construct the API URL
    if pfam_id:
        url = f"{base_url}{pfam_id}"
    else:
        url = f"{base_url}?page_size={page_size}"
        if keyword:
            url += f"&search={keyword}"
    
    # Send the request
    response = requests.get(url, headers={"Accept": "application/json"})

    # Check if the request was successful
    if response.status_code == 200:
        data = response.json()
        # If fetching a single PFAM ID
        if pfam_id:
            if data["metadata"]["description"] is not None:
                to_return = data["metadata"]["description"][0]["text"].strip()
                if to_return is not None:
                    #print(to_return)
                    return to_return
                else:
                    return ""
            else:
                return ""
    else:
        #print(url)
        #print(f"Error {response.status_code}: Unable to fetch data.")
        return ""


def extract_last_desc(text):
    matches = re.findall(r'<DESC>(.*?)</DESC>', text,re.DOTALL)
    if len(matches) > 0:
        #print(matches)
        #print(len(matches))
        #print("atyyy")
        return matches  # Return the second occurrence
    return None

class Conversation():
    def __init__(self,client, model="claude-3-5-sonnet-20241022",max_tokens=1024):
        self.client = client
        self.client = anthropic.Anthropic(api_key=API_KEY)
        self.conversation = []
        self.model = model
        self.max_tokens = max_tokens

    def add_message(self,content):
        self.conversation.append({"role": "user", "content": content})

    def get_response(self):
        #print(self.conversation)
        if self.conversation == []:
            return ""
        new_message = self.client.messages.create(
            model = self.model,
            max_tokens = self.max_tokens,
            messages = self.conversation,
            temperature = 0
        )
        self.conversation.append({"role": "assistant", "content": new_message.content[0].text})
        #print(new_message.content[0].text)
        return new_message.content[0].text

    def replace_tags(pattern,input_string):
        matches = re.findall(pattern,input_string,flags=re.DOTALL)
        for match in matches:
            match.replace(match,)
        return " ".join(matches)

from tqdm import tqdm

def extract_new_description(text):
    marker = "New Description:"
    if marker in text:
        return text.split(marker, 1)[1].strip()
    return None

def extract_final_ruling(text):

    marker = "Final Ruling:"
    if marker in text:
        return text.split(marker, 1)[1].strip()
    return None

def generate_description_for_feature(client, feature_id, prompts_path, llm_input_dir, overwrite=False,critic=False,run_path=None):
    convo = AssistantConversation(client)
    with open(prompts_path, 'r') as file:
        data = json.load(file)  # Load and parse the JSON file
    description_path = Path(f"{run_path}/feature_{feature_id}/description.txt")
    if description_path.exists() and not overwrite:
        with open(description_path, "r") as f:
            description = f.read()
            description = extract_last_desc(description)
            #print(description)
        return description

    input_path = Path(f"{llm_input_dir}/feature_{feature_id}/train/full.csv")
    if not input_path.exists():
        return None, None
    input_pd = pd.read_csv(input_path)

    if run_path is not None:
        os.makedirs(f"{run_path}/feature_{feature_id}", exist_ok=True)
        write_dir = f"{run_path}/feature_{feature_id}"

    with open(os.path.join(write_dir,"dashboard_uniprot_ids.txt"), "w") as f:
        f.write("\n".join(input_pd["uniprot_entry_id"].tolist()))
    input_data = input_pd.to_csv(index=False,lineterminator='\n\n\n\n')
    input_data = fix_np_float32(input_data)
    input_binding = input_pd[["uniprot_entry_id","Binding site"]] 

    full_response = []
    pattern_rows = r'<ROWS>(.*?)</ROWS>'
    pattern_cols = r'<COLS>(.*?)</COLS>'
    cdd_tools = r'<CDD>(.*?)</CDD>'
    pfam_tools = r'<PFAM>(.*?)</PFAM>'

    for prompt in list(data.keys()):
        #time.sleep(30)
        if prompt != "predict_activation" and prompt != "predict_binary":

            if "<INPUT_DATA>" in data[prompt]:
                print(input_pd)
                input_pd["Maximum activation value in protein"] = pd.to_numeric(
                    input_pd["Maximum activation value in protein"], errors="coerce"
                )
                print(input_pd)
                input_data = input_pd.loc[input_pd["Maximum activation value in protein"]>.7,["uniprot_entry_id","Protein names","Features","InterPro","pfam"]].to_csv(index=False)
                print(input_data)
                input = data[prompt].replace("<INPUT_DATA>", input_data)
                convo.add_message(input)
            else:
                convo.add_message(data[prompt])
            response = convo.get_response()
            full_response.append(f"===================={prompt}")
            full_response.append(response)
            pfam_followups = re.findall(pfam_tools,response,flags=re.DOTALL)
            cdd_followups = re.findall(cdd_tools,response,flags=re.DOTALL)
            row_followups = re.findall(pattern_rows,response,flags=re.DOTALL)
            col_followups = re.findall(pattern_cols,response,flags=re.DOTALL)

            this_input = ""
            if len(row_followups)>0:
                row_results = []
                for item in row_followups:
                    for s in item.split(','):
                        value = s.strip().strip("'")
                        if value not in row_results:
                            row_results.append(value)
                this_input = input_pd[input_pd["uniprot_entry_id"].isin(row_results)]
            if len(col_followups)>0:
                col_results = []
                for item in col_followups:
                    for s in item.split(','):
                        value = s.strip().strip("'")
                        if value not in col_results:
                            col_results.append(value)
                this_input = input_pd[col_results]
            if len(this_input)>0:
                convo.add_message(this_input.to_csv(index=False))
                response = convo.get_response()
                full_response.append(f"====================additional_data")
                full_response.append(response)
            cdd_descriptions = []
            if len(cdd_followups)>0:
                for cdd in cdd_followups:
                    cdd_descriptions.append(get_pfam_description(cdd,"cdd"))
                cdd_descriptions = "\n".join(cdd_descriptions)
                pattern = r"\[cite:[^\]]+\]"
                cdd_descriptions = re.sub(pattern, "", cdd_descriptions)
                if len(cdd_descriptions)>0:
                    convo.add_message(cdd_descriptions)
                    response = convo.get_response()
                    full_response.append(f"====================cdd")
                    full_response.append(response)
            if len(pfam_followups)>0:
                pfam_descriptions = []
                for pfam in pfam_followups:
                    pfam_descriptions.append(get_pfam_description(pfam,"pfam"))

                pfam_descriptions = "\n".join(pfam_descriptions)
                pattern = r"\[\[cite:[^\]]+\]\]"
                pfam_descriptions = re.sub(pattern, "", pfam_descriptions)
                if len(pfam_descriptions)>0:
                    convo.add_message("\n".join(pfam_descriptions))
                    response = convo.get_response()
                    full_response.append(f"====================pfam")
                    full_response.append(response)



    if run_path is not None:
        os.makedirs(f"{run_path}/feature_{feature_id}", exist_ok=True)
        write_dir = f"{run_path}/feature_{feature_id}"

    full_string = "\n".join(full_response)

    with open(os.path.join(write_dir,"description.txt"), "w") as f:
        f.write(full_string)

    final_description = extract_last_desc(full_string) 
    return final_description

def extract_feature_activation(text, summary_only: bool = False):
    """
    Extracts the description of feature activation from a given text.
    
    Args:
        text (str): Input text containing feature activation description
        
    Returns:
        str: Extracted description starting with "The feature activates on"
        None: If no matching pattern is found
    """
    # Pattern to match "The feature activates on" and everything that follows
    if summary_only:
        pattern = r"The feature activates on.*$"
    else:
        pattern = r"The activation patterns are characterized by.*$"
    
    # Search for the pattern in the text
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        return match.group(0).strip()