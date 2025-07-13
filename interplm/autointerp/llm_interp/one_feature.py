from generate_descriptions_safe import generate_description_for_feature, extract_new_description, extract_feature_activation
from evaluate_descriptions import predict_activations_for_feature
import pandas as pd
import anthropic

from pathlib import Path
import re
import numpy as np
import os
from openai import OpenAI


from tqdm import tqdm
import wandb
import argparse
import json
import random
import time

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Argument parser for model configuration")
    parser.add_argument('--prompts_path', default="prompts.json", type=str, help="Path to the prompts file")
    parser.add_argument('--data_path', default="",type=str, help="Path to the data folder")
    parser.add_argument('--critic', action='store_true', help="Enable critic mode")
    parser.add_argument('--overwrite_descriptions', action='store_true', help="overwrite descriptions")
    parser.add_argument('--overwrite_evaluations', action='store_true', help="overwrite evaluations")
    parser.add_argument('--feature', type=str,required=True,help="give a feature number")
    parser.add_argument('--ablation', default=None, type=str)
    parser.add_argument('--run_path', default=None, help="Path to the new description folder")
    parser.add_argument('--sample_by', default="activation", type=str, help="Path to the new description folder")
    parser.add_argument('--resample',default="",type=str)



    # Parse arguments
    args = parser.parse_args()

    args_dict = vars(args)

    data_path = args.data_path
    prompts_path = args.prompts_path
    llm_input_dir = os.path.join(data_path,"features")
    f1_post_list = []
    f1_direct_list = []


    # Convert arguments to dictionary
    with open(os.path.join(args.data_path, "arguments.json"), "w") as f:
        json.dump(args_dict, f, indent=4)

    client = anthropic.Anthropic(api_key=API_KEY)
    client = OpenAI(api_key=API_KEY)
 
    all_precisions = []
    all_recalls = []
    total_counter = 0
    recall_counter = 0
    recall_8 = 0
    prec_8 = 0 
    for feature_id in args.feature.split(","): #tqdm(args.feature.split(",")):
        try:
            descriptions = generate_description_for_feature(client, feature_id, prompts_path, llm_input_dir, overwrite=args.overwrite_descriptions,critic=args.critic,run_path=args.run_path,ablation=args.ablation,sample_by=args.sample_by,resample=args.resample)

            os.makedirs(args.run_path+f"/feature_{feature_id}",exist_ok=True)

            features_f1s = []
            feature_precisions = []
            feature_recalls = []

            for this_desc in descriptions:
                f1_post, prec, recall = predict_activations_for_feature(client=client, feature_id=feature_id, prompts_path=prompts_path, description=this_desc, llm_input_dir=llm_input_dir, overwrite=args.overwrite_evaluations,run_path=args.run_path,ablation=args.ablation,sample_by=args.sample_by,resample=args.resample)
                features_f1s.append(f1_post)
                feature_precisions.append(prec)
                feature_recalls.append(recall)
                total_counter+=1
                if recall-prec>0:
                    recall_counter+=1
                if recall>.8:
                    recall_8 +=1
                if prec>.8:
                    prec_8 +=1 

            desc_df = pd.DataFrame({"Description":descriptions,"F1":features_f1s})

            best_desc = features_f1s.index(f1_post)
            best_desc = descriptions[best_desc]

            if f1_post is not np.nan:
                f1_post_list.append(f1_post)
        
        except Exception as e:
            print(e)
            print(f"{feature_id} failed")
    f1_post_mean = np.mean(f1_post_list)
    print(f1_post_mean)
    print(total_counter)
    print(recall_counter)
    print(recall_8)
    print(prec_8)