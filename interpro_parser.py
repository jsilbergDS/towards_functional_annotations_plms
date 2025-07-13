#!/usr/bin/env python3
import os
import argparse
import pandas as pd
import subprocess
import tempfile
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(
        description="For each shard directory in an annotations directory, "
                    "search a huge protein2ipr.gz file for rows matching any 'entry' "
                    "from protein_data.tsv and save the matching rows."
    )
    parser.add_argument(
        "--annotations_dir",
        type=str,
        help="Path to the annotations directory (e.g., uniprotkb/annotations)"
    )

    parser.add_argument(
        "--start",
        type=int,
        help="starting shard"
    )
    args = parser.parse_args()

    base_dir = Path(args.annotations_dir)
    huge_file = "/oak/stanford/groups/jamesz/jes/protein2ipr.dat.gz"

    if not base_dir.exists() or not base_dir.is_dir():
        print(f"Directory {base_dir} does not exist or is not a directory.")
        return

    # Get a sorted list of subdirectories that start with 'shard_'
    subdirs = sorted(
        [d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith("shard_")],
        key=lambda x: int(x.name.split('_')[1]) if x.name.split('_')[1].isdigit() else 0)

    subdirs = subdirs[args.start:]
    for subdir in subdirs:
        existing_path = subdir / "matching_interpro_rows.csv"
        if not existing_path.exists():
            protein_data_path = subdir / "protein_data.tsv"
            if not protein_data_path.exists():
                print(f"File {protein_data_path} not found, skipping {subdir}")
                continue

            print(f"Processing {protein_data_path}")
            try:
                df = pd.read_csv(protein_data_path, sep="\t")
            except Exception as e:
                print(f"Error reading {protein_data_path}: {e}")
                continue

            if "Entry" not in df.columns:
                print(f"'entry' column not found in {protein_data_path}, skipping")
                continue

            # Extract unique entries from the 'entry' column.
            entries = df["Entry"].dropna().unique().tolist()
            if not entries:
                print(f"No entries found in {protein_data_path}, skipping")
                continue

            # Write the entries to a temporary file (one per line) to use as patterns.
            with tempfile.NamedTemporaryFile(mode="w+", delete=False) as tmp:
                for entry in entries:
                    tmp.write(entry + "\n")
                tmp_path = tmp.name

            # Construct the ripgrep command.
            # -F for fixed-string matching, -f to read patterns, and --search-zip to search gzipped files.
            cmd = ["rg", "-F", "-f", tmp_path, "--search-zip", huge_file]
            try:
                result = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True
                )
                matched_lines = result.stdout.splitlines()
            except subprocess.CalledProcessError as e:
                print(f"Error running ripgrep in {subdir}: {e.stderr}")
                matched_lines = []

            # Clean up the temporary file.
            os.remove(tmp_path)

            # Save the matching lines to a CSV file in the subdirectory.
            output_csv = subdir / "matching_interpro_rows.csv"
            try:
                with open(output_csv, "w") as out_f:
                    for line in matched_lines:
                        out_f.write(line + "\n")
                print(f"Saved {len(matched_lines)} matching rows to {output_csv}")
            except Exception as e:
                print(f"Error writing to {output_csv}: {e}")

if __name__ == "__main__":
    main()
