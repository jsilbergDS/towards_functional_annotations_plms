#!/usr/bin/env python3

import unittest
from Bio import pairwise2
from Bio.Seq import Seq
import sys
import os
import pandas as pd
import tempfile

# Import the function from your main script
# Assuming your script is named pairwise_alignment.py and in the same directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from interplm.protein_annotation.sequence_alignment import calculate_identity, align_batch_of_seqs

class TestPairwiseAlignment(unittest.TestCase):
    
    def test_identical_sequences(self):
        """Test that identical sequences have 100% identity"""
        seq = "ACDEFGHIKLMNPQRSTVWY"  # All 20 standard amino acids
        identity = calculate_identity(seq, seq)
        self.assertEqual(identity, 1.0)
    
    def test_completely_different(self):
        """Test completely different sequences"""
        seq1 = "AAAAAAAA"
        seq2 = "DDDDDDDD"
        identity = calculate_identity(seq1, seq2)
        self.assertLess(identity, 0.5)  # Should be low, but not necessarily 0
    
    def test_known_identity(self):
        """Test with sequences of known similarity"""
        # 80% identical (8/10 positions match)
        seq1 = "ACDEFGHIKL"
        seq2 = "ACDEFGHIXY"
        identity = calculate_identity(seq1, seq2)
        # We allow some tolerance due to alignment algorithm differences
        self.assertAlmostEqual(identity, 0.8, delta=0.1)
    
    def test_with_gaps(self):
        """Test sequences that would require gaps in alignment"""
        seq1 = "ACDEFGHIKLMNPQRSTVWY"
        seq2 = "ACDEIKLMNPQRSTVWY"  # FGH deleted from middle
        identity = calculate_identity(seq1, seq2)
        # Should be around 17/20 = 0.85, but could vary with gap penalties
        self.assertGreater(identity, 0.7)
        self.assertLess(identity, 1.0)
    
    def test_align_batch_of_seqs(self):
        """Test the full batch processing function"""
        sequences = [
            "ACDEFGHIKLMNPQRSTVWY",  # Seq 1: Reference
            "ACDEFGHIKLMNPQRSTVWY",  # Seq 2: 100% identical to Seq 1
            "ACDEIKLMNPQRSTVWY",     # Seq 3: FGH deleted from Seq 1
            "AAAAAAAAAAAAAAAAAAAA"   # Seq 4: All A's, very different
        ]
        names = ["Ref", "Identical", "Deletion", "Different"]
        
        # Process the batch
        result_df = align_batch_of_seqs(sequences, names)
        
        # Check dimensions
        self.assertEqual(result_df.shape, (4, 4))
        
        # Check specific expected values
        self.assertEqual(result_df.loc["Ref", "Ref"], 1.0)  # Self identity
        self.assertEqual(result_df.loc["Ref", "Identical"], 1.0)  # Perfect match
        self.assertGreater(result_df.loc["Ref", "Deletion"], 0.7)  # Should be high
        self.assertLess(result_df.loc["Ref", "Different"], 0.5)  # Should be low
        
        # Check symmetry
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                name1, name2 = names[i], names[j]
                self.assertEqual(result_df.loc[name1, name2], result_df.loc[name2, name1])
    
    def test_with_real_proteins(self):
        """Test with real protein sequences (hemoglobin variants)"""
        # Human hemoglobin alpha chain
        hba_human = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
        
        # Human hemoglobin beta chain (should be <50% identity to alpha)
        hbb_human = "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"
        
        # Chimpanzee hemoglobin alpha chain (should be >90% identity to human alpha)
        hba_chimp = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
        
        # Calculate identities
        human_alpha_beta = calculate_identity(hba_human, hbb_human)
        human_chimp_alpha = calculate_identity(hba_human, hba_chimp)
        
        # Verify expected ranges
        self.assertLess(human_alpha_beta, 0.6)  # Different chains should have low identity
        self.assertGreater(human_chimp_alpha, 0.9)  # Same chain across species should be high
    
    def test_command_line(self):
        """Test the command line interface with a temporary file"""
        # Create a temporary FASTA file
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.fasta', delete=False) as tmp:
            tmp.write(">Seq1\nACDEFGHIKLMNPQRSTVWY\n")
            tmp.write(">Seq2\nACDEFGHIKLMNPQRSTVWY\n")
            tmp.write(">Seq3\nACDEIKLMNPQRSTVWY\n")
            tmp_name = tmp.name
        
        # Define a temporary output CSV
        output_csv = tmp_name + ".csv"
        
        try:
            # Run the command line tool (imported from the main script)
            command = f"python sequence_alignment.py -f {tmp_name} -o {output_csv}"
            exit_code = os.system(command)
            
            # Check that it ran successfully
            self.assertEqual(exit_code, 0)
            
            # Check that the output file exists and has correct data
            self.assertTrue(os.path.exists(output_csv))
            
            # Read the output and verify
            df = pd.read_csv(output_csv, index_col=0)
            self.assertEqual(df.shape, (3, 3))
            
            # Check specific values
            self.assertEqual(df.loc["Seq1", "Seq1"], 1.0)
            self.assertEqual(df.loc["Seq1", "Seq2"], 1.0)
            self.assertGreater(df.loc["Seq1", "Seq3"], 0.7)
            
        finally:
            # Clean up temporary files
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            if os.path.exists(output_csv):
                os.remove(output_csv)

if __name__ == "__main__":
    unittest.main()