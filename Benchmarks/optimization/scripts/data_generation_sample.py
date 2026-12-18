# generate data for optimization
# run with the location of this script as the working directory

from boolmore.benchmark import generate_experiments
from boolmore.genetic.operators.mutation import mutate_model
from boolmore.io.load import load_model

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_helpers import EMPTY_CONSTRAINTS, export_bnet

base_directory = "../../models"

sample_models = ["Cell Cycle Transcription by Coupled CDK and Network Oscillators",
                 "Metabolic Interactions in the Gut Microbiome",
                 "Mammalian Cell Cycle 2006",
                 "T-LGL Survival Network 2011 Reduced Network",
                 "IL-1 Signaling",
                 "Glucose Repression Signaling 2009",
                 "Signaling in Macrophage Activation",
                 "Influenza A Virus Replication Cycle"]

data_directory = "../data"

### Generate data
for model_name in sample_models:
    base = load_model(f"{base_directory}/{model_name}.bnet")
    for i in range(5):
        exps, fixes_list = generate_experiments(base.primes, seed = i,
                                                export=True, file_name=f"../data/{model_name}_data_{i+1}.tsv")
        
        start = mutate_model(base, 0.5, 0, EMPTY_CONSTRAINTS, seed=i)
        
        export_bnet(start, f"../data/{model_name}_start_{i+1}")
