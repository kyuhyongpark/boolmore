# run with the location of this script as the working directory

import os
import re
import itertools as it
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_helpers import (
    evaluate_model,
    load_base_model,
    load_nav_experiments,
    load_start_model,
    make_evaluator,
    run_ga,
)

PROB = 0.2
PRAM_LIST = [[1,100],
             [2,50],
             [5,20],
             [10,10],
             [20,5],
             [50,2],
             [100,1]]
KEEP = 1
MIX = 0

total = 100

sample_models = ["Cell Cycle Transcription by Coupled CDK and Network Oscillators",
                 "Metabolic Interactions in the Gut Microbiome",
                 "Mammalian Cell Cycle 2006",
                 "T-LGL Survival Network 2011 Reduced Network",
                 "IL-1 Signaling",
                 "Glucose Repression Signaling 2009",
                 "Signaling in Macrophage Activation",
                 "Influenza A Virus Replication Cycle"]

base_directory = "../../models"

data_directory = "../data"

results_directory = "../results"


### benchmark runs
base_paths = dict()
data_paths = dict()
start_paths = dict()

for sample_model in sample_models:
    for filename in os.listdir(base_directory):
        if filename == sample_model+".bnet":
            base_paths[sample_model] = f"{base_directory}/{filename}"

    data_paths[sample_model] = []
    start_paths[sample_model] = []
    for filename in os.listdir(data_directory):
        if filename.startswith(sample_model):
            if filename.endswith(".tsv"):
                data_paths[sample_model].append(f"{data_directory}/{filename}")
            elif re.match(r".+_start_", filename):
                start_paths[sample_model].append(f"{data_directory}/{filename}")

fp = open(f"{results_directory}/iteration_log.csv", "a")
fp.write("sample_model,seed,iter,pop,keep,mix,prob")
for i in range(total + 1):
    fp.write(f",{i}")
fp.write("\n")
fp.close()

for sample_model in sample_models:
    print(sample_model)
    seed = 0
    for parameters, data, start_path in it.product(PRAM_LIST, data_paths[sample_model], start_paths[sample_model]):
        
        TOTAL_ITERATIONS = parameters[0]
        PER_ITERATION = parameters[1]

        seed += 1

        base = load_base_model(base_paths[sample_model])
        start = load_start_model(start_path, base)
        exps = load_nav_experiments(data, base)
        evaluator = make_evaluator(base, exps, generate_defaults=True)
        start_score = evaluate_model(evaluator, start).score

        final, log = run_ga(start, evaluator,
                            total_iter=TOTAL_ITERATIONS, per_iter=PER_ITERATION, keep=KEEP, mix=MIX,
                            prob=PROB, edge_prob=0,
                            stop_if_max=True, core=6, seed=seed)

        fp = open(f"{results_directory}/iteration_log.csv", "a")

        fp.write(f"{sample_model},{seed},{TOTAL_ITERATIONS},{PER_ITERATION},{KEEP},{MIX},\"{PROB}\",{start_score}")
        for score in log:
            # extra commas to make the output csv file neat
            for i in range(int(PER_ITERATION)):
                fp.write(",")
            fp.write(f"{score}")

        # if the genetic algorithm ended early, have the final score appended.
        if len(log) != TOTAL_ITERATIONS:
            for i in range(TOTAL_ITERATIONS - len(log)):
                # extra commas to make the output csv file neat
                for j in range(int(PER_ITERATION)):
                    fp.write(",")
                fp.write(f"{log[-1]}")
                
        fp.write("\n")
        fp.close()
