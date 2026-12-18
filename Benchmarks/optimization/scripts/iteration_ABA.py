# run with the location of this script as the working directory

import sys
from pathlib import Path

from boolmore.io.load import load_json_config

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_helpers import (
    evaluate_model,
    load_base_model,
    load_nav_experiments,
    load_start_model,
    make_evaluator,
    run_ga,
)


REPEAT = 50
PROB = 0.01
PRAM_LIST = [[1,100],
             [2,50],
             [5,20],
             [10,100],
             [20,5],
             [50,2],
             [100,1]]
KEEP = 2
MIX = 0

total = 100


json_file = "../../../case_study/ABA/data/ABA_A.json"
start_path = "../../../case_study/ABA/baseline_models/ABA_GA_base_A.bnet"

data_loc = "../../../case_study/ABA/data/data_A.tsv"
base_loc = "../../../case_study/ABA/baseline_models/ABA_GA_base_A.bnet"

results_directory = "../results"

json_dict = load_json_config(json_file)

# take parameters from the json file
EDGE_PROB = json_dict["parameters"]["edge_prob"]

# take model specific data from the json file
DEFAULT_SOURCES = json_dict["default_sources"]
CONSTRAINTS = json_dict["constraints"]
EDGE_POOL = json_dict["edge_pool"]

    
base = load_base_model(base_loc, edge_pool=EDGE_POOL)
start = load_start_model(start_path, base)
exps = load_nav_experiments(data_loc, base)
evaluator = make_evaluator(
    base, exps, constraints=CONSTRAINTS, default_sources=DEFAULT_SOURCES
)
start_score = evaluate_model(evaluator, start).score

fp = open(f"{results_directory}/iteration_log.csv", "a")
fp.write("sample_model,seed,iter,pop,keep,mix,prob")
for i in range(total + 1):
    fp.write(f",{i}")
fp.write("\n")
fp.close()

for parameters in PRAM_LIST:
    for run_number in range(REPEAT):

        TOTAL_ITERATIONS = parameters[0]
        PER_ITERATION = parameters[1]

        final, log = run_ga(start, evaluator,
                            total_iter=TOTAL_ITERATIONS, per_iter=PER_ITERATION, keep=KEEP, mix=MIX,
                            prob=PROB, edge_prob=EDGE_PROB,
                            stop_if_max=True, core=6, seed=run_number+1)

        fp = open(f"{results_directory}/iteration_log.csv", "a")

        fp.write(f"ABA_GA_base_A,{run_number+1},{TOTAL_ITERATIONS},{PER_ITERATION},{KEEP},{MIX},\"{PROB}\",{start_score}")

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
