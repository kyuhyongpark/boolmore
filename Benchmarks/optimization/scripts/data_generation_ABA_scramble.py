# Generate scrambled ABA models for optimization
# run with the location of this script as the working directory

import sys
from pathlib import Path

from boolmore.genetic.operators.mutation import mutate_model
from boolmore.io.load import load_json_config

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_helpers import evaluate_model, export_bnet, load_base_model, load_nav_experiments, make_evaluator

# take ABA model specific data from the json file
json_file = "../../../case_study/ABA/data/ABA_A.json"
data_loc = "../../../case_study/ABA/data/data_A.tsv"
base_loc = "../../../case_study/ABA/baseline_models/ABA_GA_base_A.bnet"

json_dict = load_json_config(json_file)

DEFAULT_SOURCES = json_dict["default_sources"]
CONSTRAINTS = json_dict["constraints"]
EDGE_POOL = json_dict["edge_pool"]

base = load_base_model(base_loc, edge_pool=EDGE_POOL)
exps = load_nav_experiments(data_loc, base)
evaluator = make_evaluator(
    base, exps, constraints=CONSTRAINTS, default_sources=DEFAULT_SOURCES
)

# generate scrambled models
for i in range(25):
    start = mutate_model(base, 0.5, 0, CONSTRAINTS, seed=i)
    evaluate_model(evaluator, start)
    export_bnet(start, f"../data/ABA_scramble_{i+1}")
