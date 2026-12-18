import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_helpers import (
    EMPTY_CONSTRAINTS,
    evaluate_model,
    export_bnet,
    load_base_model,
    make_evaluator,
    run_ga,
    tuples_to_nav,
)

from boolmore.benchmark import generate_experiments, train_and_valid
from boolmore.genetic.operators.mutation import mutate_model


REPEAT = 5
DIRECTORY = "../models"
FILE = "benchmark_log.csv"
N_LIMIT = 30
TOTAL_ITERATIONS = 20
PER_ITERATION = 5
KEEP = 2
MIX = 0
PROB = 0.1

fp = open(FILE, "a")
fp.write("model_name,N,repeat,start_train,final_train,valid_ids,start_valid,final_valid,")
fp.write(",".join([str(x) for x in range(1,101)]) + "\n")
fp.close()

start_from = False
for model_file in os.listdir(DIRECTORY):
    BASE = model_file
    if not BASE.endswith(".bnet"):
        continue

    model_name = BASE.split("/")[-1][:-5]

    try:
        base = load_base_model(DIRECTORY+"/"+BASE)
    except Exception:
        print(model_name, "- failed to import primes\n")
        continue

    N = len(base.primes)

    if N > N_LIMIT:
        print(model_name, f"- has more than {N_LIMIT} nodes\n")
        continue

    for i in range(REPEAT):
        exps, fixes_list = generate_experiments(base.primes, export=True, file_name=model_name+"_data_"+str(i+1)+".tsv")
        train, valid, valid_ids = train_and_valid(exps, ratio=0.2)

        start = mutate_model(base, 0.5, 0, EMPTY_CONSTRAINTS)
        train_eval = make_evaluator(base, tuples_to_nav(train), generate_defaults=True)
        valid_eval = make_evaluator(base, tuples_to_nav(valid), generate_defaults=True)

        export_bnet(start, model_name+"_start_"+str(i+1))

        start_train = evaluate_model(train_eval, start).score
        start_valid = evaluate_model(valid_eval, start).score

        print("model name:", model_name)
        print("model size", N)
        print("start training score:", start_train)
        print("valid ids:", valid_ids)
        print("start validation score:", start_valid)

        final, log = run_ga(start, train_eval,
                            total_iter=TOTAL_ITERATIONS, per_iter=PER_ITERATION, keep=KEEP, mix=MIX,
                            prob=PROB, edge_prob=0,
                            stop_if_max=True, core=6, seed=i+1)

        export_bnet(final.model, model_name+"_final_"+str(i+1))

        final_train = final.eval_result.score
        final_valid = evaluate_model(valid_eval, final.model).score

        print("final training score:", final_train)
        print("final validation score:", final_valid)
        print("training score curve: "+",".join([str(x) for x in log]))

        valid_ids_str = "\"" + ",".join([str(x) for x in valid_ids]) + "\""
        lst = [model_name, N, i, start_train, final_train, valid_ids_str, start_valid, final_valid]
        scores = list(log)
        if not scores:
            scores = [final_train]
        while len(scores) < 100:
            scores.append(scores[-1])
        lst.extend(scores[:100])
        with open(FILE, mode="a") as fp:
            fp.write(",".join([str(x) for x in lst]) + "\n")
