# boolmore
Boolean Model Refiner

The algorithm takes an existing Boolean model and refines it to fit better with the given experimental results. Hundreds or thousands of Boolean models are explored in the process, each being consistent with the interaction graph of the starting model and any mechanistic constraints given (such as a documented enzyme-substrate pair). The score (or fitness) of each model is determined by comparing its attractors with the experimental data for every perturbation (fixed node state, such as gene KO).  
We showcase the strength of our algorithm by a case study on a plant signaling model. After several hours of automatic refinement, the fittest models recapture and surpass the accuracy gain achieved over 10 years of manual revision and provide new, testable predictions. See our manuscript [here](https://www.nature.com/articles/s41540-025-00532-y).

## Cite

This repository contains the code associated with the following [publication](https://www.nature.com/articles/s41540-025-00532-y):

> Park, K. H., Rozum, J. C., & Albert, R. (2025). *Automated model refinement using perturbation-observation pairs*. npj Systems Biology and Applications, 11(1), 65.

The version associated with the publication is **v0.1.2**, identified by the Git tag `v0.1.2`.

To install this specific version:

```bash
pip install git+https://github.com/kyuhyongpark/boolmore.git@v0.1.2
```


## Install
```bash
pip install git+https://github.com/kyuhyongpark/boolmore
```

## Docs

The full documentation is published at: [kyuhyongpark.github.io/boolmore/](https://kyuhyongpark.github.io/boolmore/)

To build the HTML docs locally:

```bash
pip install -e ".[docs]"
cd docs
make html
```

Open `docs/build/html/index.html` in a browser. On Windows, use `make.bat html` instead of `make html`.

### Optional Cython extensions

Boolmore can build two optional Cython kernels (`_get_uni_rr`, `_ldoi_closure`) for faster rule rewriting and LDOI. They need **Cython** and a **C compiler** available when boolmore is installed/built.

```bash
pip install Cython
# then install or reinstall boolmore, e.g.:
pip install -e .
```

If Cython is missing at build time, install still succeeds with pure-Python fallbacks; `setup.py` prints a warning. After install, check:

```bash
python -c "from boolmore.boolean_functions import _UNI_RR_CYTHON; from boolmore.inference.ldoi import _LDOI_CYTHON; print('uni_rr', _UNI_RR_CYTHON, 'ldoi', _LDOI_CYTHON)"
```

Both flags should be `True` when the extensions built successfully.

Installation of boolmore also installs [PyBoolNet](https://github.com/hklarner/pyboolnet).
Prediction, scoring, and trap-space features call PyBoolNet's ASP solvers (`gringo` + `clasp`), which ship as binaries under `pyboolnet/binaries/`.
They are separate from the Python `clingo` package; installing `pip install clingo` does not configure PyBoolNet.

After install, verify that trap-space computation works:

```bash
python -c "from pyboolnet.external.bnet2primes import bnet_text2primes; from pyboolnet.trap_spaces import compute_trap_spaces; print(compute_trap_spaces(bnet_text2primes('A, A\nB, A\n'), 'min'))"
```

Expected output includes `{'A': 0, 'B': 0}` and `{'A': 1, 'B': 1}`.
If you get `[]` with no error, the ASP binaries are present but not running (common in restricted/sandboxed environments, and on some Mac setups).
Boolmore probes this on the first trap-space call (prediction / phenotype helpers) and raises `RuntimeError` instead of silently returning empty predictions; see Troubleshooting below.

<details>
   <summary>Troubleshooting: PyBoolNet gringo / clasp</summary>
   <br>
   <b>macOS</b><br>
   PyBoolNet may not ship a working <code>gringo</code> binary. Install Potassco tools with Homebrew:

   ```
   brew install clingo
   ```

   then point PyBoolNet at the Homebrew <code>gringo</code>, for example:

   ```
   ln -sf "$(brew --prefix)/bin/gringo" .../site-packages/pyboolnet/binaries/gringo-4.4.0/gringo_mac64
   ```

   Replace <code>.../site-packages</code> with your environment's path (see <code>python -c "import pyboolnet; print(pyboolnet.__file__)"</code>).

   <br>
   <b>Linux / WSL</b><br>
   Bundled Linux binaries are 32-bit and usually work when run outside restricted sandboxes.
   If the verification command above returns <code>[]</code>, check that the binaries themselves print a version:

   ```
   python -c "from pyboolnet import find_command; import subprocess; g=find_command('gringo'); print(subprocess.run([g,'--version'], capture_output=True, text=True))"
   ```

   If <code>stdout</code> is empty or the process exits with a negative code (e.g. <code>-31</code> / SIGSYS), install system Potassco tools and symlink them over PyBoolNet's copies, similar to the Mac steps:

   ```
   sudo apt install gringo clasp
   # then ln -sf $(which gringo) .../pyboolnet/binaries/gringo-4.4.0/gringo
   # and ln -sf $(which clasp)  .../pyboolnet/binaries/clasp-3.1.1/clasp-3.1.1-x86-linux
   ```
</details>

## Quickstart with an example run

1. install `boolmore`
2. download 4 files from demo

   `CAD.bnet` : This is the baseline model  
   `CAD_start.bnet` : This is the scrambled starting model  
   `CAD_data.tsv` : This is the generated artificial experiments as in benchmarks  
   `CAD_config.json` : This contains the path to above files and other constraints
       
4. in `CAD_config.json`, modify paths for data and base

   ```json
   "data": "your_path/CAD.bnet"
   
   "base": "your_path/CAD_data.tsv"
   ```

5. run the demo (or point a study config at your files):

   ```bash
   python boolmore/demo/run.py
   # or: python -m boolmore run demo/CAD_config.json --seeds 0,1,2 --name demo
   ```

   For a single seed without the batch folder layout:

   ```python
   from boolmore.runner import run_ga

   run_ga(json_file="demo/CAD_config.json", seed=0, core=1)
   ```

## Details for configuring input files

### 1. Experimental data input
Write the experimental results in a spreadsheet in a following format. Export in a tsv file.

Example

| ID | Score | Source | Perturbation | Observed node | Categorization |
| -- | ----- | ------ | ------------ | ------------- | -------------- |
|  6 | 	1.0 |  ABA=0 |       ROS KO |       Closure |            OFF |
|  9 |   1.0 |  ABA=1 | PLDalpha KO, RBOH KO | Closure | OFF |

- ID : id of the experiment for easy reference  
- Score : A model that agrees with this experiment will get this score.  
- Source : Values of the source nodes. For example, source1=0, source2=1. *Note that all source nodes that have a default value (see parameters), must have their values specified for every experiment.*  
- Perturbation : Any known interventions. For example, node1 KO, node2 CA, node3 KO  
- Observed node : the observed node  
- Categorization : one of OFF, OFF/Some, Some, Some/ON, ON  

### 2. Base model
This model is the base of all generated models. Every edge in the base model can be deleted and then added back at any time. The Boolean functions should be specified in a bnet format.
```
A, A & (!B | C) 
```
### 3. json file
For example, see case_study/ABA/data/ABA_A.json

```json
{
"parameters" : {
    "starting_id": 1,           
    "starting_gen": 1,
    "total_iterations": 100,
    "per_iteration": 100,
    "keep": 20,
    "prob": 0.01,
    "edge_prob": 0.5,
    "export_top": 1,
    "export_threshold": 430,
    },

"data": "boolmore/ABA_case_study/data/data_A.tsv",

"base": "boolmore/ABA_case_study/baseline_models/ABA_GA_base_A.bnet",

"default_sources": {"ABA":0},

"constraints": {"fixed": ["Ca2_ATPase", "Ca2c", "Closure"],
                "regulate": {"ABI1":["RCARs"],
                             "OST1":["ABI1","ABI2"]},
                "necessary" : {"8-nitro-cGMP":["cGMP"],
                               "Malate":["PEPC", "AnionEM"]},
                "group": {"PA":[["PC","PLDalpha"],["PC","PLDdelta"],["DAG","DAGK"]],
                          "S1P_PhytoS1P":[["SPHK1_2","Sph"]]},
                "possible_constant": []},

"edge_pool": [["Ca2c", "ABI2", "0"],
              ["PA", "ABI2", "0"],
              ["PA", "Microtubule_Depolymerization", "1"]]
}
```
#### parameters
- starting_id, starting_gen ( int ) : modify in case the user wants to keep track of the generations and the number of models generated in the repeated use of the algorithm  
- total_iterations, per_iteration, keep ( int ) : For example, one can have 100 total iterations, 100 models per iteration and keep top 20 to the next iteration  
- prob ( float ) : probability for each digit in the rule representation to mutate  
- edge_prob ( float ) : probability to add/delete extra edge from the edge_pool  
- export_top ( int ), export_threshold ( float ) : In case the user wants to export intermediate outcomes. e.g. top 2 of every iterations are exported if their score is higher than 430.  

#### default_sources 
{ node_name: value ( int ) } : Decides which values of the sources are taken as the default value. If given an empty dictionary, all sources being 0 will be taken as the default value.

The default value is important when determining the hierarchy between experiments. For example, say source=0 is taken as the default value. For a model to get score from an observation with source=1, it should also agree with the observation with source=0 (but not the other way around).

#### constraints
Constraints limit the searchspace, and also ensures that only reasonable models are generated.

- fixed ( list[ str ] ) : a list of nodes whose functions will not be mutated  
- regulate ( dict{ str: list[ str ] } ) : the regulated node (key) is guaranteed to be regulated by the regulators (nodes in the list). i.e., the edge is preserved.  
- necessary ( dict{ str: list[ str ] } ) : certain values of the regulators (nodes in the list) are necessary for the activation of the regulated node (key). In case of activation, the regulators being ON is necessary. In case of inhibition, the regulators being OFF is necessary.  
- group ( dict{ str: list[ list[ str ] ] } ): the regulators must appear in a group in the regulatory function. In case of {A: [[B,C], [D,E]]}, the regulators B and C must appear together with an AND rule, and same goes with regulators D and E. For example, B & C | D & E, B & C, B & C & D & E are allowed, and B & D, B | E are not allowed.  
- possible_constant ( list[ str ] ): only the nodes in this list are allowed to become constant nodes. The nodes that were constant nodes in the base model can become constant nodes even if they are not on this list.  

#### edge_pool
[ [ regulator, target, sign ], ... ] : Only edges in the edge_pool can be added to the model. "0" represents a negative edge, and "1" represents a positive edge. Added edge can be deleted througout the iterations. *Note that having two edges with same regulator and target but with different signs is not allowed.*


### 4. Starting model
The genetic algorithm starts from one or more models. Config options:

- `"start"`: a single path (string) or a list of `.bnet`/`.pkl` paths
- `"start_from_batch"`: path to a prior batch run directory; loads each seed’s best model via `summary.csv` (mutually exclusive with `"start"`)
- `"start_top_n"`: how many starts to keep (default: `parameters.keep`). For a batch source this truncates by prior batch score before loading; for an explicit list it truncates by freshly evaluated score after loading.

If neither start source is given when building an inline config, the base model is used. *Note that any edge that is present in a starting model but not in the base model should be included in the pool of extra edges.*

Example (continue from a previous breast-cancer batch):

```json
"start_from_batch": "case_study/breast_cancer/runs/20261205T002101Z",
"start_top_n": 20
```
