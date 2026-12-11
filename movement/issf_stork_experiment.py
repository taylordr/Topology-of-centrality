"""MoveBench experiment: integrated step selection (iSSF) on white storks.

Same format as the configs in movebench's experiments/ folder
(https://github.com/justinkay/movebench). Run with

    export MOVEBENCH_DATA_ROOT=/path/to/data
    movebench download points --studies acacio_967b7813 --timescales 12h --layers ndvi dem
    movebench bench run movement/issf_stork_experiment.py
"""
EXPERIMENT = {
    "name": "issf_stork_12h",
    "release": "1.0.0",
    "studies": ["acacio_967b7813"],          # white storks (Acácio et al. 2022)
    "timescales": ["12h"],
    "covariate_sets": ["lite"],              # NDVI + elevation (DEM)
    "methods": [
        "baseline_nomove",                   # predict the start location
        "baseline_randomwalk",               # correlated random walk
        "issf_linear",                       # iSSF (Avgar et al. 2016)
    ],
    "seed": 0,
}
