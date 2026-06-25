import sys
sys.path.insert(0, r'E:\clawworkspace\molego')

# Test imports one by one
modules = [
    "molego.core.molecular_state",
    "molego.core.interaction_field",
    "molego.core.fragment_token",
    "molego.world_model.pocket_encoder",
    "molego.world_model.interaction_analyzer",
    "molego.world_model.hotspot_engine",
    "molego.planner.chemical_action",
    "molego.planner.fragment_vocab",
    "molego.constructor.constraint_engine",
    "molego.constructor.diffusion_refiner",
    "molego.scoring.scoring_system",
    "molego.affinity.surrogate_predictor",
    "molego.search.tree_search",
]

import importlib
for mod in modules:
    try:
        importlib.import_module(mod)
        print(f"OK: {mod}")
    except Exception as e:
        print(f"FAIL: {mod} -> {e}")
