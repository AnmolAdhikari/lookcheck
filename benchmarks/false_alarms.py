"""How often does lookcheck accuse an honest model? Every flag here is a false alarm.

The "honest" model finds the object and judges its shape; it never uses fixed spots or backgrounds.
Run:  python benchmarks/false_alarms.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))

from test_lookcheck import honest_model  # noqa: E402

import lookcheck as lc  # noqa: E402

N_DATASETS = 30
spot_alarms = background_alarms = 0
for seed in range(N_DATASETS):
    X, y, M, names = lc.make_shapes(300, seed=500 + seed)
    r = lc.scan(honest_model, X, y, class_names=names, masks=M, tests=("spots", "objects"), n_permutations=500,
                max_images=None, random_state=seed)
    spot_alarms += bool(r.spots.flagged.any())
    background_alarms += bool((r.objects.background_shortcut | r.objects.follows_background).any())
print(f"{N_DATASETS} datasets of 300 images, honest model")
print(f"datasets with a false fixed-spot alarm:   {spot_alarms}")
print(f"datasets with a false background alarm:   {background_alarms}")
