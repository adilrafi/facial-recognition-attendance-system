import importlib.util
from pathlib import Path

script_path = Path("Scripts/11_generate_full_degradation_dataset.py")

spec = importlib.util.spec_from_file_location(
    "degradation_generator",
    script_path,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

print("\nTESTING SCRIPT 11 INPUT VALIDATION")
print("=================================")

probes = module.load_all_probes()

print("\nVALIDATION RESULTS")
print("==================")
print(f"Development probes: {len(probes['Development']):,}")
print(f"Test probes: {len(probes['Test']):,}")
print(f"Total probes: {sum(len(x) for x in probes.values()):,}")

assert len(probes["Development"]) == 2678
assert len(probes["Test"]) == 6274
assert sum(len(x) for x in probes.values()) == 8952

print("\nRESULT: ALL INPUT VALIDATION TESTS PASSED")