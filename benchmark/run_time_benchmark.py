import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path


def find_binaries(repo_root, binary_names, custom_build_dir=None):
    """Locate compiled benchmark binaries across Windows, Linux, and macOS build layouts."""
    exe_ext = ".exe" if os.name == "nt" else ""
    target_files = [f"{name}{exe_ext}" for name in binary_names]

    if custom_build_dir:
        custom_path = Path(custom_build_dir).expanduser().resolve()
        candidate_tiers = [[
            custom_path,
            custom_path / "Release",
            custom_path / "RelWithDebInfo",
            custom_path / "MinSizeRel",
            custom_path / "Debug",
            custom_path / "benchmark",
            custom_path / "benchmark" / "Release",
            custom_path / "benchmark" / "RelWithDebInfo",
            custom_path / "benchmark" / "MinSizeRel",
            custom_path / "benchmark" / "Debug",
        ]]
    else:
        release_roots = [
            repo_root / "build",
            repo_root / "cmake-build-release",
            repo_root / "build-release",
            repo_root / "out" / "build" / "x64-Release",
            repo_root / "out" / "build" / "x64-release",
        ]
        relwithdebinfo_roots = [
            repo_root / "cmake-build-relwithdebinfo",
        ] + release_roots
        debug_roots = [
            repo_root / "cmake-build-debug",
            repo_root / "out" / "build" / "x64-Debug",
            repo_root / "out" / "build" / "x64-debug",
        ] + release_roots

        candidate_tiers = [
            # Tier 1: Release / single-config builds
            [r / "benchmark" / "Release" for r in release_roots]
            + [r / "benchmark" for r in release_roots],
            # Tier 2: RelWithDebInfo / MinSizeRel
            [r / "benchmark" / "RelWithDebInfo" for r in relwithdebinfo_roots]
            + [r / "benchmark" / "MinSizeRel" for r in release_roots]
            + [repo_root / "cmake-build-relwithdebinfo" / "benchmark"],
            # Tier 3: Debug builds
            [r / "benchmark" / "Debug" for r in debug_roots]
            + [repo_root / "cmake-build-debug" / "benchmark"]
            + [repo_root / "out" / "build" / "x64-Debug" / "benchmark"]
            + [repo_root / "out" / "build" / "x64-debug" / "benchmark"],
        ]

    for tier in candidate_tiers:
        matches = []
        seen = set()
        for bdir in tier:
            resolved = bdir.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            paths = [resolved / fname for fname in target_files]
            if all(p.is_file() for p in paths):
                newest_mtime = max(p.stat().st_mtime for p in paths)
                matches.append((newest_mtime, paths))
        if matches:
            matches.sort(key=lambda item: item[0], reverse=True)
            return matches[0][1]

    return None


parser = argparse.ArgumentParser(description="Run RDL vs Pinocchio timing benchmarks.")
parser.add_argument(
    "--build-dir",
    default=os.environ.get("BENCHMARK_BUILD_DIR"),
    help="Optional path to CMake build directory (or benchmark binary directory).",
)
args = parser.parse_args()

script_dir = Path(__file__).resolve().parent
repo_root = script_dir.parent
models_base_dir = repo_root / "models"

test_cases = [
    {"model": models_base_dir / "ur10e.urdf", "floating": 0},
    {"model": models_base_dir / "franka-fr3.urdf", "floating": 0},
    {"model": models_base_dir / "unitree-go2.urdf", "floating": 1},
    {"model": models_base_dir / "spot.urdf", "floating": 1},
    {"model": models_base_dir / "atlas.urdf", "floating": 1},
    {"model": models_base_dir / "HumanURDFmodel.urdf", "floating": 1},
    {"model": models_base_dir / "unitree-h1-2.urdf", "floating": 1},
]

found = find_binaries(repo_root, ["benchmark_rdl", "benchmark_pinocchio"], args.build_dir)
if not found:
    print(
        "[Error] Binaries 'benchmark_rdl' / 'benchmark_pinocchio' not found. "
        "Please compile first or specify --build-dir."
    )
    sys.exit(1)

rdl_bin, pin_bin = found
print(f"[Info] Using RDL binary: {rdl_bin}")
print(f"[Info] Using Pinocchio binary: {pin_bin}")

results = []

for case in test_cases:
    model_file = case["model"]
    floating_base = case["floating"]

    if not model_file.exists():
        print(f"[Warning] Model file {model_file} not found, skipping...")
        continue

    print(f"--> Testing model: {model_file.name} (Floating Base: {floating_base})")

    def run_binary(bin_path, name):
        cmd = [str(bin_path), str(model_file), str(floating_base)]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if res.returncode != 0:
                print(f"[Error] {name} failed for {model_file.name}:\n{res.stderr}")
                return None
            return res.stdout + res.stderr
        except Exception as e:
            print(f"[Error] Exception running {name}: {e}")
            return None

    pin_out = run_binary(pin_bin, "Pinocchio")
    rdl_out = run_binary(rdl_bin, "RDL")

    if not rdl_out or not pin_out:
        continue

    dof_match = re.search(r'(?:Total Joints \(nv\)|DOF \(nv\)):\s*(\d+)', rdl_out, re.IGNORECASE)
    dof_val = dof_match.group(1) if dof_match else "0"
    base_name = model_file.stem
    model_label = f"{base_name}({dof_val}dof)"

    def extract_val(output, framework, key):
        pattern = rf'-->\s*{framework}\s*{key}:\s*([eE\+\-\.\d]+)\s*us'
        match = re.search(pattern, output, re.IGNORECASE)
        return float(match.group(1)) if match else 0.0

    data = {
        "Model": base_name,
        "DOF": dof_val,
        "ModelLabel": model_label,
        # FK
        "RDL_FK": extract_val(rdl_out, "RDL", "FK Median Time"),
        "RDL_FK_P99": extract_val(rdl_out, "RDL", "FK P99 Time"),
        "Pin_FK": extract_val(pin_out, "Pinocchio", "FK Median Time"),
        "Pin_FK_P99": extract_val(pin_out, "Pinocchio", "FK P99 Time"),
        # Total Times
        "RDL_CRBA_Total": extract_val(rdl_out, "RDL", "CRBA Total Time"),
        "RDL_CRBA_Total_P99": extract_val(rdl_out, "RDL", "CRBA Total P99"),
        "Pin_CRBA_Total": extract_val(pin_out, "Pinocchio", "CRBA Total Time"),
        "Pin_CRBA_Total_P99": extract_val(pin_out, "Pinocchio", "CRBA Total P99"),
        "RDL_RNEA_Total": extract_val(rdl_out, "RDL", "RNEA Total Time"),
        "RDL_RNEA_Total_P99": extract_val(rdl_out, "RDL", "RNEA Total P99"),
        "Pin_RNEA_Total": extract_val(pin_out, "Pinocchio", "RNEA Total Time"),
        "Pin_RNEA_Total_P99": extract_val(pin_out, "Pinocchio", "RNEA Total P99"),
        "RDL_ABA_Total": extract_val(rdl_out, "RDL", "ABA Total Time"),
        "RDL_ABA_Total_P99": extract_val(rdl_out, "RDL", "ABA Total P99"),
        "Pin_ABA_Total": extract_val(pin_out, "Pinocchio", "ABA Total Time"),
        "Pin_ABA_Total_P99": extract_val(pin_out, "Pinocchio", "ABA Total P99"),
        # Pure Times
        "RDL_CRBA_Pure": extract_val(rdl_out, "RDL", "CRBA Pure Time"),
        "RDL_CRBA_Pure_P99": extract_val(rdl_out, "RDL", "CRBA Pure P99"),
        "Pin_CRBA_Pure": extract_val(pin_out, "Pinocchio", "CRBA Pure Time"),
        "Pin_CRBA_Pure_P99": extract_val(pin_out, "Pinocchio", "CRBA Pure P99"),
        "RDL_RNEA_Pure": extract_val(rdl_out, "RDL", "RNEA Pure Time"),
        "RDL_RNEA_Pure_P99": extract_val(rdl_out, "RDL", "RNEA Pure P99"),
        "Pin_RNEA_Pure": extract_val(pin_out, "Pinocchio", "RNEA Pure Time"),
        "Pin_RNEA_Pure_P99": extract_val(pin_out, "Pinocchio", "RNEA Pure P99"),
        "RDL_ABA_Pure": extract_val(rdl_out, "RDL", "ABA Pure Time"),
        "RDL_ABA_Pure_P99": extract_val(rdl_out, "RDL", "ABA Pure P99"),
        "Pin_ABA_Pure": extract_val(pin_out, "Pinocchio", "ABA Pure Time"),
        "Pin_ABA_Pure_P99": extract_val(pin_out, "Pinocchio", "ABA Pure P99"),
    }

    results.append(data)
    print(f"  [{model_label}] FK P50 -> RDL: {data['RDL_FK']:.2f}us | Pin: {data['Pin_FK']:.2f}us")

if results:
    csv_filename = script_dir / "time_benchmark_results.csv"
    with open(csv_filename, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = list(results[0].keys())
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Completed] Benchmarks finished. Data saved to {csv_filename}")
else:
    print("[Error] No benchmark results collected.")