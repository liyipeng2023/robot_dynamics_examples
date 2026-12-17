import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path


def find_binary(repo_root, binary_name, custom_build_dir=None):
    """Locate a compiled benchmark binary across Windows, Linux, and macOS build layouts."""
    exe_ext = ".exe" if os.name == "nt" else ""
    target_file = f"{binary_name}{exe_ext}"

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
            [r / "benchmark" / "Release" for r in release_roots]
            + [r / "benchmark" for r in release_roots],
            [r / "benchmark" / "RelWithDebInfo" for r in relwithdebinfo_roots]
            + [r / "benchmark" / "MinSizeRel" for r in release_roots]
            + [repo_root / "cmake-build-relwithdebinfo" / "benchmark"],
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
            candidate = resolved / target_file
            if candidate.is_file():
                matches.append((candidate.stat().st_mtime, candidate))
        if matches:
            matches.sort(key=lambda item: item[0], reverse=True)
            return matches[0][1]

    return None


parser = argparse.ArgumentParser(description="Run URDF vs MJCF (XML) comparison benchmarks.")
parser.add_argument(
    "models",
    nargs="*",
    help="Optional model names to test (e.g. ur10e atlas-v4).",
)
parser.add_argument(
    "--build-dir",
    default=os.environ.get("BENCHMARK_BUILD_DIR"),
    help="Optional path to CMake build directory (or benchmark binary directory).",
)
args = parser.parse_args()

script_dir = Path(__file__).resolve().parent
repo_root = script_dir.parent
models_base_dir = repo_root / "models"

# 默认测试模型列表（自动匹配同名的 .urdf 和 .xml 文件）
default_test_cases = [
    # {"model": "ur10e", "floating": 0},
    {"model": "franka-fr3", "floating": 0},
    {"model": "unitree-go2", "floating": 1},
    {"model": "spot", "floating": 1},
    {"model": "atlas-v4", "floating": 1},
    {"model": "unitree-h1-2", "floating": 1},
]

# 支持通过命令行指定特定模型名称，例如: python3 run_compare_urdf_mcjf.py ur10e atlas-v4
if args.models:
    specified_names = [Path(arg).stem for arg in args.models]
    floating_lookup = {c["model"]: c["floating"] for c in default_test_cases}
    test_cases = [
        {"model": name, "floating": floating_lookup.get(name, 1)}
        for name in specified_names
    ]
else:
    test_cases = default_test_cases

binary_path = find_binary(repo_root, "compare_urdf_mjcf_rdl", args.build_dir)
if not binary_path:
    print(
        "[Error] Binary 'compare_urdf_mjcf_rdl' not found. "
        "Please compile your C++ program first or specify --build-dir."
    )
    sys.exit(1)

print(f"[Info] Using binary: {binary_path}")
results = []

for case in test_cases:
    model_name = case["model"]
    floating_base = case["floating"]

    urdf_file = models_base_dir / f"{model_name}.urdf"
    xml_file = models_base_dir / f"{model_name}.xml"

    if not urdf_file.is_file() or not xml_file.is_file():
        print(f"[Warning] Model files for '{model_name}' (.urdf or .xml) not found in {models_base_dir}, skipping...")
        continue

    # 传入不含后缀的模型路径前缀（或模型名称），由 C++ 程序自动拼接 .urdf 和 .xml
    model_prefix = str(models_base_dir / model_name)
    print(f"--> Testing model: {model_name} (Floating Base: {floating_base})")
    cmd = [str(binary_path), model_prefix, str(floating_base)]

    try:
        # 执行 C++ 测试程序并捕获输出
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        output = res.stdout + res.stderr

        # 检查是否运行成功
        if res.returncode != 0:
            err_detail = output.strip() or f"exit code {res.returncode}"
            print(f"[Error] Test failed for {model_name}: {err_detail}")
            continue

        # 提取自由度 nv (DOF)
        dof_match = re.search(r'(?:Total Joints \(nv\)|DOF \(nv\)|nv):\s*(\d+)', output, re.IGNORECASE)
        dof_val = dof_match.group(1) if dof_match else "0"

        # 构造带 dof 的标签，如 atlas(36dof)
        model_label = f"{model_name}({dof_val}dof)"

        # 使用正则表达式提取各项算法的最大误差
        crba_errs = re.findall(r'\[CRBA \(M matrix\)\] Max error:\s*([eE\+\-\.\d]+)', output)
        rnea_errs = re.findall(r'\[RNEA \(tau\)\] Max error:\s*([eE\+\-\.\d]+)', output)
        aba_errs = re.findall(r'\[ABA \(ddq\)\] Max error:\s*([eE\+\-\.\d]+)', output)

        # 取多轮迭代中的最大误差作为指标
        def get_max_err(err_list):
            return max([float(e) for e in err_list]) if err_list else 0.0

        max_crba = get_max_err(crba_errs)
        max_rnea = get_max_err(rnea_errs)
        max_aba = get_max_err(aba_errs)

        results.append({
            "Model": model_name,
            "DOF": dof_val,
            "ModelLabel": model_label,
            "FloatingBase": floating_base,
            "CRBA_Max_Error": max_crba,
            "RNEA_Max_Error": max_rnea,
            "ABA_Max_Error": max_aba,
        })
        print(f"    [Success] [{model_label}] CRBA: {max_crba:.2e} | RNEA: {max_rnea:.2e} | ABA: {max_aba:.2e}")

    except subprocess.TimeoutExpired:
        print(f"[Error] Test timeout for {model_name}")
    except Exception as e:
        print(f"[Error] Exception occurred while running {model_name}: {e}")

# 终端打印汇总报表
if results:
    header = f"{'ModelLabel':<24} | {'Floating':<8} | {'CRBA Max Err':<14} | {'RNEA Max Err':<14} | {'ABA Max Err':<14}"
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for r in results:
        print(
            f"{r['ModelLabel']:<24} | {r['FloatingBase']:<8} | "
            f"{r['CRBA_Max_Error']:<14.3e} | {r['RNEA_Max_Error']:<14.3e} | {r['ABA_Max_Error']:<14.3e}"
        )
    print(sep)

# 将结果保存为 CSV 文件
if results:
    csv_filename = script_dir / "urdf_xml_compare_results.csv"
    with open(csv_filename, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["Model", "DOF", "ModelLabel", "FloatingBase", "CRBA_Max_Error", "RNEA_Max_Error", "ABA_Max_Error"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Completed] URDF vs XML precision tests finished. Data recorded to {csv_filename}")
else:
    print("\n[Error] No URDF vs XML comparison results collected.")
