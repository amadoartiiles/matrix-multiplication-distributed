"""Create the folder that is copied to C:\\mm4 on every machine of the two-node experiment.

The folder holds build/distributed.exe, the MinGW runtime DLLs it needs (found recursively
with objdump in the directory of gcc; msmpi.dll comes from the MS-MPI runtime installed on
each machine) and scripts/{setup,cleanup}_node.ps1. mpiexec -hosts needs the executable at the same
path on every host, so the same folder is also installed on this machine.

    python scripts/make_node_bundle.py [--out C:/mm4]
"""
import argparse
import os
import re
import shutil
import subprocess


def dll_names(path):
    out = subprocess.run(["objdump", "-p", path], capture_output=True, text=True,
                         check=True).stdout
    return re.findall(r"DLL Name: (\S+)", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="C:/mm4")
    parser.add_argument("--exe", default="build/distributed.exe")
    args = parser.parse_args()
    gcc_dir = os.path.dirname(shutil.which("gcc"))
    os.makedirs(args.out, exist_ok=True)
    shutil.copy2(args.exe, args.out)
    for script in ("scripts/setup_node.ps1", "scripts/cleanup_node.ps1"):
        shutil.copy2(script, args.out)
    todo, seen = [args.exe], set()
    while todo:
        for name in dll_names(todo.pop()):
            src = os.path.join(gcc_dir, name)
            if name.lower() in seen or not os.path.exists(src):
                continue  # system DLL, UCRT or msmpi.dll
            seen.add(name.lower())
            shutil.copy2(src, args.out)
            todo.append(src)
    print(f"{args.out}: {os.path.basename(args.exe)} + {sorted(seen)} + setup_node.ps1, cleanup_node.ps1")


if __name__ == "__main__":
    main()
