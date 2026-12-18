"""Run the fixed64 benchmark (pass --help for flags)."""
import subprocess, sys
from pathlib import Path
if __name__ == "__main__":
    if any(x=="--workload" or x.startswith("--workload=") for x in sys.argv[1:]):
        raise SystemExit("This entry point sets its own workload")
    raise SystemExit(subprocess.call([sys.executable,"-B",str(Path(__file__).with_name("bench_vllm.py")),
                                      "--workload","fixed64",*sys.argv[1:]]))
