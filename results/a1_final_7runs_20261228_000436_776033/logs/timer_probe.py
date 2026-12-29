import dataclasses
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
import run_a1_final_unified as run


work = Path(__file__).parent
source = Path("src/dot/dot_mpi.cpp").read_text(encoding="utf-8")
source = "#include <chrono>\n#include <cstdlib>\n#include <iomanip>\n#include <iostream>\n#include <thread>\n#include <vector>\n" + source
delay = """if (rank == 1 && std::getenv("A1_PROBE_DELAY")) {
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }
    """
source = source.replace("const double init_ms =", delay + "const double init_ms =")
source = source.replace("const double compute_ms =", delay + "const double compute_ms =")
needle = "    const std::uint64_t local_peak"
assert needle in source
source = source.replace(needle, """    std::vector<double> observed(rank == 0 ? 2 * comm_size : 0);
    MPI_Gather(local_times, 2, MPI_DOUBLE, observed.data(), 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        std::cerr << std::setprecision(17);
        for (double elapsed : observed) {
            std::cerr << elapsed << ' ';
        }
        std::cerr << '\\n';
    }

""" + needle)
probe_source, probe_exe = work / "mpi_timer_probe.cpp", work / "mpi_timer_probe.exe"
probe_source.write_text(source, encoding="utf-8")
env = run.runtime_env()
subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3", "-march=native",
                "-DTARGET_MPI", "-Isrc", str(probe_source), "src/dot/main_dot_mpi.cpp",
                "-o", str(probe_exe), "-lmsmpi", "-lpsapi"], env=env, check=True)
case = next(case for case in run.matrix() if case.variant == "mpi")
with (work / "timer-probe.jsonl").open("w", encoding="utf-8") as log:
    for n, p, reps, delayed in ((1_000_000, 1, 10, False), (1_000_000, 2, 10, True),
                              (10_000_000, 16, 1, False), (10_000_000, 4, 1, True),
                              (100_000_000, 16, 1, False)):
        test = dataclasses.replace(case, n=n, threads=p, reps=reps)
        cmd = [run.bench.find_mpiexec(env), "-n", str(p), str(probe_exe), "--variant", "mpi",
               "--n", str(n), "--threads", str(p), "--reps", str(reps), "--verify", "1", "--json"]
        invocation_env = dict(env, A1_PROBE_DELAY="1") if delayed else env
        result = subprocess.run(cmd, env=invocation_env, capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError((cmd, result.returncode, result.stdout, result.stderr))
        payload = run.extended.VALIDATE(test, result.stdout)
        spans = list(map(float, result.stderr.split()))
        init, compute = spans[::2], spans[1::2]
        assert len(init) == len(compute) == p
        assert payload["t_init_ms"] == max(init)
        assert payload["t_compute_ms"] == max(compute) / reps
        assert 0 <= payload["t_comm_ms"] <= compute[0] / reps
        if delayed:
            assert init[1] == max(init) and init[1] > init[0] + 50
            assert compute[1] == max(compute) and compute[1] > compute[0] + 50
        log.write(json.dumps(dict(n=n, p=p, reps=reps, delayed_rank_1=delayed,
                                  init_ms_by_rank=init, full_compute_ms_by_rank=compute,
                                  payload=payload)) + "\n")
        log.flush()
        print(f"PASS N={n}, p={p}, reps={reps}, delayed={delayed}", flush=True)
