import csv
import time
import argparse
from pathlib import Path
from datetime import datetime

import psutil
import pynvml as nv

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()

    if args.interval < 0.5:
        parser.error("Minimum interval is 0.5 seconds")

    output = ROOT / "benchmarks" / (
        "resource_profile_" +
        datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)

    fields = [
        "timestamp", "elapsed_s", "cpu_pct",
        "busiest_core_pct", "ram_used_gib",
        "ram_available_gib", "gpu_pct",
        "gpu_memory_pct", "vram_used_mib",
        "vram_free_mib", "decoder_pct",
        "gpu_temp_c", "gpu_power_w"
    ]

    start = time.monotonic()
    psutil.cpu_percent(percpu=True)

    print("Resource profiler running.")
    print("Output:", output)
    print("Press Ctrl+C to stop monitoring.")

    try:
        with output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()

            while True:
                cores = psutil.cpu_percent(
                    interval=args.interval, percpu=True
                )
                ram = psutil.virtual_memory()
                mem = nv.nvmlDeviceGetMemoryInfo(gpu)
                util = nv.nvmlDeviceGetUtilizationRates(gpu)

                try:
                    decoder = nv.nvmlDeviceGetDecoderUtilization(gpu)[0]
                except nv.NVMLError:
                    decoder = None

                try:
                    power = nv.nvmlDeviceGetPowerUsage(gpu) / 1000
                except nv.NVMLError:
                    power = None

                row = {
                    "timestamp": datetime.now().isoformat(),
                    "elapsed_s": round(time.monotonic()-start, 2),
                    "cpu_pct": round(sum(cores)/len(cores), 1),
                    "busiest_core_pct": max(cores),
                    "ram_used_gib": round(ram.used/2**30, 2),
                    "ram_available_gib": round(ram.available/2**30, 2),
                    "gpu_pct": util.gpu,
                    "gpu_memory_pct": util.memory,
                    "vram_used_mib": round(mem.used/2**20),
                    "vram_free_mib": round(mem.free/2**20),
                    "decoder_pct": decoder,
                    "gpu_temp_c": nv.nvmlDeviceGetTemperature(
                        gpu, nv.NVML_TEMPERATURE_GPU
                    ),
                    "gpu_power_w": power
                }

                writer.writerow(row)
                f.flush()

                print(
                    f"CPU {row['cpu_pct']:5.1f}% | "
                    f"GPU {util.gpu:3}% | "
                    f"NVDEC {decoder}% | "
                    f"VRAM {row['vram_used_mib']} MiB | "
                    f"RAM {row['ram_used_gib']} GiB"
                )

    except KeyboardInterrupt:
        print("\nMonitoring completed.")
        print(output)
    finally:
        nv.nvmlShutdown()

if __name__ == "__main__":
    main()
