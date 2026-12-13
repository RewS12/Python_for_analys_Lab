"""Задание 8. Запуск Modin в отдельном процессе для измерения выгрузки."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ["MODIN_ENGINE"] = "dask"
os.environ["MODIN_NPARTITIONS"] = "50"

import dask
from distributed import Client, LocalCluster, wait


def spill_bytes(dask_worker):
    return int(dask_worker.data.spilled_total.disk)


def run(path):
    import modin.pandas as mpd
    from modin.distributed.dataframe.pandas import unwrap_partitions

    settings = {"distributed.worker.memory.target": 0.15, "distributed.worker.memory.spill": 0.75}
    with dask.config.set(settings), LocalCluster(n_workers=1, threads_per_worker=2,
            memory_limit="900MiB", dashboard_address=None) as cluster, Client(cluster) as client:
        start = perf_counter()
        small = mpd.read_parquet(path, columns=["region","units","amount"], dtype_backend="pyarrow")
        grouped = small[small.units >= 3].groupby("region").amount.agg(["sum","mean","count"])
        answer = grouped._to_pandas().sort_index()
        elapsed = perf_counter() - start
        wide = mpd.read_parquet(path, dtype_backend="pyarrow")
        partitions = [block for row in unwrap_partitions(wide) for block in row]
        wait(partitions)
        sizes = client.gather([client.submit(lambda x: int(x.memory_usage(index=False, deep=True).sum()), part)
                               for part in partitions])
        spill = sum(client.run(spill_bytes).values())
        assert sum(sizes) > 900 * 1024**2 and spill > 0
        return dict(seconds=elapsed, totals=answer.to_dict(), table_bytes=sum(sizes),
                    worker_limit_bytes=900 * 1024**2, spilled_bytes=spill)


if __name__ == "__main__":
    report = run(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2), encoding="utf-8")

