"""
Rebuild the hosted data archives of the built-in benchmarks.

Each main archive holds ``benchmark.json`` (the benchmark's current config) and ``data/<key>.npz``
(the canonical training arrays); its test archive holds ``data/<key>/test.npz``. They are separate so
that a cached main archive is not downloaded again for the test splits. [UrlSource][SRToolkit.dataset.data_source.UrlSource] reads this layout,
in this release and in SRToolkit 1.6.0, so keep it: the files are served from GitHub master to
every installed version.

What it does, per benchmark:
  1. Clears any stale cache for the benchmark.
  2. Loads every dataset, which downloads the *canonical* data archives once into the cache
     (so the archived arrays are the authoritative, cross-machine-identical bytes, NOT a fresh
     local sample).
  3. Writes ``benchmark.json`` and the cached training data into the main zip, the test splits into
     the test zip.

Usage:
    python scripts/build_archives.py            # writes data/{nguyen-1.0.1,feynman,srsd-1.0.4}.zip and
                                                # data/{nguyen,feynman,srsd}-test.zip
"""

import json
import zipfile

from SRToolkit.dataset import Feynman, Nguyen, SRSD_Feynman, data_cache

# (benchmark class, main archive, test archive) for each benchmark.
TARGETS = [
    (Nguyen, "data/nguyen-1.0.1.zip", "data/nguyen-test.zip"),  # keep nguyen.zip: SRToolkit 2.0 and older download it
    (Feynman, "data/feynman.zip", "data/feynman-test.zip"),
    (SRSD_Feynman, "data/srsd-1.0.4.zip", "data/srsd-test.zip"),  # keep srsd.zip, for the same reason
]


def build(bm_cls, out_path: str, test_path: str) -> None:
    bm = bm_cls()

    # 1. Start from a clean cache so no stale or locally-sampled arrays leak in.
    data_cache.remove(bm.benchmark_name)

    # 2. Warm the cache with the canonical data (one archive download).
    names = bm.list_datasets(verbose=False)
    datasets = [bm.create_dataset(name) for name in names]

    # 3. Write the config and the cached files in the hosted layout.
    with (
        zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf,
        zipfile.ZipFile(test_path, "w", zipfile.ZIP_DEFLATED) as test_zf,
    ):
        zf.writestr("benchmark.json", json.dumps(bm.to_dict(), indent=2))
        for ds in datasets:
            for key, _ in ds._splits():
                archive = test_zf if key == f"{ds.dataset_name}/test" else zf
                archive.write(data_cache.dataset_path(bm.benchmark_name, bm.version, key), f"data/{key}.npz")
    print(f"wrote {out_path} and {test_path} ({len(names)} datasets)")


def main() -> None:
    for target in TARGETS:
        build(*target)


if __name__ == "__main__":
    main()
