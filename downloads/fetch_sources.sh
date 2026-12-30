#!/bin/bash
# bash downloads/fetch_sources.sh OUT        a repeated call resumes
set -euo pipefail
out=$(mkdir -p "$1" && cd "$1" && pwd)
cd "$(dirname "$0")/.."

for source in h01 microns hemibrain j0126 liconn; do
    for split in train val; do python -m downloads.fetch box $source $split "$out"; done
done

mkdir -p "$out/cremi"
for s in A B C; do curl -fL -C - -o "$out/cremi/sample_$s.hdf" https://cremi.org/static/data/sample_${s}_20160501.hdf; done
(cd "$out/cremi" && sha256sum -c) <<END
4c563d1b78acb2bcfb3ea958b6fe1533422f7f4a19f3e05b600bfa11430b510d  sample_A.hdf
887e85521e00deead18c94a21ad71f278d88a5214c7edeed943130a1f4bb48b8  sample_B.hdf
2874496f224d222ebc29d0e4753e8c458093e1d37bc53acd1b69b19ed1ae7052  sample_C.hdf
END
python -m downloads.fetch check "$out"
