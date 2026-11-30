"""
Extract a small sample of real fault recordings from the RTE database
(DATA_S.npz, 2 GB, https://dfrdb.rte-france.com/, licence ODbL) without
loading the whole 3 GB array into memory.

DATA_S has shape (12053, 6, 21000): 12053 recorded faults on the French
90 kV transmission grid, signals v1, v2, v3, i1, i2, i3, 21000 samples each
at 6400 Hz (3.28 s), int16, voltage step 18.310 V.

The records are stored one after another, so this script reads the array
header and then only the first N_READ records, and keeps every STEP-th one.

Usage (from the ISIE2027 folder, in a VS Code terminal):
    python tools/extract_rte.py "C:\\path\\to\\DATA_S.npz"
Writes data/rte_sample.npz (about 7.5 MB): array v (records x 3 phases x
21000 samples, int16) and the record numbers.
"""
import os
import sys
import zipfile

import numpy as np
from numpy.lib import format as npf

N_READ = 300      # records read from the start of the file
STEP = 10         # keep every STEP-th record -> 30 records

src = sys.argv[1]
with zipfile.ZipFile(src) as z:
    name = next(n for n in z.namelist() if n.startswith("DATA_S"))
    with z.open(name) as fh:
        version = npf.read_magic(fh)
        read_header = npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0
        shape, fortran, dtype = read_header(fh)
        print("array", shape, dtype, "fortran order" if fortran else "C order")
        assert not fortran and len(shape) == 3
        per_record = int(np.prod(shape[1:])) * dtype.itemsize
        keep, ids = [], []
        for i in range(min(N_READ, shape[0])):
            buf = fh.read(per_record)
            if i % STEP == 0:
                rec = np.frombuffer(buf, dtype=dtype).reshape(shape[1:])
                keep.append(rec[:3].copy())           # voltages v1, v2, v3
                ids.append(i)
os.makedirs("data", exist_ok=True)
np.savez_compressed("data/rte_sample.npz", v=np.stack(keep), ids=np.array(ids))
print(f"wrote data/rte_sample.npz: {len(keep)} records, "
      f"{os.path.getsize('data/rte_sample.npz') / 1e6:.1f} MB")
