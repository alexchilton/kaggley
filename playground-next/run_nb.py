"""Execute a generated notebook locally, in place, with PG_DATA / PG_OUT set.

    python run_nb.py <notebook.ipynb> <data_dir> <out_dir>

Writes the executed notebook back (outputs included) and prints the wall time. Exit code 1 on any cell error;
the executed-so-far notebook is still written, so the traceback is in it.
"""
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


def run(nb_path, data_dir, out_dir, timeout=None):
    nb_path, out_dir = Path(nb_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PG_DATA"] = str(Path(data_dir).resolve())
    os.environ["PG_OUT"] = str(out_dir.resolve())
    nb = nbformat.read(nb_path, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(out_dir)}})
    t0 = time.time()
    ok = True
    try:
        client.execute()
    except CellExecutionError as e:
        ok = False
        print(str(e)[-4000:], file=sys.stderr)
    finally:
        nbformat.write(nb, nb_path)
    wall = time.time() - t0
    print(f"{'OK' if ok else 'FAILED'} {nb_path} in {wall / 60:.1f} min", flush=True)
    return ok, wall


if __name__ == "__main__":
    ok, _ = run(*sys.argv[1:4])
    sys.exit(0 if ok else 1)
