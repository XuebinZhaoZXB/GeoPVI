# Installation details

## Full GeoPVI setup

With Python >= 3.11 (3.12 recommended), run from the GeoPVI repository root:

```bash
sh setup.sh install
```

This installs `requirements.txt`, builds the existing 2D solvers, installs
GeoPVI, and runs `python -m geopvi.forward.tomo3d.install --backend process`.
The requirements include the Python bridge; the final command finds/downloads
Julia and prepares its packages. First setup needs internet access for missing
files and can take several minutes or longer. You do not need to repeat it
before each inversion. The 2D builds require C/Fortran build tools; they are
not required by tomo3d itself. A failed 2D build is reported with a nonzero
exit status after the script attempts the remaining installation steps.

`sh setup.sh` without `install` installs the Python requirements and builds the
2D solvers, but does not install GeoPVI or prepare Julia. For only tomo3d, use
the selective installation below; inversion also needs GeoPVI's SciPy dependency.

## Optional Python dependencies

Ordinary GeoPVI users can install from the repository root with
`python -m pip install -e .`, after preparing GeoPVI's general dependencies.
That command includes tomo3d source files but does not request its optional
Python dependencies or install a Julia runtime. Nothing in a basic GeoPVI import
starts the tomo3d solver.

For a selective installation, choose an extra from the same repository root:

```bash
# Numerical modelling and gradients:
python -m pip install -e ".[tomo3d]"

# Or, numerical modelling plus the PyTorch Posterior interface:
python -m pip install -e ".[tomo3d-inversion]"
```

`.` means the current project; the bracketed name selects a group in
`setup.py`'s `extras_require`. `tomo3d` requests NumPy, JuliaCall, JuliaPkg and
filelock. `tomo3d-inversion` also requests PyTorch. These dependencies are not
added to the base installation. Existing dependencies that satisfy the requested
versions can be reused by pip.

`python -m pip` runs pip with that Python interpreter. `pip install` is equivalent
when pip and Python belong to the same environment. `-e` is an editable install:
Python source edits take effect in new sessions without reinstalling. Omit it
for a regular install. Changes to dependency requirements still require updating
the environment.

This module has no Cython extension, so `build_ext --inplace` is not needed.
Other GeoPVI forward modules keep their own build requirements.

## Julia setup and first-call startup

The pip commands above do not run the wrapper's Julia preparation. After the
Python installation, you can prepare the runtime explicitly:

```bash
python -m geopvi.forward.tomo3d.install
```

This executes the installed Python setup module. It finds a compatible Julia
executable or downloads one, copies the bundled Julia project to a writable
cache, installs missing Julia dependencies and loads EikonalSolvers, then saves
configuration for this Python environment. Downloads and preparation can take
several minutes or longer.

If you skip this optional command, the first numerical solver call prepares the
runtime automatically. Importing the module does none of this. Setup is guarded
by a file lock so simultaneous workers do not install into the same cache
concurrently. A changed bundled Julia project uses a separate cached project.

Installed files persist between sessions. Each new Python process must still
start Julia and load the solver; its first numerical call may also JIT-compile
methods. The setup command does not precompile every numerical operation.
Repeated solver calls in the same process reuse its initialized backend.

This is not a command to run before each calculation, and there is no shell
script to source. Run the Python interpreter in which GeoPVI is installed.
If you intend to work offline, prepare the runtime and exercise the operations
you will use beforehand. Removing cached dependencies or updating the bundled
Julia project may require additional preparation.

## Choose a backend

The default `embedded` backend uses JuliaCall in the Python process. This avoids
pipe transfers but requires compatible Python/Julia native libraries. If another
package has already initialized JuliaCall with a different project, use a fresh
Python session or the isolated backend.

```bash
python -m geopvi.forward.tomo3d.install --backend process
```

The `process` backend runs Julia independently. It starts on the first calculation
and stays alive for later calls. Numeric arrays travel through local binary pipes;
there is no network service or repeated text-file conversion. The Python methods
and outputs are the same for both backends. Large velocity and gradient arrays
incur additional copying and communication costs. Benchmark your model before
choosing worker counts.

Both backends run Julia serially. Python's model/source worker pool supplies
parallelism. Each Python worker has its own backend, and closing the pool releases
the workers. The main Python process keeps its backend for reuse until exit.

## Choose installation locations

The cache follows the platform's usual user-cache location. To reuse an installed
Julia or put new files on another disk:

```bash
python -m geopvi.forward.tomo3d.install \
    --julia /path/to/julia \
    --cache-dir /path/to/cache \
    --backend process
```

`--depot /path/to/existing/julia/depot` optionally reuses Julia packages already
downloaded. The configuration is saved under the Python environment's
`share/geopvi` directory, or a per-environment user location if it is read-only.
Restart Python after changing a backend that is already loaded.

These are optional deployment choices. No cluster path, environment name,
`LD_PRELOAD` setting or shell script is built into the package. The default
installer needs internet access only when the runtime or dependencies are missing.
If Julia dependency setup fails, the exception names the saved `install.log`.

## Versions and tested platforms

- Python >= 3.11, required by the pinned JuliaPkg 0.1.28. JuliaCall 0.9.37
  itself requires >= 3.10; the combined dependency requirements determine the
  minimum for tomo3d and the full setup script.
- NumPy >= 1.26. The tested NumPy 2.3.2 itself requires Python >= 3.11.
- Julia 1.10.3 or later in the 1.10 series. The bundled manifest fixes package versions.
- PyTorch >= 2.0 for `Posterior`; the tested build is 2.14.1+cpu.

Tests use Linux, Python 3.12.13 and Julia 1.10.14. The isolated backend has been
run with Julia-related environment variables, PYTHONPATH and LD_PRELOAD removed.
Its warm calls reuse the same Julia process, and its serial and parallel
posterior results have been checked against finite differences and the earlier API.

The test host needs a native-library preload for embedded Julia; this workaround
exists only in the test fixture. The package does not apply it to other users.
Windows/macOS execution and a completely fresh network download have not been
validated here. Existing Julia binaries and downloaded dependencies were reused
for the installation tests.
