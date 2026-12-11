"""Lazy Julia bridge; portable first-use setup with an optional isolated process."""
import os
from pathlib import Path
import sys
from threading import RLock

LOCK = RLock()
_bridge = None
_pid = None


def backend():
    global _bridge, _pid
    if _bridge is not None:
        if _pid != os.getpid():
            raise RuntimeError("Julia was inherited through fork; use spawn workers")
        return _bridge
    with LOCK:
        if _bridge is None:
            from .runtime import prepare_runtime
            runtime = prepare_runtime()
            if runtime.backend == 'process':
                from .process_backend import ProcessBridge
                _bridge = ProcessBridge(runtime)
            else:
                if 'juliacall' in sys.modules:
                    old = sys.modules['juliacall'].CONFIG.get('project')
                    if old is None or Path(old).resolve() != Path(runtime.project).resolve():
                        raise RuntimeError('JuliaCall is already using another project; start a fresh Python process or configure the process backend')
                env = runtime.environment()
                for key in ('JULIA_PROJECT', 'JULIA_DEPOT_PATH', 'JULIA_NUM_THREADS',
                            'JULIA_PKG_PRECOMPILE_AUTO', 'JULIA_CONDAPKG_BACKEND', 'JULIA_PYTHONCALL_EXE'):
                    os.environ[key] = env[key]
                os.environ['PYTHON_JULIACALL_PROJECT'] = runtime.project
                os.environ['PYTHON_JULIACALL_EXE'] = runtime.executable
                from juliacall import Main as jl
                jl.include(str(Path(runtime.project) / 'Bridge.jl'))
                _bridge = jl.GeoPVITomo3D
            _pid = os.getpid()
    return _bridge
