"""Find Julia and prepare a writable, versioned project on first use.

No cluster paths or shell activation are required. Installation configuration is
optional and belongs to the Python environment, not the GeoPVI source tree.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def _user_cache():
    if sys.platform == 'win32':
        base = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local'))
    elif sys.platform == 'darwin':
        base = Path.home() / 'Library' / 'Caches'
    else:
        base = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
    return base / 'geopvi' / 'tomo3d'


def _config_paths():
    # Prefer configuration written with a writable Python environment. For a
    # shared/read-only interpreter, keep a per-environment user configuration.
    key = hashlib.sha256(str(Path(sys.prefix).resolve()).encode()).hexdigest()[:16]
    return (Path(sys.prefix) / 'share' / 'geopvi' / 'tomo3d.json',
            _user_cache() / ('environment-' + key + '.json'))


def _settings():
    for path in reversed(_config_paths()):
        if path.exists():
            return json.loads(path.read_text(encoding='utf8'))
    return {}


@dataclass(frozen=True)
class Runtime:
    executable: str
    project: str
    depot: str
    backend: str

    def environment(self):
        env = os.environ.copy()
        env.update(JULIA_PROJECT=self.project, JULIA_DEPOT_PATH=self.depot,
                   JULIA_NUM_THREADS='1', JULIA_PKG_PRECOMPILE_AUTO='0',
                   JULIA_CONDAPKG_BACKEND='Null', JULIA_PYTHONCALL_EXE=sys.executable,
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        return env


def prepare_runtime(settings=None):
    """Provision once under a file lock; subsequent processes reuse the project."""
    settings = _settings() if settings is None else dict(settings)
    mode = settings.get('backend', 'embedded')
    if mode not in ('embedded', 'process'):
        raise ValueError("backend must be 'embedded' or 'process'")
    # Compatibility with the earlier explicit setup; new installations do not
    # need these variables. Do not override a saved environment configuration.
    if not settings and os.environ.get('PYTHON_JULIACALL_EXE') and os.environ.get('PYTHON_JULIACALL_PROJECT'):
        project = Path(os.environ['PYTHON_JULIACALL_PROJECT']).resolve()
        expected = (Path(__file__).resolve().parents[1] / 'julia').resolve()
        if project != expected:
            raise RuntimeError("JuliaCall points to another project; configure the tomo3d runtime before use")
        return Runtime(os.environ['PYTHON_JULIACALL_EXE'], str(project),
                       os.environ.get('JULIA_DEPOT_PATH', str(Path.home()/'.julia')), mode)
    from filelock import FileLock
    from juliapkg.compat import Compat
    from juliapkg.find_julia import find_julia, julia_version
    root = Path(settings.get('cache_dir', _user_cache())).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root/'install.lock'), timeout=1800):
        # Stay on the tested Julia minor series; do not silently select a new
        # minor runtime for a manifest created with Julia 1.10.
        compat = Compat.parse('~1.10.3')
        exe = settings.get('julia')
        if exe:
            exe = shutil.which(exe) or str(Path(exe).expanduser().resolve())
            version = julia_version(exe)
        else:
            exe, version = find_julia(compat=compat, prefix=str(root/'runtime'), install=True)
        if version is None or version not in compat:
            raise RuntimeError(f"Julia 1.10.3 or later in the 1.10 series is required; got {version}")
        source = (Path(__file__).resolve().parents[1] / 'julia')
        digest = hashlib.sha256()
        for path in sorted(p for p in source.rglob('*') if p.is_file()):
            digest.update(path.relative_to(source).as_posix().encode())
            digest.update(path.read_bytes())
        project = root / 'projects' / digest.hexdigest()[:20]
        if not project.exists():
            temporary = project.with_name(project.name+'.tmp')
            if temporary.exists():
                shutil.rmtree(temporary)
            shutil.copytree(source, temporary)
            temporary.rename(project)
        depot = str(Path(settings.get('depot', root/'depot')).expanduser().resolve())
        runtime = Runtime(str(exe), str(project), depot, mode)
        stamp = project / ('ready-'+hashlib.sha256((str(exe)+str(version)+depot).encode()).hexdigest()[:16])
        if not stamp.exists():
            command = [str(exe), '--startup-file=no', '--project='+str(project), '-e',
                       'using Pkg; Pkg.instantiate(); using EikonalSolvers']
            log = root/'install.log'
            with log.open('w', encoding='utf8') as output:
                result = subprocess.run(command, env=runtime.environment(), stdout=output, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Julia dependency preparation failed; see {log}")
            stamp.write_text(str(version)+'\n', encoding='utf8')
        return runtime


def configure_runtime(*, julia=None, cache_dir=None, depot=None, backend='embedded'):
    """One-time optional setup for an existing Julia, custom disk or isolated backend.

    Prepares dependencies now, then saves paths for this Python environment.
    Call before the first solver use; changing an already loaded Julia requires
    a fresh Python process. The default first-use setup needs no configuration.
    """
    if 'juliacall' in sys.modules:
        raise RuntimeError("configure before JuliaCall is loaded, then restart Python after a change")
    from . import backend as backend_module
    if backend_module._bridge is not None:
        raise RuntimeError("configure before the first solver call")
    settings = _settings()
    settings['backend'] = backend
    if julia is not None:
        settings['julia'] = str(julia)
    for name, value in (('cache_dir', cache_dir), ('depot', depot)):
        if value is not None:
            settings[name] = str(Path(value).expanduser().resolve())
    runtime = prepare_runtime(settings)
    settings.update(julia=runtime.executable, depot=runtime.depot)
    # Save the resolved root even when the user accepted the platform default.
    settings.setdefault('cache_dir', str(_user_cache().resolve()))
    candidates = _config_paths()
    existing_user = candidates[1].exists()
    for path in (candidates[1],) if existing_user else candidates:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp-'+str(os.getpid()))
            tmp.write_text(json.dumps(settings, indent=2)+'\n', encoding='utf8')
            tmp.replace(path)
            return runtime
        except PermissionError:
            continue
    raise PermissionError("cannot save tomo3d runtime configuration for this Python environment")
