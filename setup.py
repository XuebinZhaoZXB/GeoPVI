from pathlib import Path
from setuptools import setup, find_packages, find_namespace_packages

# forward is an existing namespace directory (no __init__.py). Include the
# optional tomo3d package and its pinned Julia sources in wheels as well.
_tomo3d = Path(__file__).parent / 'geopvi' / 'forward' / 'tomo3d'
_tomo3d_data = [str(p.relative_to(_tomo3d)) for folder in ('julia', 'docs')
               for p in (_tomo3d / folder).rglob('*')
               if p.is_file() and '__pycache__' not in p.parts]

# Setting up
setup(
      name = 'geopvi',
      version = '1.0.0',
      author = 'Xuebin Zhao',
      author_email = '<xuebin.zhao@ed.ac.uk>',
      description = 'Geophysical inversion using parametric variational inference',
      packages = sorted(set(find_packages()) | set(find_namespace_packages(
          include=['geopvi.forward', 'geopvi.forward.tomo3d',
                   'geopvi.forward.tomo3d._internal']))),
      package_data = {'geopvi.forward.tomo3d': _tomo3d_data + ['README.md']},
      extras_require = {'tomo3d': ['numpy>=1.26', 'juliacall==0.9.37',
                                  'juliapkg==0.1.28', 'filelock>=3.16,<5'],
                        'tomo3d-inversion': ['numpy>=1.26', 'juliacall==0.9.37',
                                            'juliapkg==0.1.28', 'filelock>=3.16,<5', 'torch>=2.0']},
      keywords=['variational inference', 'geophysical inversion']
      )
