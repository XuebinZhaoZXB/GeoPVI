"""Optional one-time setup: python -m geopvi.forward.tomo3d.install."""
import argparse
from dataclasses import asdict
import json
from ._internal.runtime import configure_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--julia', help='existing Julia executable; otherwise discover/download Julia')
    parser.add_argument('--cache-dir', help='runtime, project and dependency cache directory')
    parser.add_argument('--depot', help='optional existing Julia package depot')
    parser.add_argument('--backend', choices=('embedded', 'process'), default='embedded')
    args = parser.parse_args()
    print(json.dumps(asdict(configure_runtime(**vars(args))), indent=2))


if __name__ == '__main__':
    main()
