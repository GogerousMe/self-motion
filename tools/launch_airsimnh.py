"""Launch an extracted Linux AirSimNH environment with explicit road settings.

Run from a MobaXterm SSH session with a working X server. No AirSim Python,
NumPy, Conda or MSTD imports required; the running scene provides the RPC server.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--environment', type=Path, required=True,
                        help='directory containing the extracted Linux AirSimNH environment')
    parser.add_argument('--settings', type=Path,
                        default=ROOT/'configs/airsim/airsimnh_road_capture_v01.json')
    parser.add_argument('--dry-run', action='store_true', help='print launch command only')
    args = parser.parse_args(argv)
    try:
        environment = args.environment.resolve()
        if not environment.is_dir():
            raise ValueError('Extracted environment directory not found: '+str(environment))
        candidates = [p for p in environment.rglob('*.sh') if p.name.lower() == 'airsimnh.sh']
        if len(candidates) != 1:
            found = [str(p.relative_to(environment)) for p in environment.rglob('*.sh')]
            raise ValueError('Expected exactly one AirSimNH.sh; found shell scripts: '+str(found))
        launcher = candidates[0]
        settings_path = args.settings.resolve()
        settings = json.loads(settings_path.read_text(encoding='utf-8-sig'))
        if settings.get('SimMode') != 'ComputerVision' or not settings.get('RpcEnabled',True):
            raise ValueError('ComputerVision mode with RPC enabled is required')
        capture = {c['ImageType']:c for c in settings['CameraDefaults']['CaptureSettings']}
        for kind in [0,1]:
            if (capture[kind]['Width'],capture[kind]['Height']) != (640,192):
                raise ValueError('Road preview expects Scene and DepthPlanar at 640x192')
        if capture[0]['FOV_Degrees'] != capture[1]['FOV_Degrees']:
            raise ValueError('Scene and DepthPlanar capture FOV must match')
        port = int(settings.get('ApiServerPort',41451))
        if not 1 <= port <= 65535:
            raise ValueError('Invalid RPC port')
        command = ['bash', str(launcher), '-settings='+str(settings_path),
                   '-ResX=960','-ResY=540','-windowed']
        print('[launcher]',launcher,flush=True)
        print('[settings]',settings_path,flush=True)
        print('[capture] 640x192; initial camera height/road position NOT yet calibrated',flush=True)
        print('[command]',json.dumps(command),flush=True)
        if args.dry_run:
            return 0
        if not sys.platform.startswith('linux'):
            raise RuntimeError('Execute this launcher on the Ubuntu server')
        if not os.environ.get('DISPLAY'):
            raise RuntimeError('DISPLAY is empty. Use the MobaXterm session that can display scene windows.')
        if not shutil.which('bash'):
            raise RuntimeError('bash not found')
        with socket.socket() as sock:
            sock.settimeout(1)
            if sock.connect_ex(('127.0.0.1',port)) == 0:
                raise RuntimeError('RPC port {} is already in use. Close the old Blocks/AirSim scene first.'.format(port))
        return subprocess.call(command,cwd=str(launcher.parent))
    except (Exception,KeyboardInterrupt) as exc:
        print('[ERROR] {}: {}'.format(type(exc).__name__,exc),file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
