"""Create a local Python 3.12 environment, install dependencies, verify, launch."""
from pathlib import Path
import hashlib
import subprocess
import sys
import socket
import venv

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    subprocess.run([str(x) for x in args], cwd=ROOT, check=True)


def main():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError('Install Python 3.12 and run run_neuralgrid.bat again.')
    env = ROOT / '.venv'
    python = env / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    if not python.exists():
        print('Creating the project virtual environment...', flush=True)
        venv.EnvBuilder(with_pip=True).create(env)
    run([python, '-c', 'import sys; assert sys.version_info[:2] == (3,12), "Existing .venv must use Python 3.12"'])
    requirements = ROOT / 'requirements.txt'
    digest = hashlib.sha256(requirements.read_bytes()).hexdigest()
    marker = env / 'neuralgrid_requirements.sha256'
    installed = marker.read_text().strip() if marker.exists() else ''
    probe = subprocess.run([str(python), '-c', 'import streamlit,pandas,numpy,plotly,xgboost,sklearn'], cwd=ROOT, capture_output=True)
    if installed != digest or probe.returncode:
        print('Installing dependencies. Internet is needed for this first setup...', flush=True)
        run([python, '-m', 'pip', 'install', '--upgrade', 'pip'])
        run([python, '-m', 'pip', 'install', '-r', requirements])
        marker.write_text(digest)
    print('Verifying saved models and the synthetic forecast...', flush=True)
    run([python, '-m', 'utils.verify_neuralgrid'])
    port = None
    for candidate in range(8501, 8511):
        with socket.socket() as sock:
            try:
                sock.bind(('127.0.0.1', candidate))
                port = candidate
                break
            except OSError:
                continue
    if port is None:
        raise RuntimeError('Ports 8501-8510 are occupied. Stop an older dashboard and retry.')
    print(f'Starting NeuralGrid at http://localhost:{port}. Keep this terminal open; Ctrl+C stops it.', flush=True)
    run([python, '-m', 'streamlit', 'run', ROOT / 'app.py', '--server.address=127.0.0.1', f'--server.port={port}', '--browser.gatherUsageStats=false'])


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f'\nNeuralGrid could not start: {exc}', file=sys.stderr)
        sys.exit(1)
