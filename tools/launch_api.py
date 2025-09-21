#!/usr/bin/env python3
"""
API launcher with structured readiness reporting and PID management
Handles port conflicts, process reuse, and atomic file operations
"""

import os
import sys
import time
import json
import socket
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List
import psutil

from infra_health import ensure_ready


def find_free_port(start_port: int = 8000, max_attempts: int = 100) -> int:
    """Find a free port starting from start_port"""
    for port in range(start_port, start_port + max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(('127.0.0.1', port))
                return port
        except OSError:
            continue
    raise RuntimeError(f"Could not find free port in range {start_port}-{start_port + max_attempts}")


def is_process_alive(pid: int) -> bool:
    """Check if process with given PID is alive"""
    try:
        return psutil.pid_exists(pid) and psutil.Process(pid).is_running()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def get_endpoint_from_file() -> Optional[str]:
    """Read endpoint from .api_endpoint file"""
    try:
        if os.path.exists('.api_endpoint'):
            with open('.api_endpoint', 'r') as f:
                return f.read().strip()
    except:
        pass
    return None


def get_pid_from_file() -> Optional[int]:
    """Read PID from .api_server.pid file"""
    try:
        if os.path.exists('.api_server.pid'):
            with open('.api_server.pid', 'r') as f:
                return int(f.read().strip())
    except:
        pass
    return None


def atomic_write(filepath: str, content: str) -> None:
    """Write content to file atomically using temp file + rename"""
    # Create temp file in same directory to ensure same filesystem
    dir_path = os.path.dirname(os.path.abspath(filepath)) or '.'
    with tempfile.NamedTemporaryFile(mode='w', dir=dir_path, delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    # Atomic rename
    try:
        if os.name == 'nt':
            # Windows requires removing target first
            if os.path.exists(filepath):
                os.remove(filepath)
        shutil.move(tmp_path, filepath)
    except:
        # Cleanup on failure
        try:
            os.remove(tmp_path)
        except:
            pass
        raise


def check_existing_server() -> Optional[str]:
    """Check if we have a healthy existing server"""
    existing_pid = get_pid_from_file()
    existing_endpoint = get_endpoint_from_file()

    if existing_pid and existing_endpoint and is_process_alive(existing_pid):
        # Quick health check
        health_result = ensure_ready(existing_endpoint, deadline_s=5)
        if health_result["ok"]:
            return existing_endpoint

    return None


def kill_port_process(port: int) -> bool:
    """Kill process using the specified port"""
    try:
        for conn in psutil.net_connections(kind='inet'):
            if conn.laddr.port == port and conn.pid:
                try:
                    process = psutil.Process(conn.pid)
                    process.terminate()
                    time.sleep(1)
                    if process.is_running():
                        process.kill()
                    return True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
    except:
        pass
    return False


def get_last_stderr_lines(process: subprocess.Popen, max_lines: int = 30) -> List[str]:
    """Get last N lines from process stderr"""
    try:
        if process.stderr:
            # Try to read remaining stderr
            stderr_output = process.stderr.read().decode('utf-8', errors='ignore')
            lines = stderr_output.split('\n')
            return lines[-max_lines:] if len(lines) > max_lines else lines
    except:
        pass
    return []


def launch_api_server(port: int, deadline_s: int = 60) -> Dict[str, Any]:
    """
    Launch the API server and wait for it to be ready

    Args:
        port: Port to bind to
        deadline_s: Maximum time to wait for readiness

    Returns:
        Result dict with success/failure information
    """
    endpoint = f"http://127.0.0.1:{port}"

    # Check if port is already in use
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(('127.0.0.1', port))
    except OSError:
        # Port in use - try to kill existing process
        if not kill_port_process(port):
            # Find alternative port
            port = find_free_port(port + 1)
            endpoint = f"http://127.0.0.1:{port}"

    # Launch uvicorn server
    cmd = [
        sys.executable, "-m", "uvicorn",
        "src.api.app:app",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--workers", "1"  # No reloader for stability
    ]

    try:
        # Start process
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=os.getcwd()
        )

        # Write PID atomically
        atomic_write('.api_server.pid', str(process.pid))

        # Wait for readiness
        start_time = time.time()
        health_result = ensure_ready(endpoint, deadline_s)

        if health_result["ok"]:
            # Success - write endpoint
            atomic_write('.api_endpoint', endpoint)

            return {
                "ready": True,
                "endpoint": endpoint,
                "pid": process.pid,
                "startup_time": round(time.time() - start_time, 2)
            }
        else:
            # Health check failed
            stderr_lines = get_last_stderr_lines(process)

            # Terminate process
            try:
                process.terminate()
                process.wait(timeout=5)
            except:
                try:
                    process.kill()
                except:
                    pass

            return {
                "ready": False,
                "endpoint": endpoint,
                "error": f"Health check failed: {health_result.get('error')}",
                "stderr_tail": stderr_lines[-30:] if stderr_lines else [],
                "health_result": health_result
            }

    except Exception as e:
        return {
            "ready": False,
            "endpoint": endpoint,
            "error": f"Launch failed: {str(e)}",
            "stderr_tail": []
        }

def main():
    """Main launcher entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Launch DiagnoseMe API server")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--deadline", type=int, default=60, help="Startup deadline in seconds")
    parser.add_argument("--reuse", action="store_true", help="Reuse existing healthy server")

    args = parser.parse_args()

    # Check for existing healthy server
    if args.reuse:
        existing_endpoint = check_existing_server()
        if existing_endpoint:
            result = {
                "ready": True,
                "endpoint": existing_endpoint,
                "reused": True
            }
            print(json.dumps(result))
            return 0

    # Launch new server
    result = launch_api_server(args.port, args.deadline)

    # Print structured result
    print(json.dumps(result))

    # Return appropriate exit code
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())