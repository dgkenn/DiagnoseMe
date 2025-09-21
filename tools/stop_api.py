#!/usr/bin/env python3
"""
Graceful API server shutdown utility
Reads PID from .api_server.pid and cleanly shuts down the server
"""

import os
import sys
import time
import psutil
from pathlib import Path


def get_pid_from_file() -> int:
    """Read PID from .api_server.pid file"""
    try:
        if os.path.exists('.api_server.pid'):
            with open('.api_server.pid', 'r') as f:
                return int(f.read().strip())
    except (ValueError, IOError):
        pass
    return None


def stop_api_server():
    """Stop the API server gracefully"""

    pid = get_pid_from_file()

    if not pid:
        print("No PID file found (.api_server.pid)")
        return False

    try:
        if not psutil.pid_exists(pid):
            print(f"Process {pid} not found - cleaning up PID file")
            os.remove('.api_server.pid')
            if os.path.exists('.api_endpoint'):
                os.remove('.api_endpoint')
            return True

        process = psutil.Process(pid)
        print(f"Stopping API server (PID: {pid})...")

        # Try graceful termination first
        process.terminate()

        # Wait up to 5 seconds for graceful shutdown
        try:
            process.wait(timeout=5)
            print("API server stopped gracefully")
        except psutil.TimeoutExpired:
            print("Graceful shutdown timed out, forcing stop...")
            process.kill()
            print("API server force stopped")

        # Clean up files
        try:
            os.remove('.api_server.pid')
            print("Removed PID file")
        except FileNotFoundError:
            pass

        try:
            os.remove('.api_endpoint')
            print("Removed endpoint file")
        except FileNotFoundError:
            pass

        return True

    except psutil.NoSuchProcess:
        print(f"Process {pid} not found - cleaning up PID file")
        os.remove('.api_server.pid')
        if os.path.exists('.api_endpoint'):
            os.remove('.api_endpoint')
        return True

    except psutil.AccessDenied:
        print(f"Access denied to process {pid}")
        return False

    except Exception as e:
        print(f"Error stopping server: {e}")
        return False


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Stop DiagnoseMe API server gracefully")
    parser.add_argument("--force", action="store_true", help="Force kill without graceful shutdown")

    args = parser.parse_args()

    success = stop_api_server()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())