#!/usr/bin/env python3
"""
Cross-platform free port picker
"""

import socket

def pick_free_port(host="127.0.0.1"):
    """Pick a free port on the given host"""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, 0))
        addr, port = s.getsockname()
        return port
    finally:
        s.close()

if __name__ == "__main__":
    port = pick_free_port()
    print(f"Free port: {port}")