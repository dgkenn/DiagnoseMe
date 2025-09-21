#!/usr/bin/env python3

try:
    from src.ddx.pipeline import DdxResult
    print("DdxResult import successful")
except ImportError as e:
    print(f"Import error: {e}")

try:
    from src.ddx.pipeline import DdxPipeline
    print("DdxPipeline import successful")
except ImportError as e:
    print(f"DdxPipeline import error: {e}")