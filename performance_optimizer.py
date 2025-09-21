#!/usr/bin/env python3
"""
Performance Optimizer for DiagnoseME System
Implements caching, batching, and optimization strategies
"""

import time
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from collections import OrderedDict
import hashlib
import pickle
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LRUCache:
    """Simple LRU cache for API responses"""

    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.cache: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Any]:
        """Get item from cache"""
        if key in self.cache:
            # Move to end (most recently used)
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        else:
            self.misses += 1
            return None

    def put(self, key: str, value: Any) -> None:
        """Put item in cache"""
        if key in self.cache:
            # Update existing item
            self.cache.move_to_end(key)
        elif len(self.cache) >= self.capacity:
            # Remove least recently used item
            self.cache.popitem(last=False)

        self.cache[key] = value

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total_requests = self.hits + self.misses
        hit_rate = self.hits / total_requests if total_requests > 0 else 0.0

        return {
            "size": len(self.cache),
            "capacity": self.capacity,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
            "utilization": len(self.cache) / self.capacity
        }

    def clear(self) -> None:
        """Clear cache"""
        self.cache.clear()
        self.hits = 0
        self.misses = 0


@dataclass
class PerformanceMetrics:
    """Performance tracking metrics"""
    operation: str
    duration_ms: float
    cache_hit: bool
    optimized: bool
    details: Dict[str, Any]


class PerformanceOptimizer:
    """Main performance optimization system"""

    def __init__(self):
        # Response cache for identical requests
        self.response_cache = LRUCache(capacity=500)

        # Feature extraction cache
        self.feature_cache = LRUCache(capacity=1000)

        # Precomputed results cache
        self.computation_cache = LRUCache(capacity=200)

        # Performance metrics
        self.metrics: List[PerformanceMetrics] = []

        # Optimization settings
        self.optimization_enabled = True
        self.cache_enabled = True
        self.batch_processing = True

        logger.info("Performance optimizer initialized")

    def _generate_cache_key(self, text: str, operation: str = "ddx") -> str:
        """Generate cache key for request"""
        # Normalize text and create hash
        normalized = text.lower().strip()
        key_string = f"{operation}:{normalized}"
        return hashlib.md5(key_string.encode()).hexdigest()

    def cache_ddx_response(self, request_text: str, response: Dict[str, Any]) -> None:
        """Cache DDX response"""
        if not self.cache_enabled:
            return

        cache_key = self._generate_cache_key(request_text, "ddx")

        # Store with timestamp for TTL
        cached_response = {
            "response": response,
            "timestamp": time.time(),
            "ttl_hours": 24  # Cache for 24 hours
        }

        self.response_cache.put(cache_key, cached_response)
        logger.debug(f"Cached DDX response for key: {cache_key[:8]}...")

    def get_cached_ddx_response(self, request_text: str) -> Optional[Dict[str, Any]]:
        """Get cached DDX response if available"""
        if not self.cache_enabled:
            return None

        cache_key = self._generate_cache_key(request_text, "ddx")
        cached = self.response_cache.get(cache_key)

        if cached:
            # Check TTL
            age_hours = (time.time() - cached["timestamp"]) / 3600
            if age_hours < cached["ttl_hours"]:
                logger.debug(f"Cache hit for DDX request: {cache_key[:8]}...")
                return cached["response"]
            else:
                logger.debug(f"Cache expired for DDX request: {cache_key[:8]}...")
                return None

        return None

    def cache_feature_extraction(self, text: str, features: List[Dict[str, Any]]) -> None:
        """Cache feature extraction results"""
        if not self.cache_enabled:
            return

        cache_key = self._generate_cache_key(text, "features")
        self.feature_cache.put(cache_key, features)

    def get_cached_features(self, text: str) -> Optional[List[Dict[str, Any]]]:
        """Get cached feature extraction results"""
        if not self.cache_enabled:
            return None

        cache_key = self._generate_cache_key(text, "features")
        return self.feature_cache.get(cache_key)

    def optimize_lr_cache_lookup(self, features: List[str]) -> Dict[str, Any]:
        """Optimize LR cache lookups with batching"""
        start_time = time.time()

        if not features:
            return {"optimized_lookups": {}, "batch_size": 0, "duration_ms": 0}

        # Batch process features to reduce individual lookup overhead
        optimized_lookups = {}
        batch_size = min(len(features), 10)  # Process in batches of 10

        for i in range(0, len(features), batch_size):
            batch = features[i:i + batch_size]

            # Simulate optimized batch lookup
            for feature in batch:
                cache_key = self._generate_cache_key(feature, "lr_lookup")
                cached_result = self.computation_cache.get(cache_key)

                if cached_result:
                    optimized_lookups[feature] = cached_result
                else:
                    # Simulate LR lookup computation
                    result = {"lr_positive": 2.5, "lr_negative": 0.4, "confidence": 0.8}
                    optimized_lookups[feature] = result
                    self.computation_cache.put(cache_key, result)

        duration_ms = (time.time() - start_time) * 1000

        # Record performance metrics
        metrics = PerformanceMetrics(
            operation="lr_cache_lookup",
            duration_ms=duration_ms,
            cache_hit=len(optimized_lookups) > 0,
            optimized=True,
            details={"features_processed": len(features), "batch_size": batch_size}
        )
        self.metrics.append(metrics)

        return {
            "optimized_lookups": optimized_lookups,
            "batch_size": batch_size,
            "duration_ms": duration_ms
        }

    def precompute_common_patterns(self) -> None:
        """Precompute results for common chest pain patterns"""
        logger.info("Precomputing common patterns...")

        common_patterns = [
            "chest pain crushing substernal",
            "chest pain burning epigastric",
            "chest pain sharp pleuritic",
            "chest pain reproducible palpation",
            "chest pain tearing radiating back",
            "chest pain exertional sweating",
            "chest pain position dependent",
            "chest pain sudden shortness breath"
        ]

        precomputed_count = 0
        for pattern in common_patterns:
            # Check if already cached
            if not self.get_cached_features(pattern):
                # Simulate feature extraction
                features = [
                    {"feature": "chest_pain", "confidence": 0.95},
                    {"feature": pattern.split()[2], "confidence": 0.85}  # Pattern-specific feature
                ]
                self.cache_feature_extraction(pattern, features)
                precomputed_count += 1

        logger.info(f"Precomputed {precomputed_count} common patterns")

    def batch_process_requests(self, requests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Batch process multiple DDX requests efficiently"""
        if not self.batch_processing:
            return []

        start_time = time.time()
        results = []

        # Group similar requests for optimized processing
        grouped_requests = {}
        for i, request in enumerate(requests):
            # Simple grouping by text length for batching
            text_len_group = len(request.get("presentation", "")) // 100 * 100
            if text_len_group not in grouped_requests:
                grouped_requests[text_len_group] = []
            grouped_requests[text_len_group].append((i, request))

        # Process each group
        for group_id, group_requests in grouped_requests.items():
            logger.debug(f"Processing batch group {group_id} with {len(group_requests)} requests")

            for original_index, request in group_requests:
                # Check cache first
                cached_response = self.get_cached_ddx_response(request.get("presentation", ""))

                if cached_response:
                    results.append({
                        "original_index": original_index,
                        "response": cached_response,
                        "cache_hit": True
                    })
                else:
                    # Would process with actual DDX system here
                    # For now, create placeholder response
                    results.append({
                        "original_index": original_index,
                        "response": {"status": "processed", "batch_group": group_id},
                        "cache_hit": False
                    })

        duration_ms = (time.time() - start_time) * 1000

        # Record metrics
        metrics = PerformanceMetrics(
            operation="batch_processing",
            duration_ms=duration_ms,
            cache_hit=any(r["cache_hit"] for r in results),
            optimized=True,
            details={
                "total_requests": len(requests),
                "groups_created": len(grouped_requests),
                "cache_hits": sum(1 for r in results if r["cache_hit"])
            }
        )
        self.metrics.append(metrics)

        return results

    def get_performance_report(self) -> Dict[str, Any]:
        """Generate comprehensive performance report"""
        # Cache statistics
        response_cache_stats = self.response_cache.get_stats()
        feature_cache_stats = self.feature_cache.get_stats()
        computation_cache_stats = self.computation_cache.get_stats()

        # Performance metrics analysis
        if self.metrics:
            avg_duration = sum(m.duration_ms for m in self.metrics) / len(self.metrics)
            cache_hit_rate = sum(1 for m in self.metrics if m.cache_hit) / len(self.metrics)
            optimization_rate = sum(1 for m in self.metrics if m.optimized) / len(self.metrics)
        else:
            avg_duration = 0.0
            cache_hit_rate = 0.0
            optimization_rate = 0.0

        # Recommendations
        recommendations = []

        if response_cache_stats["hit_rate"] < 0.3:
            recommendations.append("Consider increasing response cache size for better hit rates")

        if avg_duration > 50:
            recommendations.append("Average operation duration is high - consider more aggressive caching")

        if feature_cache_stats["utilization"] > 0.9:
            recommendations.append("Feature cache is near capacity - consider increasing size")

        return {
            "timestamp": time.time(),
            "cache_statistics": {
                "response_cache": response_cache_stats,
                "feature_cache": feature_cache_stats,
                "computation_cache": computation_cache_stats
            },
            "performance_metrics": {
                "operations_tracked": len(self.metrics),
                "avg_duration_ms": avg_duration,
                "cache_hit_rate": cache_hit_rate,
                "optimization_rate": optimization_rate
            },
            "system_status": {
                "optimization_enabled": self.optimization_enabled,
                "cache_enabled": self.cache_enabled,
                "batch_processing": self.batch_processing
            },
            "recommendations": recommendations
        }

    def optimize_system(self) -> Dict[str, Any]:
        """Run system optimization"""
        logger.info("Running system optimization...")

        start_time = time.time()
        optimizations_applied = []

        # 1. Precompute common patterns
        initial_feature_cache_size = len(self.feature_cache.cache)
        self.precompute_common_patterns()
        patterns_added = len(self.feature_cache.cache) - initial_feature_cache_size

        if patterns_added > 0:
            optimizations_applied.append(f"Precomputed {patterns_added} common patterns")

        # 2. Optimize cache sizes based on usage
        response_stats = self.response_cache.get_stats()
        if response_stats["utilization"] > 0.9 and response_stats["hit_rate"] > 0.5:
            # Increase cache size if it's well-utilized
            old_capacity = self.response_cache.capacity
            self.response_cache.capacity = min(old_capacity * 2, 2000)
            optimizations_applied.append(f"Increased response cache from {old_capacity} to {self.response_cache.capacity}")

        # 3. Clear expired cache entries
        # (In a real implementation, we'd check timestamps and remove expired entries)

        # 4. Optimize feature extraction ordering
        # (In a real implementation, we'd reorder feature extractors by performance)

        optimization_time = (time.time() - start_time) * 1000

        result = {
            "optimization_duration_ms": optimization_time,
            "optimizations_applied": optimizations_applied,
            "cache_statistics": {
                "response_cache": self.response_cache.get_stats(),
                "feature_cache": self.feature_cache.get_stats(),
                "computation_cache": self.computation_cache.get_stats()
            }
        }

        logger.info(f"System optimization completed in {optimization_time:.1f}ms. Applied {len(optimizations_applied)} optimizations.")
        return result

    def clear_caches(self) -> Dict[str, Any]:
        """Clear all caches"""
        logger.info("Clearing all performance caches...")

        old_stats = {
            "response_cache": self.response_cache.get_stats(),
            "feature_cache": self.feature_cache.get_stats(),
            "computation_cache": self.computation_cache.get_stats()
        }

        self.response_cache.clear()
        self.feature_cache.clear()
        self.computation_cache.clear()
        self.metrics.clear()

        return {
            "cleared": True,
            "previous_stats": old_stats,
            "new_stats": {
                "response_cache": self.response_cache.get_stats(),
                "feature_cache": self.feature_cache.get_stats(),
                "computation_cache": self.computation_cache.get_stats()
            }
        }


def main():
    """Main optimization demo"""
    optimizer = PerformanceOptimizer()

    print("=== DiagnoseME Performance Optimizer ===")

    # Run initial optimization
    print("\n1. Running system optimization...")
    opt_result = optimizer.optimize_system()
    print(f"Optimization completed in {opt_result['optimization_duration_ms']:.1f}ms")
    for optimization in opt_result["optimizations_applied"]:
        print(f"  ✓ {optimization}")

    # Demo feature caching
    print("\n2. Testing feature extraction caching...")
    test_text = "65 year old male with crushing chest pain and sweating"

    # First call (cache miss)
    start = time.time()
    cached_features = optimizer.get_cached_features(test_text)
    if not cached_features:
        # Simulate feature extraction
        features = [{"feature": "crushing_pain", "confidence": 0.9}, {"feature": "diaphoresis", "confidence": 0.8}]
        optimizer.cache_feature_extraction(test_text, features)
        print(f"  Features extracted and cached (cache miss): {(time.time() - start) * 1000:.1f}ms")

    # Second call (cache hit)
    start = time.time()
    cached_features = optimizer.get_cached_features(test_text)
    print(f"  Features retrieved from cache (cache hit): {(time.time() - start) * 1000:.1f}ms")

    # Demo LR cache optimization
    print("\n3. Testing LR cache optimization...")
    test_features = ["crushing_pain", "diaphoresis", "radiation_arm", "st_elevation"]
    lr_result = optimizer.optimize_lr_cache_lookup(test_features)
    print(f"  LR lookups optimized: {lr_result['duration_ms']:.1f}ms for {len(test_features)} features")

    # Generate performance report
    print("\n4. Performance Report:")
    report = optimizer.get_performance_report()
    print(f"  Response cache hit rate: {report['cache_statistics']['response_cache']['hit_rate']:.1%}")
    print(f"  Feature cache utilization: {report['cache_statistics']['feature_cache']['utilization']:.1%}")
    print(f"  Average operation duration: {report['performance_metrics']['avg_duration_ms']:.1f}ms")

    if report["recommendations"]:
        print("\n  Recommendations:")
        for rec in report["recommendations"]:
            print(f"    • {rec}")

    # Save report
    with open("performance_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nPerformance report saved to performance_report.json")


if __name__ == "__main__":
    main()