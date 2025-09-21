#!/usr/bin/env python3
"""
Enhanced Error Handling and Logging System for DiagnoseME
Provides structured error handling, logging, and recovery mechanisms
"""

import logging
import sys
import traceback
import time
import json
from datetime import datetime
from typing import Dict, List, Any, Optional, Callable, Union
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path
import functools


class ErrorSeverity(Enum):
    """Error severity levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ErrorCategory(Enum):
    """Error category classification"""
    API = "api"
    PARSING = "parsing"
    SCORING = "scoring"
    RETRIEVAL = "retrieval"
    CACHE = "cache"
    VALIDATION = "validation"
    SYSTEM = "system"
    NETWORK = "network"
    DATA = "data"


@dataclass
class ErrorContext:
    """Error context information"""
    timestamp: datetime
    error_id: str
    category: ErrorCategory
    severity: ErrorSeverity
    component: str
    operation: str
    message: str
    details: Dict[str, Any]
    stack_trace: Optional[str] = None
    user_context: Optional[Dict[str, Any]] = None
    recovery_attempted: bool = False
    recovery_successful: bool = False


class StructuredLogger:
    """Enhanced structured logging system"""

    def __init__(self, name: str = "diagnoseme", log_level: int = logging.INFO):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(log_level)

        # Remove existing handlers
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)

        # Console handler with structured format
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)

        # File handler for persistent logging
        file_handler = logging.FileHandler('diagnoseme_errors.log')
        file_handler.setLevel(logging.WARNING)

        # JSON formatter for structured logs
        class JSONFormatter(logging.Formatter):
            def format(self, record):
                log_entry = {
                    'timestamp': datetime.fromtimestamp(record.created).isoformat(),
                    'level': record.levelname,
                    'component': getattr(record, 'component', 'unknown'),
                    'operation': getattr(record, 'operation', 'unknown'),
                    'message': record.getMessage(),
                    'details': getattr(record, 'details', {}),
                }

                if record.exc_info:
                    log_entry['exception'] = self.formatException(record.exc_info)

                return json.dumps(log_entry)

        # Simple formatter for console
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

        console_handler.setFormatter(console_formatter)
        file_handler.setFormatter(JSONFormatter())

        self.logger.addHandler(console_handler)
        self.logger.addHandler(file_handler)

    def log_error(self, error_context: ErrorContext) -> None:
        """Log structured error"""
        extra = {
            'component': error_context.component,
            'operation': error_context.operation,
            'details': error_context.details
        }

        level_map = {
            ErrorSeverity.LOW: logging.INFO,
            ErrorSeverity.MEDIUM: logging.WARNING,
            ErrorSeverity.HIGH: logging.ERROR,
            ErrorSeverity.CRITICAL: logging.CRITICAL
        }

        level = level_map.get(error_context.severity, logging.ERROR)
        self.logger.log(level, error_context.message, extra=extra)

    def log_operation(self, component: str, operation: str, message: str,
                     details: Dict[str, Any] = None, level: int = logging.INFO) -> None:
        """Log operation with context"""
        extra = {
            'component': component,
            'operation': operation,
            'details': details or {}
        }
        self.logger.log(level, message, extra=extra)


class ErrorRecovery:
    """Error recovery strategies"""

    @staticmethod
    def retry_with_backoff(func: Callable, max_retries: int = 3,
                          backoff_factor: float = 1.5) -> Any:
        """Retry function with exponential backoff"""
        for attempt in range(max_retries):
            try:
                return func()
            except Exception as e:
                if attempt == max_retries - 1:
                    raise e
                wait_time = backoff_factor ** attempt
                time.sleep(wait_time)

    @staticmethod
    def fallback_to_cache(primary_func: Callable, cache_func: Callable) -> Any:
        """Try primary function, fallback to cache on error"""
        try:
            return primary_func()
        except Exception:
            return cache_func()

    @staticmethod
    def degrade_gracefully(func: Callable, fallback_result: Any = None) -> Any:
        """Execute function with graceful degradation"""
        try:
            return func()
        except Exception as e:
            # Log the error but return fallback result
            logging.warning(f"Function degraded gracefully: {str(e)}")
            return fallback_result


class EnhancedErrorHandler:
    """Main error handling system"""

    def __init__(self):
        self.logger = StructuredLogger()
        self.error_history: List[ErrorContext] = []
        self.error_counts: Dict[str, int] = {}
        self.recovery_strategies: Dict[ErrorCategory, List[Callable]] = {}

        # Initialize recovery strategies
        self._setup_recovery_strategies()

    def _setup_recovery_strategies(self) -> None:
        """Setup recovery strategies for different error categories"""
        self.recovery_strategies = {
            ErrorCategory.API: [
                lambda: ErrorRecovery.retry_with_backoff,
                lambda: ErrorRecovery.degrade_gracefully
            ],
            ErrorCategory.CACHE: [
                lambda: ErrorRecovery.fallback_to_cache
            ],
            ErrorCategory.NETWORK: [
                lambda: ErrorRecovery.retry_with_backoff
            ],
            ErrorCategory.PARSING: [
                lambda: ErrorRecovery.degrade_gracefully
            ]
        }

    def handle_error(self, error: Exception, category: ErrorCategory,
                    component: str, operation: str,
                    user_context: Dict[str, Any] = None,
                    attempt_recovery: bool = True) -> ErrorContext:
        """Main error handling entry point"""

        # Generate unique error ID
        error_id = f"{category.value}_{component}_{int(time.time())}"

        # Determine severity
        severity = self._classify_severity(error, category)

        # Create error context
        error_context = ErrorContext(
            timestamp=datetime.now(),
            error_id=error_id,
            category=category,
            severity=severity,
            component=component,
            operation=operation,
            message=str(error),
            details={
                "error_type": type(error).__name__,
                "error_args": str(error.args) if error.args else ""
            },
            stack_trace=traceback.format_exc(),
            user_context=user_context or {}
        )

        # Log error
        self.logger.log_error(error_context)

        # Track error frequency
        error_key = f"{category.value}:{type(error).__name__}"
        self.error_counts[error_key] = self.error_counts.get(error_key, 0) + 1

        # Attempt recovery if enabled
        if attempt_recovery and severity != ErrorSeverity.CRITICAL:
            recovery_successful = self._attempt_recovery(error_context)
            error_context.recovery_attempted = True
            error_context.recovery_successful = recovery_successful

        # Store error history
        self.error_history.append(error_context)

        # Cleanup old errors (keep last 1000)
        if len(self.error_history) > 1000:
            self.error_history = self.error_history[-1000:]

        return error_context

    def _classify_severity(self, error: Exception, category: ErrorCategory) -> ErrorSeverity:
        """Classify error severity"""
        # Critical errors that require immediate attention
        if isinstance(error, (SystemError, MemoryError, KeyboardInterrupt)):
            return ErrorSeverity.CRITICAL

        # High severity for data/API errors
        if category in [ErrorCategory.API, ErrorCategory.DATA, ErrorCategory.SYSTEM]:
            if "timeout" in str(error).lower() or "connection" in str(error).lower():
                return ErrorSeverity.HIGH
            return ErrorSeverity.MEDIUM

        # Medium severity for processing errors
        if category in [ErrorCategory.PARSING, ErrorCategory.SCORING]:
            return ErrorSeverity.MEDIUM

        # Low severity for cache/validation errors
        return ErrorSeverity.LOW

    def _attempt_recovery(self, error_context: ErrorContext) -> bool:
        """Attempt to recover from error"""
        strategies = self.recovery_strategies.get(error_context.category, [])

        for strategy in strategies:
            try:
                strategy()
                self.logger.log_operation(
                    error_context.component,
                    "recovery",
                    f"Recovery successful using {strategy.__name__}",
                    {"error_id": error_context.error_id}
                )
                return True
            except Exception as recovery_error:
                self.logger.log_operation(
                    error_context.component,
                    "recovery",
                    f"Recovery failed: {str(recovery_error)}",
                    {"error_id": error_context.error_id},
                    level=logging.WARNING
                )

        return False

    def get_error_summary(self) -> Dict[str, Any]:
        """Get error summary and statistics"""
        if not self.error_history:
            return {"total_errors": 0, "error_rate": 0.0}

        now = datetime.now()
        recent_errors = [
            e for e in self.error_history
            if (now - e.timestamp).total_seconds() < 3600  # Last hour
        ]

        # Error distribution by category
        category_counts = {}
        severity_counts = {}

        for error in recent_errors:
            category_counts[error.category.value] = category_counts.get(error.category.value, 0) + 1
            severity_counts[error.severity.value] = severity_counts.get(error.severity.value, 0) + 1

        # Recovery statistics
        recovery_attempted = sum(1 for e in recent_errors if e.recovery_attempted)
        recovery_successful = sum(1 for e in recent_errors if e.recovery_successful)
        recovery_rate = (recovery_successful / recovery_attempted) if recovery_attempted > 0 else 0.0

        return {
            "total_errors": len(self.error_history),
            "recent_errors_1h": len(recent_errors),
            "error_rate_1h": len(recent_errors) / 60,  # Errors per minute
            "category_distribution": category_counts,
            "severity_distribution": severity_counts,
            "recovery_statistics": {
                "recovery_attempted": recovery_attempted,
                "recovery_successful": recovery_successful,
                "recovery_rate": recovery_rate
            },
            "top_error_types": dict(sorted(self.error_counts.items(),
                                         key=lambda x: x[1], reverse=True)[:5])
        }

    def create_error_decorator(self, category: ErrorCategory, component: str):
        """Create decorator for automatic error handling"""
        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    error_context = self.handle_error(
                        e, category, component, func.__name__
                    )
                    # Re-raise if critical or recovery failed
                    if (error_context.severity == ErrorSeverity.CRITICAL or
                        (error_context.recovery_attempted and not error_context.recovery_successful)):
                        raise e
                    # Return None for handled errors
                    return None
            return wrapper
        return decorator


# Global error handler instance
error_handler = EnhancedErrorHandler()

# Convenience decorators
def handle_api_errors(func: Callable) -> Callable:
    """Decorator for API error handling"""
    return error_handler.create_error_decorator(ErrorCategory.API, "api")(func)

def handle_parsing_errors(func: Callable) -> Callable:
    """Decorator for parsing error handling"""
    return error_handler.create_error_decorator(ErrorCategory.PARSING, "parser")(func)

def handle_scoring_errors(func: Callable) -> Callable:
    """Decorator for scoring error handling"""
    return error_handler.create_error_decorator(ErrorCategory.SCORING, "scorer")(func)


def main():
    """Demo error handling system"""
    print("=== DiagnoseME Enhanced Error Handler ===")

    # Demo 1: Basic error handling
    print("\n1. Testing basic error handling...")

    @handle_api_errors
    def test_api_function():
        raise ConnectionError("API connection failed")

    @handle_parsing_errors
    def test_parsing_function():
        raise ValueError("Invalid input format")

    # Test errors
    result1 = test_api_function()
    result2 = test_parsing_function()

    print(f"API function result: {result1}")
    print(f"Parsing function result: {result2}")

    # Demo 2: Manual error handling
    print("\n2. Testing manual error handling...")
    try:
        raise TimeoutError("Request timeout")
    except Exception as e:
        error_context = error_handler.handle_error(
            e, ErrorCategory.NETWORK, "ddx_service", "diagnosis_request",
            user_context={"case_id": "TEST_001", "user_id": "demo_user"}
        )
        print(f"Error handled: {error_context.error_id}")

    # Demo 3: Error recovery
    print("\n3. Testing error recovery...")
    def failing_function():
        raise RuntimeError("Simulated failure")

    def cache_fallback():
        return "cached_result"

    try:
        result = ErrorRecovery.fallback_to_cache(failing_function, cache_fallback)
        print(f"Recovery result: {result}")
    except Exception as e:
        print(f"Recovery failed: {e}")

    # Demo 4: Error summary
    print("\n4. Error Summary:")
    summary = error_handler.get_error_summary()
    print(f"  Total errors: {summary['total_errors']}")
    print(f"  Recent errors (1h): {summary['recent_errors_1h']}")
    print(f"  Error rate: {summary['error_rate_1h']:.2f} errors/min")
    print(f"  Recovery rate: {summary['recovery_statistics']['recovery_rate']:.1%}")

    if summary['category_distribution']:
        print("  Error categories:")
        for category, count in summary['category_distribution'].items():
            print(f"    {category}: {count}")

    # Save error log
    with open('error_analysis.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print("\nError analysis saved to error_analysis.json")


if __name__ == "__main__":
    main()