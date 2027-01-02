#!/usr/bin/env python3
"""Configuration validation for RingRift AI service.

Validates all configuration files at startup to catch errors early before
any expensive operations begin. This prevents runtime failures due to
misconfiguration.

Usage:
    from app.config.config_validator import (
        ConfigValidator,
        validate_all_configs,
        ValidationResult,
    )

    # Validate everything
    result = validate_all_configs()
    if not result.valid:
        for error in result.errors:
            print(f"ERROR: {error}")
        sys.exit(1)

    # Validate specific config
    validator = ConfigValidator()
    result = validator.validate_unified_loop_config()
    if not result.valid:
        print(result.errors)
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_AI_SERVICE_ROOT = str(Path(__file__).resolve().parents[2])
if _AI_SERVICE_ROOT not in sys.path:
    sys.path.insert(0, _AI_SERVICE_ROOT)

from app.utils.paths import AI_SERVICE_ROOT


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_int_value(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class ValidationResult:
    """Result of configuration validation."""
    valid: bool
    config_name: str
    config_path: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def merge(self, other: ValidationResult) -> ValidationResult:
        """Merge another result into this one."""
        return ValidationResult(
            valid=self.valid and other.valid,
            config_name=f"{self.config_name}, {other.config_name}",
            errors=self.errors + other.errors,
            warnings=self.warnings + other.warnings,
        )


class ConfigValidator:
    """Validates RingRift configuration files."""

    def __init__(self, base_path: Path | None = None):
        self.base_path = base_path or AI_SERVICE_ROOT

    def validate_all(
        self,
        *,
        include_unified_loop: bool = True,
        include_deprecated_hosts: bool = True,
    ) -> ValidationResult:
        """Validate all configuration files.

        Args:
            include_unified_loop: When False, skip unified_loop.yaml validation.
                This is useful for inference-only deployments that do not boot
                the orchestration/training runtime and therefore do not require
                the unified loop config to exist.
            include_deprecated_hosts: When False, skip remote_hosts.yaml
                deprecation checks. Inference-only deployments do not use the
                legacy coordination host file and should not warn on its
                presence.
        """
        results = []

        # Core configs
        if include_unified_loop:
            results.append(self.validate_unified_loop_config())
        results.append(self.validate_distributed_hosts())
        if include_deprecated_hosts:
            legacy_hosts = self.validate_remote_hosts()
            if legacy_hosts.config_path:
                results.append(legacy_hosts)
        results.append(self.validate_hyperparameters())
        results.append(
            self.validate_resource_limits(include_unified_loop=include_unified_loop)
        )

        # Optional configs
        elo_alerts = self.validate_elo_alerts()
        if elo_alerts.config_path:  # Only include if file exists
            results.append(elo_alerts)

        # Combine all results
        if not results:
            return ValidationResult(valid=True, config_name="all")

        combined = results[0]
        for r in results[1:]:
            combined = combined.merge(r)

        return combined

    def validate_unified_loop_config(self) -> ValidationResult:
        """Validate unified_loop.yaml configuration."""
        config_path = self.base_path / "config" / "unified_loop.yaml"
        errors = []
        warnings = []

        if not config_path.exists():
            return ValidationResult(
                valid=False,
                config_name="unified_loop.yaml",
                config_path=str(config_path),
                errors=[f"Config file not found: {config_path}"],
            )

        try:
            with open(config_path, encoding="utf-8") as f:
                config = yaml.safe_load(f)

            if not config:
                errors.append("Config file is empty")
                return ValidationResult(
                    valid=False,
                    config_name="unified_loop.yaml",
                    config_path=str(config_path),
                    errors=errors,
                )

            if not isinstance(config, dict):
                errors.append(
                    f"Expected YAML mapping in unified_loop.yaml, got {type(config).__name__}"
                )
                return ValidationResult(
                    valid=False,
                    config_name="unified_loop.yaml",
                    config_path=str(config_path),
                    errors=errors,
                )

            # Validate required sections
            required_sections = ["data_ingestion", "evaluation", "training", "promotion"]
            for section in required_sections:
                if section not in config:
                    errors.append(f"Missing required section: {section}")

            # Validate data_ingestion
            if "data_ingestion" in config:
                di = config["data_ingestion"]
                if not isinstance(di, dict):
                    errors.append(
                        f"Expected YAML mapping under 'data_ingestion', got {type(di).__name__}"
                    )
                else:
                    poll_interval = di.get("poll_interval_seconds", 0)
                    if not _is_finite_number(poll_interval) or poll_interval < 0:
                        errors.append(
                            f"data_ingestion.poll_interval_seconds must be a finite non-negative number, got {poll_interval!r}"
                        )
                    elif poll_interval < 10:
                        warnings.append("data_ingestion.poll_interval_seconds < 10 may cause high load")
                    elif poll_interval > 3600:
                        warnings.append("data_ingestion.poll_interval_seconds > 3600 may cause stale data")

            # Validate evaluation
            if "evaluation" in config:
                ev = config["evaluation"]
                if not isinstance(ev, dict):
                    errors.append(
                        f"Expected YAML mapping under 'evaluation', got {type(ev).__name__}"
                    )
                else:
                    shadow_interval = ev.get("shadow_interval_seconds", 0)
                    if not _is_finite_number(shadow_interval) or shadow_interval < 0:
                        errors.append(
                            f"evaluation.shadow_interval_seconds must be a finite non-negative number, got {shadow_interval!r}"
                        )
                    elif shadow_interval < 60:
                        warnings.append("evaluation.shadow_interval_seconds < 60 may cause excessive evaluations")
                    games_per_match = ev.get("games_per_shadow_match", 4)
                    if not _is_int_value(games_per_match) or games_per_match < 2:
                        errors.append(
                            f"evaluation.games_per_shadow_match must be >= 2, got {games_per_match!r}"
                        )
                    elif games_per_match > 50:
                        warnings.append("evaluation.games_per_shadow_match > 50 may cause slow evaluations")

            # Validate training
            if "training" in config:
                tr = config["training"]
                if not isinstance(tr, dict):
                    errors.append(
                        f"Expected YAML mapping under 'training', got {type(tr).__name__}"
                    )
                else:
                    min_games = tr.get("min_games_for_training", 0)
                    if not _is_int_value(min_games) or min_games < 0:
                        errors.append(
                            f"training.min_games_for_training must be a non-negative integer, got {min_games!r}"
                        )
                    elif min_games < 100:
                        warnings.append("training.min_games_for_training < 100 may lead to poor models")
                    elif min_games > 100000:
                        warnings.append("training.min_games_for_training > 100000 may delay training too much")

            # Validate promotion
            if "promotion" in config:
                pr = config["promotion"]
                if not isinstance(pr, dict):
                    errors.append(
                        f"Expected YAML mapping under 'promotion', got {type(pr).__name__}"
                    )
                else:
                    elo_threshold = pr.get("elo_threshold", 0)
                    if not _is_finite_number(elo_threshold) or elo_threshold < 0:
                        errors.append(
                            f"promotion.elo_threshold must be a finite non-negative number, got {elo_threshold!r}"
                        )
                    elif elo_threshold < 10:
                        warnings.append("promotion.elo_threshold < 10 may promote weak models")
                    elif elo_threshold > 200:
                        warnings.append("promotion.elo_threshold > 200 may be too conservative")

        except yaml.YAMLError as e:
            errors.append(f"YAML parse error: {e}")
        except (KeyError, TypeError, AttributeError, OSError) as e:
            # Config access/file errors: missing keys, wrong types, file I/O
            errors.append(f"Config validation error: {e}")

        return ValidationResult(
            valid=len(errors) == 0,
            config_name="unified_loop.yaml",
            config_path=str(config_path),
            errors=errors,
            warnings=warnings,
        )

    def validate_distributed_hosts(self) -> ValidationResult:
        """Validate distributed_hosts.yaml configuration."""
        config_path = self.base_path / "config" / "distributed_hosts.yaml"
        errors = []
        warnings = []

        if not config_path.exists():
            return ValidationResult(
                valid=False,
                config_name="distributed_hosts.yaml",
                config_path=str(config_path),
                errors=[f"Config file not found: {config_path}"],
            )

        try:
            with open(config_path, encoding="utf-8") as f:
                config = yaml.safe_load(f)

            if not config:
                errors.append("Config file is empty")
                return ValidationResult(
                    valid=False,
                    config_name="distributed_hosts.yaml",
                    config_path=str(config_path),
                    errors=errors,
                    warnings=warnings,
                )

            if not isinstance(config, dict):
                errors.append(
                    f"Expected YAML mapping in distributed_hosts.yaml, got {type(config).__name__}"
                )
                return ValidationResult(
                    valid=False,
                    config_name="distributed_hosts.yaml",
                    config_path=str(config_path),
                    errors=errors,
                    warnings=warnings,
                )

            hosts = config.get("hosts")
            if not hosts:
                errors.append("No hosts defined under 'hosts'")
                hosts = {}
            elif not isinstance(hosts, dict):
                errors.append(
                    f"Expected YAML mapping under 'hosts', got {type(hosts).__name__}"
                )
                hosts = {}

            for name, info in hosts.items():
                if not isinstance(info, dict):
                    errors.append(f"Host '{name}' entry must be a mapping")
                    continue
                ssh_host = info.get("tailscale_ip") or info.get("ssh_host", "")
                role = str(info.get("role", "")).lower()
                proxy_only = role == "proxy" or (
                    info.get("p2p_enabled") is False
                    and info.get("selfplay_enabled") is False
                    and info.get("training_enabled") is False
                )
                if not ssh_host:
                    errors.append(f"Host '{name}' missing ssh_host/tailscale_ip")
                if not info.get("ssh_user"):
                    warnings.append(f"Host '{name}' missing ssh_user (defaulting to 'ubuntu')")

                if ssh_host and (not isinstance(ssh_host, str) or not self._is_valid_host(ssh_host)):
                    warnings.append(f"Host '{name}' has invalid ssh_host: {ssh_host}")

                # Validate tailscale_ip format (Dec 30, 2025)
                tailscale_ip = info.get("tailscale_ip")
                if tailscale_ip and (not isinstance(tailscale_ip, str) or not self._is_valid_ip(tailscale_ip)):
                    warnings.append(f"Host '{name}' has invalid tailscale_ip format: {tailscale_ip}")

                memory_gb = info.get("memory_gb")
                if memory_gb is not None:
                    if not _is_finite_number(memory_gb) or memory_gb < 0:
                        errors.append(
                            f"Host '{name}' has invalid memory_gb: {memory_gb!r}"
                        )
                    elif memory_gb and memory_gb < 16 and not proxy_only:
                        warnings.append(f"Host '{name}' has low memory: {memory_gb}GB")

                # Validate GPU VRAM bounds (Dec 30, 2025)
                gpu = info.get("gpu", {})
                if isinstance(gpu, dict):
                    vram_gb = gpu.get("vram_gb")
                    if vram_gb is not None:
                        if not _is_finite_number(vram_gb) or vram_gb < 0:
                            errors.append(
                                f"Host '{name}' has invalid gpu.vram_gb: {vram_gb!r}"
                            )
                        elif vram_gb:
                            if vram_gb < 8:
                                warnings.append(f"Host '{name}' has unusually low GPU VRAM: {vram_gb}GB")
                            elif vram_gb > 200:
                                warnings.append(f"Host '{name}' has unusually high GPU VRAM: {vram_gb}GB (check for typo)")

                # Provider-specific validation (Dec 30, 2025)
                raw_provider = info.get("provider")
                provider = raw_provider.lower() if isinstance(raw_provider, str) else ""
                if provider in ("vast", "vast.ai"):
                    # Vast.ai hosts should have instance_id for API operations
                    if not info.get("instance_id") and not info.get("vast_instance_id"):
                        warnings.append(f"Host '{name}' (Vast.ai) missing instance_id")
                elif provider == "runpod":
                    # RunPod hosts should have pod_id
                    if not info.get("pod_id") and not info.get("runpod_pod_id"):
                        warnings.append(f"Host '{name}' (RunPod) missing pod_id")
                elif provider == "lambda":
                    # Lambda hosts should have instance_id
                    if not info.get("instance_id") and not info.get("lambda_instance_id"):
                        warnings.append(f"Host '{name}' (Lambda) missing instance_id")

        except yaml.YAMLError as e:
            errors.append(f"YAML parse error: {e}")
        except (KeyError, TypeError, AttributeError, OSError) as e:
            # Config access/file errors: missing keys, wrong types, file I/O
            errors.append(f"Config validation error: {e}")

        return ValidationResult(
            valid=len(errors) == 0,
            config_name="distributed_hosts.yaml",
            config_path=str(config_path),
            errors=errors,
            warnings=warnings,
        )

    def validate_remote_hosts(self) -> ValidationResult:
        """Validate remote_hosts.yaml configuration (deprecated)."""
        config_path = self.base_path / "config" / "remote_hosts.yaml"
        if not config_path.exists():
            return ValidationResult(
                valid=True,
                config_name="remote_hosts.yaml",
                config_path=None,
            )
        return ValidationResult(
            valid=True,
            config_name="remote_hosts.yaml",
            config_path=str(config_path),
            warnings=[
                "remote_hosts.yaml is deprecated; use distributed_hosts.yaml instead",
            ],
        )

    def validate_hyperparameters(self) -> ValidationResult:
        """Validate hyperparameters.json configuration."""
        config_path = self.base_path / "config" / "hyperparameters.json"
        errors = []
        warnings = []

        if not config_path.exists():
            return ValidationResult(
                valid=False,
                config_name="hyperparameters.json",
                config_path=str(config_path),
                errors=[f"Config file not found: {config_path}"],
            )

        try:
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)

            if not isinstance(config, dict):
                errors.append(
                    f"Expected JSON object in hyperparameters.json, got {type(config).__name__}"
                )
                return ValidationResult(
                    valid=False,
                    config_name="hyperparameters.json",
                    config_path=str(config_path),
                    errors=errors,
                    warnings=warnings,
                )

            # Validate configs section
            configs = config.get("configs")
            if not configs:
                warnings.append("No board configurations defined")
                configs = {}
            elif not isinstance(configs, dict):
                errors.append(
                    f"Expected JSON object under 'configs', got {type(configs).__name__}"
                )
                configs = {}

            for config_key, params in configs.items():
                if not isinstance(params, dict):
                    errors.append(f"Config '{config_key}' entry must be a JSON object")
                    continue
                # Validate config key format
                if not re.match(r"^[a-z]+\d*_\d+p$", config_key):
                    warnings.append(f"Config key '{config_key}' doesn't match expected format (e.g., 'square8_2p')")

                if "hyperparameters" in params:
                    hp = params["hyperparameters"]
                    if not isinstance(hp, dict):
                        errors.append(
                            f"Config '{config_key}' hyperparameters must be a JSON object"
                        )
                        continue
                else:
                    hp = params

                # Validate learning rate
                if "learning_rate" in hp and hp["learning_rate"] is not None:
                    lr = hp["learning_rate"]
                    if not _is_finite_number(lr) or lr < 0:
                        errors.append(
                            f"{config_key}: learning_rate must be a finite non-negative number, got {lr!r}"
                        )
                    elif lr > 0:
                        if lr < 1e-6:
                            warnings.append(f"{config_key}: learning_rate {lr} is very low")
                        if lr > 1e-2:
                            warnings.append(f"{config_key}: learning_rate {lr} is very high")

                # Validate batch size
                if "batch_size" in hp and hp["batch_size"] is not None:
                    batch_size = hp["batch_size"]
                    if not _is_int_value(batch_size) or batch_size < 0:
                        errors.append(
                            f"{config_key}: batch_size must be a non-negative integer, got {batch_size!r}"
                        )
                    elif batch_size > 0:
                        if batch_size < 32:
                            warnings.append(f"{config_key}: batch_size {batch_size} is small")
                        if batch_size > 4096:
                            warnings.append(f"{config_key}: batch_size {batch_size} may cause OOM")

                # Validate exploration parameters
                if "c_puct" in hp and hp["c_puct"] is not None:
                    cpuct = hp["c_puct"]
                    if not _is_finite_number(cpuct) or cpuct < 0:
                        errors.append(
                            f"{config_key}: c_puct must be a finite non-negative number, got {cpuct!r}"
                        )
                    elif cpuct > 0:
                        if cpuct < 0.5:
                            warnings.append(f"{config_key}: c_puct {cpuct} may underexplore")
                        if cpuct > 5.0:
                            warnings.append(f"{config_key}: c_puct {cpuct} may overexplore")

        except json.JSONDecodeError as e:
            errors.append(f"JSON parse error: {e}")
        except Exception as e:
            errors.append(f"Unexpected error: {e}")

        return ValidationResult(
            valid=len(errors) == 0,
            config_name="hyperparameters.json",
            config_path=str(config_path),
            errors=errors,
            warnings=warnings,
        )

    def validate_elo_alerts(self) -> ValidationResult:
        """Validate elo_alerts.yml configuration."""
        config_path = self.base_path / "config" / "elo_alerts.yml"
        errors = []
        warnings = []

        try:
            config_path.lstat()
        except FileNotFoundError:
            return ValidationResult(
                valid=True,
                config_name="elo_alerts.yml",
                config_path=None,  # Signal optional file not present
                warnings=[],
            )
        except OSError as e:
            return ValidationResult(
                valid=False,
                config_name="elo_alerts.yml",
                config_path=str(config_path),
                errors=[f"Cannot access elo_alerts.yml: {e}"],
            )

        try:
            with open(config_path, encoding="utf-8") as f:
                config = yaml.safe_load(f)

            if config is not None:
                if not isinstance(config, dict):
                    errors.append(
                        f"Expected YAML mapping in elo_alerts.yml, got {type(config).__name__}"
                    )
                else:
                    # Validate alert thresholds
                    thresholds = config.get("thresholds")
                    if thresholds is not None:
                        if not isinstance(thresholds, dict):
                            errors.append(
                                f"Expected YAML mapping under 'thresholds', got {type(thresholds).__name__}"
                            )
                        else:
                            for name, value in thresholds.items():
                                if not _is_finite_number(value):
                                    errors.append(
                                        f"Threshold '{name}' must be a finite number, got {value!r}"
                                    )
                                elif value < 0:
                                    errors.append(f"Threshold '{name}' cannot be negative: {value}")

        except yaml.YAMLError as e:
            errors.append(f"YAML parse error: {e}")
        except Exception as e:
            errors.append(f"Unexpected error: {e}")

        return ValidationResult(
            valid=len(errors) == 0,
            config_name="elo_alerts.yml",
            config_path=str(config_path),
            errors=errors,
            warnings=warnings,
        )

    def validate_database_paths(self) -> ValidationResult:
        """Validate that required database directories exist and are writable."""
        errors = []
        warnings = []

        db_paths = [
            self.base_path / "data" / "games",
            self.base_path / "data" / "coordination",
            self.base_path / "logs" / "unified_loop",
        ]

        for db_path in db_paths:
            if not db_path.exists():
                try:
                    db_path.mkdir(parents=True, exist_ok=True)
                    warnings.append(f"Created missing directory: {db_path}")
                except OSError as e:
                    errors.append(f"Cannot create directory {db_path}: {e}")
            elif not db_path.is_dir():
                errors.append(f"Path is not a directory: {db_path}")
            elif not os.access(db_path, os.W_OK):
                errors.append(f"Directory not writable: {db_path}")

        return ValidationResult(
            valid=len(errors) == 0,
            config_name="database_paths",
            errors=errors,
            warnings=warnings,
        )

    def validate_resource_limits(self, *, include_unified_loop: bool = True) -> ValidationResult:
        """Validate resource limit configurations across modules.

        Ensures consistent 80% utilization limits are enforced.
        """
        errors = []
        warnings = []

        # Check unified_loop.yaml safety section
        config_path = self.base_path / "config" / "unified_loop.yaml"
        if include_unified_loop and config_path.exists():
            try:
                with open(config_path, encoding="utf-8") as f:
                    config = yaml.safe_load(f)

                if config is not None and not isinstance(config, dict):
                    errors.append(
                        f"Expected YAML mapping in unified_loop.yaml, got {type(config).__name__}"
                    )
                    return ValidationResult(
                        valid=False,
                        config_name="resource_limits",
                        errors=errors,
                        warnings=warnings,
                    )

                config_map = config or {}

                # Check safety thresholds
                safety = config_map.get("safety") or {}
                if not isinstance(safety, dict):
                    errors.append(
                        f"Expected YAML mapping under 'safety', got {type(safety).__name__}"
                    )
                    safety = {}

                # Memory limit check (should not exceed 80% of available)
                min_mem = safety.get("min_memory_gb")
                if min_mem is not None:
                    if not _is_finite_number(min_mem) or min_mem < 0:
                        errors.append(
                            f"safety.min_memory_gb must be a finite non-negative number, got {min_mem!r}"
                        )
                    elif min_mem > 0 and min_mem < 16:
                        warnings.append(f"safety.min_memory_gb={min_mem}GB is low - consider 32GB+ for production")

                # Overfitting threshold (should be reasonable)
                overfit = safety.get("overfit_threshold")
                if overfit is not None:
                    if not _is_finite_number(overfit) or overfit < 0:
                        errors.append(
                            f"safety.overfit_threshold must be a finite non-negative number, got {overfit!r}"
                        )
                    elif overfit > 0.3:
                        warnings.append(f"safety.overfit_threshold={overfit} is high - may allow overfitted models")

                # Check safeguards section for process limits
                safeguards = config_map.get("safeguards") or {}
                if not isinstance(safeguards, dict):
                    errors.append(
                        f"Expected YAML mapping under 'safeguards', got {type(safeguards).__name__}"
                    )
                    safeguards = {}

                max_python = safeguards.get("max_python_processes_per_host")
                if max_python is not None:
                    if not _is_int_value(max_python) or max_python < 0:
                        errors.append(
                            f"safeguards.max_python_processes_per_host must be a non-negative integer, got {max_python!r}"
                        )
                    elif max_python > 100:
                        warnings.append(f"safeguards.max_python_processes_per_host={max_python} is high - may cause resource exhaustion")

                max_selfplay = safeguards.get("max_selfplay_processes")
                if max_selfplay is not None:
                    if not _is_int_value(max_selfplay) or max_selfplay < 0:
                        errors.append(
                            f"safeguards.max_selfplay_processes must be a non-negative integer, got {max_selfplay!r}"
                        )
                    elif max_selfplay > 100:
                        warnings.append(f"safeguards.max_selfplay_processes={max_selfplay} is high")

                # Check resource limit consistency with resource_guard
                # Keep thresholds aligned with the canonical resource_guard limits.
                try:
                    from app.utils.resource_guard import LIMITS
                    if LIMITS:
                        # Verify consistency
                        if LIMITS.CPU_MAX_PERCENT != 80.0:
                            warnings.append(f"resource_guard.CPU_MAX_PERCENT={LIMITS.CPU_MAX_PERCENT} != 80%")
                        if LIMITS.MEMORY_MAX_PERCENT != 90.0:
                            warnings.append(f"resource_guard.MEMORY_MAX_PERCENT={LIMITS.MEMORY_MAX_PERCENT} != 90%")
                        if LIMITS.GPU_MAX_PERCENT != 80.0:
                            warnings.append(f"resource_guard.GPU_MAX_PERCENT={LIMITS.GPU_MAX_PERCENT} != 80%")
                        if LIMITS.DISK_MAX_PERCENT != 95.0:
                            warnings.append(f"resource_guard.DISK_MAX_PERCENT={LIMITS.DISK_MAX_PERCENT} != 95%")
                except ImportError:
                    warnings.append("resource_guard module not available - cannot verify limits")

            except yaml.YAMLError as e:
                errors.append(f"YAML parse error in unified_loop.yaml: {e}")
            except Exception as e:
                errors.append(f"Error reading unified_loop.yaml: {e}")

        return ValidationResult(
            valid=len(errors) == 0,
            config_name="resource_limits",
            errors=errors,
            warnings=warnings,
        )

    def _is_valid_host(self, host: str) -> bool:
        """Check if host is a valid IP or hostname."""
        # IP address pattern
        ip_pattern = r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$"
        if re.match(ip_pattern, host):
            parts = host.split(".")
            return all(0 <= int(p) <= 255 for p in parts)

        # Hostname pattern
        hostname_pattern = r"^[a-zA-Z0-9]([a-zA-Z0-9\-\.]*[a-zA-Z0-9])?$"
        return bool(re.match(hostname_pattern, host))

    def _is_valid_ip(self, ip: str) -> bool:
        """Check if string is a valid IPv4 address.

        Dec 30, 2025: Added for Tailscale IP validation.
        """
        ip_pattern = r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$"
        if not re.match(ip_pattern, ip):
            return False
        parts = ip.split(".")
        return all(0 <= int(p) <= 255 for p in parts)


def validate_all_configs(
    base_path: Path | None = None,
    *,
    include_unified_loop: bool = True,
    include_deprecated_hosts: bool = True,
) -> ValidationResult:
    """Convenience function to validate all configurations."""
    validator = ConfigValidator(base_path)
    return validator.validate_all(
        include_unified_loop=include_unified_loop,
        include_deprecated_hosts=include_deprecated_hosts,
    )


def validate_startup() -> bool:
    """Validate configurations at startup. Returns True if valid."""
    result = validate_all_configs()

    if result.warnings:
        for warning in result.warnings:
            print(f"[ConfigValidator] WARNING: {warning}")

    if not result.valid:
        for error in result.errors:
            print(f"[ConfigValidator] ERROR: {error}")
        return False

    print(f"[ConfigValidator] All configurations valid ({len(result.warnings)} warnings)")
    return True


if __name__ == "__main__":
    import sys

    result = validate_all_configs()

    print("=== Configuration Validation ===\n")

    if result.warnings:
        print("WARNINGS:")
        for w in result.warnings:
            print(f"  ⚠️  {w}")
        print()

    if result.errors:
        print("ERRORS:")
        for e in result.errors:
            print(f"  ✗ {e}")
        print()

    if result.valid:
        print("✓ All configurations valid")
        sys.exit(0)
    else:
        print("✗ Configuration validation failed")
        sys.exit(1)
