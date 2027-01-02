"""Tests for app.config.config_validator - Configuration Validation.

This module tests the configuration validation system including:
- ValidationResult dataclass
- ConfigValidator class
- validate_all_configs function
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from app.config.config_validator import (
    ConfigValidator,
    ValidationResult,
    validate_all_configs,
)


# =============================================================================
# ValidationResult Tests
# =============================================================================


class TestValidationResult:
    """Tests for ValidationResult dataclass."""

    def test_valid_result(self):
        """Should create valid result."""
        result = ValidationResult(valid=True, config_name="test.yaml")
        assert result.valid is True
        assert result.config_name == "test.yaml"
        assert result.errors == []
        assert result.warnings == []

    def test_invalid_result_with_errors(self):
        """Should create invalid result with errors."""
        result = ValidationResult(
            valid=False,
            config_name="test.yaml",
            errors=["Error 1", "Error 2"],
        )
        assert result.valid is False
        assert len(result.errors) == 2

    def test_result_with_warnings(self):
        """Should allow warnings on valid result."""
        result = ValidationResult(
            valid=True,
            config_name="test.yaml",
            warnings=["Warning 1"],
        )
        assert result.valid is True
        assert len(result.warnings) == 1

    def test_merge_two_valid(self):
        """Should merge two valid results."""
        r1 = ValidationResult(valid=True, config_name="a.yaml")
        r2 = ValidationResult(valid=True, config_name="b.yaml")
        merged = r1.merge(r2)
        assert merged.valid is True
        assert "a.yaml" in merged.config_name
        assert "b.yaml" in merged.config_name

    def test_merge_valid_and_invalid(self):
        """Should result in invalid when merging valid and invalid."""
        r1 = ValidationResult(valid=True, config_name="a.yaml")
        r2 = ValidationResult(valid=False, config_name="b.yaml", errors=["error"])
        merged = r1.merge(r2)
        assert merged.valid is False

    def test_merge_combines_errors(self):
        """Should combine errors from both results."""
        r1 = ValidationResult(valid=False, config_name="a.yaml", errors=["e1"])
        r2 = ValidationResult(valid=False, config_name="b.yaml", errors=["e2"])
        merged = r1.merge(r2)
        assert len(merged.errors) == 2
        assert "e1" in merged.errors
        assert "e2" in merged.errors

    def test_merge_combines_warnings(self):
        """Should combine warnings from both results."""
        r1 = ValidationResult(valid=True, config_name="a.yaml", warnings=["w1"])
        r2 = ValidationResult(valid=True, config_name="b.yaml", warnings=["w2"])
        merged = r1.merge(r2)
        assert len(merged.warnings) == 2

    def test_config_path_optional(self):
        """Should allow config_path to be None."""
        result = ValidationResult(valid=True, config_name="test")
        assert result.config_path is None


# =============================================================================
# ConfigValidator Tests
# =============================================================================


class TestConfigValidator:
    """Tests for ConfigValidator class."""

    def test_init_default_path(self):
        """Should use default base path."""
        validator = ConfigValidator()
        assert validator.base_path is not None

    def test_init_custom_path(self):
        """Should accept custom base path."""
        custom_path = Path("/custom/path")
        validator = ConfigValidator(base_path=custom_path)
        assert validator.base_path == custom_path

    def test_validate_missing_unified_loop(self):
        """Should report error for missing unified_loop.yaml."""
        with tempfile.TemporaryDirectory() as tmpdir:
            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_unified_loop_config()
            assert result.valid is False
            assert any("not found" in e for e in result.errors)

    def test_validate_empty_unified_loop(self):
        """Should report error for empty config file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()
            config_file = config_dir / "unified_loop.yaml"
            config_file.write_text("")

            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_unified_loop_config()
            assert result.valid is False
            assert any("empty" in e.lower() for e in result.errors)

    def test_validate_valid_unified_loop(self):
        """Should pass for valid config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()
            config_file = config_dir / "unified_loop.yaml"
            config_file.write_text("""
data_ingestion:
  poll_interval_seconds: 300
evaluation:
  shadow_interval_seconds: 600
  games_per_shadow_match: 10
training:
  min_games_for_training: 1000
promotion:
  elo_threshold: 50
""")

            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_unified_loop_config()
            assert result.valid is True
            assert len(result.errors) == 0

    def test_validate_missing_required_sections(self):
        """Should report error for missing required sections."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()
            config_file = config_dir / "unified_loop.yaml"
            config_file.write_text("""
data_ingestion:
  poll_interval_seconds: 300
""")

            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_unified_loop_config()
            assert result.valid is False
            assert any("evaluation" in e for e in result.errors)
            assert any("training" in e for e in result.errors)
            assert any("promotion" in e for e in result.errors)

    def test_validate_warns_on_low_poll_interval(self):
        """Should warn on low poll interval."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()
            config_file = config_dir / "unified_loop.yaml"
            config_file.write_text("""
data_ingestion:
  poll_interval_seconds: 5
evaluation:
  games_per_shadow_match: 10
training:
  min_games_for_training: 1000
promotion:
  elo_threshold: 50
""")

            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_unified_loop_config()
            assert any("poll_interval" in w and "high load" in w for w in result.warnings)

    def test_validate_errors_on_low_games_per_match(self):
        """Should error on games_per_shadow_match < 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()
            config_file = config_dir / "unified_loop.yaml"
            config_file.write_text("""
data_ingestion:
  poll_interval_seconds: 300
evaluation:
  games_per_shadow_match: 1
training:
  min_games_for_training: 1000
promotion:
  elo_threshold: 50
""")

            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_unified_loop_config()
            assert result.valid is False
            assert any("games_per_shadow_match" in e for e in result.errors)

    def test_validate_remote_hosts_optional(self):
        """Should not fail if remote_hosts.yaml is missing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()

            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_remote_hosts()
            assert result.valid is True

    def test_validate_distributed_hosts_skips_low_memory_warning_for_proxy_only_host(self):
        """Proxy-only relay hosts should not warn on intentionally tiny memory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()
            (config_dir / "distributed_hosts.yaml").write_text(
                """
hosts:
  aws-proxy:
    ssh_host: 3.147.65.95
    ssh_user: ec2-user
    memory_gb: 1
    role: proxy
    selfplay_enabled: false
    training_enabled: false
    p2p_enabled: false
"""
            )

            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_distributed_hosts()
            assert result.valid is True
            assert all("low memory" not in warning for warning in result.warnings)

    def test_validate_distributed_hosts_keeps_low_memory_warning_for_active_host(self):
        """Active hosts should still warn when memory is implausibly low."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()
            (config_dir / "distributed_hosts.yaml").write_text(
                """
hosts:
  tiny-worker:
    ssh_host: 100.64.0.2
    ssh_user: ubuntu
    memory_gb: 1
    role: gpu_training_selfplay
    selfplay_enabled: true
    training_enabled: true
    p2p_enabled: true
"""
            )

            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_distributed_hosts()
            assert any("low memory" in warning for warning in result.warnings)

    def test_validate_all_with_missing_configs(self):
        """Should validate all configs and report issues."""
        with tempfile.TemporaryDirectory() as tmpdir:
            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_all()
            # Missing unified_loop.yaml should cause failure
            assert result.valid is False

    def test_validate_all_can_skip_unified_loop_for_inference_only(self):
        """Inference-only validation should not require unified_loop.yaml."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()
            (config_dir / "distributed_hosts.yaml").write_text(
                """
hosts:
  test-node:
    tailscale_ip: 100.64.0.1
    ssh_user: ubuntu
"""
            )
            (config_dir / "hyperparameters.json").write_text('{"configs": {}}')
            (config_dir / "remote_hosts.yaml").write_text("legacy: true\n")

            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_all(
                include_unified_loop=False,
                include_deprecated_hosts=False,
            )
            assert result.valid is True
            assert all("unified_loop" not in error for error in result.errors)
            assert all("remote_hosts.yaml" not in warning for warning in result.warnings)


# =============================================================================
# validate_all_configs Tests
# =============================================================================


class TestValidateAllConfigs:
    """Tests for validate_all_configs function."""

    def test_returns_validation_result(self):
        """Should return a ValidationResult."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = validate_all_configs(base_path=Path(tmpdir))
            assert isinstance(result, ValidationResult)

    def test_default_path_is_used(self):
        """Should use default path when none provided."""
        # This will validate the actual config files
        result = validate_all_configs()
        assert isinstance(result, ValidationResult)
        # Result validity depends on actual config state

    def test_wrapper_supports_skipping_unified_loop(self):
        """Wrapper should expose the inference-only skip flag."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()
            (config_dir / "distributed_hosts.yaml").write_text(
                """
hosts:
  test-node:
    tailscale_ip: 100.64.0.1
    ssh_user: ubuntu
"""
            )
            (config_dir / "hyperparameters.json").write_text('{"configs": {}}')
            (config_dir / "remote_hosts.yaml").write_text("legacy: true\n")

            result = validate_all_configs(
                base_path=Path(tmpdir),
                include_unified_loop=False,
                include_deprecated_hosts=False,
            )
            assert result.valid is True


# =============================================================================
# Integration Tests
# =============================================================================


class TestConfigValidatorIntegration:
    """Integration tests for ConfigValidator."""

    def test_full_validation_workflow(self):
        """Test complete validation workflow."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()

            # Create valid unified_loop.yaml
            (config_dir / "unified_loop.yaml").write_text("""
data_ingestion:
  poll_interval_seconds: 300
  max_concurrent_syncs: 5
evaluation:
  shadow_interval_seconds: 600
  games_per_shadow_match: 10
training:
  min_games_for_training: 1000
  epochs: 20
promotion:
  elo_threshold: 50
  min_games_evaluated: 100
""")

            validator = ConfigValidator(base_path=Path(tmpdir))

            # Validate unified_loop
            ul_result = validator.validate_unified_loop_config()
            assert ul_result.valid is True

            # Validate hyperparameters - it's optional and may look for .json
            # so we just check that it returns a ValidationResult
            hp_result = validator.validate_hyperparameters()
            assert isinstance(hp_result, ValidationResult)

    def test_yaml_parse_error_handled(self):
        """Should handle YAML parse errors gracefully."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            config_dir.mkdir()

            # Create invalid YAML
            (config_dir / "unified_loop.yaml").write_text("""
invalid: yaml: content:
  - not: valid
  indentation problems here
""")

            validator = ConfigValidator(base_path=Path(tmpdir))
            result = validator.validate_unified_loop_config()
            assert result.valid is False
            assert any("YAML" in e or "parse" in e.lower() for e in result.errors)


class TestConfigValidatorHardening:
    """Regression tests for inference-only startup, malformed roots, symlinks, and standalone CLI."""

    def test_inference_only_skips_broken_unified_loop_in_resource_limits(
        self, tmp_path: Path
    ) -> None:
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "distributed_hosts.yaml").write_text(
            "hosts:\n  node-1:\n    tailscale_ip: 100.64.0.1\n    ssh_user: ubuntu\n",
            encoding="utf-8",
        )
        (config_dir / "hyperparameters.json").write_text('{"configs": {}}', encoding="utf-8")
        # Broken/empty unified_loop.yaml must not fail inference-only startup validation.
        (config_dir / "unified_loop.yaml").write_text("{bad: yaml: [", encoding="utf-8")

        validator = ConfigValidator(base_path=tmp_path)
        result = validator.validate_all(
            include_unified_loop=False,
            include_deprecated_hosts=False,
        )
        assert result.valid is True
        assert result.errors == []

    def test_empty_distributed_hosts_records_error(self, tmp_path: Path) -> None:
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "distributed_hosts.yaml").write_text("", encoding="utf-8")

        result = ConfigValidator(base_path=tmp_path).validate_distributed_hosts()
        assert result.valid is False
        assert any("empty" in e.lower() for e in result.errors)

    def test_non_dict_roots_and_null_sections_handled_cleanly(self, tmp_path: Path) -> None:
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        validator = ConfigValidator(base_path=tmp_path)

        # List YAML matching required section names must be rejected as non-mapping.
        (config_dir / "unified_loop.yaml").write_text(
            "- data_ingestion\n- evaluation\n- training\n- promotion\n",
            encoding="utf-8",
        )
        ul = validator.validate_unified_loop_config()
        assert ul.valid is False
        assert any("mapping" in e.lower() for e in ul.errors)

        # Empty unified_loop.yaml and null sections must not raise AttributeError in resource_limits.
        (config_dir / "unified_loop.yaml").write_text("", encoding="utf-8")
        rl_empty = validator.validate_resource_limits()
        assert rl_empty.valid is True

        (config_dir / "unified_loop.yaml").write_text(
            "safety: null\nsafeguards: null\n",
            encoding="utf-8",
        )
        rl_null = validator.validate_resource_limits()
        assert rl_null.valid is True

        # Null host entry must produce a host-specific error and still validate later hosts.
        (config_dir / "distributed_hosts.yaml").write_text(
            "hosts:\n  bad-node: null\n  missing-ip: {}\n",
            encoding="utf-8",
        )
        dh = validator.validate_distributed_hosts()
        assert dh.valid is False
        assert any("bad-node" in e for e in dh.errors)
        assert any("missing-ip" in e for e in dh.errors)

        # JSON array root and null configs must be handled cleanly.
        (config_dir / "hyperparameters.json").write_text("[]", encoding="utf-8")
        hp_list = validator.validate_hyperparameters()
        assert hp_list.valid is False
        assert any("object" in e.lower() or "mapping" in e.lower() for e in hp_list.errors)

        (config_dir / "hyperparameters.json").write_text('{"configs": null}', encoding="utf-8")
        hp_null = validator.validate_hyperparameters()
        assert hp_null.valid is True
        assert any("no board" in w.lower() for w in hp_null.warnings)

        # Null thresholds in elo_alerts.yml must not raise AttributeError; non-mapping must fail.
        (config_dir / "elo_alerts.yml").write_text("thresholds: null\n", encoding="utf-8")
        ea_null = validator.validate_elo_alerts()
        assert ea_null.valid is True

        (config_dir / "elo_alerts.yml").write_text("- bad\n", encoding="utf-8")
        ea_list = validator.validate_elo_alerts()
        assert ea_list.valid is False
        assert any("mapping" in e.lower() for e in ea_list.errors)

    def test_broken_symlink_elo_alerts_reports_error(self, tmp_path: Path) -> None:
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "distributed_hosts.yaml").write_text(
            "hosts:\n  node-1:\n    tailscale_ip: 100.64.0.1\n    ssh_user: ubuntu\n",
            encoding="utf-8",
        )
        (config_dir / "hyperparameters.json").write_text('{"configs": {}}', encoding="utf-8")
        broken = config_dir / "elo_alerts.yml"
        broken.symlink_to(config_dir / "missing_alerts.yml")

        validator = ConfigValidator(base_path=tmp_path)
        ea = validator.validate_elo_alerts()
        assert ea.valid is False
        assert ea.config_path == str(broken)
        assert ea.errors

        combined = validator.validate_all(
            include_unified_loop=False,
            include_deprecated_hosts=False,
        )
        assert combined.valid is False

    def test_standalone_cli_runs_without_pythonpath(self) -> None:
        import os
        import subprocess
        import sys

        from app.config import config_validator

        script = Path(config_validator.__file__).resolve()
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=script.parents[2],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert "ModuleNotFoundError" not in proc.stderr
        assert "=== Configuration Validation ===" in proc.stdout

    def test_validate_hyperparameters_inspects_nested_hyperparameters_block(
        self, tmp_path: Path
    ) -> None:
        """Real hyperparameters.json nests learning_rate/batch_size under 'hyperparameters'."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "hyperparameters.json").write_text(
            '{"configs": {'
            '"square8_2p": {"hyperparameters": {"learning_rate": 0.5, "batch_size": 16}},'
            '"hex8_2p": {"hyperparameters": "bad"}'
            "}}",
            encoding="utf-8",
        )

        result = ConfigValidator(base_path=tmp_path).validate_hyperparameters()
        assert result.valid is False
        assert any("square8_2p" in w and "learning_rate" in w for w in result.warnings)
        assert any("square8_2p" in w and "batch_size" in w for w in result.warnings)
        assert any("hex8_2p" in e and "hyperparameters" in e for e in result.errors)

    def test_validate_hyperparameters_rejects_negative_nan_bool_and_non_numeric(
        self, tmp_path: Path
    ) -> None:
        """Negative, NaN, Inf, bool, and non-numeric hyperparameters must fail per config."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "hyperparameters.json").write_text(
            '{"configs": {'
            '"square8_2p": {"hyperparameters": {"learning_rate": -0.001, "batch_size": true}},'
            '"square8_3p": {"hyperparameters": {"learning_rate": NaN, "c_puct": Infinity}},'
            '"square8_4p": {"learning_rate": "0.001", "batch_size": -16},'
            '"hex8_2p": {"hyperparameters": {"learning_rate": 0.0001, "batch_size": 256}}'
            "}}",
            encoding="utf-8",
        )

        result = ConfigValidator(base_path=tmp_path).validate_hyperparameters()
        assert result.valid is False
        assert any("square8_2p" in e and "learning_rate" in e for e in result.errors)
        assert any("square8_2p" in e and "batch_size" in e for e in result.errors)
        assert any("square8_3p" in e and "learning_rate" in e for e in result.errors)
        assert any("square8_3p" in e and "c_puct" in e for e in result.errors)
        assert any("square8_4p" in e and "learning_rate" in e for e in result.errors)
        assert any("square8_4p" in e and "batch_size" in e for e in result.errors)
        assert all("hex8_2p" not in e for e in result.errors)

    def test_validate_elo_alerts_rejects_non_finite_bool_and_string_thresholds(
        self, tmp_path: Path
    ) -> None:
        """Alert thresholds must be finite non-boolean non-negative numbers."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "elo_alerts.yml").write_text(
            "thresholds:\n"
            "  nan_thresh: .nan\n"
            "  inf_thresh: .inf\n"
            "  bool_thresh: true\n"
            "  str_thresh: '10'\n"
            "  ok_thresh: 25\n",
            encoding="utf-8",
        )

        result = ConfigValidator(base_path=tmp_path).validate_elo_alerts()
        assert result.valid is False
        assert any("nan_thresh" in e for e in result.errors)
        assert any("inf_thresh" in e for e in result.errors)
        assert any("bool_thresh" in e for e in result.errors)
        assert any("str_thresh" in e for e in result.errors)
        assert all("ok_thresh" not in e for e in result.errors)

    def test_validate_unified_loop_handles_non_mapping_sections_and_bad_games(
        self, tmp_path: Path
    ) -> None:
        """Non-mapping sections and NaN/bool games_per_shadow_match must record explicit errors."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "unified_loop.yaml").write_text(
            "data_ingestion: null\n"
            "evaluation:\n"
            "  games_per_shadow_match: .nan\n"
            "training: []\n"
            "promotion:\n"
            "  elo_threshold: 50\n",
            encoding="utf-8",
        )

        result = ConfigValidator(base_path=tmp_path).validate_unified_loop_config()
        assert result.valid is False
        assert any("data_ingestion" in e and "mapping" in e.lower() for e in result.errors)
        assert any("games_per_shadow_match" in e for e in result.errors)
        assert any("training" in e and "mapping" in e.lower() for e in result.errors)

    def test_validate_database_paths_rejects_regular_file_at_dir_path(
        self, tmp_path: Path
    ) -> None:
        """A regular file where a required database directory belongs must fail validation."""
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "games").write_text("not a directory", encoding="utf-8")

        result = ConfigValidator(base_path=tmp_path).validate_database_paths()
        assert result.valid is False
        assert any("games" in e and "directory" in e.lower() for e in result.errors)

    def test_repo_hyperparameters_json_validates_cleanly(self) -> None:
        """Checked-in config/hyperparameters.json must pass validation with nested checks active."""
        result = ConfigValidator().validate_hyperparameters()
        assert result.valid is True
        assert result.errors == []
        assert result.warnings == []

    def test_validate_distributed_hosts_handles_null_and_non_numeric_fields_without_skipping_later_hosts(
        self, tmp_path: Path
    ) -> None:
        """Null/non-numeric host fields must not raise TypeError/AttributeError and skip later hosts."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "distributed_hosts.yaml").write_text(
            "hosts:\n"
            "  node-1:\n"
            "    ssh_host: 100.64.0.1\n"
            "    ssh_user: ubuntu\n"
            "    provider: null\n"
            "    memory_gb: '32GB'\n"
            "    gpu:\n"
            "      vram_gb: .nan\n"
            "  node-2:\n"
            "    ssh_user: ubuntu\n",
            encoding="utf-8",
        )

        result = ConfigValidator(base_path=tmp_path).validate_distributed_hosts()
        assert result.valid is False
        assert any("node-1" in e and "memory_gb" in e for e in result.errors)
        assert any("node-1" in e and "vram_gb" in e for e in result.errors)
        assert any("node-2" in e and "ssh_host" in e for e in result.errors)

    def test_validate_resource_limits_handles_null_and_non_numeric_yaml_fields(
        self, tmp_path: Path
    ) -> None:
        """Null or non-numeric safety/safeguards fields must report explicit errors, not crash."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "unified_loop.yaml").write_text(
            "safety:\n"
            "  min_memory_gb: null\n"
            "  overfit_threshold: '0.2'\n"
            "safeguards:\n"
            "  max_python_processes_per_host: null\n"
            "  max_selfplay_processes: .nan\n",
            encoding="utf-8",
        )

        result = ConfigValidator(base_path=tmp_path).validate_resource_limits()
        assert result.valid is False
        assert any("overfit_threshold" in e for e in result.errors)
        assert any("max_selfplay_processes" in e for e in result.errors)
        assert all("Error reading unified_loop.yaml" not in e for e in result.errors)
