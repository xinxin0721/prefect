"""Tests for deploy config CLI option merging, especially job_variables."""

from unittest.mock import MagicMock

import pytest

from prefect.cli.deploy._config import _apply_cli_options_to_deploy_config


@pytest.fixture
def console() -> MagicMock:
    return MagicMock()


class TestApplyCliOptionsJobVariablesMerging:
    """CLI --variable should override same-name keys but preserve
    existing YAML job_variables that are not specified on the CLI.

    Regression test: previously the function checked the wrong key
    ("variables" instead of "job_variables"), which caused it to
    unconditionally reset job_variables to an empty dict.
    """

    def test_key_value_variable_preserves_existing_job_variables(
        self, console: MagicMock
    ):
        deploy_config = {
            "work_pool": {
                "name": "my-pool",
                "job_variables": {
                    "image": "my-image:latest",
                    "env": {"FOO": "bar"},
                },
            },
        }
        cli_options = {
            "variables": ["cpu=2"],
        }

        result, overrides = _apply_cli_options_to_deploy_config(
            deploy_config, cli_options, console=console
        )

        job_vars = result["work_pool"]["job_variables"]
        # CLI variable applied
        assert job_vars["cpu"] == "2"
        # YAML values preserved
        assert job_vars["image"] == "my-image:latest"
        assert job_vars["env"] == {"FOO": "bar"}
        # Override tracking
        assert overrides == {"cpu": "2"}

    def test_json_object_variable_preserves_existing_job_variables(
        self, console: MagicMock
    ):
        deploy_config = {
            "work_pool": {
                "name": "my-pool",
                "job_variables": {
                    "image": "my-image:latest",
                    "cpu": "1",
                },
            },
        }
        cli_options = {
            "variables": ['{"memory": "4Gi", "cpu": "4"}'],
        }

        result, overrides = _apply_cli_options_to_deploy_config(
            deploy_config, cli_options, console=console
        )

        job_vars = result["work_pool"]["job_variables"]
        # CLI JSON values applied (cpu overridden)
        assert job_vars["memory"] == "4Gi"
        assert job_vars["cpu"] == "4"
        # YAML-only value preserved
        assert job_vars["image"] == "my-image:latest"
        assert overrides == {"memory": "4Gi", "cpu": "4"}

    def test_mixed_key_value_and_json_variables_preserve_yaml(
        self, console: MagicMock
    ):
        deploy_config = {
            "work_pool": {
                "name": "my-pool",
                "job_variables": {
                    "image": "my-image:latest",
                    "env": {"FOO": "bar"},
                },
            },
        }
        cli_options = {
            "variables": ["cpu=2", '{"memory": "4Gi"}'],
        }

        result, overrides = _apply_cli_options_to_deploy_config(
            deploy_config, cli_options, console=console
        )

        job_vars = result["work_pool"]["job_variables"]
        assert job_vars["cpu"] == "2"
        assert job_vars["memory"] == "4Gi"
        assert job_vars["image"] == "my-image:latest"
        assert job_vars["env"] == {"FOO": "bar"}
        assert overrides == {"cpu": "2", "memory": "4Gi"}

    def test_cli_variable_overrides_same_name_yaml_key(self, console: MagicMock):
        deploy_config = {
            "work_pool": {
                "name": "my-pool",
                "job_variables": {
                    "image": "old-image:v1",
                    "cpu": "1",
                },
            },
        }
        cli_options = {
            "variables": ["image=new-image:v2"],
        }

        result, _ = _apply_cli_options_to_deploy_config(
            deploy_config, cli_options, console=console
        )

        job_vars = result["work_pool"]["job_variables"]
        assert job_vars["image"] == "new-image:v2"
        assert job_vars["cpu"] == "1"

    def test_no_existing_job_variables_creates_dict(self, console: MagicMock):
        deploy_config = {
            "work_pool": {
                "name": "my-pool",
            },
        }
        cli_options = {
            "variables": ["cpu=2"],
        }

        result, _ = _apply_cli_options_to_deploy_config(
            deploy_config, cli_options, console=console
        )

        assert result["work_pool"]["job_variables"] == {"cpu": "2"}
