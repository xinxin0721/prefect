from __future__ import annotations

from typing import Any

import pytest
from rich.console import Console

from prefect.cli.deploy._config import _apply_cli_options_to_deploy_config


@pytest.fixture
def console() -> Console:
    return Console()


class TestApplyCliOptionsJobVariablesMerge:
    """CLI --job-variable values should merge into existing YAML job_variables,
    overriding same-name keys while preserving keys that only exist in YAML."""

    def _apply(
        self,
        deploy_config: dict[str, Any],
        variables: list[str],
        console: Console,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cli_options: dict[str, Any] = {"variables": variables}
        return _apply_cli_options_to_deploy_config(
            deploy_config, cli_options, console=console
        )

    def test_cli_variables_merge_with_existing_yaml_job_variables(
        self, console: Console
    ):
        deploy_config: dict[str, Any] = {
            "work_pool": {
                "name": "test-pool",
                "job_variables": {
                    "image": "my-repo/my-image:latest",
                    "env": {"KEY": "value"},
                },
            }
        }

        result, variable_overrides = self._apply(
            deploy_config, ["cpu=2", '{"memory":"4Gi"}'], console
        )

        jv = result["work_pool"]["job_variables"]
        # YAML-only keys preserved
        assert jv["image"] == "my-repo/my-image:latest"
        assert jv["env"] == {"KEY": "value"}
        # CLI keys added
        assert jv["cpu"] == "2"
        assert jv["memory"] == "4Gi"
        # variable_overrides contains only CLI-provided values
        assert variable_overrides == {"cpu": "2", "memory": "4Gi"}

    def test_cli_variables_override_same_name_yaml_keys(self, console: Console):
        deploy_config: dict[str, Any] = {
            "work_pool": {
                "name": "test-pool",
                "job_variables": {
                    "image": "old-image:v1",
                    "env": {"OLD": "value"},
                },
            }
        }

        result, _ = self._apply(
            deploy_config, ["image=new-image:v2"], console
        )

        jv = result["work_pool"]["job_variables"]
        assert jv["image"] == "new-image:v2"
        # non-overlapping key preserved
        assert jv["env"] == {"OLD": "value"}

    def test_json_object_overrides_same_name_yaml_key(self, console: Console):
        deploy_config: dict[str, Any] = {
            "work_pool": {
                "name": "test-pool",
                "job_variables": {
                    "resources": {"limits": {"cpu": 1}},
                    "image": "keep-me",
                },
            }
        }

        result, _ = self._apply(
            deploy_config,
            ['{"resources":{"limits":{"cpu":4,"memory":"8Gi"}}}'],
            console,
        )

        jv = result["work_pool"]["job_variables"]
        assert jv["resources"] == {"limits": {"cpu": 4, "memory": "8Gi"}}
        assert jv["image"] == "keep-me"

    def test_cli_variables_when_no_existing_job_variables(self, console: Console):
        deploy_config: dict[str, Any] = {
            "work_pool": {"name": "test-pool"}
        }

        result, _ = self._apply(deploy_config, ["cpu=2"], console)

        assert result["work_pool"]["job_variables"] == {"cpu": "2"}

    def test_cli_variables_when_no_existing_work_pool(self, console: Console):
        deploy_config: dict[str, Any] = {}

        result, _ = self._apply(deploy_config, ["cpu=2"], console)

        assert result["work_pool"]["job_variables"] == {"cpu": "2"}
