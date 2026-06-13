"""Tests for deploy config parsing and unknown-field diagnostics.

Covers ``_detect_and_remove_unknown_fields`` and the end-to-end behaviour of
``_load_deploy_configs_and_actions`` with respect to typos / unknown keys in
prefect.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from prefect.cli.deploy._config import (
    _detect_and_remove_unknown_fields,
    _load_deploy_configs_and_actions,
)


@pytest.fixture
def console() -> MagicMock:
    return MagicMock()


def _printed_text(console: MagicMock) -> str:
    """Join all ``console.print`` calls into one string for easy assertion."""
    return "\n".join(str(call.args[0]) for call in console.print.call_args_list)


# ──────────────────────────────────────────────────────────────────────────────
# _detect_and_remove_unknown_fields – unit tests
# ──────────────────────────────────────────────────────────────────────────────


class TestDetectUnknownTopLevelFields:
    def test_unknown_top_level_field_is_reported_and_removed(
        self, console: MagicMock
    ):
        raw: dict[str, Any] = {
            "deployment": [{"name": "d1"}],  # typo: should be "deployments"
            "deployments": [{"name": "d2", "entrypoint": "f.py:g"}],
        }

        result = _detect_and_remove_unknown_fields(raw, console=console)

        assert "deployment" not in result
        assert "deployments" in result
        text = _printed_text(console)
        assert "deployment" in text
        assert "Unknown top-level field" in text

    def test_multiple_unknown_top_level_fields(self, console: MagicMock):
        raw: dict[str, Any] = {
            "deployment": [],
            "workpool": "my-pool",
            "deployments": [],
        }

        result = _detect_and_remove_unknown_fields(raw, console=console)

        assert "deployment" not in result
        assert "workpool" not in result
        assert "deployments" in result
        text = _printed_text(console)
        assert "deployment" in text
        assert "workpool" in text

    def test_no_warning_when_all_top_level_fields_valid(
        self, console: MagicMock
    ):
        raw: dict[str, Any] = {
            "name": "my-project",
            "deployments": [],
            "build": [],
            "push": [],
            "pull": [],
        }

        _detect_and_remove_unknown_fields(raw, console=console)

        console.print.assert_not_called()

    def test_prefect_version_alias_is_recognised(self, console: MagicMock):
        raw: dict[str, Any] = {"prefect-version": "3.0.0", "deployments": []}

        _detect_and_remove_unknown_fields(raw, console=console)

        console.print.assert_not_called()


class TestDetectUnknownDeploymentFields:
    def test_unknown_deployment_field_is_reported_and_deployment_skipped(
        self, console: MagicMock
    ):
        raw: dict[str, Any] = {
            "deployments": [
                {
                    "name": "my-deploy",
                    "workpool": {"name": "pool"},  # typo: should be "work_pool"
                    "entrypoint": "f.py:g",
                }
            ]
        }

        result = _detect_and_remove_unknown_fields(raw, console=console)

        # The deployment with the unknown field should be removed
        assert result["deployments"] == []
        text = _printed_text(console)
        assert "workpool" in text
        assert "my-deploy" in text
        assert "Unknown field" in text

    def test_unknown_field_with_unnamed_deployment_uses_index(
        self, console: MagicMock
    ):
        raw: dict[str, Any] = {
            "deployments": [
                {"workpool": "pool", "entrypoint": "f.py:g"},  # no "name"
            ]
        }

        result = _detect_and_remove_unknown_fields(raw, console=console)

        assert result["deployments"] == []
        text = _printed_text(console)
        assert "#0" in text

    def test_valid_deployments_are_preserved(self, console: MagicMock):
        raw: dict[str, Any] = {
            "deployments": [
                {"name": "good", "entrypoint": "f.py:g"},
                {"name": "bad", "workpool": "pool"},
                {"name": "also-good", "flow_name": "my_flow"},
            ]
        }

        result = _detect_and_remove_unknown_fields(raw, console=console)

        names = [d["name"] for d in result["deployments"]]
        assert names == ["good", "also-good"]
        # Only one warning, for the bad deployment
        text = _printed_text(console)
        assert "bad" in text
        assert "workpool" in text

    def test_no_warning_when_all_deployment_fields_valid(
        self, console: MagicMock
    ):
        raw: dict[str, Any] = {
            "deployments": [
                {
                    "name": "d1",
                    "entrypoint": "f.py:g",
                    "work_pool": {"name": "pool"},
                    "tags": ["prod"],
                }
            ]
        }

        _detect_and_remove_unknown_fields(raw, console=console)

        console.print.assert_not_called()

    def test_action_step_dicts_are_not_inspected(self, console: MagicMock):
        """build/push/pull action-step parameter dicts may carry arbitrary
        user-defined keys (function arguments). These must not be flagged."""
        raw: dict[str, Any] = {
            "build": [
                {
                    "prefect_docker.deployments.steps.build_docker_image": {
                        "image_name": "my-image",
                        "tag": "latest",
                        "dockerfile": "auto",
                    }
                }
            ],
            "deployments": [
                {
                    "name": "d1",
                    "entrypoint": "f.py:g",
                    "push": [
                        {
                            "prefect_docker.deployments.steps.push_docker_image": {
                                "image_name": "my-image",
                                "custom_param": "value",
                            }
                        }
                    ],
                }
            ],
        }

        _detect_and_remove_unknown_fields(raw, console=console)

        console.print.assert_not_called()
        # The build action and deployment push action should be intact
        assert len(raw["build"]) == 1
        assert len(raw["deployments"][0]["push"]) == 1

    def test_non_dict_deployment_item_is_removed(self, console: MagicMock):
        """If a deployment item is not a dict (e.g. None or a string),
        it is invalid and should be removed without crashing."""
        raw: dict[str, Any] = {
            "deployments": [
                None,
                "bad-item",
                {"name": "good", "entrypoint": "f.py:g"},
            ]
        }

        result = _detect_and_remove_unknown_fields(raw, console=console)

        # Non-dict items are removed; valid dict items are preserved
        assert len(result["deployments"]) == 1
        assert result["deployments"][0]["name"] == "good"
        # No warnings for non-dict items (they fail Pydantic validation later)
        console.print.assert_not_called()


class TestDetectBothLevels:
    def test_top_level_and_deployment_unknown_fields_both_reported(
        self, console: MagicMock
    ):
        raw: dict[str, Any] = {
            "deployment": [],  # top-level typo
            "deployments": [
                {"name": "d1", "workpool": "pool"},  # deployment-level typo
            ],
        }

        result = _detect_and_remove_unknown_fields(raw, console=console)

        assert "deployment" not in result
        assert result["deployments"] == []
        text = _printed_text(console)
        assert "Unknown top-level field" in text
        assert "deployment" in text  # the unknown top-level key
        assert "workpool" in text    # the unknown deployment key


# ──────────────────────────────────────────────────────────────────────────────
# _load_deploy_configs_and_actions – integration tests
# ──────────────────────────────────────────────────────────────────────────────


def _write_prefect_yaml(tmp_path: Path, content: dict[str, Any]) -> Path:
    """Write a prefect.yaml into *tmp_path* and return its path."""
    p = tmp_path / "prefect.yaml"
    p.write_text(yaml.dump(content, default_flow_style=False))
    return p


class TestLoadDeployConfigsTopLevelDiagnostics:
    def test_top_level_typo_is_warned_and_valid_deployments_returned(
        self, tmp_path: Path, console: MagicMock
    ):
        path = _write_prefect_yaml(
            tmp_path,
            {
                "deployment": [{"name": "wrong"}],  # typo
                "deployments": [
                    {"name": "right", "entrypoint": "f.py:g"},
                ],
            },
        )

        deploy_configs, actions = _load_deploy_configs_and_actions(
            path, console=console
        )

        # The valid deployment is still returned
        assert len(deploy_configs) == 1
        assert deploy_configs[0]["name"] == "right"
        # A warning about the typo was printed
        text = _printed_text(console)
        assert "deployment" in text
        assert "Unknown top-level field" in text

    def test_unknown_top_level_field_with_no_valid_deployments(
        self, tmp_path: Path, console: MagicMock
    ):
        path = _write_prefect_yaml(
            tmp_path,
            {
                "deployment": [{"name": "only-typo"}],
            },
        )

        deploy_configs, actions = _load_deploy_configs_and_actions(
            path, console=console
        )

        assert deploy_configs == []
        text = _printed_text(console)
        assert "deployment" in text


class TestLoadDeployConfigsDeploymentDiagnostics:
    def test_deployment_level_typo_skips_that_deployment(
        self, tmp_path: Path, console: MagicMock
    ):
        path = _write_prefect_yaml(
            tmp_path,
            {
                "deployments": [
                    {
                        "name": "broken",
                        "workpool": {"name": "pool"},  # typo
                        "entrypoint": "f.py:g",
                    },
                    {
                        "name": "ok",
                        "entrypoint": "f.py:h",
                    },
                ],
            },
        )

        deploy_configs, actions = _load_deploy_configs_and_actions(
            path, console=console
        )

        names = [d["name"] for d in deploy_configs]
        assert "broken" not in names
        assert "ok" in names
        text = _printed_text(console)
        assert "workpool" in text
        assert "broken" in text

    def test_all_deployments_with_typos_yields_empty_list(
        self, tmp_path: Path, console: MagicMock
    ):
        path = _write_prefect_yaml(
            tmp_path,
            {
                "deployments": [
                    {"name": "a", "workpool": "x"},
                    {"name": "b", "entrypoint_typo": "f.py:g"},
                ],
            },
        )

        deploy_configs, actions = _load_deploy_configs_and_actions(
            path, console=console
        )

        assert deploy_configs == []
        text = _printed_text(console)
        assert "workpool" in text
        assert "entrypoint_typo" in text


class TestLoadDeployConfigsActionStepCustomKeys:
    def test_build_push_pull_action_params_are_not_flagged(
        self, tmp_path: Path, console: MagicMock
    ):
        """Action step function-parameter dicts may contain arbitrary keys."""
        path = _write_prefect_yaml(
            tmp_path,
            {
                "build": [
                    {
                        "prefect_docker.deployments.steps.build_docker_image": {
                            "image_name": "demo",
                            "tag": "latest",
                            "dockerfile": "Dockerfile",
                        }
                    }
                ],
                "push": [
                    {
                        "prefect_docker.deployments.steps.push_docker_image": {
                            "image_name": "demo",
                        }
                    }
                ],
                "pull": [
                    {
                        "prefect.deployments.steps.git_clone": {
                            "repository": "https://github.com/org/repo",
                            "branch": "main",
                        }
                    }
                ],
                "deployments": [
                    {
                        "name": "d1",
                        "entrypoint": "f.py:g",
                        "build": [
                            {
                                "some.custom.step": {
                                    "custom_arg_1": "a",
                                    "custom_arg_2": "b",
                                }
                            }
                        ],
                    }
                ],
            },
        )

        deploy_configs, actions = _load_deploy_configs_and_actions(
            path, console=console
        )

        # No warnings should have been printed
        console.print.assert_not_called()
        # Actions should be preserved
        assert len(actions["build"]) == 1
        assert len(actions["push"]) == 1
        assert len(actions["pull"]) == 1
        # Deployment and its custom build step should be intact
        assert len(deploy_configs) == 1
        assert deploy_configs[0]["name"] == "d1"
        assert len(deploy_configs[0]["build"]) == 1


class TestLoadDeployConfigsCleanFile:
    def test_no_warnings_for_valid_config(
        self, tmp_path: Path, console: MagicMock
    ):
        path = _write_prefect_yaml(
            tmp_path,
            {
                "name": "my-project",
                "deployments": [
                    {
                        "name": "prod",
                        "entrypoint": "f.py:g",
                        "work_pool": {"name": "pool"},
                        "tags": ["production"],
                    }
                ],
            },
        )

        deploy_configs, actions = _load_deploy_configs_and_actions(
            path, console=console
        )

        console.print.assert_not_called()
        assert len(deploy_configs) == 1
        assert deploy_configs[0]["name"] == "prod"

    def test_empty_config_no_warnings(
        self, tmp_path: Path, console: MagicMock
    ):
        path = _write_prefect_yaml(tmp_path, {})

        deploy_configs, actions = _load_deploy_configs_and_actions(
            path, console=console
        )

        console.print.assert_not_called()
        assert deploy_configs == []
