"""Tests for unknown-field detection in prefect.yaml parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, call

import pytest
import yaml

from prefect.cli.deploy._config import (
    _check_unknown_fields,
    _load_deploy_configs_and_actions,
)


@pytest.fixture
def console() -> MagicMock:
    return MagicMock()


# ---------------------------------------------------------------------------
# _check_unknown_fields – top-level
# ---------------------------------------------------------------------------


class TestUnknownTopLevelFields:
    def test_warns_on_unknown_top_level_field(self, console: MagicMock):
        raw: dict[str, Any] = {
            "deployment": [{"name": "a"}],  # typo for 'deployments'
            "deployments": [{"name": "a"}],
        }
        _check_unknown_fields(raw, console=console)

        output = console.print.call_args_list[0][0][0]
        assert "deployment" in output
        assert "Unknown top-level field" in output

    def test_warns_on_multiple_unknown_top_level_fields(self, console: MagicMock):
        raw: dict[str, Any] = {
            "deployment": [],
            "builder": [],
            "deployments": [],
        }
        _check_unknown_fields(raw, console=console)

        output = console.print.call_args_list[0][0][0]
        assert "builder" in output
        assert "deployment" in output

    def test_no_warning_for_valid_top_level_fields(self, console: MagicMock):
        raw: dict[str, Any] = {
            "name": "my-project",
            "prefect-version": "3.0.0",
            "build": [],
            "push": [],
            "pull": [],
            "deployments": [],
        }
        _check_unknown_fields(raw, console=console)
        console.print.assert_not_called()

    def test_prefect_version_alias_accepted(self, console: MagicMock):
        """Both 'prefect_version' and 'prefect-version' should be accepted."""
        for key in ("prefect_version", "prefect-version"):
            console.reset_mock()
            raw: dict[str, Any] = {key: "3.0.0", "deployments": []}
            _check_unknown_fields(raw, console=console)
            console.print.assert_not_called()


# ---------------------------------------------------------------------------
# _check_unknown_fields – deployment-level
# ---------------------------------------------------------------------------


class TestUnknownDeploymentFields:
    def test_warns_and_skips_deployment_with_unknown_field(self, console: MagicMock):
        raw: dict[str, Any] = {
            "deployments": [
                {"name": "good", "entrypoint": "flow.py:fn"},
                {"name": "bad", "workpool": {"name": "p"}},  # typo
            ]
        }
        result = _check_unknown_fields(raw, console=console)

        # 'bad' deployment removed
        assert len(result["deployments"]) == 1
        assert result["deployments"][0]["name"] == "good"

        # warning printed
        output = console.print.call_args_list[0][0][0]
        assert "bad" in output
        assert "workpool" in output
        assert "Skipping" in output

    def test_unnamed_deployment_uses_index(self, console: MagicMock):
        raw: dict[str, Any] = {
            "deployments": [
                {"entrypoint": "flow.py:fn", "workpool": {"name": "p"}},
            ]
        }
        result = _check_unknown_fields(raw, console=console)

        assert len(result["deployments"]) == 0
        output = console.print.call_args_list[0][0][0]
        assert "#0" in output

    def test_multiple_unknown_fields_listed(self, console: MagicMock):
        raw: dict[str, Any] = {
            "deployments": [
                {
                    "name": "bad",
                    "workpool": {"name": "p"},
                    "entrypoints": "flow.py:fn",  # typo
                },
            ]
        }
        _check_unknown_fields(raw, console=console)

        output = console.print.call_args_list[0][0][0]
        assert "workpool" in output
        assert "entrypoints" in output

    def test_valid_deployment_passes(self, console: MagicMock):
        raw: dict[str, Any] = {
            "deployments": [
                {
                    "name": "ok",
                    "entrypoint": "flow.py:fn",
                    "work_pool": {"name": "p"},
                    "tags": ["a"],
                    "parameters": {"x": 1},
                }
            ]
        }
        result = _check_unknown_fields(raw, console=console)

        assert len(result["deployments"]) == 1
        console.print.assert_not_called()


# ---------------------------------------------------------------------------
# Build/push/pull step custom keys must NOT be flagged
# ---------------------------------------------------------------------------


class TestStepCustomKeysAllowed:
    def test_custom_keys_in_build_steps_are_allowed(self, console: MagicMock):
        raw: dict[str, Any] = {
            "build": [
                {
                    "prefect_docker.deployments.steps.build_docker_image": {
                        "image_name": "my-img",
                        "custom_arg": True,
                    }
                }
            ],
            "deployments": [
                {
                    "name": "ok",
                    "entrypoint": "flow.py:fn",
                    "build": [
                        {
                            "prefect_docker.deployments.steps.build_docker_image": {
                                "dockerfile": "auto",
                                "my_custom_key": "value",
                            }
                        }
                    ],
                }
            ],
        }
        result = _check_unknown_fields(raw, console=console)

        assert len(result["deployments"]) == 1
        console.print.assert_not_called()

    def test_custom_keys_in_pull_steps_are_allowed(self, console: MagicMock):
        raw: dict[str, Any] = {
            "pull": [
                {
                    "prefect.deployments.steps.git_clone": {
                        "repository": "https://github.com/org/repo",
                        "branch": "main",
                        "custom_token": "{{ prefect.blocks.secret.gh-token }}",
                    }
                }
            ],
            "deployments": [],
        }
        result = _check_unknown_fields(raw, console=console)
        console.print.assert_not_called()


# ---------------------------------------------------------------------------
# Mixed valid / invalid deployments
# ---------------------------------------------------------------------------


class TestMixedDeployments:
    def test_keeps_valid_and_skips_invalid(self, console: MagicMock):
        raw: dict[str, Any] = {
            "deployments": [
                {"name": "first", "entrypoint": "a.py:fn"},
                {"name": "second", "workpool": {"name": "p"}},  # bad
                {"name": "third", "entrypoint": "b.py:fn"},
                {"name": "fourth", "scheduler": "daily"},  # bad
            ]
        }
        result = _check_unknown_fields(raw, console=console)

        names = [d["name"] for d in result["deployments"]]
        assert names == ["first", "third"]
        assert console.print.call_count == 2

    def test_original_raw_not_mutated(self, console: MagicMock):
        original_deployments = [
            {"name": "ok", "entrypoint": "a.py:fn"},
            {"name": "bad", "workpool": {}},
        ]
        raw: dict[str, Any] = {"deployments": original_deployments}

        _check_unknown_fields(raw, console=console)

        # The original list must remain unchanged
        assert len(original_deployments) == 2


# ---------------------------------------------------------------------------
# Integration: _load_deploy_configs_and_actions
# ---------------------------------------------------------------------------


class TestLoadDeployConfigsUnknownFields:
    def test_top_level_typo_warns(self, tmp_path: Path, console: MagicMock):
        yaml_content = {
            "deployment": [  # typo for 'deployments'
                {"name": "my-deploy", "entrypoint": "flow.py:fn"}
            ]
        }
        prefect_file = tmp_path / "prefect.yaml"
        prefect_file.write_text(yaml.dump(yaml_content))

        configs, actions = _load_deploy_configs_and_actions(
            prefect_file, console=console
        )

        # No deployments loaded (because key was 'deployment' not 'deployments')
        assert configs == []
        # Warning printed about unknown top-level field
        printed_texts = [c[0][0] for c in console.print.call_args_list]
        assert any("deployment" in t and "Unknown top-level" in t for t in printed_texts)

    def test_deployment_level_typo_skips_config(
        self, tmp_path: Path, console: MagicMock
    ):
        yaml_content = {
            "deployments": [
                {
                    "name": "good-deploy",
                    "entrypoint": "flow.py:fn",
                    "work_pool": {"name": "my-pool"},
                },
                {
                    "name": "bad-deploy",
                    "entrypoint": "flow.py:fn",
                    "workpool": {"name": "my-pool"},  # typo
                },
            ]
        }
        prefect_file = tmp_path / "prefect.yaml"
        prefect_file.write_text(yaml.dump(yaml_content))

        configs, actions = _load_deploy_configs_and_actions(
            prefect_file, console=console
        )

        assert len(configs) == 1
        assert configs[0]["name"] == "good-deploy"
        printed_texts = [c[0][0] for c in console.print.call_args_list]
        assert any("bad-deploy" in t and "workpool" in t for t in printed_texts)

    def test_valid_config_no_warnings(self, tmp_path: Path, console: MagicMock):
        yaml_content = {
            "name": "my-project",
            "build": [],
            "push": [],
            "pull": [
                {
                    "prefect.deployments.steps.set_working_directory": {
                        "directory": "/app"
                    }
                }
            ],
            "deployments": [
                {
                    "name": "deploy-a",
                    "entrypoint": "flow.py:fn",
                    "work_pool": {"name": "my-pool"},
                    "tags": ["prod"],
                }
            ],
        }
        prefect_file = tmp_path / "prefect.yaml"
        prefect_file.write_text(yaml.dump(yaml_content))

        configs, actions = _load_deploy_configs_and_actions(
            prefect_file, console=console
        )

        assert len(configs) == 1
        assert configs[0]["name"] == "deploy-a"
        console.print.assert_not_called()

    def test_step_custom_keys_not_flagged(self, tmp_path: Path, console: MagicMock):
        yaml_content = {
            "deployments": [
                {
                    "name": "with-steps",
                    "entrypoint": "flow.py:fn",
                    "build": [
                        {
                            "prefect_docker.deployments.steps.build_docker_image": {
                                "image_name": "my-img",
                                "custom_build_arg": "value",
                            }
                        }
                    ],
                    "pull": [
                        {
                            "prefect.deployments.steps.git_clone": {
                                "repository": "https://github.com/org/repo",
                                "access_token": "{{ prefect.blocks.secret.token }}",
                            }
                        }
                    ],
                }
            ]
        }
        prefect_file = tmp_path / "prefect.yaml"
        prefect_file.write_text(yaml.dump(yaml_content))

        configs, actions = _load_deploy_configs_and_actions(
            prefect_file, console=console
        )

        assert len(configs) == 1
        console.print.assert_not_called()
