"""Unit tests for the buildx backend module."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from prefect._internal.buildx import (
    buildx_build_image,
    buildx_push_image,
)
from prefect.utilities.dockerutils import IMAGE_LABELS, BuildError


class TestBuildxBuildImage:
    @patch("prefect._internal.buildx.python_on_whales")
    def test_basic_build(self, mock_pow, tmp_path: Path):
        mock_image = MagicMock()
        mock_image.id = "sha256:abc123"
        mock_pow.docker.buildx.build.return_value = mock_image

        result = buildx_build_image(
            context=tmp_path,
            dockerfile="Dockerfile",
            tag="test:latest",
        )

        assert result == "sha256:abc123"
        mock_pow.docker.buildx.build.assert_called_once()
        call_kwargs = mock_pow.docker.buildx.build.call_args[1]
        assert call_kwargs["context_path"] == str(tmp_path)
        assert call_kwargs["tags"] == ["test:latest"]
        assert call_kwargs["push"] is False

    @patch("prefect._internal.buildx.python_on_whales")
    def test_labels_are_applied(self, mock_pow, tmp_path: Path):
        mock_image = MagicMock()
        mock_image.id = "sha256:abc123"
        mock_pow.docker.buildx.build.return_value = mock_image

        buildx_build_image(context=tmp_path, tag="test:latest")

        call_kwargs = mock_pow.docker.buildx.build.call_args[1]
        for key, value in IMAGE_LABELS.items():
            assert call_kwargs["labels"][key] == value

    @patch("prefect._internal.buildx.python_on_whales")
    def test_custom_labels_merged_with_image_labels(self, mock_pow, tmp_path: Path):
        mock_image = MagicMock()
        mock_image.id = "sha256:abc123"
        mock_pow.docker.buildx.build.return_value = mock_image

        buildx_build_image(
            context=tmp_path,
            tag="test:latest",
            labels={"custom.label": "value"},
        )

        call_kwargs = mock_pow.docker.buildx.build.call_args[1]
        assert call_kwargs["labels"]["custom.label"] == "value"
        for key, value in IMAGE_LABELS.items():
            assert call_kwargs["labels"][key] == value

    @patch("prefect._internal.buildx.python_on_whales")
    def test_kwargs_passthrough(self, mock_pow, tmp_path: Path):
        mock_image = MagicMock()
        mock_image.id = "sha256:abc123"
        mock_pow.docker.buildx.build.return_value = mock_image

        buildx_build_image(
            context=tmp_path,
            tag="test:latest",
            secrets=["id=mysecret,src=secret.txt"],
            ssh="default",
            cache_from=["type=registry,ref=myregistry/myimage:cache"],
            cache_to=["type=inline"],
        )

        call_kwargs = mock_pow.docker.buildx.build.call_args[1]
        assert call_kwargs["secrets"] == ["id=mysecret,src=secret.txt"]
        assert call_kwargs["ssh"] == "default"
        assert call_kwargs["cache_from"] == [
            "type=registry,ref=myregistry/myimage:cache"
        ]
        assert call_kwargs["cache_to"] == ["type=inline"]

    @patch("prefect._internal.buildx.python_on_whales")
    def test_single_platform_build(self, mock_pow, tmp_path: Path):
        mock_image = MagicMock()
        mock_image.id = "sha256:abc123"
        mock_pow.docker.buildx.build.return_value = mock_image

        buildx_build_image(
            context=tmp_path,
            tag="test:latest",
            platform="linux/amd64",
        )

        call_kwargs = mock_pow.docker.buildx.build.call_args[1]
        assert call_kwargs["platforms"] == ["linux/amd64"]

    @patch("prefect._internal.buildx.python_on_whales")
    def test_multi_platform_requires_push(self, mock_pow, tmp_path: Path):

        with pytest.raises(ValueError, match="Multi-platform builds require push=True"):
            buildx_build_image(
                context=tmp_path,
                tag="test:latest",
                platforms=["linux/amd64", "linux/arm64"],
                push=False,
            )

    @patch("prefect._internal.buildx.python_on_whales")
    def test_multi_platform_with_push(self, mock_pow, tmp_path: Path):
        mock_pow.docker.buildx.build.return_value = None

        result = buildx_build_image(
            context=tmp_path,
            tag="registry/repo:latest",
            platforms=["linux/amd64", "linux/arm64"],
            push=True,
        )

        assert result == "registry/repo:latest"
        call_kwargs = mock_pow.docker.buildx.build.call_args[1]
        assert call_kwargs["push"] is True
        assert call_kwargs["platforms"] == ["linux/amd64", "linux/arm64"]

    @patch("prefect._internal.buildx.python_on_whales")
    def test_build_error_is_raised(self, mock_pow, tmp_path: Path):
        mock_pow.exceptions.DockerException = Exception
        mock_pow.docker.buildx.build.side_effect = Exception("build failed")

        with pytest.raises(BuildError, match="build failed"):
            buildx_build_image(context=tmp_path, tag="test:latest")

    @patch("prefect._internal.buildx.python_on_whales")
    def test_build_error_includes_diagnostics_single_platform(
        self, mock_pow, tmp_path: Path
    ):
        """Single-platform local build failure includes context, dockerfile,
        tags, platforms, push in BuildError but redacts sensitive kwargs."""
        mock_pow.exceptions.DockerException = Exception
        mock_pow.docker.buildx.build.side_effect = Exception("compile error")

        with pytest.raises(BuildError) as exc_info:
            buildx_build_image(
                context=tmp_path,
                dockerfile="Dockerfile.dev",
                tag="myimage:v1",
                extra_tags=["myimage:latest"],
                platform="linux/amd64",
                push=False,
                secrets=["id=mysecret,src=secret.txt"],
                ssh="default",
                cache_from=["type=registry,ref=cache:v1"],
                cache_to=["type=inline"],
            )

        msg = str(exc_info.value)
        # Safe diagnostics are present
        assert f"context={tmp_path}" in msg
        assert "dockerfile=Dockerfile.dev" in msg
        assert "tags=['myimage:v1', 'myimage:latest']" in msg
        assert "platforms=['linux/amd64']" in msg
        assert "push=False" in msg
        # Sensitive values are redacted
        assert "secret.txt" not in msg
        assert "id=mysecret" not in msg
        assert "secrets=<redacted>" in msg
        assert "ssh=<redacted>" in msg
        assert "cache_from=<redacted>" in msg
        assert "cache_to=<redacted>" in msg
        assert "type=registry" not in msg
        assert "type=inline" not in msg

    @patch("prefect._internal.buildx.python_on_whales")
    def test_build_error_includes_diagnostics_multi_platform_push(
        self, mock_pow, tmp_path: Path
    ):
        """Multi-platform push build failure includes context, dockerfile,
        tags, platforms, push in BuildError but redacts sensitive kwargs."""
        mock_pow.exceptions.DockerException = Exception
        mock_pow.docker.buildx.build.side_effect = Exception("push denied")

        with pytest.raises(BuildError) as exc_info:
            buildx_build_image(
                context=tmp_path,
                dockerfile="Dockerfile",
                tag="registry.io/app:v2",
                platforms=["linux/amd64", "linux/arm64"],
                push=True,
                secrets=["id=token,src=/run/secrets/token"],
                cache_to=["type=registry,ref=registry.io/app:cache"],
            )

        msg = str(exc_info.value)
        # Safe diagnostics are present
        assert f"context={tmp_path}" in msg
        assert "dockerfile=Dockerfile" in msg
        assert "tags=['registry.io/app:v2']" in msg
        assert "platforms=['linux/amd64', 'linux/arm64']" in msg
        assert "push=True" in msg
        # Sensitive values are redacted
        assert "/run/secrets/token" not in msg
        assert "secrets=<redacted>" in msg
        assert "cache_to=<redacted>" in msg
        assert "type=registry" not in msg

    @patch("prefect._internal.buildx.python_on_whales")
    def test_build_failure_logs_warning_with_diagnostics(
        self, mock_pow, tmp_path: Path, caplog
    ):
        """The warning log should carry the same diagnostic info so CI logs
        are searchable even when the exception is caught upstream."""
        mock_pow.exceptions.DockerException = Exception
        mock_pow.docker.buildx.build.side_effect = Exception("network down")

        import logging

        with caplog.at_level(logging.WARNING, logger="prefect._internal.buildx"):
            with pytest.raises(BuildError):
                buildx_build_image(
                    context=tmp_path,
                    tag="app:latest",
                    platform="linux/amd64",
                    secrets=["id=key,src=/secret"],
                )

        assert len(caplog.records) >= 1
        log_msg = caplog.records[-1].getMessage()
        assert "Buildx build failed" in log_msg
        assert f"context={tmp_path}" in log_msg
        assert "tags=['app:latest']" in log_msg
        assert "secrets=<redacted>" in log_msg
        # Secret value must not appear anywhere in the log
        assert "/secret" not in log_msg

    def test_requires_context(self):
        with pytest.raises(ValueError, match="context required"):
            buildx_build_image(context=None, tag="test:latest")

    def test_requires_existing_context(self, tmp_path: Path):
        with pytest.raises(ValueError, match="does not exist"):
            buildx_build_image(context=tmp_path / "nonexistent", tag="test:latest")

    @patch("prefect._internal.buildx.python_on_whales")
    def test_push_build(self, mock_pow, tmp_path: Path):
        mock_image = MagicMock()
        mock_image.id = "sha256:abc123"
        mock_pow.docker.buildx.build.return_value = mock_image

        buildx_build_image(
            context=tmp_path,
            tag="registry/repo:latest",
            push=True,
        )

        call_kwargs = mock_pow.docker.buildx.build.call_args[1]
        assert call_kwargs["push"] is True

    @patch("prefect._internal.buildx.python_on_whales")
    @patch("prefect._internal.buildx.time.sleep")
    def test_retries_on_transient_error(self, mock_sleep, mock_pow, tmp_path: Path):
        mock_image = MagicMock()
        mock_image.id = "sha256:abc123"
        mock_pow.exceptions.DockerException = Exception
        mock_pow.docker.buildx.build.side_effect = [
            Exception("502 Bad Gateway"),
            mock_image,
        ]

        result = buildx_build_image(context=tmp_path, tag="test:latest")

        assert result == "sha256:abc123"
        assert mock_pow.docker.buildx.build.call_count == 2
        mock_sleep.assert_called_once()

    @patch("prefect._internal.buildx.python_on_whales")
    def test_decode_kwarg_stripped(self, mock_pow, tmp_path: Path):
        mock_image = MagicMock()
        mock_image.id = "sha256:abc123"
        mock_pow.docker.buildx.build.return_value = mock_image

        buildx_build_image(context=tmp_path, tag="test:latest", decode=True)

        call_kwargs = mock_pow.docker.buildx.build.call_args[1]
        assert "decode" not in call_kwargs


class TestBuildxPushImage:
    @patch("prefect._internal.buildx.python_on_whales")
    def test_push_image(self, mock_pow):

        buildx_push_image(name="registry/repo", tag="latest")

        mock_pow.docker.image.push.assert_called_once_with("registry/repo:latest")

    @patch("prefect._internal.buildx.python_on_whales")
    def test_push_image_without_tag(self, mock_pow):

        buildx_push_image(name="registry/repo")

        mock_pow.docker.image.push.assert_called_once_with("registry/repo")

    @patch("prefect._internal.buildx.python_on_whales")
    def test_push_raises_on_error(self, mock_pow):
        mock_pow.exceptions.DockerException = Exception
        mock_pow.docker.image.push.side_effect = Exception("push failed")

        with pytest.raises(OSError, match="push failed"):
            buildx_push_image(name="registry/repo", tag="latest")

    @patch("prefect._internal.buildx.python_on_whales")
    def test_push_streams_progress(self, mock_pow):
        import io

        stream = io.StringIO()
        buildx_push_image(name="registry/repo", tag="latest", stream_progress_to=stream)

        output = stream.getvalue()
        assert "Pushing registry/repo:latest" in output
        assert "Pushed registry/repo:latest" in output
