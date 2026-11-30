from typer.testing import CliRunner

from paperpilot import __version__
from paperpilot.cli import app


def test_info_command() -> None:
    result = CliRunner().invoke(app, ["info"])
    assert result.exit_code == 0
    assert f"paperpilot {__version__}" in result.stdout
    assert "embedding_model" in result.stdout
