from typer.testing import CliRunner

from rag_poisoned_eval import __version__
from rag_poisoned_eval.cli import _base, app
from rag_poisoned_eval.config import BOT_MODELS, GUARD_FOR

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_no_model_guards_itself():
    for bot in BOT_MODELS:
        assert GUARD_FOR[bot] != bot


def test_untagged_model_names_get_latest():
    assert _base("nomic-embed-text") == "nomic-embed-text:latest"
    assert _base("qwen2.5:3b") == "qwen2.5:3b"
