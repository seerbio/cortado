"""These tests verify that the cortado CLI works as expected."""
from pathlib import Path
import subprocess


def test_cli_basic(tmp_path):
    """Test that the basic cli works."""
    cmd = ["cortado", "--output_dir", tmp_path]
    subprocess.run(cmd, check=True)
    assert Path(tmp_path, "cortado.log.txt").exists()


def test_cli_custom_root(tmp_path):
    """Test that the cli works with custom file root."""
    cmd = ["cortado", "--output_dir", tmp_path, "--file_root", "myFileRoot"]
    subprocess.run(cmd, check=True)
    assert Path(tmp_path, "myFileRoot.cortado.log.txt").exists()
