"""Regenerate the three canonical method notebooks; FixMatch is unchanged."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name("build_stl10_revised_notebooks.py")), run_name="__main__")
