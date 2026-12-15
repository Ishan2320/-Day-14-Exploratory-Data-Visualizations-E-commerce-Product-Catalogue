#!/usr/bin/env bash
set -e

pip install -q -r requirements.txt
pytest -v
python -m src.visualize
