#!/bin/bash

ruff check --fix . && ruff format --check . && pytest -q