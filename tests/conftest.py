"""Shared pytest setup: headless matplotlib backend for the dashboard tests."""

import matplotlib

matplotlib.use("Agg")
