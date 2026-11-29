"""YAML defaults for inference CLIs, using their argparse options as the schema."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


class InferenceArgumentParser(argparse.ArgumentParser):
    """Accept ``--config`` with CLI overrides and reversible boolean flags.

    YAML keys are argparse destination names (``head_ckpt``, ``pixel_color``, ...).
    Paths remain relative to the working directory, just like CLI paths. Boolean
    flags also accept ``--no-<name>`` so a true config value can be disabled.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)
        self.add_argument("--config", metavar="PATH",
                          help="YAML inference defaults; explicit CLI options override them")

    def add_argument(self, *args, **kwargs):
        if kwargs.get("action") == "store_true":
            kwargs["action"] = argparse.BooleanOptionalAction
            kwargs.setdefault("default", False)
        return super().add_argument(*args, **kwargs)

    def parse_args(self, args=None, namespace=None):
        argv = list(sys.argv[1:] if args is None else args)
        probe = argparse.ArgumentParser(add_help=False, allow_abbrev=self.allow_abbrev)
        probe.add_argument("--config")
        config_path = probe.parse_known_args(argv)[0].config
        if config_path is None:
            return super().parse_args(argv, namespace)

        try:
            with Path(config_path).open(encoding="utf-8") as stream:
                values = yaml.safe_load(stream)
            if not isinstance(values, dict):
                raise ValueError("expected a YAML mapping of option names to values")
            actions = {action.dest: action for action in self._actions
                       if action.dest not in ("help", "config")}
            unknown = set(values) - set(actions)
            if unknown:
                raise ValueError(f"unknown option(s): {', '.join(sorted(map(str, unknown)))}")
            values = {key: _validate_value(actions[key], value)
                      for key, value in values.items()}
        except (OSError, yaml.YAMLError, ValueError) as error:
            self.error(f"config {config_path}: {error}")

        # Restore parser state so a parser can be reused without leaking defaults.
        saved_defaults = self._defaults.copy()
        saved_actions = [(action, action.default, action.required)
                         for action in self._actions]
        try:
            self.set_defaults(**values)
            for action in self._actions:
                if action.dest in values:
                    action.required = False
                    if isinstance(action, argparse._AppendAction):
                        # argparse normally appends to nonempty defaults; explicit
                        # CLI lists should instead replace the YAML list entirely.
                        action.default = argparse.SUPPRESS
                        self._defaults.pop(action.dest, None)
            result = super().parse_args(argv, namespace)
            for key, value in values.items():
                if not hasattr(result, key):
                    setattr(result, key, value)
            return result
        finally:
            self._defaults = saved_defaults
            for action, default, required in saved_actions:
                action.default, action.required = default, required


def _validate_value(action: argparse.Action, value):
    """Validate YAML types before argparse applies its defaults (which skip choices)."""
    key = action.dest
    if value is None:
        if action.default is None and not action.required:
            return None
        raise ValueError(f"{key} cannot be null")
    if action.nargs == 0:
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean (true or false)")
        return value

    def scalar(item):
        converter = action.type or str
        if converter is int:
            valid = type(item) is int
            expected = "an integer"
        elif converter is float:
            valid = type(item) in (int, float)
            expected = "a number"
        else:
            valid = isinstance(item, str)
            expected = "a string"
        if not valid:
            raise ValueError(f"{key} must contain {expected}" if is_list
                             else f"{key} must be {expected}")
        try:
            converted = converter(item)
        except (ValueError, TypeError, argparse.ArgumentTypeError) as error:
            raise ValueError(f"{key}: {error}") from error
        if action.choices is not None and converted not in action.choices:
            raise ValueError(f"{key}: invalid choice {converted!r}; choose from "
                             f"{', '.join(map(str, action.choices))}")
        return converted

    is_list = action.nargs in ("*", "+") or isinstance(action.nargs, int) \
        or isinstance(action, argparse._AppendAction)
    if not is_list:
        return scalar(value)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    if action.nargs == "+" and not value:
        raise ValueError(f"{key} requires at least one value")
    if isinstance(action.nargs, int) and len(value) != action.nargs:
        raise ValueError(f"{key} requires exactly {action.nargs} values")
    return [scalar(item) for item in value]
