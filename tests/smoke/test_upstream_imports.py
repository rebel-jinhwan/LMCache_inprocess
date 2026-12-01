# SPDX-License-Identifier: Apache-2.0
# Standard
from importlib import import_module
from pathlib import Path
import ast
import traceback
import types

# Third Party
import pytest

# First Party
import lmcache.inprocess

_OPTIONAL_LMCACHE_MODULES = frozenset(
    {
        "lmcache.lmcache_aerospike",
        "lmcache.lmcache_redis",
    }
)


def _inprocess_modules() -> list[str]:
    root = Path(lmcache.inprocess.__file__).parent
    modules = []
    for path in sorted(root.rglob("*.py")):
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        modules.append(".".join(["lmcache.inprocess", *parts]))
    return modules


def _is_upstream_break(exc: ImportError) -> bool:
    name = exc.name or ""
    if name in _OPTIONAL_LMCACHE_MODULES:
        return False
    if name == "lmcache" or name.startswith("lmcache."):
        return True
    return not name and "lmcache" in str(exc)


def test_every_module_resolves_lmcache_imports() -> None:
    failures: dict[str, str] = {}
    for module in _inprocess_modules():
        try:
            import_module(module)
        except ImportError as exc:
            if _is_upstream_break(exc):
                failures[module] = "".join(
                    traceback.format_exception_only(type(exc), exc)
                ).strip()
        except Exception:
            continue

    if failures:
        report = "\n".join(f"{mod}: {err}" for mod, err in failures.items())
        pytest.fail(
            f"{len(failures)} module(s) import a path that the installed "
            f"LMCache does not provide:\n{report}"
        )


_OWNED_MODULE_PREFIXES = (
    "lmcache.inprocess",
    "lmcache.integration.vllm.vllm_v1_adapter",
    "lmcache.integration.tensorrt_llm.tensorrt_adapter",
)


def _is_upstream_module(name: str) -> bool:
    return (name == "lmcache" or name.startswith("lmcache.")) and not any(
        name == prefix or name.startswith(prefix + ".")
        for prefix in _OWNED_MODULE_PREFIXES
    )


class _Unresolvable(Exception):
    pass


def _load(module: str):
    try:
        return import_module(module)
    except ImportError as exc:
        if _is_upstream_break(exc):
            raise _Unresolvable(f"cannot import {module}: {exc}") from exc
        return None


def _resolve(module: str, name: str):
    """Return the named object, or None when an optional dependency hides it."""
    parent = _load(module)
    if parent is None:
        return None
    if hasattr(parent, name):
        return getattr(parent, name)
    qualified = f"{module}.{name}"
    if qualified in _OPTIONAL_LMCACHE_MODULES:
        return None
    try:
        return import_module(qualified)
    except ImportError as exc:
        if exc.name == qualified:
            raise _Unresolvable(f"{module} has no attribute {name!r}") from exc
        if _is_upstream_break(exc):
            raise _Unresolvable(f"cannot import {qualified}: {exc}") from exc
        return None


def test_every_upstream_reference_resolves() -> None:
    root = Path(lmcache.inprocess.__file__).parent
    failures: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(), str(path))
        where = path.relative_to(root.parent.parent)
        module_aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            try:
                if isinstance(node, ast.ImportFrom) and node.level == 0:
                    if node.module is None or not _is_upstream_module(node.module):
                        continue
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        target = _resolve(node.module, alias.name)
                        if isinstance(target, types.ModuleType):
                            module_aliases[alias.asname or alias.name] = target.__name__
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.asname and _is_upstream_module(alias.name):
                            if _load(alias.name) is not None:
                                module_aliases[alias.asname] = alias.name
            except _Unresolvable as exc:
                failures.append(f"{where}:{node.lineno}: {exc}")

        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in module_aliases
            ):
                continue
            try:
                _resolve(module_aliases[node.value.id], node.attr)
            except _Unresolvable as exc:
                failures.append(f"{where}:{node.lineno}: {exc}")

    if failures:
        pytest.fail(
            f"{len(failures)} reference(s) to names that the installed LMCache "
            "does not provide:\n" + "\n".join(failures)
        )
