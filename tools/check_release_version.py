#!/usr/bin/env python3
"""check_release_version.py -- Verify release tag matches source and dist metadata."""

from __future__ import absolute_import, division, print_function, unicode_literals

import argparse
import io
import os
import re
import sys
import tarfile
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def normalize_dist_name(name):
    """PEP 503 normalize a distribution name for metadata comparison."""
    return re.sub(r"[-_.]+", "-", name).lower()


def normalize_file_prefix(name):
    """Normalize a distribution name for wheel/sdist filename comparison."""
    return re.sub(r"[-_.]+", "_", name).lower()


def parse_expected_version(tag):
    """Strip a single leading 'v' from a git tag and validate non-empty."""
    if tag.startswith("v"):
        version = tag[1:]
    else:
        version = tag
    if not version:
        raise ValueError("Empty version extracted from tag {!r}".format(tag))
    return version


def parse_rfc822_headers(text):
    """Extract the first Name and Version headers before the first blank line."""
    name = None
    version = None
    for line in text.splitlines():
        if not line.strip():
            break
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key_lower = key.strip().lower()
        val_stripped = val.strip()
        if key_lower == "name" and name is None:
            name = val_stripped
        elif key_lower == "version" and version is None:
            version = val_stripped
    return name, version


def check_source_versions(expected_version, repo_root=REPO_ROOT):
    """Verify c2ImageD11/__init__.py and lib/meson.build match expected_version."""
    errors = []

    init_path = os.path.join(repo_root, "c2ImageD11", "__init__.py")
    if not os.path.isfile(init_path):
        errors.append("Missing file: {}".format(init_path))
    else:
        with io.open(init_path, "r", encoding="utf-8") as fh:
            init_text = fh.read()
        m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init_text, re.MULTILINE)
        if not m:
            errors.append("Could not find __version__ in {}".format(init_path))
        elif m.group(1) != expected_version:
            errors.append(
                "{} __version__ is {!r}, expected {!r}".format(
                    init_path, m.group(1), expected_version
                )
            )
        else:
            print("OK: {} __version__ == {}".format(init_path, expected_version))

    meson_path = os.path.join(repo_root, "lib", "meson.build")
    if not os.path.isfile(meson_path):
        errors.append("Missing file: {}".format(meson_path))
    else:
        with io.open(meson_path, "r", encoding="utf-8") as fh:
            meson_text = fh.read()
        m = re.search(r"^\s*version\s*:\s*['\"]([^'\"]+)['\"]", meson_text, re.MULTILINE)
        if not m:
            errors.append("Could not find project version in {}".format(meson_path))
        elif m.group(1) != expected_version:
            errors.append(
                "{} version is {!r}, expected {!r}".format(
                    meson_path, m.group(1), expected_version
                )
            )
        else:
            print("OK: {} version == {}".format(meson_path, expected_version))

    return errors


def _matches_prefix_and_rest(fname, norm_prefix, expected_rest):
    """Check case-insensitive package prefix followed by exact expected_rest."""
    if len(fname) < len(norm_prefix):
        return False
    prefix_part = re.sub(r"[-_.]+", "_", fname[:len(norm_prefix)]).lower()
    return prefix_part == norm_prefix and fname[len(norm_prefix):].startswith(expected_rest)


def _check_wheel(fpath, fname, expected_version, norm_prefix, norm_meta):
    """Verify wheel filename and internal .dist-info/METADATA."""
    errors = []
    expected_rest = "-{}-".format(expected_version)
    if not _matches_prefix_and_rest(fname, norm_prefix, expected_rest):
        errors.append(
            "Wheel filename {!r} does not match package {!r} version {!r}".format(
                fname, norm_prefix, expected_version
            )
        )

    try:
        with zipfile.ZipFile(fpath, "r") as zf:
            meta_entries = []
            for entry in zf.namelist():
                parts = entry.split("/")
                if len(parts) == 2 and parts[0].endswith(".dist-info") and parts[1] == "METADATA":
                    meta_entries.append(entry)
            if not meta_entries:
                errors.append("Wheel {!r} has no *.dist-info/METADATA".format(fname))
                return errors
            raw = zf.read(meta_entries[0])
            text = raw.decode("utf-8")
    except Exception as exc:
        errors.append("Failed to read wheel {!r}: {}".format(fname, exc))
        return errors

    name, version = parse_rfc822_headers(text)
    if not name or normalize_dist_name(name) != norm_meta:
        errors.append(
            "Wheel {!r} METADATA Name is {!r}, expected {!r}".format(
                fname, name, norm_meta
            )
        )
    if version != expected_version:
        errors.append(
            "Wheel {!r} METADATA Version is {!r}, expected {!r}".format(
                fname, version, expected_version
            )
        )
    if not errors:
        print("OK: wheel {} (Name={}, Version={})".format(fname, name, version))
    return errors


def _check_sdist(fpath, fname, expected_version, norm_prefix, norm_meta):
    """Verify sdist filename and internal */PKG-INFO."""
    errors = []
    expected_rest = "-{}.tar.gz".format(expected_version)
    if not (
        len(fname) == len(norm_prefix) + len(expected_rest)
        and _matches_prefix_and_rest(fname, norm_prefix, expected_rest)
    ):
        errors.append(
            "Sdist filename {!r} does not match package {!r} version {!r}".format(
                fname, norm_prefix, expected_version
            )
        )

    try:
        with tarfile.open(fpath, "r:gz") as tf:
            pkg_member = None
            for member in tf.getmembers():
                rel = member.name.lstrip("./")
                parts = rel.split("/")
                if len(parts) == 2 and parts[1] == "PKG-INFO" and member.isfile():
                    pkg_member = member
                    break
            if pkg_member is None:
                errors.append("Sdist {!r} has no top-level */PKG-INFO".format(fname))
                return errors
            fobj = tf.extractfile(pkg_member)
            if fobj is None:
                errors.append("Could not extract PKG-INFO from {!r}".format(fname))
                return errors
            text = fobj.read().decode("utf-8")
    except Exception as exc:
        errors.append("Failed to read sdist {!r}: {}".format(fname, exc))
        return errors

    name, version = parse_rfc822_headers(text)
    if not name or normalize_dist_name(name) != norm_meta:
        errors.append(
            "Sdist {!r} PKG-INFO Name is {!r}, expected {!r}".format(
                fname, name, norm_meta
            )
        )
    if version != expected_version:
        errors.append(
            "Sdist {!r} PKG-INFO Version is {!r}, expected {!r}".format(
                fname, version, expected_version
            )
        )
    if not errors:
        print("OK: sdist {} (Name={}, Version={})".format(fname, name, version))
    return errors


def check_dist_dir(dist_dir, expected_version, package_name):
    """Verify all distributions in dist_dir match expected_version and package_name."""
    if not os.path.isdir(dist_dir):
        return ["Distribution directory does not exist: {}".format(dist_dir)]

    norm_prefix = normalize_file_prefix(package_name)
    norm_meta = normalize_dist_name(package_name)
    entries = sorted(os.listdir(dist_dir))

    wheels = []
    sdists = []
    errors = []

    for fname in entries:
        fpath = os.path.join(dist_dir, fname)
        if not os.path.isfile(fpath):
            errors.append("Unexpected non-file entry in {}: {}".format(dist_dir, fname))
        elif fname.endswith(".whl"):
            wheels.append((fpath, fname))
        elif fname.endswith(".tar.gz"):
            sdists.append((fpath, fname))
        else:
            errors.append("Unexpected file in {}: {}".format(dist_dir, fname))

    if not wheels:
        errors.append("No .whl files found in {}".format(dist_dir))
    if not sdists:
        errors.append("No .tar.gz sdist files found in {}".format(dist_dir))

    for fpath, fname in wheels:
        errors.extend(_check_wheel(fpath, fname, expected_version, norm_prefix, norm_meta))

    for fpath, fname in sdists:
        errors.extend(_check_sdist(fpath, fname, expected_version, norm_prefix, norm_meta))

    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify git release tag matches source versions and built distributions."
    )
    parser.add_argument("--tag", required=True, help="Git tag name (e.g. v0.5.1)")
    parser.add_argument(
        "--package-name",
        default="c2ImageD11",
        help="Expected PyPI distribution name (default: c2ImageD11)",
    )
    parser.add_argument(
        "--check-source",
        action="store_true",
        help="Verify source files (__init__.py and lib/meson.build) match the tag",
    )
    parser.add_argument(
        "--check-dist",
        metavar="DIR",
        help="Verify .whl and .tar.gz files in DIR match the tag and package name",
    )
    args = parser.parse_args(argv)

    if not args.check_source and not args.check_dist:
        parser.error("At least one of --check-source or --check-dist must be specified")

    try:
        expected_version = parse_expected_version(args.tag)
    except ValueError as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 1

    errors = []
    if args.check_source:
        errors.extend(check_source_versions(expected_version))
    if args.check_dist:
        errors.extend(check_dist_dir(args.check_dist, expected_version, args.package_name))

    if errors:
        for err in errors:
            print("ERROR: {}".format(err), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
