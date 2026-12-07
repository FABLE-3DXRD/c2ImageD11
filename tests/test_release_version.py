"""Tests for tools/check_release_version.py (Python 2.7 and 3.x compatible)."""

from __future__ import absolute_import, division, print_function, unicode_literals

import io
import os
import shutil
import sys
import tarfile
import tempfile
import zipfile

import c2ImageD11

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import check_release_version as crv  # noqa: E402


def _make_wheel(dest_dir, filename, meta_name, meta_version):
    path = os.path.join(dest_dir, filename)
    dist_info = "{}-{}.dist-info".format(
        meta_name.replace("-", "_"), meta_version
    )
    metadata = (
        "Metadata-Version: 2.1\n"
        "Name: {}\n"
        "Version: {}\n"
    ).format(meta_name, meta_version).encode("utf-8")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("{}/METADATA".format(dist_info), metadata)
        zf.writestr("{}/WHEEL".format(dist_info), b"Wheel-Version: 1.0\n")
    return path


def _make_sdist(dest_dir, filename, meta_name, meta_version):
    path = os.path.join(dest_dir, filename)
    root_dir = "{}-{}".format(meta_name, meta_version)
    pkg_info = (
        "Metadata-Version: 2.1\n"
        "Name: {}\n"
        "Version: {}\n"
    ).format(meta_name, meta_version).encode("utf-8")
    with tarfile.open(path, "w:gz") as tf:
        info = tarfile.TarInfo(name="{}/PKG-INFO".format(root_dir))
        info.size = len(pkg_info)
        tf.addfile(info, io.BytesIO(pkg_info))
    return path


class TestSourceCheck(object):
    def test_repo_source_matches_current_version(self):
        init_file = os.path.join(REPO_ROOT, "c2ImageD11", "__init__.py")
        if os.path.isfile(init_file):
            ver = c2ImageD11.__version__
            assert crv.main(["--tag", "v{}".format(ver), "--check-source"]) == 0
            assert crv.main(["--tag", ver, "--check-source"]) == 0
            assert crv.main(["--tag", "v0.4.0", "--check-source"]) == 1

    def test_synthetic_source_matching_and_mismatch(self):
        tmp = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(tmp, "c2ImageD11"))
            os.makedirs(os.path.join(tmp, "lib"))
            with io.open(
                os.path.join(tmp, "c2ImageD11", "__init__.py"),
                "w",
                encoding="utf-8",
            ) as fh:
                fh.write('__version__ = "0.5.1"\n')
            with io.open(
                os.path.join(tmp, "lib", "meson.build"),
                "w",
                encoding="utf-8",
            ) as fh:
                fh.write("project('c2ImageD11', 'c',\n  version: '0.5.1')\n")

            assert crv.check_source_versions("0.5.1", repo_root=tmp) == []
            errs = crv.check_source_versions("0.4.9", repo_root=tmp)
            assert len(errs) == 2
        finally:
            shutil.rmtree(tmp)


class TestDistCheck(object):
    def test_valid_wheel_and_sdist(self):
        tmp = tempfile.mkdtemp()
        try:
            _make_wheel(
                tmp,
                "c2imaged11-0.5.1-py2.py3-none-manylinux_2_28_x86_64.whl",
                "c2ImageD11",
                "0.5.1",
            )
            _make_sdist(
                tmp,
                "c2imaged11-0.5.1.tar.gz",
                "c2ImageD11",
                "0.5.1",
            )
            assert crv.main(["--tag", "v0.5.1", "--check-dist", tmp]) == 0
        finally:
            shutil.rmtree(tmp)

    def test_stale_wheel_version_fails(self):
        tmp = tempfile.mkdtemp()
        try:
            _make_wheel(
                tmp,
                "c2imaged11-0.4.9-py2.py3-none-manylinux_2_28_x86_64.whl",
                "c2ImageD11",
                "0.4.9",
            )
            _make_sdist(
                tmp,
                "c2imaged11-0.5.1.tar.gz",
                "c2ImageD11",
                "0.5.1",
            )
            assert crv.main(["--tag", "v0.5.1", "--check-dist", tmp]) == 1
        finally:
            shutil.rmtree(tmp)

    def test_wrong_package_name_fails(self):
        tmp = tempfile.mkdtemp()
        try:
            _make_wheel(
                tmp,
                "c2imaged11-0.5.1-py2.py3-none-any.whl",
                "other_pkg",
                "0.5.1",
            )
            _make_sdist(
                tmp,
                "c2imaged11-0.5.1.tar.gz",
                "c2ImageD11",
                "0.5.1",
            )
            assert crv.main(["--tag", "v0.5.1", "--check-dist", tmp]) == 1
        finally:
            shutil.rmtree(tmp)

    def test_missing_sdist_or_unexpected_file_fails(self):
        tmp = tempfile.mkdtemp()
        try:
            _make_wheel(
                tmp,
                "c2imaged11-0.5.1-py2.py3-none-any.whl",
                "c2ImageD11",
                "0.5.1",
            )
            assert crv.main(["--tag", "v0.5.1", "--check-dist", tmp]) == 1

            _make_sdist(
                tmp,
                "c2imaged11-0.5.1.tar.gz",
                "c2ImageD11",
                "0.5.1",
            )
            with io.open(os.path.join(tmp, "stray.txt"), "w", encoding="utf-8") as fh:
                fh.write("junk\n")
            assert crv.main(["--tag", "v0.5.1", "--check-dist", tmp]) == 1
        finally:
            shutil.rmtree(tmp)
