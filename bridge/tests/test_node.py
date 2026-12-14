"""The pinned Node download, offline: a local tarball stands in for nodejs.org."""

import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agentrun_bridge import _node


def fake_tarball(path: Path, target: str) -> str:
    folder = f"node-v{_node.PINNED_VERSION}-{target}"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in ((f"{folder}/bin/node", b"#!/bin/sh\necho v24.22.3\n"), (f"{folder}/LICENSE", b"MIT"),
                           (f"{folder}/lib/node_modules/npm/index.js", b"x")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.target = _node._target()
        self.archive = self.dir / "node.tar.gz"
        self.sha = fake_tarball(self.archive, self.target)

    def patched(self, sha):
        return mock.patch.multiple(_node, DIST_URL=self.archive.as_uri(),PINNED_SHA256={self.target: sha})

    def test_a_matching_tarball_is_unpacked_once_keeping_only_the_binary(self):
        with self.patched(self.sha):
            binary = Path(_node.download_node(self.dir / "cache"))
            self.assertTrue(binary.is_file())
            self.assertEqual(binary.parent.parent.name, f"node-v{_node.PINNED_VERSION}-{self.target}")
            self.assertFalse((binary.parent.parent / "lib").exists())
            self.archive.unlink()  # a second call must not download again
            self.assertEqual(Path(_node.download_node(self.dir / "cache")), binary)

    def test_a_tarball_that_does_not_match_its_pin_is_refused(self):
        with self.patched("0" * 64):
            with self.assertRaises(_node.NodeNotFound):
                _node.download_node(self.dir / "cache")
        self.assertFalse((self.dir / "cache" / f"node-v{_node.PINNED_VERSION}-{self.target}").exists())


class FloorTest(unittest.TestCase):
    def fake_node(self, version):
        path = Path(tempfile.mkdtemp()) / "node"
        path.write_text(f"#!/bin/sh\necho v{version}\n")
        path.chmod(0o755)
        return str(path)

    def test_an_explicit_node_below_the_floor_is_refused(self):
        with mock.patch.dict("os.environ", {"AGENTRUN_NODE": self.fake_node("22.23.3")}):
            with self.assertRaisesRegex(_node.NodeNotFound, "needs >= 24.22.3"):
                _node.find_node(download=False)
        good = self.fake_node(_node.PINNED_VERSION)
        with mock.patch.dict("os.environ", {"AGENTRUN_NODE": good}):
            self.assertEqual(_node.find_node(download=False), good)


if __name__ == "__main__":
    unittest.main()
