"""Offline tests for free open-source download bundles and launch scripts."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from sojourner.web import downloads


class SourceBundleTests(unittest.TestCase):
    def test_source_zip_excludes_private_data_and_large_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("# Sojourner", encoding="utf-8")
            (root / "LICENSE").write_text("MIT", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("secret", encoding="utf-8")
            (root / "sojourner" / "web" / "data").mkdir(parents=True)
            (root / "sojourner" / "web" / "data" / "conversations.json").write_text(
                '{"conversations": {"private": {}}}', encoding="utf-8")
            (root / "sojourner" / "web" / "static").mkdir(parents=True)
            (root / "sojourner" / "web" / "static" / "app.js").write_text("// ok", encoding="utf-8")
            (root / "models" / "big").mkdir(parents=True)
            (root / "models" / "big" / "model.safetensors").write_bytes(b"x" * 64)
            (root / "train.log").write_text("log", encoding="utf-8")
            (root / "data").mkdir()
            (root / "data" / "sft.jsonl").write_text('{"messages": []}\n', encoding="utf-8")

            target = downloads.build_source_zip(root, dest=root / "cache")
            self.assertTrue(target.is_file())
            with zipfile.ZipFile(target) as zf:
                names = zf.namelist()
                prefix = f"sojourner-{downloads.VERSION}/"
                self.assertIn(prefix + "README.md", names)
                self.assertIn(prefix + "LICENSE", names)
                self.assertIn(prefix + "sojourner/web/static/app.js", names)
                self.assertIn(prefix + "data/sft.jsonl", names)
                self.assertIn(prefix + "start-windows.bat", names)
                self.assertIn(prefix + "fetch-model.py", names)
                for bad in (".git/config", "sojourner/web/data/conversations.json",
                            "models/big/model.safetensors", "train.log"):
                    self.assertNotIn(prefix + bad, names)

    def test_streamed_model_zip_is_valid_and_size_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "checkpoints" / "sojourner-lora-merged"
            model.mkdir(parents=True)
            (model / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
            (model / "model.safetensors").write_bytes(b"M" * 4096)
            (model / "tokenizer.json").write_text('{"version": 1}', encoding="utf-8")
            prefix = "sojourner-1.5b-merged/"

            expected = downloads.model_zip_size(model, prefix)
            payload = b"".join(downloads.iter_model_zip(model, prefix))
            self.assertEqual(len(payload), expected)
            with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                self.assertEqual(sorted(zf.namelist()), sorted(prefix + p.name for p in model.iterdir()))
                self.assertEqual(zf.read(prefix + "model.safetensors"), b"M" * 4096)
                self.assertEqual(zf.read(prefix + "config.json"), b'{"model_type": "qwen2"}')

    def test_launch_scripts_are_valid_and_bind_lan(self):
        scripts = downloads._script_texts()
        self.assertEqual(set(scripts), set(downloads.SCRIPT_NAMES))
        compile(scripts["fetch-model.py"], "fetch-model.py", "exec")
        self.assertIn("HOST=0.0.0.0", scripts["start-windows.bat"])
        for name in ("start-macos.sh", "start-linux.sh", "start-termux.sh", "start-ios.sh"):
            self.assertIn("export HOST=0.0.0.0", scripts[name])
            self.assertIn("sojourner.web.server", scripts[name])
        self.assertIn("huggingface.co", scripts["fetch-model.py"])

    def test_launch_scripts_enable_evolution_everywhere(self):
        """Every device launched via a script gets the self-evolution module."""
        scripts = downloads._script_texts()
        self.assertIn("set SOJOURNER_EVOLUTION=1", scripts["start-windows.bat"])
        self.assertIn("set SOJOURNER_DATA_CODE=1", scripts["start-windows.bat"])
        for name in ("start-macos.sh", "start-linux.sh", "start-termux.sh", "start-ios.sh"):
            self.assertIn("export SOJOURNER_EVOLUTION=1", scripts[name])
            self.assertIn("export SOJOURNER_DATA_CODE=1", scripts[name])

    def test_catalog_and_whitelist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("MIT", encoding="utf-8")
            cache = root / "cache"
            data = downloads.catalog(root, cache_dir=cache)
            self.assertEqual(data["license"], "MIT")
            self.assertEqual(data["domain"], "sojourner-ai.com")
            names = [item["name"] for item in data["items"]]
            self.assertIn(f"sojourner-{downloads.VERSION}-source.zip", names)
            self.assertIn("start-termux.sh", names)
            self.assertNotIn("sojourner-1.5b-merged.zip", names)  # no local weights in temp root

            ctype, path = downloads.resolve_download("start-linux.sh", root, cache)
            self.assertIn("text/plain", ctype)
            self.assertTrue(path.is_file())
            with self.assertRaises(KeyError):
                downloads.resolve_download("../../server.py", root, cache)
            with self.assertRaises(FileNotFoundError):
                downloads.resolve_download("sojourner-1.5b-merged.zip", root, cache)

    def test_offline_sync_skipped_without_a_real_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("not a real repo", encoding="utf-8")
            cache = root / "cache"
            self.assertIsNone(downloads._sync_zip(root, cache))
            data = downloads.catalog(root, cache_dir=cache)
            self.assertNotIn(downloads.SYNC_NAME, [i["name"] for i in data["items"]])
            with self.assertRaises(FileNotFoundError):
                downloads.resolve_download(downloads.SYNC_NAME, root, cache)

    def test_offline_sync_bundle_contains_history_and_pending_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            path = downloads._sync_zip(downloads.ROOT, cache)
            self.assertIsNotNone(path)
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
                for required in ("sojourner-main.bundle", "sojourner-updates.patch",
                                 "commits.txt", "SYNC.md"):
                    self.assertIn(required, names)
                self.assertTrue(zf.read("sojourner-main.bundle").startswith(b"# v2 git bundle"))
                # The pending patch may legitimately be empty when main is fully
                # pushed to origin (nothing unpushed to format). It must still be
                # present as an entry; assert non-empty only for the history files.
                self.assertIn("sojourner-updates.patch", names)
                self.assertTrue(zf.read("commits.txt"))
                self.assertIn(b"git clone", zf.read("SYNC.md"))
            ctype, resolved = downloads.resolve_download(downloads.SYNC_NAME, downloads.ROOT, cache)
            self.assertEqual(ctype, "application/zip")
            self.assertEqual(resolved, path)
            data = downloads.catalog(downloads.ROOT, cache_dir=cache)
            sync = [i for i in data["items"] if i["kind"] == "sync"]
            self.assertEqual(len(sync), 1)
            self.assertEqual(sync[0]["sha256"], downloads._sha256_file(path))

    def test_private_lan_ip_filter(self):
        self.assertEqual(downloads._private_lan_ip("192.168.1.20"), "192.168.1.20")
        self.assertEqual(downloads._private_lan_ip("10.0.0.5"), "10.0.0.5")
        self.assertEqual(downloads._private_lan_ip("172.16.2.3"), "172.16.2.3")
        self.assertEqual(downloads._private_lan_ip("198.18.0.1"), "")
        self.assertEqual(downloads._private_lan_ip("169.254.1.2"), "")
        self.assertEqual(downloads._private_lan_ip("127.0.0.1"), "")

    def test_private_lan_ip_malformed_and_ipv6(self):
        # Malformed / non-IPv4 inputs must be rejected, never raised.
        self.assertEqual(downloads._private_lan_ip("not.an.ip"), "")
        self.assertEqual(downloads._private_lan_ip("10.0.0"), "")
        self.assertEqual(downloads._private_lan_ip("10.0.0.1.2"), "")
        self.assertEqual(downloads._private_lan_ip("172.32.0.1"), "")  # 172.32 not in 172.16-31

    def test_dos_datetime_clamps_year(self):
        # Year must clamp to the DOS range [1980, 2107].
        dt, dd = downloads._dos_datetime(0.0)  # epoch 1970 -> clamps to 1980
        year = ((dd >> 9) & 0x7F) + 1980
        self.assertEqual(year, 1980)

    def test_should_skip_excluded(self):
        self.assertTrue(downloads._should_skip(Path(".git/config")))
        self.assertTrue(downloads._should_skip(Path("models/x.bin")))
        self.assertTrue(downloads._should_skip(Path("weights/model.safetensors")))
        self.assertTrue(downloads._should_skip(Path("sojourner/web/data/x")))
        self.assertTrue(downloads._should_skip(Path("foo.log")))
        self.assertFalse(downloads._should_skip(Path("sojourner/agent.py")))

    def test_model_dir_unknown_name_returns_none(self):
        self.assertIsNone(downloads.model_dir("bogus.zip"))

    def test_resolve_download_rejects_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(KeyError):
                downloads.resolve_download("bogus", root=Path(tmp), cache_dir=Path(tmp) / "c")

    def test_resolve_download_missing_model_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            # name maps to a model dir that doesn't exist -> FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                downloads.resolve_download("sojourner-1.5b-merged.zip",
                                           root=Path(tmp), cache_dir=Path(tmp) / "c")

    def test_source_stale_detects_newer_file(self):
        import time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sojourner").mkdir()
            src = root / "sojourner" / "agent.py"
            src.write_text("x", encoding="utf-8")
            zip_path = root / "sojourner-0.1.0-source.zip"
            zip_path.write_bytes(b"dummy")
            # Set the zip mtime to the past so the newer source file looks stale.
            past = time.time() - 1000
            import os
            os.utime(zip_path, (past, past))
            self.assertTrue(downloads._source_stale(root, zip_path))

    def test_source_not_stale_when_zip_is_newer(self):
        import time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sojourner").mkdir()
            src = root / "sojourner" / "agent.py"
            src.write_text("x", encoding="utf-8")
            zip_path = root / "sojourner-0.1.0-source.zip"
            zip_path.write_bytes(b"dummy")
            future = time.time() + 1000
            import os
            os.utime(zip_path, (future, future))
            self.assertFalse(downloads._source_stale(root, zip_path))


class DownloadsBranchTests(unittest.TestCase):
    def test_cache_dir_returns_default(self):
        self.assertEqual(downloads._cache_dir(), downloads._CACHE_DIR)

    def test_script_path_unknown_name_raises(self):
        with self.assertRaises(KeyError):
            downloads._script_path("not-a-real-script.sh")

    def test_git_failure_returns_none(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # OSError during subprocess (e.g. git not installed) -> None
            with mock.patch("subprocess.run", side_effect=OSError("no git")):
                self.assertIsNone(downloads._git(root, "log"))
            # non-zero return code -> None
            with mock.patch("subprocess.run", return_value=type("P", (), {"returncode": 1, "stdout": b""})()):
                self.assertIsNone(downloads._git(root, "log"))

    def test_sync_zip_bundle_failure_returns_none(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()  # pretend a checkout
            # rev-parse succeeds but bundle create fails -> _sync_zip returns None
            # at the bundle step (not the earlier rev-parse step).
            def fake_git(r, *args):
                if args and args[0] == "rev-parse":
                    return b"abc123\n"
                if args and args[0] == "bundle":
                    return None  # bundle creation fails
                return b""
            with mock.patch.object(downloads, "_git", side_effect=fake_git):
                self.assertIsNone(downloads._sync_zip(root, Path(tmp) / "cache"))

    def test_sync_zip_oserror_returns_none(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            head_path = root / ".git" / "HEAD"
            head_path.write_text("ref: refs/heads/main\n", encoding="utf-8")
            # bundle succeeds but writing the zip raises OSError
            def fake_git(r, *args):
                if args and args[0] == "bundle":
                    return b"bundle-data"
                if args and args[0] == "rev-parse":
                    return b"abc123\n"
                return b""
            with mock.patch.object(downloads, "_git", side_effect=fake_git), \
                 mock.patch.object(downloads.zipfile, "ZipFile", side_effect=OSError("disk full")):
                self.assertIsNone(downloads._sync_zip(root, Path(tmp) / "cache"))

    def test_sync_zip_unlink_failure_is_ignored(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            def fake_git(r, *args):
                if args and args[0] == "rev-parse":
                    return b"abc123\n"
                if args and args[0] == "bundle":
                    # Actually write the bundle file so read_bytes() succeeds.
                    Path(args[2]).write_bytes(b"bundle-data")
                    return b"ok"
                return b""
            # The whole bundle is written successfully; only the cleanup unlink of
            # the temp bundle file fails, which must be swallowed (not raised).
            real_unlink = Path.unlink

            def flaky_unlink(self, *a, **k):
                if self.name.endswith(".bundle.tmp"):
                    raise OSError("locked")
                return real_unlink(self, *a, **k)

            with mock.patch.object(downloads, "_git", side_effect=fake_git), \
                 mock.patch.object(Path, "unlink", flaky_unlink):
                result = downloads._sync_zip(root, Path(tmp) / "cache")
            self.assertIsNotNone(result)

    def test_lan_address_falls_back_and_empty(self):
        from unittest import mock
        # socket fails, gethostbyname fails -> ""
        with mock.patch.object(downloads.socket, "socket", side_effect=OSError("no net")), \
             mock.patch.object(downloads.socket, "gethostbyname", side_effect=OSError("no dns")):
            self.assertEqual(downloads.lan_address(), "")
        # socket fails, gethostbyname returns public IP -> "" (not private)
        with mock.patch.object(downloads.socket, "socket", side_effect=OSError("no net")), \
             mock.patch.object(downloads.socket, "gethostbyname", return_value="8.8.8.8"):
            self.assertEqual(downloads.lan_address(), "")

    def test_ensure_source_zip_rebuilds_when_stale(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = Path(tmp) / "cache"
            cache.mkdir()
            zip_path = cache / f"sojourner-{downloads.VERSION}-source.zip"
            zip_path.write_bytes(b"old")
            with mock.patch.object(downloads, "_source_stale", return_value=True), \
                 mock.patch.object(downloads, "build_source_zip", return_value=zip_path) as mbuild:
                result = downloads._ensure_source_zip(root, cache)
            mbuild.assert_called_once()
            self.assertEqual(result, zip_path)

    def test_resolve_download_model_branch(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build a fake model dir with the two required files.
            name = "sojourner-1.5b-merged.zip"
            mdir = root / downloads.MODEL_DIRS[name]
            mdir.mkdir(parents=True)
            (mdir / "config.json").write_text("{}", encoding="utf-8")
            (mdir / "model.safetensors").write_bytes(b"weights")
            ctype, resolved = downloads.resolve_download(name, root=root)
            self.assertEqual(ctype, "application/zip")
            directory, prefix = resolved
            self.assertEqual(directory, mdir)
            self.assertIn("sojourner-1.5b-merged", prefix)

    def test_resolve_download_source_zip_branch(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = Path(tmp) / "cache"
            fake_zip = cache / "sojourner-0.1.0-source.zip"
            with mock.patch.object(downloads, "_ensure_source_zip",
                                   return_value=fake_zip) as mensure:
                ctype, path = downloads.resolve_download(
                    f"sojourner-{downloads.VERSION}-source.zip", root=root, cache_dir=cache)
            mensure.assert_called_once_with(root, cache)
            self.assertEqual(ctype, "application/zip")
            self.assertEqual(path, fake_zip)

    def test_lan_address_returns_private_ip(self):
        from unittest import mock
        # A socket that reports a private LAN address is returned verbatim.
        fake_sock = mock.Mock()
        fake_sock.getsockname.return_value = ("192.168.1.20", 0)
        with mock.patch.object(downloads.socket, "socket", return_value=fake_sock):
            self.assertEqual(downloads.lan_address(), "192.168.1.20")
        fake_sock.close.assert_called_once()

    def test_ensure_source_zip_returns_existing_when_fresh(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = Path(tmp) / "cache"
            cache.mkdir()
            zip_path = cache / f"sojourner-{downloads.VERSION}-source.zip"
            zip_path.write_bytes(b"fresh")
            # target exists and is not stale -> returned as-is, no rebuild.
            with mock.patch.object(downloads, "_source_stale", return_value=False), \
                 mock.patch.object(downloads, "build_source_zip") as mbuild:
                result = downloads._ensure_source_zip(root, cache)
            mbuild.assert_not_called()
            self.assertEqual(result, zip_path)

    def test_source_stale_skips_excluded_suffixes(self):
        import os
        import time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sojourner").mkdir()
            # An excluded suffix file (.log) newer than the zip must NOT trigger stale.
            (root / "sojourner" / "noise.log").write_text("x", encoding="utf-8")
            zip_path = root / "sojourner-0.1.0-source.zip"
            zip_path.write_bytes(b"dummy")
            past = time.time() - 1000
            os.utime(zip_path, (past, past))
            self.assertFalse(downloads._source_stale(root, zip_path))

    def test_source_stale_stat_oserror_is_skipped(self):
        import os
        import time
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sojourner").mkdir()
            src = root / "sojourner" / "agent.py"
            src.write_text("x", encoding="utf-8")
            zip_path = root / "sojourner-0.1.0-source.zip"
            zip_path.write_bytes(b"dummy")
            past = time.time() - 1000
            os.utime(zip_path, (past, past))
            # The source file's stat raises OSError (e.g. deleted mid-walk) ->
            # treated as non-stale rather than crashing.
            real_stat = Path.stat

            def flaky_stat(self, *a, **k):
                if self.name == "agent.py":
                    raise OSError("gone")
                return real_stat(self, *a, **k)

            with mock.patch.object(Path, "stat", flaky_stat):
                self.assertFalse(downloads._source_stale(root, zip_path))


if __name__ == "__main__":
    unittest.main()
