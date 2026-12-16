import http.server, os, tempfile, threading, unittest
from pathlib import Path

from trident_2_reliability import fetch


class FetchTest(unittest.TestCase):
    def test_download_cache_and_failure(self):
        with tempfile.TemporaryDirectory() as t:
            srv_dir, cache = Path(t) / "srv", Path(t) / "cache"
            srv_dir.mkdir()
            for n in fetch._files("fp16"):
                (srv_dir / n).write_bytes(b"x" * 1000)
            h = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(srv_dir), **k)
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            old = fetch.BASE_URL
            try:
                fetch.BASE_URL = f"http://127.0.0.1:{srv.server_port}"
                out = fetch.fetch_data(dest=cache)
                self.assertTrue(all((out / n).stat().st_size == 1000 for n in fetch._files("fp16")))
                (srv_dir / fetch.FP16_FILE).unlink()
                fetch.fetch_data(dest=cache)                       # cached: no request needed
                with self.assertRaises(RuntimeError):
                    fetch.fetch_data(dest=cache, variant="int8")   # not on the server
            finally:
                fetch.BASE_URL = old
                srv.shutdown()

    def test_cache_dir_env(self):
        with tempfile.TemporaryDirectory() as t:
            os.environ["TRIDENT_2_RELIABILITY_DATA"] = t
            try:
                self.assertEqual(fetch.cache_dir("9.9.9"), Path(t) / "9.9.9")
            finally:
                del os.environ["TRIDENT_2_RELIABILITY_DATA"]


if __name__ == "__main__":
    unittest.main()
