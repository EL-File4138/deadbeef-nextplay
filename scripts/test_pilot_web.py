import http.client
import json
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from pilot_web import make_server


class WebTests(unittest.TestCase):
    @patch("pilot_web.subprocess.run")
    def test_local_api_and_csrf(self, run):
        with tempfile.TemporaryDirectory() as root:
            store = Path(root) / "pilot.sqlite"
            run.return_value.stdout = b"blind\t10\t1\n"
            server = make_server(store, 0)
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                client = http.client.HTTPConnection("127.0.0.1", server.server_port)
                client.request("GET", "/")
                response = client.getresponse()
                html = response.read().decode()
                self.assertEqual(response.status, 200)
                token = html.split('name="pilot-token" content="')[1].split('"')[0]
                client.request("POST", "/ask", '{"mode":"validation"}')
                response = client.getresponse()
                response.read()
                self.assertEqual(response.status, 403)
                headers = {
                    "Origin": f"http://127.0.0.1:{server.server_port}",
                    "X-Pilot-Token": token,
                }
                client.request("POST", "/ask", '{"mode":"validation"}', headers)
                response = client.getresponse()
                q = json.loads(response.read())
                self.assertEqual(response.status, 200)
                self.assertEqual(q, {"phase": "blind", "query": "10", "number": "1"})
                run.return_value.stdout = b"RIFF"
                client.request("GET", f"/audio/{q['query']}/X/body")
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.read()[:4], b"RIFF")
                self.assertEqual(
                    run.call_args.args[0],
                    ["nextplay-mer", "audio", store, "10", "X", "body"],
                )
                client.request(
                    "POST",
                    "/answer",
                    json.dumps({"query": q["query"], "answer": "A"}),
                    headers,
                )
                response = client.getresponse()
                self.assertEqual(json.loads(response.read()), {})
                self.assertEqual(
                    run.call_args.args[0], ["nextplay-mer", "answer", store, "10", "A"]
                )
                run.side_effect = subprocess.CalledProcessError(2, "audio")
                client.request("GET", "/audio/999/X/body")
                response = client.getresponse()
                response.read()
                self.assertEqual(response.status, 404)
                client.close()
            finally:
                server.shutdown()
                thread.join()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
