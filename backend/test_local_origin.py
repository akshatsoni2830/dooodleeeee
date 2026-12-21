import unittest

from api_fixture import fresh


class LocalOriginTests(unittest.TestCase):
    def test_default_frontends_have_access(self):
        for origin in ("http://localhost:3000", "http://127.0.0.1:3000"):
            with self.subTest(origin=origin):
                result = fresh().get("/notes", headers={"Origin": origin})
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.headers.get("Access-Control-Allow-Origin"), origin)

    def test_unknown_browser_is_rejected_before_import(self):
        for origin in ("https://example.org", "null", "http://localhost:30001"):
            with self.subTest(origin=origin):
                client = fresh()
                headers = {"Origin": origin}
                for method, path in (("GET", "/notes"), ("POST", "/notes"), ("GET", "/uploads/test.png")):
                    result = client.open(path, method=method, headers=headers)
                    self.assertEqual(result.status_code, 403)
                    self.assertIsNone(result.headers.get("Access-Control-Allow-Origin"))
                self.assertEqual(client.get("/notes").get_json(), [])

    def test_nonlocal_host_is_rejected(self):
        client = fresh()
        self.assertEqual(client.get("/notes", headers={"Host": "example.org:5000"}).status_code, 403)
