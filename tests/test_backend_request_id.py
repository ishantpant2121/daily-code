import re
import unittest
from backend_utils.request_id import RequestIdMiddleware
class CorrelationTests(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, headers, trust):
        messages=[]
        initial={"type":"http","headers":headers,"state":{"existing":1}}
        async def app(scope, receive, send):
            self.assertEqual(scope["state"]["existing"],1)
            await send({"type":"http.response.start","status":200,
                        "headers":[(b"x-request-id",b"old"),(b"content-type",b"text/plain")]})
            await send({"type":"http.response.body","body":scope["state"]["request_id"].encode()})
        async def send(message): messages.append(message)
        await RequestIdMiddleware(app,trust_incoming=trust)(initial,None,send)
        self.assertNotIn("request_id",initial["state"])
        result=dict(messages[0]["headers"])[b"x-request-id"]
        self.assertEqual(result,messages[1]["body"])
        return result
    async def test_trusted_and_untrusted(self):
        self.assertEqual(await self.invoke([(b"x-request-id",b"abc")],True),b"abc")
        self.assertRegex(await self.invoke([(b"x-request-id",b"abc")],False),rb"^[a-f0-9]{32}$")
    async def test_duplicate_and_invalid(self):
        for headers in [[(b"x-request-id",b"a"),(b"x-request-id",b"b")],
                        [(b"x-request-id",b"bad value")]]:
            self.assertRegex(await self.invoke(headers,True),rb"^[a-f0-9]{32}$")
