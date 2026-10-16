"""Metadata HTTP representation preserves legacy readers and old relays."""
import gzip
import json
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web

from comfylink.relay import RelayClient, RelayError


class MetadataCompressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_signed_upload_and_legacy_http_reader(self):
        uploads = []

        async def upload(request):
            # aiohttp server also transparently expands request gzip.
            uploads.append((request.headers.get('Content-Encoding'), await request.read()))
            return web.Response()

        raw = json.dumps({'nodes': ['clothing'] * 1000}).encode()

        async def download(request):
            body = gzip.compress(raw)
            if request.query.get('truncated'):
                body = body[:-5]
            return web.Response(body=body, headers={
                'Content-Type': 'application/json', 'Content-Encoding': 'gzip'})

        app = web.Application()
        app.router.add_put('/object', upload)
        app.router.add_get('/object', download)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        url = f'http://127.0.0.1:{port}/object'
        try:
            async with aiohttp.ClientSession() as session:
                client = RelayClient.__new__(RelayClient)
                client._session = session
                with patch('comfylink.relay._validate_url'):
                    await client.put_object(url + '?X-Amz-SignedHeaders=content-encoding%3Bhost', raw, 'application/json', retry=False)
                    await client.put_object(url + '?X-Amz-SignedHeaders=host', raw, 'application/json', retry=False)
                    self.assertEqual(await client.get_object(url), raw)
                    with self.assertRaises(RelayError):
                        await client.get_object(url + '?truncated=1')
                    with self.assertRaises(RelayError):
                        await client.get_object(url, max_bytes=1000)
                # Old plugin uses aiohttp's default HTTP decompression.
                async with session.get(url) as response:
                    self.assertEqual(await response.read(), raw)
                self.assertEqual(uploads, [('gzip', raw), (None, raw)])
        finally:
            await runner.cleanup()
