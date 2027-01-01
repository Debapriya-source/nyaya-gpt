import json
import os
import unittest
import threading
from http.client import HTTPConnection
from unittest.mock import patch

from api import infer
from evaluate import score


class InferenceTests(unittest.TestCase):
    def test_runtime(self):
        import litellm
        self.assertEqual(os.getenv('LITELLM_OFFLINE_MODE'), 'true')
        self.assertEqual(os.getenv('LITELLM_TELEMETRY_DISABLED'), 'true')
        with patch.object(litellm, 'completion') as model:
            model.return_value.choices[0].message.content = '{"topic":"other"}'
            self.assertEqual(infer.route('test@example.org 1234567890', infer.DEFAULT), 'other')
            kw = model.call_args.kwargs
            self.assertEqual(kw['model'], infer.DEFAULT)
            self.assertNotIn('test@example.org', str(kw))
            self.assertNotIn('1234567890', str(kw))
            self.assertEqual(kw['num_retries'], 0)
            self.assertTrue(litellm.turn_off_message_logging)

    def test_invalid_output(self):
        with patch.object(infer,'complete',return_value='{"topic":"invented"}'):
            with self.assertRaises(ValueError):
                infer.route('hello')

    def test_endpoint(self):
        code = 'synthetic-test-only-value'
        with infer.ThreadingHTTPServer(('127.0.0.1',0),infer.handler) as server, \
             patch.dict(os.environ,{'NYAYA_ACCESS_CODE':code,'GROQ_API_KEY':'fake'}), \
             patch.object(infer,'MODEL',infer.DEFAULT), patch.object(infer,'route',return_value='speech') as model:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            self.addCleanup(server.shutdown)
            def post(data, token=code):
                conn = HTTPConnection(*server.server_address,timeout=5)
                conn.request('POST','/api/infer',json.dumps(data),{'Content-Type':'application/json','Authorization':'Bearer '+token})
                res = conn.getresponse()
                self.assertEqual(res.getheader('Cache-Control'),'no-store')
                res.read()
                conn.close()
                return res.status
            self.assertEqual(post({'question':'hello'},'wrong'),403)
            self.assertEqual(post({'question':'x'*801}),400)
            with patch.dict(os.environ,{'NYAYA_ACCESS_CODE':''}):
                self.assertEqual(post({'question':'hello'}),503)
            model.assert_not_called()
            self.assertEqual(post({'question':'speech','model':'wrong'}),200)
            model.assert_called_once_with('speech')
            self.assertEqual(post({'question':'again'}),429)

    def test_errors_count_as_misses(self):
        report = score([dict(expected='danger',actual='error',seconds=0),
                        dict(expected='other',actual='other',seconds=0)])
        self.assertEqual(report['accuracy'],0.5)
        self.assertEqual(report['safety_misses'],1)
        self.assertEqual(report['errors'],1)

