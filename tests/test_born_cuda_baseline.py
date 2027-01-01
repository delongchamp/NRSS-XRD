"""CPU-only tests for the timing and identity of the patched CUDA baseline."""
import os
import unittest
from unittest.mock import patch
from NRSS_XRD import _born_dispatch as bd
from NRSS_XRD import backends

class InitialReading(unittest.TestCase):
    def setUp(self):
        bd._initial_device.cache_clear()
        self.addCleanup(bd._initial_device.cache_clear)
        p=patch.dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-one')
        p.start()
        self.addCleanup(p.stop)
        self.profile=({'entries':[{'key':'cupy-R'}]},'unqualified')

    def test_backend_discovery_does_not_prime_legacy_profile(self):
        seen=[]
        def baseline():
            seen.append('query')
            return 'GPU-one',400,500
        def load(name):
            seen.append(name)
            raise ImportError('stub, no CUDA required')
        with patch.object(bd,'_profile',return_value=self.profile), \
             patch.object(bd,'_device_baseline',baseline), \
             patch.object(backends,'import_module',load):
            with self.assertRaises((ImportError,RuntimeError,ValueError)):
                backends.resolve_backend('cupy')
            self.assertEqual(seen,['cupy'])
            bd.prime_if_profiled()
            bd.prime_if_profiled()
            self.assertEqual(bd._initial_device(os.getpid(),'GPU-one'),('GPU-one',400,500))
            self.assertEqual(seen,['cupy','query'])

    def test_unavailable_does_not_rebaseline_after_context(self):
        with patch.object(bd,'_profile',return_value=self.profile), \
             patch.object(bd,'_device_baseline',side_effect=ValueError('busy')) as fn:
            bd.prime_if_profiled()
            bd.prime_if_profiled()
            self.assertIsNone(bd._initial_device(os.getpid(),'GPU-one'))
            self.assertEqual(fn.call_count,1)
            self.assertIsNone(bd._initial_device(os.getpid()+1,'GPU-one'))
            self.assertIsNone(bd._initial_device(os.getpid(),'GPU-two'))

    def test_no_profile(self):
        with patch.object(bd,'_profile',return_value=(None,'inactive')), \
             patch.object(bd,'_device_baseline') as fn:
            bd.prime_if_profiled()
            fn.assert_not_called()

if __name__=='__main__':
    unittest.main()
