"""Exercise the actual installed dispatcher's RSS row without GPU or allocations."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from NRSS_XRD import _born_dispatch as bd, _host_view as hv

M = 1 << 20


class DispatchBudget(unittest.TestCase):
    def test_live_cap_boundaries(self):
        backend = SimpleNamespace(name="numpy",device=None)
        with patch.dict(os.environ,{hv.ENV:"2048"}), patch.object(bd,"_one_worker"), \
                patch.object(bd,"host_remaining",return_value=20000*M) as live, \
                patch.object(bd,"_proc_bytes",return_value=612*M):
            d = bd.BornDispatch(backend,"CGAU","auto","gaussian_pair")
            d.initial = 22000*M
            self.assertEqual(d._require_memory(1436*M)["host"]["cap"],2048*M)
            with self.assertRaises(ValueError):
                d._require_memory(1436*M+1)
            live.return_value = 100*M
            d._require_memory(80*M)
            with self.assertRaises(ValueError):
                d._require_memory(80*M+1)
            os.environ[hv.ENV] = "400"
            with self.assertRaises(ValueError):
                d._require_memory(0)

    def test_uncapped_visible_uses_original_record(self):
        with patch.dict(os.environ,{}):
            os.environ.pop(hv.ENV,None)
            self.assertNotIn("cap",hv.host_row(100,90,10,20))


if __name__ == "__main__":
    unittest.main()
