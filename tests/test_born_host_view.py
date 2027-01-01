"""Offline tests. Synthetic counters do not authorize any measured solver."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from NRSS_XRD import _host_view as hv
from NRSS_XRD import _born_policy as policy

M = hv.MIB
G = 1024 * M


class HostBudget(unittest.TestCase):
    def setUp(self):
        context = patch.dict(os.environ, {hv.ENV:"2048"})
        context.start()
        self.addCleanup(context.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name) / "proc"
        self.r = Path(tmp.name) / "cgroup"
        (self.p / "self").mkdir(parents=True)
        (self.p / "self/cgroup").write_text("0::/\n")
        (self.p / "self/mountinfo").write_text("1 2 0:3 / /proc rw - proc proc rw\n")
        self.ram(717*G)

    def ram(self, value):
        (self.p / "meminfo").write_text(f"MemAvailable: {value//1024} kB\n")

    def view(self, remaining=None):
        return hv.snapshot(remaining,self.p,self.r)

    def visible(self):
        node = self.r / "group/leaf"
        node.mkdir(parents=True)
        (self.r / "cgroup.controllers").write_text("cpu memory")
        (self.p / "self/cgroup").write_text("0::/group/leaf\n")
        (node / "cgroup.procs").write_text(str(os.getpid())+"\n")
        for folder in [node,node.parent]:
            for k in hv.FIELDS[:2]:
                (folder / k).write_text("max")
            (folder / "memory.current").write_text(str(256*M))
        return node

    def test_hidden_without_any_cgroup_files(self):
        (self.p / "self/cgroup").unlink()
        s = self.view()
        self.assertEqual(s["controller"],"unseen")
        self.assertEqual(s["cap"],2*G)
        self.assertEqual(s["available"],717*G)

    def test_hidden_without_explicit_value_is_unqualified(self):
        del os.environ[hv.ENV]
        with self.assertRaisesRegex(ValueError,hv.ENV):
            self.view()

    def test_invalid_explicit_never_relaxes(self):
        for value in ["","0","-3","1.5","2G"," 32","1_024","99999999999999999"]:
            os.environ[hv.ENV]=value
            with self.assertRaises(ValueError):
                self.view()

    def test_exact_boundary_and_single_fraction(self):
        row=hv.host_row(717*G,715*G,612*M,1436*M)
        self.assertEqual(policy.headroom(row),0)
        self.assertTrue(policy.fits({"host":row},False))
        row["extra"]+=1
        with self.assertRaises(ValueError):
            policy.fits({"host":row},False)

    def test_visible_automatic_is_not_a_global_two_gib_limit(self):
        self.visible()
        del os.environ[hv.ENV]
        self.ram(8*G)
        s=self.view()
        self.assertIsNone(s["cap"])
        self.assertEqual(policy.allowance(s["available"],s["cap"]),8*G*4//5)

    def test_modest_available_system(self):
        self.ram(1024*M)
        s=self.view()
        self.assertEqual(policy.allowance(s["available"],s["cap"]),G*4//5)
        with self.assertRaises(ValueError):
            policy.fits({"host":hv.host_row(G,G,640*M,200*M)},False)

    def test_smaller_explicit(self):
        os.environ[hv.ENV]="512"
        self.assertEqual(policy.headroom(hv.host_row(8*G,7*G,400*M,0)),112*M)

    def test_visible_parent_limit_and_pressure(self):
        leaf=self.visible()
        (leaf / "memory.max").write_text(str(4*G))
        (leaf.parent / "memory.high").write_text(str(G))
        self.assertEqual(self.view()["available"],768*M)
        (leaf.parent / "memory.current").write_text(str(G-10*M))
        live=self.view()["available"]
        self.assertEqual(live,10*M)
        self.assertEqual(policy.headroom(hv.host_row(768*M,live,256*M,8*M)),0)
        (leaf.parent / "memory.current").write_text(str(2*G))
        self.assertEqual(self.view()["available"],0)

    def test_visible_tighter_leaf_and_process_limit(self):
        leaf=self.visible()
        (leaf / "memory.max").write_text(str(512*M))
        self.assertEqual(self.view()["available"],256*M)
        self.assertEqual(self.view(128*M)["available"],128*M)

    def test_unknown_or_bad_visible_limit(self):
        leaf=self.visible()
        (leaf / "memory.max").write_text("unknown")
        with self.assertRaises(ValueError):
            self.view()
        (leaf / "memory.max").unlink()
        with self.assertRaises(ValueError):
            self.view()

    def test_unidentified_mapped_limit(self):
        (self.p / "self/mountinfo").write_text("1 2 0:3 / /other ro - cgroup2 cgroup ro\n")
        with self.assertRaises(ValueError):
            self.view()

    def test_visible_membership_mismatch(self):
        leaf=self.visible()
        (leaf / "cgroup.procs").write_text("0")
        with self.assertRaises(ValueError):
            self.view()

    def test_independent_device_budget(self):
        host=hv.host_row(717*G,715*G,612*M,128*M)
        gpu=dict(initial=48401*M,free=30000*M,current=16000*M,extra=4096*M,
                 live=8000*M,reserved=14000*M)
        self.assertTrue(policy.fits(dict(host=host,device=gpu),True))
        gpu["free"]=256*M
        with self.assertRaisesRegex(ValueError,"device"):
            policy.fits(dict(host=host,device=gpu),True)


if __name__=="__main__":
    unittest.main()
