"""Throughput planner vs brute force (tests by ChatGPT, 11-18)."""
import itertools
import random
import unittest
from mesh.planner import Device, PlanError, plan_throughput


def brute(devices, n, mac_ms, mac_max, mac_min=1, head=60):
    best = None
    for picks in itertools.product(*(range(d.max_layers+1) for d in devices)):
        mac = n-sum(picks)
        if not mac_min <= mac <= mac_max:
            continue
        stages = [d.round_trip_ms+k*d.ms_per_layer if k else 0 for d,k in zip(devices,picks)]
        stages.append(mac*mac_ms+head)
        candidate = (max(stages), sum(stages), picks, mac)
        if best is None or candidate < best:
            best = candidate
    return best

class TestPlanner(unittest.TestCase):
    def test_example(self):
        ds = [Device('PC',22.7,8,7.5),Device('iPad',25,3,8.7),
              Device('iPhone',27.1,3,10.5),Device('mini',48.3,4,11)]
        p = plan_throughput(ds,40,3.3,30)
        self.assertEqual(sum(p['layers'].values())+p['mac_layers'],40)
        self.assertEqual((p['bottleneck_ms'],p['ms_per_token']),
                         tuple(round(x,3) for x in brute(ds,40,3.3,30)[:2]))

    def test_random_against_brute(self):
        r = random.Random(2048)
        for _ in range(600):
            ds = [Device(f'd{i}',r.uniform(0.5,30),r.randint(0,4),r.uniform(0,20))
                  for i in range(r.randint(0,5))]
            n = r.randint(1,10)
            mac_max = r.randint(1,10)
            mac_min = r.randint(1,mac_max)
            mac_ms = r.uniform(0.1,20)
            head = r.uniform(0,80)
            expected = brute(ds,n,mac_ms,mac_max,mac_min,head)
            if expected is None:
                with self.assertRaises(PlanError):
                    plan_throughput(ds,n,mac_ms,mac_max,mac_min,head)
                continue
            result = plan_throughput(ds,n,mac_ms,mac_max,mac_min,head)
            self.assertAlmostEqual(result['bottleneck_ms'],expected[0],places=3)
            self.assertAlmostEqual(result['ms_per_token'],expected[1],places=3)
            self.assertEqual(sum(result['layers'].values())+result['mac_layers'],n)

    def test_invalid(self):
        with self.assertRaises(PlanError):
            plan_throughput([],40,3,10)
        with self.assertRaises(PlanError):
            plan_throughput([Device('a',1,5,1),Device('a',1,5,1)],5,1,5)

if __name__=='__main__':
    unittest.main()
