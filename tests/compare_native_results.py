# -*- coding: utf-8 -*-
"""compare_native_results.py — compare compare_0.pt (pure torch) vs compare_1.pt (native)."""
import os
import sys

import torch

D = os.environ.get("BNB_MUSA_OUT", "/root/autodl-tmp/musa_native")
a = torch.load(os.path.join(D, "compare_0.pt"), map_location="cpu", weights_only=False)
b = torch.load(os.path.join(D, "compare_1.pt"), map_location="cpu", weights_only=False)


def rel(x, y):
    x = x.float()
    y = y.float()
    den = y.norm()
    if den == 0:
        return float((x - y).abs().max())
    return float((x - y).norm() / den)


print("mode0:", a["mode"], " mode1:", b["mode"])
print("\n=== accuracy: native vs pure-torch ===")
ra, rb = a["results"], b["results"]
for k in ra:
    x, y = rb[k], ra[k]
    if x.dtype == torch.uint8:
        same = bool(torch.equal(x, y))
        ndiff = int((x != y).sum()) if not same else 0
        print("  %-28s uint8  exact_equal=%s  ndiff=%d" % (k, same, ndiff))
    else:
        print("  %-28s max_abs_diff=%.3e  rel_err=%.3e" % (k, float((x.float() - y.float()).abs().max()), rel(x, y)))

print("\n=== timing: pure-torch vs native (ms) ===")
ta, tb = a["timings"], b["timings"]
print("  %-40s %10s %10s %8s" % ("op", "torch_ms", "native_ms", "speedup"))
for k in ta:
    print("  %-40s %10.3f %10.3f %7.2fx" % (k, ta[k], tb[k], ta[k] / tb[k]))
