#!/bin/bash
cd /root/autodl-tmp
echo "=== GPU procs ==="
ps aux | grep -E 'python.*(_flow512|_probe|test_bnb)' | grep -v grep | awk '{print $2, $3"%", $11, $12}' | head -5
echo "=== run test ==="
timeout 420 /usr/bin/python -u /root/autodl-tmp/_bnb_musa_test2.py > /root/autodl-tmp/bnb_musa_test2.out 2>&1
echo "exit=$?"
grep -vE 'INFO :|WARNING :|Overriding|previous kernel|new kernel|registered at|Warning: Warning only once|operator:|dispatch key:|^\s*$' /root/autodl-tmp/bnb_musa_test2.out | tail -45
