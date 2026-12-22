#!/bin/bash
cd /root/autodl-tmp
timeout 420 /usr/bin/python -u _bnb_musa_test3.py > bnb_musa_test3.out 2>&1
echo "exit=$?"
grep -vE 'INFO :|WARNING :|Overriding|previous kernel|new kernel|registered at|Warning: Warning only once|operator:|dispatch key:' bnb_musa_test3.out | tail -36