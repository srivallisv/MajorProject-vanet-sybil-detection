#!/bin/bash
cd /c/VANET/omnetpp-6.0.2
. ./setenv -q
export PATH=$PATH:"/c/vanet sybil detection/src"
cd "/c/vanet sybil detection/examples/veins"
opp_run -l../../src/veins -n "../../src/veins;." --image-path=../../images -u Cmdenv -c WithBeaconing omnetpp.ini "$@"
