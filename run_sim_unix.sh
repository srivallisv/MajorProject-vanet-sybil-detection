#!/bin/bash
expot PATH=$PATH:/c/VANET/omnetpp-6.0.2/bin:"/c/vanet sybil detection/sc"
cd "/c/vanet sybil detection/examples/veins"
opp_un_dbg -l../../sc/veins -n "../../sc/veins;." --image-path=../../images -u Cmdenv -c WithBeaconing omnetpp.ini "$@"
