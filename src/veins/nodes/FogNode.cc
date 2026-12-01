#include "veins/nodes/FogNode.h"
#include "veins/modules/application/ieee80211p/CryptoUtils.h"
#include "veins/modules/application/ieee80211p/CertificateAuthority.h"
#include "veins/modules/messages/VdfMessage_m.h"
#include <iomanip>
#include <sstream>
#include <cstdlib>

using namespace veins;

Define_Module(veins::FogNode);

FogNode::~FogNode()
{
    cancelAndDelete(periodicTimer);
    cancelAndDelete(evaluationTimer);
    if (fogLogFile.is_open()) {
        fogLogFile.close();
    }
}

void FogNode::initialize(int stage)
{
    cSimpleModule::initialize(stage);

    if (stage == 0) {
        periodicInterval = par("periodicInterval").doubleValue();
        rsaModulusSize = par("rsaModulusSize");
        maxExpectedDensity = par("maxExpectedDensity");
        weightMode = par("weightMode").stdstringValue();
        thresholdMultiplierK = par("thresholdMultiplierK").doubleValue();

        runIdVal = 0;
        densityVal = 100;
        if (const char* envR = std::getenv("RUN_ID")) {
            try { runIdVal = std::stoi(envR); } catch (...) {}
        }
        if (const char* envD = std::getenv("DENSITY")) {
            try { densityVal = std::stoi(envD); } catch (...) {}
        }

        fogLogPath = "raw_logs/fog_run_" + std::to_string(runIdVal) + ".csv";
        fogLogFile.open(fogLogPath, std::ios::out | std::ios::trunc);
        if (!fogLogFile.is_open()) {
            fogLogPath = "../../vanet_dataset/raw_logs/fog_run_" + std::to_string(runIdVal) + ".csv";
            fogLogFile.open(fogLogPath, std::ios::out | std::ios::trunc);
        }

        if (fogLogFile.is_open() && !headerWritten) {
            fogLogFile << "pseudonym_id,run_id,density,timestamp,x,y,speed,heading,lane_index,acceleration,edge_id,lane_id,rsu_id,dist_to_rsu,rssi,pdr,e2e_delay,beacon_interval,beacon_cv,neighbor_count,vdf_difficulty_T,vdf_solve_time,vdf_expected_time,vdf_age,vdf_score,spatial_score,temporal_score,history_score,w_vdf,w_spatial,w_temporal,w_history,suspicion_score,t_ss,l1_flag\n";
            headerWritten = true;
        }

        // Initialize RSA modulus N (512 bits)
        CryptoUtils::generateVdfModulus(rsaModulusSize, nHex);

        periodicTimer = new cMessage("periodicTimer");
        evaluationTimer = new cMessage("evaluationTimer");

        scheduleAt(simTime() + 5.0, periodicTimer);
        scheduleAt(simTime() + 1.0, evaluationTimer);
    }
    else if (stage == 1) {
        cacheRsuApps();
    }
}

void FogNode::cacheRsuApps()
{
    rsuApps.clear();
    cModule* network = getSystemModule();
    for (cModule::SubmoduleIterator iter(network); !iter.end(); ++iter) {
        cModule* sub = *iter;
        if (sub->isName("rsu")) {
            cModule* app = sub->getSubmodule("appl");
            if (app) {
                rsuApps.push_back(app);
            }
        }
    }
}

void FogNode::updateAdaptiveDifficulty(double now)
{
    int nActive = 0;
    double sumSpeed = 0.0;
    for (const auto& kv : pseudoMap) {
        if (!kv.second.recentBeacons.empty() && (now - kv.second.recentBeacons.back().rxTime) <= 2.0) {
            nActive++;
            sumSpeed += kv.second.recentBeacons.back().speed;
        }
    }
    if (nActive > 0) {
        double Dn = std::min(1.0, (double)nActive / 150.0);
        double Sn = std::min(1.0, (sumSpeed / nActive) / (50.0 / 3.6));
        double factor = std::min(1.0, std::max(0.0, 0.45 * Dn + 0.35 * emaLn + 0.20 * (1.0 - Sn)));
        currentDifficultyT = static_cast<int>(std::round(500.0 + 2500.0 * factor));
    } else {
        currentDifficultyT = 1000;
    }
}

void FogNode::handleMessage(cMessage* msg)
{
    if (msg == periodicTimer) {
        sendPeriodicChallenge();
        scheduleAt(simTime() + 10.0, periodicTimer);
    }
    else if (msg == evaluationTimer) {
        double now = simTime().dbl();
        updateAdaptiveDifficulty(now);
        double currentSec = std::round(now);
        if (currentSec >= 120.0 && currentSec <= 420.0) {
            evaluateAndLogCurrentSecond(currentSec);
        } else {
            // During warm-up, clear beacons each second so evaluation at t=120 aggregates strictly (119, 120]s
            for (auto& pair : pseudoMap) {
                pair.second.beaconsInCurrentSec.clear();
            }
        }
        scheduleAt(simTime() + 1.0, evaluationTimer);
    }
    else if (VdfMessage* vdfMsg = dynamic_cast<VdfMessage*>(msg)) {
        if (vdfMsg->getVdfType() == VDF_BEACON_REPORT) {
            processBeaconReport(vdfMsg);
        }
        else if (vdfMsg->getVdfType() == VDF_PROOF_RESPONSE) {
            handleProofResponse(vdfMsg);
        }
        delete vdfMsg;
    }
    else {
        delete msg;
    }
}

void FogNode::finish()
{
    cSimpleModule::finish();
    if (fogLogFile.is_open()) {
        fogLogFile.flush();
    }
}

void FogNode::processBeaconReport(VdfMessage* msg)
{
    std::string pseudo = msg->getVehiclePseudonym();
    if (pseudo.empty()) return;

    PseudonymBeacon b;
    b.rxTime = msg->getMsgTimestamp();
    b.sendTime = msg->getSendTimestamp();
    b.rsuId = msg->getRsuId();
    b.rssi = msg->getRssi_dBm();
    b.msgCnt = msg->getMsgCnt();
    b.x = msg->getPosX();
    b.y = msg->getPosY();
    b.speed = msg->getSpeedVal();
    b.heading = msg->getClaimedHeading();
    b.laneIndex = msg->getClaimedLaneIndex();
    b.edgeId = msg->getClaimedEdgeId();
    b.laneId = msg->getClaimedLaneId();

    PseudonymState& st = pseudoMap[pseudo];
    st.pseudonym = pseudo;
    st.beaconsInCurrentSec.push_back(b);
    st.recentBeacons.push_back(b);

    // Keep last 4 seconds of beacons for interval and CV estimation
    while (!st.recentBeacons.empty() && (b.rxTime - st.recentBeacons.front().rxTime) > 4.0) {
        st.recentBeacons.pop_front();
    }

    // Event-triggered puzzle: challenge newly observed pseudonym or if no valid VDF proof exists
    if (!st.hasVdf && (!st.challengePending || (simTime().dbl() - st.lastChallengeTime > 15.0))) {
        sendEventChallenge(pseudo, b.rsuId);
    }
}

void FogNode::sendEventChallenge(const std::string& pseudo, int rsuId)
{
    if (rsuApps.empty()) cacheRsuApps();
    if (rsuApps.empty()) return;

    cModule* targetRsuApp = nullptr;
    for (cModule* app : rsuApps) {
        if (app->getParentModule()->getIndex() == rsuId) {
            targetRsuApp = app;
            break;
        }
    }
    if (!targetRsuApp) targetRsuApp = rsuApps.front();

    long eventNonce = static_cast<long>(simTime().raw()) + static_cast<long>(pseudoMap.size());
    VdfMessage* challenge = new VdfMessage("vdfEventChallenge");
    challenge->setVdfType(VDF_CHALLENGE);
    challenge->setVehiclePseudonym(pseudo.c_str());
    challenge->setIsEventPuzzle(true);
    challenge->setRsuId(rsuId);
    challenge->setX(CryptoUtils::generateChallengeX("fog0", rsuId, pseudo, simTime().dbl(), eventNonce, nHex).c_str());
    challenge->setN(nHex.c_str());
    challenge->setT(currentDifficultyT);
    challenge->setMsgTimestamp(simTime().dbl());
    challenge->setNonce(eventNonce);

    pseudoMap[pseudo].challengePending = true;
    pseudoMap[pseudo].lastChallengeTime = simTime().dbl();

    sendDirect(challenge, targetRsuApp, "fromFog");
}

void FogNode::handleProofResponse(VdfMessage* msg)
{
    std::string pseudo = msg->getVehiclePseudonym();
    if (pseudo.empty()) return;

    // Verify Wesolowski proof
    bool valid = CryptoUtils::verifyWesolowskiVdf(msg->getX(), msg->getT(), msg->getN(), msg->getY(), msg->getPi());
    if (valid) {
        PseudonymState& st = pseudoMap[pseudo];
        st.latestT = msg->getT();
        st.latestTa = msg->getTa();
        st.latestTe = msg->getT() * 0.0006 + 0.004;
        st.latestVdfSolvedTime = simTime().dbl();
        st.hasVdf = true;
        st.isEventPuzzle = msg->isEventPuzzle();
        st.challengePending = false;
    }
}

void FogNode::sendPeriodicChallenge()
{
    if (rsuApps.empty()) cacheRsuApps();
    if (rsuApps.empty()) return;

    long epochNonce = static_cast<long>(simTime().raw());
    for (cModule* rsuApp : rsuApps) {
        VdfMessage* challenge = new VdfMessage("vdfChallenge");
        challenge->setVdfType(VDF_CHALLENGE);
        challenge->setVehiclePseudonym("BROADCAST");
        challenge->setIsEventPuzzle(false);
        challenge->setRsuId(rsuApp->getParentModule()->getIndex());
        challenge->setX(CryptoUtils::generateChallengeX("fog0", 0, "BROADCAST", simTime().dbl(), epochNonce, nHex).c_str());
        challenge->setN(nHex.c_str());
        challenge->setT(currentDifficultyT);
        challenge->setMsgTimestamp(simTime().dbl());
        challenge->setNonce(epochNonce);

        sendDirect(challenge, rsuApp, "fromFog");
    }
}

double FogNode::calculateMedian(std::vector<double> v)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double FogNode::calculateMAD(const std::vector<double>& v, double med)
{
    if (v.empty()) return 0.0;
    std::vector<double> devs;
    devs.reserve(v.size());
    for (double x : v) devs.push_back(std::abs(x - med));
    return calculateMedian(devs);
}

std::vector<double> FogNode::computeSoftmax(const std::vector<double>& counts)
{
    double maxC = -1e9;
    for (double c : counts) if (c > maxC) maxC = c;
    double sumExp = 0.0;
    std::vector<double> exps(counts.size());
    for (size_t i = 0; i < counts.size(); ++i) {
        exps[i] = std::exp(counts[i] - maxC);
        sumExp += exps[i];
    }
    std::vector<double> w(counts.size());
    for (size_t i = 0; i < counts.size(); ++i) {
        w[i] = (sumExp > 0.0) ? (exps[i] / sumExp) : 0.25;
    }
    return w;
}

void FogNode::evaluateAndLogCurrentSecond(double ts)
{
    if (!fogLogFile.is_open()) return;

    // 1. Identify active pseudonyms this second
    std::vector<std::string> activePseudos;
    for (const auto& pair : pseudoMap) {
        if (!pair.second.beaconsInCurrentSec.empty()) {
            activePseudos.push_back(pair.first);
        }
    }

    if (activePseudos.empty()) return;

    int nActive = activePseudos.size();
    double sumSpeed = 0.0;

    struct EvaluatedRow {
        std::string pseudo;
        double x, y, speed, heading;
        int laneIndex;
        std::string edgeId, laneId;
        double accel;
        int rsuId;
        double distToRsu;
        double rssi;
        double pdr;
        double e2eDelay;
        double beaconInterval;
        double beaconCv;
        double neighborCount;
        int vdfT;
        double vdfTa, vdfTe, vdfAge;
        double vdfScore, spatialScore, temporalScore, historyScore;
        double wVdf, wSpat, wTemp, wHist;
        double suspicionScore;
        double tSS;
        int l1Flag;
    };

    std::vector<EvaluatedRow> rows;
    rows.reserve(nActive);

    // First pass: extract per-pseudonym measurements
    for (const auto& pseudo : activePseudos) {
        PseudonymState& st = pseudoMap[pseudo];
        const auto& bList = st.beaconsInCurrentSec;
        const auto& lastB = bList.back();

        EvaluatedRow r;
        r.pseudo = pseudo;
        r.x = lastB.x;
        r.y = lastB.y;
        r.speed = lastB.speed;
        r.heading = lastB.heading;
        r.laneIndex = lastB.laneIndex;
        r.edgeId = lastB.edgeId;
        r.laneId = lastB.laneId;

        sumSpeed += r.speed;

        // Acceleration
        if (st.lastObsSpeed >= 0.0) {
            r.accel = (r.speed - st.lastObsSpeed) / 1.0;
        } else {
            r.accel = 0.0;
        }
        st.lastObsSpeed = r.speed;

        // RSU selection: RSU with highest mean RSSI
        std::map<int, std::pair<double, int>> rsuStats;
        for (const auto& b : bList) {
            rsuStats[b.rsuId].first += b.rssi;
            rsuStats[b.rsuId].second += 1;
        }

        int bestRsu = 0;
        double bestMeanRssi = -999.0;
        for (const auto& entry : rsuStats) {
            double meanRssi = entry.second.first / entry.second.second;
            if (meanRssi > bestMeanRssi || (meanRssi == bestMeanRssi && entry.first < bestRsu)) {
                bestMeanRssi = meanRssi;
                bestRsu = entry.first;
            }
        }
        r.rsuId = bestRsu;
        r.rssi = bestMeanRssi;

        // RSU Euclidean distance (SUMO coordinate frame: C2=(400,400), E2=(800,400), D4=(600,800))
        double rsuX = 400.0, rsuY = 400.0;
        if (bestRsu == 1) { rsuX = 800.0; rsuY = 400.0; }
        else if (bestRsu == 2) { rsuX = 600.0; rsuY = 800.0; }
        r.distToRsu = std::hypot(r.x - rsuX, r.y - rsuY);

        // PDR: beacons received by best RSU / 10
        int rsuBeaconCount = rsuStats[bestRsu].second;
        double pdrVal = std::min(1.0, std::round(rsuBeaconCount) / 10.0);
        r.pdr = std::round(pdrVal * 10.0) / 10.0;

        // E2E Delay: mean of beacons received by best RSU
        double sumDelay = 0.0;
        int delayN = 0;
        for (const auto& b : bList) {
            if (b.rsuId == bestRsu) {
                double d = b.rxTime - b.sendTime.dbl();
                if (d > 0.0) {
                    sumDelay += d;
                    delayN++;
                }
            }
        }
        r.e2eDelay = (delayN > 0) ? (sumDelay / delayN) : 0.005;

        // Beacon interval and CV over last 3 seconds
        std::vector<double> intervals;
        for (size_t k = 1; k < st.recentBeacons.size(); ++k) {
            int deltaCnt = (st.recentBeacons[k].msgCnt - st.recentBeacons[k - 1].msgCnt + 128) % 128;
            if (deltaCnt > 0 && deltaCnt <= 10) {
                double dt = st.recentBeacons[k].rxTime - st.recentBeacons[k - 1].rxTime;
                intervals.push_back(dt / deltaCnt);
            }
        }
        if (intervals.size() >= 8) {
            double meanI = 0.0;
            for (double iv : intervals) meanI += iv;
            meanI /= intervals.size();
            double varI = 0.0;
            for (double iv : intervals) varI += (iv - meanI) * (iv - meanI);
            double sdI = std::sqrt(varI / intervals.size());
            r.beaconInterval = meanI;
            r.beaconCv = (meanI > 0.0) ? (sdI / meanI) : 0.0;
        } else {
            r.beaconInterval = std::numeric_limits<double>::quiet_NaN();
            r.beaconCv = std::numeric_limits<double>::quiet_NaN();
        }

        // VDF latest stats (NO SYNTHETIC FALLBACK: if no proof exists, row explicitly shows NaN)
        if (st.hasVdf) {
            r.vdfT = st.latestT;
            r.vdfTa = st.latestTa;
            r.vdfTe = st.latestTe;
            r.vdfAge = ts - st.latestVdfSolvedTime;
            double dev = std::abs(r.vdfTa - r.vdfTe);
            if (dev <= 0.05 * r.vdfTe) {
                r.vdfScore = 0.0;
            } else {
                r.vdfScore = std::min(1.0, std::max(0.0, (dev - 0.05 * r.vdfTe) / (r.vdfTe + 1e-9)));
            }
        } else {
            r.vdfT = currentDifficultyT;
            r.vdfTe = currentDifficultyT * 0.0006 + 0.004;
            r.vdfTa = std::numeric_limits<double>::quiet_NaN();
            r.vdfAge = std::numeric_limits<double>::quiet_NaN();
            r.vdfScore = std::numeric_limits<double>::quiet_NaN();
        }

        rows.push_back(r);
    }

    // Neighbor count (within 300m)
    for (size_t i = 0; i < rows.size(); ++i) {
        int nb = 0;
        for (size_t j = 0; j < rows.size(); ++j) {
            if (i != j && std::hypot(rows[i].x - rows[j].x, rows[i].y - rows[j].y) <= 300.0) {
                nb++;
            }
        }
        rows[i].neighborCount = nb;
    }

    // Spatial Score (Appendix A: denominator = v * dt + 5.0 m sensor noise floor)
    for (auto& r : rows) {
        PseudonymState& pst = pseudoMap[r.pseudo];
        if (pst.lastObsTime > 0.0 && (ts - pst.lastObsTime) <= 2.0) {
            double D = std::hypot(r.x - pst.lastObsX, r.y - pst.lastObsY);
            double v = 0.5 * (r.speed + pst.lastObsSpeed);
            double dt = ts - pst.lastObsTime;
            double D_dev = std::abs(D - v * dt);
            r.spatialScore = std::min(1.0, std::max(0.0, D_dev / (v * dt + 5.0)));
        } else {
            r.spatialScore = 0.0;
        }
        pst.lastObsX = r.x;
        pst.lastObsY = r.y;
        pst.lastObsSpeed = r.speed;
        pst.lastObsTime = ts;
    }

    // Temporal Score: CV / CVmax (CVmax = median + 4.0 * MAD of the second's CVs, clipped 0.08 - 0.40)
    std::vector<double> cvVals;
    for (const auto& r : rows) {
        if (!std::isnan(r.beaconCv) && r.beaconCv > 0.0) cvVals.push_back(r.beaconCv);
    }
    double medCv = calculateMedian(cvVals);
    double madCv = calculateMAD(cvVals, medCv);
    double cvMax = std::min(0.40, std::max(0.08, medCv + 4.0 * madCv));
    for (auto& r : rows) {
        if (std::isnan(r.beaconCv)) {
            r.temporalScore = 0.0;
        } else {
            r.temporalScore = std::min(1.0, std::max(0.0, r.beaconCv / cvMax));
        }
    }

    // History Score (Appendix A Formula 5: lambda = 0.1 + 0.9 * emaLn)
    double lambda = 0.1 + 0.9 * emaLn;
    for (auto& r : rows) {
        r.historyScore = 1.0 - std::exp(-lambda * pseudoMap[r.pseudo].flaggedCount);
    }

    // Category Thresholds & Softmax Weights (Appendix A Formula 6)
    std::vector<double> vdfScores, spatScores, tempScores, histScores;
    for (const auto& r : rows) {
        if (!std::isnan(r.vdfScore)) vdfScores.push_back(r.vdfScore);
        spatScores.push_back(r.spatialScore);
        tempScores.push_back(r.temporalScore);
        histScores.push_back(r.historyScore);
    }

    double medVdf = calculateMedian(vdfScores);
    double tVdf = std::min(0.95, std::max(0.10, medVdf + 1.5 * calculateMAD(vdfScores, medVdf)));
    double medSpat = calculateMedian(spatScores);
    double tSpat = std::min(0.95, std::max(0.10, medSpat + 1.5 * calculateMAD(spatScores, medSpat)));
    double medTemp = calculateMedian(tempScores);
    double tTemp = std::min(0.95, std::max(0.10, medTemp + 1.5 * calculateMAD(tempScores, medTemp)));
    double medHist = calculateMedian(histScores);
    double tHist = std::min(0.95, std::max(0.10, medHist + 1.5 * calculateMAD(histScores, medHist)));

    double cVdf = 0, cSpat = 0, cTemp = 0, cHist = 0;
    for (const auto& r : rows) {
        if (!std::isnan(r.vdfScore) && r.vdfScore > tVdf) cVdf += 1.0;
        if (r.spatialScore > tSpat) cSpat += 1.0;
        if (r.temporalScore > tTemp) cTemp += 1.0;
        if (r.historyScore > tHist) cHist += 1.0;
    }

    std::vector<double> baseW;
    if (weightMode == "fraction") {
        double sumC = cVdf + cSpat + cTemp + cHist;
        if (sumC > 0.0) {
            baseW = {cVdf / sumC, cSpat / sumC, cTemp / sumC, cHist / sumC};
        } else {
            baseW = {0.25, 0.25, 0.25, 0.25};
        }
    } else {
        // Published default: softmax
        baseW = computeSoftmax({cVdf, cSpat, cTemp, cHist});
    }

    // Suspicion Score with Missing-VDF Renormalization (Appendix A Formula 6-7)
    for (auto& r : rows) {
        if (!std::isnan(r.vdfScore)) {
            r.wVdf = baseW[0];
            r.wSpat = baseW[1];
            r.wTemp = baseW[2];
            r.wHist = baseW[3];
            r.suspicionScore = r.wVdf * r.vdfScore + r.wSpat * r.spatialScore + r.wTemp * r.temporalScore + r.wHist * r.historyScore;
        } else {
            // Exclude VDF from weights and renormalise remaining
            double rem = baseW[1] + baseW[2] + baseW[3];
            if (rem > 0.0) {
                r.wVdf = 0.0;
                r.wSpat = baseW[1] / rem;
                r.wTemp = baseW[2] / rem;
                r.wHist = baseW[3] / rem;
            } else {
                r.wVdf = 0.0;
                r.wSpat = 1.0 / 3.0;
                r.wTemp = 1.0 / 3.0;
                r.wHist = 1.0 / 3.0;
            }
            r.vdfScore = 0.0; // Clean CSV reporting
            r.suspicionScore = r.wSpat * r.spatialScore + r.wTemp * r.temporalScore + r.wHist * r.historyScore;
        }
        ssCircularBuffer.push_back(r.suspicionScore);
        if (ssCircularBuffer.size() > 1000) {
            ssCircularBuffer.pop_front();
        }
    }

    std::vector<double> bufVec(ssCircularBuffer.begin(), ssCircularBuffer.end());
    double medBuf = calculateMedian(bufVec);
    double madBuf = calculateMAD(bufVec, medBuf);
    double tSS = std::min(0.75, std::max(0.35, medBuf + thresholdMultiplierK * madBuf));

    int flaggedCountThisSec = 0;
    for (auto& r : rows) {
        r.tSS = tSS;
        r.l1Flag = (r.suspicionScore > tSS) ? 1 : 0;
        if (r.l1Flag) {
            flaggedCountThisSec++;
            pseudoMap[r.pseudo].flaggedCount++;
        }
    }

    // Update EMA flagged fraction Ln and adaptive difficulty T (Appendix A Formula 1)
    double flaggedFrac = (double)flaggedCountThisSec / (double)nActive;
    emaLn = 0.7 * emaLn + 0.3 * flaggedFrac;
    double Dn = std::min(1.0, (double)nActive / 150.0);
    double Sn = std::min(1.0, (sumSpeed / nActive) / (50.0 / 3.6));
    currentDifficultyT = static_cast<int>(std::round(500.0 + 2500.0 * std::min(1.0, std::max(0.0, 0.45 * Dn + 0.35 * emaLn + 0.20 * (1.0 - Sn)))));

    // Write evaluated rows to fog_run_{runId}.csv
    fogLogFile << std::fixed << std::setprecision(6);
    for (const auto& r : rows) {
        fogLogFile << r.pseudo << ","
                   << runIdVal << ","
                   << densityVal << ","
                   << ts << ","
                   << r.x << ","
                   << r.y << ","
                   << r.speed << ","
                   << r.heading << ","
                   << r.laneIndex << ","
                   << r.accel << ","
                   << r.edgeId << ","
                   << r.laneId << ","
                   << r.rsuId << ","
                   << r.distToRsu << ","
                   << r.rssi << ","
                   << r.pdr << ","
                   << r.e2eDelay << ",";
        if (std::isnan(r.beaconInterval)) fogLogFile << "NaN,"; else fogLogFile << r.beaconInterval << ",";
        if (std::isnan(r.beaconCv)) fogLogFile << "NaN,"; else fogLogFile << r.beaconCv << ",";
        fogLogFile << r.neighborCount << ","
                   << r.vdfT << ",";
        if (std::isnan(r.vdfTa)) fogLogFile << "NaN,"; else fogLogFile << r.vdfTa << ",";
        fogLogFile << r.vdfTe << ",";
        if (std::isnan(r.vdfAge)) fogLogFile << "NaN,"; else fogLogFile << r.vdfAge << ",";
        fogLogFile << r.vdfScore << ","
                   << r.spatialScore << ","
                   << r.temporalScore << ","
                   << r.historyScore << ","
                   << r.wVdf << ","
                   << r.wSpat << ","
                   << r.wTemp << ","
                   << r.wHist << ","
                   << r.suspicionScore << ","
                   << r.tSS << ","
                   << r.l1Flag << "\n";
    }
    fogLogFile.flush();

    // Trigger event challenges on suspicious behavior with deduplication check
    for (const auto& r : rows) {
        PseudonymState& pst = pseudoMap[r.pseudo];
        if (!pst.challengePending || (ts - pst.lastChallengeTime > 15.0)) {
            if (r.l1Flag == 1 || r.spatialScore > 0.3 || r.temporalScore > 0.3) {
                sendEventChallenge(r.pseudo, r.rsuId);
            }
        }
    }

    // Clear current-second beacon buffer for next tick
    for (auto& pair : pseudoMap) {
        pair.second.beaconsInCurrentSec.clear();
    }
}
