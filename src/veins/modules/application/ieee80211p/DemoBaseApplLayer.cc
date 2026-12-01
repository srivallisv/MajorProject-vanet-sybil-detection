#include "veins/modules/application/ieee80211p/DemoBaseApplLayer.h"
#include "veins/modules/messages/VdfMessage_m.h"
#include "veins/modules/application/ieee80211p/CryptoUtils.h"
#include <iomanip>
#include <sstream>
#include <cmath>
#include <algorithm>

using namespace veins;

Define_Module(veins::DemoBaseApplLayer);

std::ofstream DemoBaseApplLayer::gtLogFile;
std::mutex DemoBaseApplLayer::gtLogMutex;
bool DemoBaseApplLayer::gtHeaderWritten = false;

void DemoBaseApplLayer::safeCancelAndDelete(omnetpp::cMessage*& msg) {
    if (msg != nullptr) {
        cancelAndDelete(msg);
        msg = nullptr;
    }
}

DemoBaseApplLayer::~DemoBaseApplLayer()
{
    safeCancelAndDelete(sendBeaconEvt);
    safeCancelAndDelete(sendWSAEvt);
    safeCancelAndDelete(cpuProcessEvt);
    safeCancelAndDelete(rotationEvt);
    safeCancelAndDelete(gtEvt);

    if (!isRsu) {
        double nextSec = std::ceil(simTime().dbl());
        if (nextSec <= lastGtSec && lastBeaconSentTime > (lastGtSec - 0.1)) {
            nextSec = lastGtSec + 1.0;
        }
        if (nextSec < 120.0 && simTime().dbl() >= 119.0) nextSec = 120.0;
        if (nextSec >= 120.0 && nextSec <= 420.0 && nextSec > lastGtSec) {
            logGroundTruth(nextSec);
        }
        hasSentBeaconsSinceLastGt = false;
        std::lock_guard<std::mutex> lock(gtLogMutex);
        if (gtLogFile.is_open()) {
            gtLogFile.flush();
        }
    }
}

void DemoBaseApplLayer::initialize(int stage)
{
    BaseApplLayer::initialize(stage);

    if (stage == 0) {
        isRsu = getParentModule()->isName("rsu");

        // Initialize pointers to mobility
        if (FindModule<TraCIMobility*>::findSubModule(getParentModule())) {
            mobility = TraCIMobilityAccess().get(getParentModule());
            traci = mobility->getCommandInterface();
            traciVehicle = mobility->getVehicleCommandInterface();
        } else {
            traci = nullptr;
            mobility = nullptr;
            traciVehicle = nullptr;
        }

        mac = FindModule<DemoBaseApplLayerToMac1609_4Interface*>::findSubModule(getParentModule());

        headerLength = par("headerLength");
        sendBeacons = par("sendBeacons").boolValue();
        beaconLengthBits = par("beaconLengthBits");
        beaconUserPriority = par("beaconUserPriority");
        beaconInterval = par("beaconInterval");

        dataLengthBits = par("dataLengthBits");
        dataOnSch = par("dataOnSch").boolValue();
        dataUserPriority = par("dataUserPriority");

        wsaInterval = par("wsaInterval").doubleValue();
    }
    else if (stage == 1) {
        if (!mac) return;
        myId = mac->getMACAddress();

        runId = 0;
        density = 100;
        if (const char* envRun = std::getenv("RUN_ID")) {
            try { runId = std::stoi(envRun); } catch (...) {}
        }
        if (const char* envDens = std::getenv("DENSITY")) {
            try { density = std::stoi(envDens); } catch (...) {}
        }

        globalUid = static_cast<int64_t>(runId) * 1000LL + static_cast<int64_t>(myId);

        if (!isRsu) {
            insertionTime = simTime().dbl();

            // Subscribe to mobility signals from parent host module
            findHost()->subscribe(BaseMobility::mobilityStateChangedSignal, this);
            findHost()->subscribe(TraCIMobility::parkingStateChangedSignal, this);

            // Seed PRNG uniquely and deterministically per vehicle
            prng.seed(static_cast<uint64_t>(globalUid) ^ 0x5bf03635ULL);

            // Initialize GPS error from steady-state AR(1) model: rho = 0.97, sd = 2.5m
            std::normal_distribution<double> normGpsInit(0.0, 2.5);
            gpsErrX = normGpsInit(prng);
            gpsErrY = normGpsInit(prng);

            // Register with CA to obtain certificate and pool of 5 pseudonyms
            registerWithCA();

            // Assign Sybil behavior profile
            profile = SybilRegistry::getInstance().assignVehicle(globalUid, myId);

            // Initialize ghost delays if attacker
            if (profile.isSybil) {
                ghostDelays = profile.ghostDelays;
                ghostSensors.resize(5);
                for (auto& gs : ghostSensors) {
                    gs.gpsErrX = 0.0;
                    gs.gpsErrY = 0.0;
                }
            }

            // Initialize position immediately
            handlePositionUpdate(nullptr);

            // Schedule initial beacon after 12.0s OBU startup / GPS lock delay (Declared input)
            sendBeaconEvt = new cMessage("sendBeaconEvt", SEND_BEACON_EVT);
            sendWSAEvt = new cMessage("sendWSAEvt", SEND_WSA_EVT);
            scheduleAt(simTime() + 12.0 + (dblrand() * 0.1), sendBeaconEvt);

            // Schedule periodic 1.0s ground truth logger
            gtEvt = new cMessage("gtEvt", GT_LOG_EVT);
            double firstLogTime = std::ceil(simTime().dbl());
            if (firstLogTime <= simTime().dbl()) firstLogTime += 1.0;
            scheduleAt(SimTime(firstLogTime), gtEvt);

            // Schedule CPU processing timer
            cpuProcessEvt = new cMessage("cpuProcessEvt", CPU_PROCESS_EVT);

            // Schedule pseudonym rotation for genuine vehicle (U(60, 120)s)
            rotationEvt = new cMessage("rotationEvt", SEND_ROTATION_EVT);
            if (!profile.isSybil) {
                std::uniform_real_distribution<double> rotDist(60.0, 120.0);
                nextRotationTime = simTime().dbl() + rotDist(prng);
                scheduleAt(SimTime(nextRotationTime), rotationEvt);
            }

            // Open ground-truth log file if not already open
            std::lock_guard<std::mutex> lock(gtLogMutex);
            if (!gtLogFile.is_open()) {
                std::string path = "raw_logs/gt_run_" + std::to_string(runId) + ".csv";
                gtLogFile.open(path, std::ios::out | std::ios::trunc);
                if (!gtLogFile.is_open()) {
                    gtLogFile.open("../../vanet_dataset/raw_logs/gt_run_" + std::to_string(runId) + ".csv", std::ios::out | std::ios::trunc);
                }
                if (gtLogFile.is_open() && !gtHeaderWritten) {
                    gtLogFile << "timestamp,pseudonym_id,gt_vehicle_id,gt_vehicle_uid,label,gt_is_ghost,gt_n_concurrent,gt_attack_profile,gt_intensity,gt_pool_slot,gt_cpu_factor,gt_true_x,gt_true_y,gt_true_speed,gt_true_heading,gt_edge_id,gt_lane_index,gt_lane_id,gt_internal_junction_flag\n";
                    gtHeaderWritten = true;
                }
            }
        }
    }
}

void DemoBaseApplLayer::finish()
{
    BaseApplLayer::finish();
    safeCancelAndDelete(gtEvt);
    safeCancelAndDelete(sendBeaconEvt);
    safeCancelAndDelete(sendWSAEvt);
    safeCancelAndDelete(cpuProcessEvt);
    safeCancelAndDelete(rotationEvt);
    if (!isRsu) {
        double nextSec = std::ceil(simTime().dbl());
        if (nextSec <= lastGtSec && lastBeaconSentTime > (lastGtSec - 0.1)) {
            nextSec = lastGtSec + 1.0;
        }
        if (nextSec < 120.0 && simTime().dbl() >= 119.0) nextSec = 120.0;
        if (nextSec >= 120.0 && nextSec <= 420.0 && nextSec > lastGtSec) {
            logGroundTruth(nextSec);
        }
        hasSentBeaconsSinceLastGt = false;
        std::lock_guard<std::mutex> lock(gtLogMutex);
        if (gtLogFile.is_open()) {
            gtLogFile.flush();
        }
    }
}

void DemoBaseApplLayer::registerWithCA()
{
    std::string encKeyHex;
    certificate = CertificateAuthority::getInstance().registerVehicle(globalUid, privateKeyPem, encKeyHex);
    if (!certificate.pseudonymPool.empty()) {
        activePseudonym = certificate.pseudonymPool[0];
        currentPseudonymIndex = 0;
    }
    if (!encKeyHex.empty()) {
        decryptedSessionKey = CertificateAuthority::getInstance().decryptSessionKey(encKeyHex, privateKeyPem);
    }
}

void DemoBaseApplLayer::receiveSignal(cComponent* source, simsignal_t signalID, cObject* obj, cObject* details)
{
    Enter_Method_Silent();
    if (signalID == BaseMobility::mobilityStateChangedSignal) {
        handlePositionUpdate(obj);
    }
    else if (signalID == TraCIMobility::parkingStateChangedSignal) {
        handleParkingUpdate(obj);
    }
}

void DemoBaseApplLayer::handlePositionUpdate(cObject* obj)
{
    if (isRsu || !mobility) return;

    Coord omnetPos = mobility->getPositionAt(simTime());
    if (mobility->getManager() && mobility->getManager()->getConnection()) {
        TraCICoord sumoPos = mobility->getManager()->getConnection()->omnet2traci(omnetPos);
        curPosition = Coord(sumoPos.x, sumoPos.y, omnetPos.z);
    } else {
        curPosition = omnetPos;
    }

    if (traciVehicle) {
        lastNormalSpeed = traciVehicle->getSpeed();
        lastNormalHeading = traciVehicle->getAngle();
        std::string roadId = traciVehicle->getRoadId();
        int laneIdx = traciVehicle->getLaneIndex();
        if (roadId.rfind(':', 0) != 0) {
            lastNormalEdgeId = roadId;
            lastNormalLaneIdx = laneIdx;
        }
    }
    curSpeed = Coord(lastNormalSpeed, 0, 0);
    std::string recordedEdge = lastNormalEdgeId;
    int recordedLaneIdx = lastNormalLaneIdx;
    std::string recordedLaneId = recordedEdge + "_" + std::to_string(recordedLaneIdx);

    // Save to trajectory buffer (true SUMO coordinates)
    TrajectoryPoint pt;
    pt.timestamp = simTime().dbl();
    pt.trueX = curPosition.x;
    pt.trueY = curPosition.y;
    pt.speed = lastNormalSpeed;
    pt.heading = lastNormalHeading;
    pt.laneIndex = recordedLaneIdx;
    pt.edgeId = recordedEdge;
    pt.laneId = recordedLaneId;
    pt.isInternal = false;

    trajectoryBuffer.push_back(pt);

    // Prune trajectory buffer: keep last 65 seconds
    while (!trajectoryBuffer.empty() && (pt.timestamp - trajectoryBuffer.front().timestamp) > 65.0) {
        trajectoryBuffer.pop_front();
    }

    // Update AR(1) GPS error model: rho = 0.97, sd = 2.5m
    std::normal_distribution<double> normGps(0.0, 2.5);
    double epsX = normGps(prng);
    double epsY = normGps(prng);
    double sqrtFactor = std::sqrt(1.0 - 0.97 * 0.97);
    gpsErrX = 0.97 * gpsErrX + sqrtFactor * epsX;
    gpsErrY = 0.97 * gpsErrY + sqrtFactor * epsY;

    // Multipath spike on 0.5% of seconds (sd = 30m) - transient error applied only to this second
    std::uniform_real_distribution<double> unif01(0.0, 1.0);
    if (unif01(prng) < 0.005) {
        std::normal_distribution<double> spikeDist(0.0, 30.0);
        transientSpikeX = spikeDist(prng);
        transientSpikeY = spikeDist(prng);
    } else {
        transientSpikeX = 0.0;
        transientSpikeY = 0.0;
    }

    // Update ghost independent AR(1) sensor noise
    for (auto& gs : ghostSensors) {
        double gx = normGps(prng);
        double gy = normGps(prng);
        gs.gpsErrX = 0.97 * gs.gpsErrX + sqrtFactor * gx;
        gs.gpsErrY = 0.97 * gs.gpsErrY + sqrtFactor * gy;
    }
}

void DemoBaseApplLayer::updateCurrentPosition()
{
}

void DemoBaseApplLayer::logGroundTruth(double now)
{
    if (now < 120.0 || now > 420.0) return; // Measurement window [120, 420]
    if (trajectoryBuffer.empty()) return;

    lastGtSec = now;
    hasSentBeaconsSinceLastGt = false;

    const TrajectoryPoint& cur = trajectoryBuffer.back();
    std::lock_guard<std::mutex> lock(gtLogMutex);
    if (!gtLogFile.is_open()) return;

    std::string labelStr = profile.isSybil ? "Sybil" : "Genuine";

    if (!profile.isSybil) {
        // Genuine vehicle: exactly 1 active pseudonym
        gtLogFile << std::fixed << std::setprecision(6)
                  << now << ","
                  << activePseudonym << ","
                  << myId << ","
                  << globalUid << ","
                  << labelStr << ","
                  << 0 << "," // gt_is_ghost
                  << 1 << "," // gt_n_concurrent
                  << "Genuine" << ","
                  << 0.0 << "," // gt_intensity
                  << currentPseudonymIndex << ","
                  << profile.cpuFactor << ","
                  << cur.trueX << ","
                  << cur.trueY << ","
                  << cur.speed << ","
                  << cur.heading << ","
                  << cur.edgeId << ","
                  << cur.laneIndex << ","
                  << cur.laneId << ","
                  << (cur.isInternal ? 1 : 0) << "\n";
    } else {
        // Attacker: check if silent period (buffer < 12s)
        double bufferAge = trajectoryBuffer.back().timestamp - trajectoryBuffer.front().timestamp;
        if (bufferAge < 12.0) return; // Silent until 12s buffer holds (Amendment 6)

        int m = profile.nConcurrent;
        // Primary pseudonym (slot 0)
        gtLogFile << std::fixed << std::setprecision(6)
                  << now << ","
                  << activePseudonym << ","
                  << myId << ","
                  << globalUid << ","
                  << labelStr << ","
                  << 0 << "," // primary is not ghost
                  << m << ","
                  << profile.attackType << ","
                  << profile.intensity << ","
                  << 0 << "," // slot 0
                  << profile.cpuFactor << ","
                  << cur.trueX << ","
                  << cur.trueY << ","
                  << cur.speed << ","
                  << cur.heading << ","
                  << cur.edgeId << ","
                  << cur.laneIndex << ","
                  << cur.laneId << ","
                  << (cur.isInternal ? 1 : 0) << "\n";

        // Ghost pseudonyms (slots 1 to m-1)
        for (int j = 0; j < m - 1 && j < (int)ghostDelays.size(); ++j) {
            if (j + 1 >= (int)certificate.pseudonymPool.size()) break;
            std::string ghostPseudo = certificate.pseudonymPool[j + 1];
            double d = ghostDelays[j];
            double targetTime = now - d;

            // Find closest sample in trajectory buffer
            const TrajectoryPoint* bestPt = &trajectoryBuffer.front();
            double minDiff = 1e9;
            for (const auto& tp : trajectoryBuffer) {
                double diff = std::abs(tp.timestamp - targetTime);
                if (diff < minDiff) {
                    minDiff = diff;
                    bestPt = &tp;
                }
            }

            gtLogFile << std::fixed << std::setprecision(6)
                      << now << ","
                      << ghostPseudo << ","
                      << myId << ","
                      << globalUid << ","
                      << labelStr << ","
                      << 1 << "," // is ghost
                      << m << ","
                      << profile.attackType << ","
                      << profile.intensity << ","
                      << (j + 1) << ","
                      << profile.cpuFactor << ","
                      << bestPt->trueX << ","
                      << bestPt->trueY << ","
                      << bestPt->speed << ","
                      << bestPt->heading << ","
                      << bestPt->edgeId << ","
                      << bestPt->laneIndex << ","
                      << bestPt->laneId << ","
                      << (bestPt->isInternal ? 1 : 0) << "\n";
        }
    }
    gtLogFile.flush();
}

void DemoBaseApplLayer::handleMessage(cMessage* msg)
{
    if (msg->isSelfMessage()) {
        handleSelfMsg(msg);
    } else if (hasGate("fromFog") && msg->getArrivalGateId() == findGate("fromFog")) {
        handleVdfMessage(msg);
    } else {
        BaseApplLayer::handleMessage(msg);
    }
}

void DemoBaseApplLayer::handleVdfMessage(cMessage* msg)
{
    VdfMessage* vdfMsg = dynamic_cast<VdfMessage*>(msg);
    if (!vdfMsg) {
        delete msg;
        return;
    }
    if (isRsu) {
        if (vdfMsg->getVdfType() == VDF_CHALLENGE) {
            populateWSM(vdfMsg, LAddress::L2BROADCAST());
            vdfMsg->setChannelNumber(static_cast<int>(Channel::cch));
            sendDown(vdfMsg);
            return;
        }
    }
    delete msg;
}

void DemoBaseApplLayer::handleSelfMsg(cMessage* msg)
{
    switch (msg->getKind()) {
    case GT_LOG_EVT: {
        double currentSec = std::round(simTime().dbl());
        logGroundTruth(currentSec);
        scheduleAt(simTime() + 1.0, gtEvt);
        break;
    }

    case SEND_BEACON_EVT: {
        if (!sendBeacons || isRsu) break;

        // Update current position from mobility (in-memory, zero socket calls)
        if (mobility) {
            Coord omnetPos = mobility->getPositionAt(simTime());
            if (mobility->getManager() && mobility->getManager()->getConnection()) {
                TraCICoord sumoPos = mobility->getManager()->getConnection()->omnet2traci(omnetPos);
                curPosition = Coord(sumoPos.x, sumoPos.y, omnetPos.z);
            } else {
                curPosition = omnetPos;
            }
        }

        // OBU start-up / GPS lock delay (12.0s silent period for all vehicles)
        if (simTime().dbl() - insertionTime < 12.0) {
            scheduleAt(simTime() + 0.1, sendBeaconEvt);
            break;
        }

        // Check silent period for genuine vehicle
        if (!profile.isSybil && inSilentPeriod) {
            if (simTime().dbl() >= silentPeriodEndTime) {
                inSilentPeriod = false;
            } else {
                scheduleAt(simTime() + 0.1, sendBeaconEvt);
                break;
            }
        }

        // Speed sensor noise (sd = 0.3 m/s)
        std::normal_distribution<double> normSpeedNoise(0.0, 0.3);
        double sNoise = normSpeedNoise(prng);

        double now = simTime().dbl();

        if (!profile.isSybil) {
            // Genuine vehicle: 1 active pseudonym
            Coord claimedPos = curPosition;
            claimedPos.x += (gpsErrX + transientSpikeX);
            claimedPos.y += (gpsErrY + transientSpikeY);
            Coord claimedSpeed = curSpeed;
            double spdLen = std::max(0.0, curSpeed.length() + sNoise);
            if (curSpeed.length() > 1e-3) {
                claimedSpeed = curSpeed * (spdLen / curSpeed.length());
            }

            double heading = lastNormalHeading;
            std::string roadId = lastNormalEdgeId;
            int laneIdx = lastNormalLaneIdx;
            std::string laneId = roadId + "_" + std::to_string(laneIdx);

            sendSingleBeacon(activePseudonym, claimedPos, claimedSpeed, heading, laneIdx, roadId, laneId);
        } else {
            // Attacker: check if trajectory buffer has 12 seconds
            double bufferAge = 0.0;
            if (!trajectoryBuffer.empty()) {
                bufferAge = trajectoryBuffer.back().timestamp - trajectoryBuffer.front().timestamp;
            }
            if (bufferAge < 12.0) {
                // Stay silent until buffer age >= 12s (Amendment 6)
                scheduleAt(simTime() + 0.1, sendBeaconEvt);
                break;
            }

            // Primary pseudonym beacon (slot 0)
            Coord claimedPos = curPosition;
            claimedPos.x += (gpsErrX + transientSpikeX);
            claimedPos.y += (gpsErrY + transientSpikeY);
            Coord claimedSpeed = curSpeed;
            double spdLen = std::max(0.0, curSpeed.length() + sNoise);
            if (curSpeed.length() > 1e-3) {
                claimedSpeed = curSpeed * (spdLen / curSpeed.length());
            }
            double heading = lastNormalHeading;
            std::string roadId = lastNormalEdgeId;
            int laneIdx = lastNormalLaneIdx;
            std::string laneId = roadId + "_" + std::to_string(laneIdx);

            sendSingleBeacon(activePseudonym, claimedPos, claimedSpeed, heading, laneIdx, roadId, laneId);

            std::uniform_real_distribution<double> unif01(0.0, 1.0);

            // PositionJumper check: re-draw delay each second with probability (0.05 + 0.35 * s)
            if (profile.doPosJump && now >= nextJumpCheckTime) {
                nextJumpCheckTime = now + 1.0;
                if (unif01(prng) < (0.05 + 0.35 * profile.intensity)) {
                    std::uniform_real_distribution<double> jumpDist(2.0, 50.0);
                    for (size_t g = 0; g < ghostDelays.size(); ++g) {
                        double newD = jumpDist(prng);
                        double maxD = std::max(1.0, bufferAge - 1.5 * (g + 1));
                        ghostDelays[g] = std::min(newD, maxD);
                    }
                }
            }

            // Ghost pseudonyms (slots 1 to m-1)
            int m = profile.nConcurrent;
            for (int j = 0; j < m - 1 && j < (int)ghostDelays.size(); ++j) {
                if (j + 1 >= (int)certificate.pseudonymPool.size()) break;
                std::string ghostPseudo = certificate.pseudonymPool[j + 1];
                double d = ghostDelays[j];
                double targetTime = now - d;

                const TrajectoryPoint* bestPt = &trajectoryBuffer.front();
                double minDiff = 1e9;
                for (const auto& tp : trajectoryBuffer) {
                    double diff = std::abs(tp.timestamp - targetTime);
                    if (diff < minDiff) {
                        minDiff = diff;
                        bestPt = &tp;
                    }
                }

                // Independent sensor noise per ghost
                double gSpikeX = 0.0, gSpikeY = 0.0;
                if (unif01(prng) < 0.005) {
                    std::normal_distribution<double> spikeDist(0.0, 30.0);
                    gSpikeX = spikeDist(prng);
                    gSpikeY = spikeDist(prng);
                }
                std::normal_distribution<double> normSpeed(0.0, 0.3);
                double gSpeedNoise = normSpeed(prng);

                Coord ghostPos(bestPt->trueX + ghostSensors[j].gpsErrX + gSpikeX,
                               bestPt->trueY + ghostSensors[j].gpsErrY + gSpikeY, 0);
                Coord ghostSpeed(std::max(0.0, bestPt->speed + gSpeedNoise), 0, 0);

                sendSingleBeacon(ghostPseudo, ghostPos, ghostSpeed, bestPt->heading, bestPt->laneIndex, bestPt->edgeId, bestPt->laneId);
            }
        }

        // Beacon scheduling with jitter
        double baseInterval = 0.1; // 10 Hz
        double jitter = 0.0;
        if (profile.doIrregularBeacon) {
            // Irregular beacon jitter: sd = (5 + 40 * s) ms
            double sdSec = (5.0 + 40.0 * profile.intensity) / 1000.0;
            std::normal_distribution<double> jitDist(0.0, sdSec);
            jitter += jitDist(prng);
        }
        if (profile.isNoisyRadio) {
            // Noisy radio: 3x jitter
            std::normal_distribution<double> radioJit(0.0, 0.015);
            jitter += radioJit(prng);
        }

        double nextSend = std::max(0.01, baseInterval + jitter);
        scheduleAt(simTime() + nextSend, sendBeaconEvt);
        break;
    }

    case SEND_ROTATION_EVT: {
        rotatePseudonym();
        break;
    }

    case CPU_PROCESS_EVT: {
        stepCpuQueue();
        break;
    }

    default:
        break;
    }
}

void DemoBaseApplLayer::sendSingleBeacon(const std::string& pseudo, const Coord& pos, const Coord& speed, double heading, int laneIdx, const std::string& edgeId, const std::string& laneId)
{
    DemoSafetyMessage* bsm = new DemoSafetyMessage();
    populateWSM(bsm);

    // Increment msgCnt per pseudonym (0-127)
    uint8_t cnt = msgCounters[pseudo];
    msgCounters[pseudo] = (cnt + 1) % 128;

    bsm->setPseudonym(pseudo.c_str());
    bsm->setMsgCnt(cnt);
    bsm->setSendTimestamp(simTime() - SimTime(2500, SIMTIME_US));
    bsm->setSenderPos(pos);
    bsm->setSenderSpeed(speed);
    bsm->setClaimedHeading(heading);
    bsm->setClaimedLaneIndex(laneIdx);
    bsm->setClaimedEdgeId(edgeId.c_str());
    bsm->setClaimedLaneId(laneId.c_str());

    sendDown(bsm);
    hasSentBeaconsSinceLastGt = true;
    lastBeaconSentTime = simTime().dbl();
}

void DemoBaseApplLayer::rotatePseudonym()
{
    if (profile.isSybil) return; // Attackers do not rotate, they hold multiple concurrent pseudonyms

    // If beacons were transmitted under the current pseudonym during this second,
    // flush ground truth for the current second before rotating to the new pseudonym
    if (!isRsu && hasSentBeaconsSinceLastGt) {
        double nextSec = std::ceil(simTime().dbl());
        if (nextSec <= lastGtSec) nextSec = lastGtSec + 1.0;
        if (nextSec < 120.0 && simTime().dbl() >= 119.0) nextSec = 120.0;
        if (nextSec >= 120.0 && nextSec <= 420.0) {
            logGroundTruth(nextSec);
        }
        hasSentBeaconsSinceLastGt = false;
        std::lock_guard<std::mutex> lock(gtLogMutex);
        if (gtLogFile.is_open()) {
            gtLogFile.flush();
        }
    }

    // Genuine rotation: draw silent period U(1.0, 2.0)s
    std::uniform_real_distribution<double> silentDist(1.0, 2.0);
    inSilentPeriod = true;
    silentPeriodEndTime = simTime().dbl() + silentDist(prng);

    // Rotate to next pseudonym if available in pool of 5
    if (currentPseudonymIndex + 1 < (int)certificate.pseudonymPool.size()) {
        currentPseudonymIndex++;
        activePseudonym = certificate.pseudonymPool[currentPseudonymIndex];
    }

    // Schedule next rotation after U(60, 120)s
    std::uniform_real_distribution<double> rotDist(60.0, 120.0);
    nextRotationTime = simTime().dbl() + rotDist(prng);
    scheduleAt(SimTime(nextRotationTime), rotationEvt);
}

void DemoBaseApplLayer::handleLowerMsg(cMessage* msg)
{
    if (isRsu) {
        if (VdfMessage* vdfMsg = dynamic_cast<VdfMessage*>(msg)) {
            if (vdfMsg->getVdfType() == VDF_PROOF_RESPONSE) {
                cModule* fog = getSystemModule()->getSubmodule("fogNode");
                if (fog) {
                    sendDirect(vdfMsg, fog, "directIn");
                    return;
                }
            }
            delete msg;
            return;
        }
        // RSUs handle BSM and WSA via subclass
        BaseFrame1609_4* wsm = dynamic_cast<BaseFrame1609_4*>(msg);
        if (DemoSafetyMessage* bsm = dynamic_cast<DemoSafetyMessage*>(wsm)) {
            receivedBSMs++;
            onBSM(bsm);
        } else if (DemoServiceAdvertisment* wsa = dynamic_cast<DemoServiceAdvertisment*>(wsm)) {
            receivedWSAs++;
            onWSA(wsa);
        } else {
            receivedWSMs++;
            onWSM(wsm);
        }
        delete msg;
        return;
    }

    // VEHICLE: Amendment 3: Vehicles skip processing of received beacons
    if (dynamic_cast<DemoSafetyMessage*>(msg)) {
        delete msg;
        return;
    }

    // Check for VDF Challenge message
    if (VdfMessage* vdfMsg = dynamic_cast<VdfMessage*>(msg)) {
        if (vdfMsg->getVdfType() == VDF_CHALLENGE) {
            handleVdfChallenge(vdfMsg);
        }
        delete msg;
        return;
    }

    delete msg;
}

void DemoBaseApplLayer::handleVdfChallenge(VdfMessage* challenge)
{
    // Check if challenge is for this vehicle's active pseudonym or broadcast
    std::string targetPseudo = challenge->getVehiclePseudonym();
    bool isTarget = (targetPseudo == "BROADCAST");
    if (!isTarget) {
        for (const auto& p : certificate.pseudonymPool) {
            if (p == targetPseudo) { isTarget = true; break; }
        }
    }
    if (!isTarget) return;

    // Processor-sharing queue task addition
    std::string assignedPseudo = (targetPseudo == "BROADCAST") ? activePseudonym : targetPseudo;

    // 1. Deduplicate by nonce: ignore if this exact challenge was already received/enqueued
    for (const auto& t : cpuTasks) {
        if (t.nonce == challenge->getNonce()) {
            return; // Duplicate broadcast received from neighboring RSU in same epoch
        }
    }

    // 2. Prevent queue explosion: if a task for assigned pseudonym is already computing, do not enqueue another one
    for (const auto& t : cpuTasks) {
        if (t.pseudonym == assignedPseudo) {
            return; // Already actively computing a challenge for this pseudonym
        }
    }

    int T = challenge->getT();
    double t_sq = 0.0006; // 0.6 ms per squaring on nominal OBU

    // Per-puzzle lognormal(0, 0.04) noise
    std::lognormal_distribution<double> puzzleNoise(0.0, 0.04);
    double pNoise = puzzleNoise(prng);

    double requiredWork = T * t_sq * profile.cpuFactor * pNoise;
    if (profile.doVdfShortcut) {
        // VDF shortcutter CPU multiplier (0.9 - 0.5 * s)
        requiredWork *= (0.9 - 0.5 * profile.intensity);
    }

    CpuTask task;
    task.T = T;
    task.initialWork = requiredWork;
    task.remainingWork = requiredWork;
    task.startTime = simTime().dbl();
    task.pseudonym = assignedPseudo;
    task.nonce = challenge->getNonce();
    task.ts = challenge->getMsgTimestamp();
    task.rsuId = challenge->getRsuId();
    task.challengeX = challenge->getX();
    task.nHex = challenge->getN();
    task.isEventPuzzle = challenge->isEventPuzzle();

    cpuTasks.push_back(task);

    if (!cpuProcessEvt->isScheduled()) {
        lastCpuUpdateTime = simTime().dbl();
        scheduleAt(simTime() + 0.02, cpuProcessEvt);
    }
}

void DemoBaseApplLayer::stepCpuQueue()
{
    double now = simTime().dbl();
    double dt = now - lastCpuUpdateTime;
    lastCpuUpdateTime = now;

    if (cpuTasks.empty() || dt <= 0.0) return;

    int activeCount = cpuTasks.size();
    int cores = profile.cpuCores;
    double progressRate = std::min(1.0, (double)cores / (double)activeCount);

    std::vector<CpuTask> remaining;
    for (auto& task : cpuTasks) {
        task.remainingWork -= (dt * progressRate);
        if (task.remainingWork <= 0.0) {
            // Task completed!
            double solveTime = (now - task.startTime) + 0.004; // 4 ms RTT
            double expectedTime = task.T * 0.0006 + 0.004;

            // Generate real Wesolowski proof
            std::string y, pi;
            CryptoUtils::computeWesolowskiVdf(task.challengeX, task.T, task.nHex, y, pi);

            // Send VDF Proof Response to RSU / Fog
            VdfMessage* resp = new VdfMessage("vdfProofResponse");
            resp->setVdfType(VDF_PROOF_RESPONSE);
            resp->setVehicleId(globalUid);
            resp->setVehiclePseudonym(task.pseudonym.c_str());
            resp->setRsuId(task.rsuId);
            resp->setNonce(task.nonce);
            resp->setMsgTimestamp(task.ts);
            resp->setT(task.T);
            resp->setTa(solveTime);
            resp->setX(task.challengeX.c_str());
            resp->setN(task.nHex.c_str());
            resp->setY(y.c_str());
            resp->setPi(pi.c_str());
            resp->setIsEventPuzzle(task.isEventPuzzle);

            resp->setRecipientAddress(LAddress::L2BROADCAST());
            resp->setSenderAddress(myId);
            resp->setBitLength(headerLength);
            resp->setUserPriority(beaconUserPriority);
            resp->setChannelNumber(static_cast<int>(Channel::cch));

            // Send towards RSU
            sendDown(resp);
        } else {
            remaining.push_back(task);
        }
    }

    cpuTasks = remaining;
    if (!cpuTasks.empty()) {
        scheduleAt(simTime() + 0.02, cpuProcessEvt);
    }
}

void DemoBaseApplLayer::populateWSM(BaseFrame1609_4* wsm, LAddress::L2Type rcvId, int serial)
{
    wsm->setRecipientAddress(rcvId);
    wsm->setSenderAddress(myId);
    wsm->setBitLength(headerLength);
    wsm->setUserPriority(beaconUserPriority);
    wsm->setChannelNumber(static_cast<int>(Channel::cch));

    if (DemoSafetyMessage* bsm = dynamic_cast<DemoSafetyMessage*>(wsm)) {
        bsm->setPsid(-1);
        bsm->setChannelNumber(static_cast<int>(Channel::cch));
        bsm->addBitLength(beaconLengthBits);
    }
}

void DemoBaseApplLayer::handleParkingUpdate(cObject* obj)
{
    isParked = mobility->getParkingState();
}

void DemoBaseApplLayer::sendDown(cMessage* msg)
{
    BaseApplLayer::sendDown(msg);
}

simtime_t DemoBaseApplLayer::computeAsynchronousSendingTime(simtime_t interval, ChannelType chan)
{
    if (!mac) return simTime() + interval;
    simtime_t randomOffset = dblrand() * interval;
    simtime_t firstEvent;
    simtime_t switchingInterval = mac->getSwitchingInterval();
    simtime_t nextCCH;

    if (mac->isCurrentChannelCCH()) {
        nextCCH = simTime() - SimTime().setRaw(simTime().raw() % switchingInterval.raw()) + switchingInterval * 2;
    } else {
        nextCCH = simTime() - SimTime().setRaw(simTime().raw() % switchingInterval.raw()) + switchingInterval;
    }

    firstEvent = nextCCH + randomOffset;
    if (firstEvent.raw() % (2 * switchingInterval.raw()) > switchingInterval.raw()) {
        if (chan == ChannelType::control) firstEvent -= switchingInterval;
    } else {
        if (chan == ChannelType::service) firstEvent += switchingInterval;
    }
    return firstEvent;
}

void DemoBaseApplLayer::startService(Channel channel, int serviceId, std::string serviceDescription)
{
    if (!mac) return;
    mac->changeServiceChannel(channel);
    currentOfferedServiceId = serviceId;
    currentServiceChannel = channel;
    currentServiceDescription = serviceDescription;

    if (sendWSAEvt) {
        if (sendWSAEvt->isScheduled()) cancelEvent(sendWSAEvt);
        simtime_t wsaTime = computeAsynchronousSendingTime(wsaInterval, ChannelType::control);
        scheduleAt(wsaTime, sendWSAEvt);
    }
}

void DemoBaseApplLayer::stopService()
{
    if (sendWSAEvt && sendWSAEvt->isScheduled()) {
        cancelEvent(sendWSAEvt);
    }
    currentOfferedServiceId = -1;
}
