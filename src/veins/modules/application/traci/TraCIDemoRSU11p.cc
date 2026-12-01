#include "veins/modules/application/traci/TraCIDemoRSU11p.h"
#include "veins/modules/application/traci/TraCIDemo11pMessage_m.h"
#include "veins/modules/messages/VdfMessage_m.h"
#include "veins/modules/phy/DeciderResult80211.h"
#include "veins/base/phyLayer/PhyToMacControlInfo.h"
#include <iomanip>
#include <cstdlib>

using namespace veins;

Define_Module(veins::TraCIDemoRSU11p);

std::ofstream TraCIDemoRSU11p::rsuRawLogFile;
std::mutex TraCIDemoRSU11p::rsuLogMutex;
bool TraCIDemoRSU11p::headerWritten = false;

void TraCIDemoRSU11p::initialize(int stage)
{
    DemoBaseApplLayer::initialize(stage);
    if (stage == 0) {
        rsuNumericId = getParentModule()->getIndex();
        
        // Read run ID and density from environment
        runId = 0;
        density = 100;
        if (const char* envRun = std::getenv("RUN_ID")) {
            try { runId = std::stoi(envRun); } catch (...) {}
        }
        if (const char* envDens = std::getenv("DENSITY")) {
            try { density = std::stoi(envDens); } catch (...) {}
        }

        std::lock_guard<std::mutex> lock(rsuLogMutex);
        if (!rsuRawLogFile.is_open()) {
            std::string logPath = "raw_logs/rsu_receptions_run_" + std::to_string(runId) + ".csv";
            rsuRawLogFile.open(logPath, std::ios::out | std::ios::trunc);
            if (!rsuRawLogFile.is_open()) {
                // Try fallback to examples directory path
                rsuRawLogFile.open("../../vanet_dataset/raw_logs/rsu_receptions_run_" + std::to_string(runId) + ".csv", std::ios::out | std::ios::trunc);
            }
            if (rsuRawLogFile.is_open() && !headerWritten) {
                rsuRawLogFile << "timestamp,rsu_id,pseudonym_id,msgCnt,sendTimestamp,claimedX,claimedY,claimedSpeed,claimedHeading,claimedLaneIndex,claimedEdgeId,claimedLaneId,rssi\n";
                headerWritten = true;
            }
        }
    }
}

void TraCIDemoRSU11p::finish()
{
    DemoBaseApplLayer::finish();
    std::lock_guard<std::mutex> lock(rsuLogMutex);
    if (rsuRawLogFile.is_open()) {
        rsuRawLogFile.flush();
    }
}

void TraCIDemoRSU11p::onWSA(DemoServiceAdvertisment* wsa)
{
    if (wsa->getPsid() == 42) {
        mac->changeServiceChannel(static_cast<Channel>(wsa->getTargetChannel()));
    }
}

void TraCIDemoRSU11p::onWSM(BaseFrame1609_4* frame)
{
    TraCIDemo11pMessage* wsm = dynamic_cast<TraCIDemo11pMessage*>(frame);
    if (wsm) {
        sendDelayedDown(wsm->dup(), 2 + uniform(0.01, 0.2));
    }
}

void TraCIDemoRSU11p::onBSM(DemoSafetyMessage* bsm)
{
    // Extract real physical RSSI from DeciderResult80211 via ControlInfo
    double rssi = -100.0;
    DeciderResult80211* deciderRes = dynamic_cast<DeciderResult80211*>(PhyToMacControlInfo::getDeciderResult(bsm));
    if (deciderRes) {
        rssi = deciderRes->getRecvPower_dBm();
    }

    double now = simTime().dbl();
    std::string pseudo = bsm->getPseudonym();
    uint8_t cnt = bsm->getMsgCnt();
    double sendTs = bsm->getSendTimestamp().dbl();
    double posX = bsm->getSenderPos().x;
    double posY = bsm->getSenderPos().y;
    double speedVal = bsm->getSenderSpeed().length();
    double heading = bsm->getClaimedHeading();
    int laneIdx = bsm->getClaimedLaneIndex();
    std::string edgeId = bsm->getClaimedEdgeId();
    std::string laneId = bsm->getClaimedLaneId();

    // 1. Write raw per-frame reception to RSU log
    {
        std::lock_guard<std::mutex> lock(rsuLogMutex);
        if (rsuRawLogFile.is_open()) {
            rsuRawLogFile << std::fixed << std::setprecision(6)
                          << now << ","
                          << rsuNumericId << ","
                          << pseudo << ","
                          << (int)cnt << ","
                          << sendTs << ","
                          << posX << ","
                          << posY << ","
                          << speedVal << ","
                          << heading << ","
                          << laneIdx << ","
                          << edgeId << ","
                          << laneId << ","
                          << rssi << "\n";
        }
    }

    // 2. Forward reception event to FogNode
    cModule* fog = getSystemModule()->getSubmodule("fogNode");
    if (fog) {
        VdfMessage* report = new VdfMessage("vdfBeaconReport");
        report->setVdfType(VDF_BEACON_REPORT);
        report->setVehiclePseudonym(pseudo.c_str());
        report->setRsuId(rsuNumericId);
        report->setMsgCnt(cnt);
        report->setSendTimestamp(bsm->getSendTimestamp());
        report->setMsgTimestamp(now);
        report->setPosX(posX);
        report->setPosY(posY);
        report->setSpeedVal(speedVal);
        report->setClaimedHeading(heading);
        report->setClaimedLaneIndex(laneIdx);
        report->setClaimedEdgeId(edgeId.c_str());
        report->setClaimedLaneId(laneId.c_str());
        report->setRssi_dBm(rssi);
        sendDirect(report, fog, "directIn");
    }
}
