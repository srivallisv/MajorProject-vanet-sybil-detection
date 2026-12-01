#pragma once

#include <map>
#include <deque>
#include <vector>
#include <random>
#include <fstream>
#include <mutex>

#include "veins/base/modules/BaseApplLayer.h"
#include "veins/modules/utility/Consts80211p.h"
#include "veins/modules/messages/BaseFrame1609_4_m.h"
#include "veins/modules/messages/DemoServiceAdvertisement_m.h"
#include "veins/modules/messages/DemoSafetyMessage_m.h"
#include "veins/base/connectionManager/ChannelAccess.h"
#include "veins/modules/mac/ieee80211p/DemoBaseApplLayerToMac1609_4Interface.h"
#include "veins/modules/mobility/traci/TraCIMobility.h"
#include "veins/modules/mobility/traci/TraCICommandInterface.h"
#include "veins/modules/application/ieee80211p/CertificateAuthority.h"
#include "veins/modules/application/ieee80211p/SybilRegistry.h"
#include "veins/base/utils/FindModule.h"

namespace veins {

class VdfMessage;

class VEINS_API DemoBaseApplLayer : public BaseApplLayer {
public:
    ~DemoBaseApplLayer() override;
    void initialize(int stage) override;
    void finish() override;
    LAddress::L2Type getMyId() const { return myId; }

    void receiveSignal(cComponent* source, simsignal_t signalID, cObject* obj, cObject* details) override;
    void handleMessage(cMessage* msg) override;

    enum DemoApplMessageKinds {
        SEND_BEACON_EVT,
        SEND_WSA_EVT,
        SEND_ROTATION_EVT,
        CPU_PROCESS_EVT,
        GT_LOG_EVT
    };

protected:
    void handleLowerMsg(cMessage* msg) override;
    void handleSelfMsg(cMessage* msg) override;

    virtual void populateWSM(BaseFrame1609_4* wsm, LAddress::L2Type rcvId = LAddress::L2BROADCAST(), int serial = 0);
    virtual void onWSM(BaseFrame1609_4* wsm) {}
    virtual void onBSM(DemoSafetyMessage* bsm) {}
    virtual void onWSA(DemoServiceAdvertisment* wsa) {}

    virtual void handlePositionUpdate(cObject* obj);
    virtual void handleParkingUpdate(cObject* obj);
    virtual void updateCurrentPosition();
    void safeCancelAndDelete(cMessage*& msg);
    virtual void handleVdfMessage(cMessage* msg);
    virtual void sendDown(cMessage* msg);

    virtual void startService(Channel channel, int serviceId, std::string serviceDescription);
    virtual void stopService();
    virtual simtime_t computeAsynchronousSendingTime(simtime_t interval, ChannelType chantype);

    virtual void registerWithCA();
    virtual void rotatePseudonym();

    // VDF and CPU processor-sharing methods
    virtual void handleVdfChallenge(VdfMessage* challenge);
    virtual void stepCpuQueue();

    // TraCI & Mobility pointers
    TraCIMobility* mobility = nullptr;
    TraCICommandInterface* traci = nullptr;
    TraCICommandInterface::Vehicle* traciVehicle = nullptr;
    DemoBaseApplLayerToMac1609_4Interface* mac = nullptr;

    bool isParked = false;
    bool isRsu = false;

    uint32_t beaconLengthBits = 256;
    uint32_t beaconUserPriority = 7;
    simtime_t beaconInterval = 0.1; // 10 Hz
    bool sendBeacons = true;

    uint32_t receivedBSMs = 0;
    uint32_t receivedWSAs = 0;
    uint32_t receivedWSMs = 0;
    uint32_t generatedBSMs = 0;
    uint32_t generatedWSAs = 0;
    uint32_t generatedWSMs = 0;

    uint32_t dataLengthBits = 0;
    uint32_t dataUserPriority = 5;
    bool dataOnSch = false;

    int currentOfferedServiceId = -1;
    std::string currentServiceDescription = "";
    Channel currentServiceChannel = Channel::cch;
    simtime_t wsaInterval = 1.0;

    Coord curPosition;
    Coord curSpeed;
    LAddress::L2Type myId = 0;
    int64_t globalUid = 0;
    int runId = 0;
    int density = 100;

    // Security & CA identities
    VeinsCertificate certificate;
    std::string privateKeyPem;
    std::vector<unsigned char> decryptedSessionKey;
    std::string activePseudonym;
    int currentPseudonymIndex = 0;
    double insertionTime = 0.0;
    bool inSilentPeriod = false;
    double silentPeriodEndTime = 0.0;
    double nextRotationTime = 0.0;

    // Message counter map per pseudonym (0-127)
    std::map<std::string, uint8_t> msgCounters;

    // Trajectory buffer for ghost position tracking
    struct TrajectoryPoint {
        double timestamp;
        double trueX;
        double trueY;
        double speed;
        double heading;
        int laneIndex;
        std::string edgeId;
        std::string laneId;
        bool isInternal;
    };
    std::deque<TrajectoryPoint> trajectoryBuffer;
    std::string lastNormalEdgeId;
    int lastNormalLaneIdx = 0;
    double lastNormalHeading = 0.0;
    double lastNormalSpeed = 0.0;

    // Sensor error model (AR(1) GPS noise)
    double gpsErrX = 0.0;
    double gpsErrY = 0.0;
    double transientSpikeX = 0.0;
    double transientSpikeY = 0.0;
    std::mt19937_64 prng;

    // Attacker profile and state
    SybilProfile profile;
    std::vector<double> ghostDelays;
    struct GhostSensorState {
        double gpsErrX = 0.0;
        double gpsErrY = 0.0;
    };
    std::vector<GhostSensorState> ghostSensors;
    double nextJumpCheckTime = 0.0;
    double lastGtSec = -1.0;
    double lastBeaconSentTime = -1.0;
    bool hasSentBeaconsSinceLastGt = false;

    // CPU processor-sharing model
    struct CpuTask {
        int T;
        double initialWork;   // nominal required work in seconds
        double remainingWork; // in seconds
        double startTime;
        std::string pseudonym;
        long nonce;
        double ts;
        int rsuId;
        std::string challengeX;
        std::string nHex;
        bool isEventPuzzle = false;
    };
    std::vector<CpuTask> cpuTasks;
    double lastCpuUpdateTime = 0.0;

    cMessage* sendBeaconEvt = nullptr;
    cMessage* sendWSAEvt = nullptr;
    cMessage* cpuProcessEvt = nullptr;
    cMessage* rotationEvt = nullptr;
    cMessage* gtEvt = nullptr;

    // Ground truth file logging
    static std::ofstream gtLogFile;
    static std::mutex gtLogMutex;
    static bool gtHeaderWritten;

    virtual void sendSingleBeacon(const std::string& pseudo, const Coord& pos, const Coord& speed, double heading, int laneIdx, const std::string& edgeId, const std::string& laneId);
    virtual void logGroundTruth(double now);
};

} // namespace veins
