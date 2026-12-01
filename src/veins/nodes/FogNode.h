#pragma once

#include "veins/veins.h"
#include <omnetpp.h>
#include "veins/modules/mobility/traci/TraCIMobility.h"
#include "veins/modules/mobility/traci/TraCICommandInterface.h"
#include "veins/modules/messages/VdfMessage_m.h"
#include <map>
#include <vector>
#include <deque>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <fstream>
#include <string>
#include <cstdint>

namespace veins {

struct PseudonymBeacon {
    double rxTime;
    simtime_t sendTime;
    int rsuId;
    double rssi;
    uint8_t msgCnt;
    double x;
    double y;
    double speed;
    double heading;
    int laneIndex;
    std::string edgeId;
    std::string laneId;
};

struct PseudonymState {
    std::string pseudonym;
    std::vector<PseudonymBeacon> beaconsInCurrentSec;
    std::deque<PseudonymBeacon> recentBeacons;
    double lastObsX = 0.0;
    double lastObsY = 0.0;
    double lastObsSpeed = -1.0;
    double lastObsTime = 0.0;
    int flaggedCount = 0;
    int latestT = 1000;
    double latestTa = 0.604;
    double latestTe = 0.604;
    double latestVdfSolvedTime = 0.0;
    bool hasVdf = false;
    bool challengePending = false;
    double lastChallengeTime = 0.0;
    bool isEventPuzzle = false;
};

class VEINS_API FogNode : public cSimpleModule {
protected:
    double periodicInterval;
    int rsaModulusSize;
    double maxExpectedDensity;
    std::string weightMode = "softmax";
    double thresholdMultiplierK = 1.0;
    int densityVal = 100;
    int runIdVal = 0;

    std::string nHex; // RSA modulus N

    // Timers
    cMessage* periodicTimer = nullptr;
    cMessage* evaluationTimer = nullptr;

    std::vector<cModule*> rsuApps;

    // Pseudonym tracking state
    std::map<std::string, PseudonymState> pseudoMap;
    std::deque<double> ssCircularBuffer;
    double emaLn = 0.10;
    int currentDifficultyT = 1000;

    // File logging
    std::string fogLogPath;
    std::ofstream fogLogFile;
    bool headerWritten = false;

    void initialize(int stage) override;
    int numInitStages() const override { return 2; }
    void handleMessage(cMessage* msg) override;
    void finish() override;
    ~FogNode() override;

    void cacheRsuApps();
    void updateAdaptiveDifficulty(double now);
    void sendPeriodicChallenge();
    void sendEventChallenge(const std::string& pseudo, int rsuId);
    void processBeaconReport(VdfMessage* msg);
    void handleProofResponse(VdfMessage* msg);
    void evaluateAndLogCurrentSecond(double ts);

    double calculateMedian(std::vector<double> v);
    double calculateMAD(const std::vector<double>& v, double med);
    std::vector<double> computeSoftmax(const std::vector<double>& counts);
};

} // namespace veins
