import veins.modules.messages.BaseFrame1609_4;

namespace veins;

enum VdfMessageType {
    VDF_VEHICLE_REQUEST = 1;
    VDF_CHALLENGE = 2;
    VDF_PROOF_RESPONSE = 3;
    VDF_VERIFICATION_RESULT = 4;
    VDF_BEACON_REPORT = 5;
    VDF_RELAY_REPORT = 6;
    VDF_RELAY_DATA = 7;
    VDF_TRAFFIC_ALERT = 8;
}

packet VdfMessage extends BaseFrame1609_4 {
    int vdfType @enum(VdfMessageType);
    int vehicleId = -1;
    string vehiclePseudonym = "";
    int rsuId = -1;
    string x = "";      // Challenge value x (hex)
    string y = "";      // Response/output value y (hex)
    string pi = "";     // Wesolowski proof pi (hex)
    string n = "";      // Modulus N (hex)
    int T = 0;          // Difficulty T
    bool verified = false;
    bool isEventPuzzle = false;
    double posX = 0.0;
    double posY = 0.0;
    double speedVal = 0.0;
    double msgTimestamp = 0.0;
    double Ta = 0.0;    // Solve time in seconds (or ms)

    // Layer-1 Beacon reception reporting fields
    uint8_t msgCnt = 0;
    simtime_t sendTimestamp = 0;
    double claimedHeading = 0.0;
    int claimedLaneIndex = 0;
    string claimedEdgeId = "";
    string claimedLaneId = "";
    double rssi_dBm = 0.0;

    // Additional fields
    double acceleration = 0.0;
    double heading = 0.0;
    string laneId = "";
    double neighborCount = 0.0;
    double distToRsu = 0.0;
    double rssi = 0.0;

    int srcId = -1;
    int dstId = -1;
    int nextHopId = -1;
    int hopCount = 0;
    double pdr = 0.0;
    double e2eDelay = 0.0;

    long nonce = 0;
    string fogId = "";
}
