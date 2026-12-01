//
// DemoSafetyMessage.msg — BSM-like beacon message for VANET Sybil Detection
//

import veins.base.utils.Coord;
import veins.modules.messages.BaseFrame1609_4;
import veins.base.utils.SimpleAddress;

namespace veins;

packet DemoSafetyMessage extends BaseFrame1609_4 {
    Coord senderPos;
    Coord senderSpeed;
    uint8_t msgCnt = 0;
    simtime_t sendTimestamp = 0;
    double claimedHeading = 0.0;
    int claimedLaneIndex = 0;
    string claimedEdgeId = "";
    string claimedLaneId = "";
}
