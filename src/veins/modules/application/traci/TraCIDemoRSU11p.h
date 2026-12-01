#pragma once

#include "veins/modules/application/ieee80211p/DemoBaseApplLayer.h"
#include <fstream>
#include <mutex>

namespace veins {

/**
 * @brief RSU application for Layer-1 beacon reception, RSSI extraction, and raw logging.
 */
class VEINS_API TraCIDemoRSU11p : public DemoBaseApplLayer {
public:
    void initialize(int stage) override;
    void finish() override;

protected:
    void onWSM(BaseFrame1609_4* wsm) override;
    void onWSA(DemoServiceAdvertisment* wsa) override;
    void onBSM(DemoSafetyMessage* bsm) override;

    int rsuNumericId = 0;
    int runId = 0;
    int density = 100;

    static std::ofstream rsuRawLogFile;
    static std::mutex rsuLogMutex;
    static bool headerWritten;
};

} // namespace veins
