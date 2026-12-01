#pragma once

#include <map>
#include <string>
#include <vector>
#include <mutex>
#include <cstdint>

namespace veins {

/**
 * @brief Per-vehicle Sybil behavior profile per Section 6 & 9.
 */
struct SybilProfile {
    bool isSybil = false;
    std::string attackType = "Genuine"; // "Genuine", "MultiPseudonym", "PositionJumper", "IrregularBeacon", "VDFShortcutter", "FullAttacker"
    double intensity = 0.0;             // s ~ Beta(1.5, 3)
    int nConcurrent = 1;                // m in {2,3,4,5} for Sybil, 1 for Genuine
    bool isLegacyCpu = false;           // 15% legacy (x U(1.3, 2.0) slower)
    double cpuFactor = 1.0;             // nominal base multiplier
    int cpuCores = 1;                   // 1 core (or 2 for attacker with s > 0.5)
    bool isNoisyRadio = false;          // 12% noisy radio
    std::vector<double> ghostDelays;    // initial ghost delays d in U(2, 12)s

    // Attack behavior flags
    bool doMultiPseudonym    = false;
    bool doPosJump           = false;
    bool doIrregularBeacon   = false;
    bool doVdfShortcut       = false;
};

class SybilRegistry {
public:
    static SybilRegistry& getInstance()
    {
        static SybilRegistry instance;
        return instance;
    }

    /**
     * @brief Assign a label and behavior profile to a vehicle.
     * Fixed across the vehicle's entire lifetime.
     */
    SybilProfile assignVehicle(int64_t uid, int rawVehicleId = 0);
    SybilProfile assignVehicle(int rawVehicleId) { return assignVehicle(static_cast<int64_t>(rawVehicleId), rawVehicleId); }

    /** @brief Look up a vehicle's previously assigned profile. */
    SybilProfile getProfile(int64_t uid) const;
    SybilProfile getProfile(int rawVehicleId) const { return getProfile(static_cast<int64_t>(rawVehicleId)); }

    /** @brief Inform the registry that a row was logged for this vehicle. */
    void recordRow(int64_t uid);
    void recordRow(int rawVehicleId) { recordRow(static_cast<int64_t>(rawVehicleId)); }

    void incrementGenuineRows(int count = 1);
    void incrementSybilRows(int count = 1);

    long getGenuineRowCount() const { return genuineRows; }
    long getSybilRowCount()   const { return sybilRows; }

    bool isDatasetComplete(long target) const
    {
        return (genuineRows >= target && sybilRows >= target);
    }

    void reset();

    void setAttackerFraction(double f) { attackerFraction = f; }
    double getAttackerFraction() const { return attackerFraction; }

private:
    SybilRegistry() = default;
    ~SybilRegistry() = default;
    SybilRegistry(const SybilRegistry&) = delete;
    SybilRegistry& operator=(const SybilRegistry&) = delete;

    mutable std::mutex mtx;
    std::map<int64_t, SybilProfile> profileMap;
    long genuineRows = 0;
    long sybilRows = 0;
    double attackerFraction = 0.20; // Default 20%
    int totalAssigned = 0;
    int attackerCount = 0;
    std::map<std::string, int> profileCounts = {
        {"MultiPseudonym", 0},
        {"PositionJumper", 0},
        {"IrregularBeacon", 0},
        {"VDFShortcutter", 0},
        {"FullAttacker", 0}
    };
};

} // namespace veins
