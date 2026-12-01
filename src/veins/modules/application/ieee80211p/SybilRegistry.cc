#include "veins/modules/application/ieee80211p/SybilRegistry.h"
#include <random>
#include <algorithm>
#include <cstdlib>

namespace veins {

void SybilRegistry::reset()
{
    std::lock_guard<std::mutex> lock(mtx);
    profileMap.clear();
    genuineRows = 0;
    sybilRows = 0;
    totalAssigned = 0;
    attackerCount = 0;
    for (auto& p : profileCounts) p.second = 0;
    
    // Check environment for attacker fraction override
    if (const char* envFrac = std::getenv("ATTACKER_FRACTION")) {
        try {
            double f = std::stod(envFrac);
            if (f > 0.0 && f <= 1.0) {
                attackerFraction = f;
            }
        } catch (...) {}
    } else {
        attackerFraction = 0.20; // Default 20%
    }
}

SybilProfile SybilRegistry::assignVehicle(int64_t uid, int rawVehicleId)
{
    std::lock_guard<std::mutex> lock(mtx);
    auto it = profileMap.find(uid);
    if (it != profileMap.end()) {
        return it->second;
    }

    // Deterministic PRNG seeded by uid
    std::mt19937_64 rng(static_cast<uint64_t>(uid) ^ 0x9e3779b97f4a7c15ULL);
    std::uniform_real_distribution<double> unif01(0.0, 1.0);

    SybilProfile profile;

    // Check attacker fraction override if not already set
    if (const char* envFrac = std::getenv("ATTACKER_FRACTION")) {
        try {
            double f = std::stod(envFrac);
            if (f > 0.0 && f <= 1.0) attackerFraction = f;
        } catch (...) {}
    }

    // 1. Stratified Label Determination (Enforces exact 20% concurrent vehicles)
    totalAssigned++;
    int targetAttackers = static_cast<int>(std::round(attackerFraction * totalAssigned));
    bool isAtk = (attackerCount < targetAttackers);

    if (!isAtk) {
        profile.isSybil = false;
        profile.attackType = "Genuine";
        profile.intensity = 0.0;
        profile.nConcurrent = 1;
        profile.doMultiPseudonym = false;
        profile.doPosJump = false;
        profile.doIrregularBeacon = false;
        profile.doVdfShortcut = false;
    } else {
        profile.isSybil = true;
        attackerCount++;

        // Profile mix among attackers via Largest Remainder method:
        // MultiPseudonym 30%, PositionJumper 20%, IrregularBeacon 20%, VDFShortcutter 10%, FullAttacker 20%
        std::vector<std::pair<std::string, double>> mixTargets = {
            {"MultiPseudonym", 0.30},
            {"PositionJumper", 0.20},
            {"IrregularBeacon", 0.20},
            {"VDFShortcutter", 0.10},
            {"FullAttacker", 0.20}
        };

        const char* e_wm = std::getenv("W_MULTI");
        const char* e_wj = std::getenv("W_JUMP");
        const char* e_wi = std::getenv("W_IRREG");
        const char* e_wv = std::getenv("W_VDF");
        const char* e_wf = std::getenv("W_FULL");
        if (e_wm && e_wj && e_wi && e_wv && e_wf) {
            try {
                double wm = std::stod(e_wm);
                double wj = std::stod(e_wj);
                double wi = std::stod(e_wi);
                double wv = std::stod(e_wv);
                double wf = std::stod(e_wf);
                double sum_w = wm + wj + wi + wv + wf;
                if (sum_w > 0.0) {
                    mixTargets = {
                        {"MultiPseudonym", wm / sum_w},
                        {"PositionJumper", wj / sum_w},
                        {"IrregularBeacon", wi / sum_w},
                        {"VDFShortcutter", wv / sum_w},
                        {"FullAttacker", wf / sum_w}
                    };
                }
            } catch (...) {}
        }

        std::string bestProfile = "MultiPseudonym";
        double maxDeficit = -1e9;
        for (const auto& entry : mixTargets) {
            double expected = attackerCount * entry.second;
            double current = profileCounts[entry.first];
            double deficit = expected - current;
            if (deficit > maxDeficit) {
                maxDeficit = deficit;
                bestProfile = entry.first;
            }
        }
        profileCounts[bestProfile]++;
        profile.attackType = bestProfile;

        if (bestProfile == "MultiPseudonym") {
            profile.doMultiPseudonym = true;
        } else if (bestProfile == "PositionJumper") {
            profile.doMultiPseudonym = true;
            profile.doPosJump = true;
        } else if (bestProfile == "IrregularBeacon") {
            profile.doMultiPseudonym = true;
            profile.doIrregularBeacon = true;
        } else if (bestProfile == "VDFShortcutter") {
            profile.doMultiPseudonym = true;
            profile.doVdfShortcut = true;
        } else if (bestProfile == "FullAttacker") {
            profile.doMultiPseudonym = true;
            profile.doPosJump = true;
            profile.doIrregularBeacon = true;
            profile.doVdfShortcut = true;
        }

        // Intensity s ~ Beta(a, b) via two Gamma variables (default 1.5, 3.0)
        double b_a = 1.5;
        double b_b = 3.0;
        if (const char* ea = std::getenv("BETA_A")) {
            try { b_a = std::stod(ea); } catch (...) {}
        }
        if (const char* eb = std::getenv("BETA_B")) {
            try { b_b = std::stod(eb); } catch (...) {}
        }
        std::gamma_distribution<double> gammaA(b_a, 1.0);
        std::gamma_distribution<double> gammaB(b_b, 1.0);
        double ga = gammaA(rng);
        double gb = gammaB(rng);
        profile.intensity = ga / (ga + gb);
        if (profile.intensity < 0.01) profile.intensity = 0.01;
        if (profile.intensity > 0.99) profile.intensity = 0.99;

        // Concurrent pseudonyms m in {2..m_max}
        int m_max = 5;
        if (const char* em = std::getenv("M_MAX")) {
            try { m_max = std::stoi(em); } catch (...) {}
        }
        if (m_max < 2) m_max = 2;
        if (m_max > 5) m_max = 5;

        double r_m = unif01(rng);
        if (m_max == 2) {
            profile.nConcurrent = 2;
        } else if (m_max == 3) {
            if (r_m < 0.60) profile.nConcurrent = 2;
            else profile.nConcurrent = 3;
        } else if (m_max == 4) {
            if (r_m < 0.50) profile.nConcurrent = 2;
            else if (r_m < 0.8333333333) profile.nConcurrent = 3;
            else profile.nConcurrent = 4;
        } else {
            // Default m_max = 5 with probabilities .45/.30/.15/.10
            if (r_m < 0.45) {
                profile.nConcurrent = 2;
            } else if (r_m < 0.75) {
                profile.nConcurrent = 3;
            } else if (r_m < 0.90) {
                profile.nConcurrent = 4;
            } else {
                profile.nConcurrent = 5;
            }
        }

        // Ghost initial delays d ~ U(2, 12)s sampled without replacement with >= 1.5s separation
        std::vector<double> baseDelays = {2.2, 4.4, 6.8, 9.2, 11.4};
        std::shuffle(baseDelays.begin(), baseDelays.end(), rng);
        std::uniform_real_distribution<double> jitterD(-0.3, 0.3);
        for (int i = 0; i < profile.nConcurrent - 1 && i < (int)baseDelays.size(); ++i) {
            double d = std::max(1.5, baseDelays[i] + jitterD(rng));
            profile.ghostDelays.push_back(d);
        }
    }

    // 2. CPU model parameters (Section 7):
    // 15% legacy (x U(1.3, 2.0) slower), others lognormal(0, 0.12) factor
    double r_cpu = unif01(rng);
    if (r_cpu < 0.15) {
        profile.isLegacyCpu = true;
        std::uniform_real_distribution<double> distLegacy(1.3, 2.0);
        profile.cpuFactor = distLegacy(rng);
    } else {
        profile.isLegacyCpu = false;
        std::lognormal_distribution<double> distLognorm(0.0, 0.12);
        profile.cpuFactor = distLognorm(rng);
    }

    // Cores: 1 core by default; 2 cores for attackers with s > 0.5
    if (profile.isSybil && profile.intensity > 0.5) {
        profile.cpuCores = 2;
    } else {
        profile.cpuCores = 1;
    }

    // 3. Noisy radios (Section 9): 12% of vehicles have 3x jitter
    double r_radio = unif01(rng);
    profile.isNoisyRadio = (r_radio < 0.12);

    profileMap[uid] = profile;
    return profile;
}

SybilProfile SybilRegistry::getProfile(int64_t uid) const
{
    std::lock_guard<std::mutex> lock(mtx);
    auto it = profileMap.find(uid);
    if (it != profileMap.end()) {
        return it->second;
    }
    // Default Genuine
    SybilProfile p;
    p.isSybil = false;
    p.attackType = "Genuine";
    p.nConcurrent = 1;
    return p;
}

void SybilRegistry::recordRow(int64_t uid)
{
    std::lock_guard<std::mutex> lock(mtx);
    auto it = profileMap.find(uid);
    if (it != profileMap.end()) {
        if (it->second.isSybil) sybilRows++;
        else genuineRows++;
    }
}

void SybilRegistry::incrementGenuineRows(int count)
{
    std::lock_guard<std::mutex> lock(mtx);
    genuineRows += count;
}

void SybilRegistry::incrementSybilRows(int count)
{
    std::lock_guard<std::mutex> lock(mtx);
    sybilRows += count;
}

} // namespace veins
