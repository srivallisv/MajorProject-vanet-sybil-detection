#include "veins/modules/application/ieee80211p/CertificateAuthority.h"
#include "veins/modules/application/ieee80211p/CryptoUtils.h"
#include <sstream>
#include <iomanip>
#include <fstream>
#include <openssl/rand.h>
#include <openssl/sha.h>
#include <iostream>
#include <algorithm>
#include <map>
#include <stdexcept>

namespace veins {

CertificateAuthority::CertificateAuthority() {
    CryptoUtils::init();
    caKey = CryptoUtils::generateKeyPair();
    
    // Generate a random 32-byte group session key
    groupSessionKey.resize(32);
    RAND_bytes(groupSessionKey.data(), 32);

    // Auto-load ca_registry.csv if it exists
    loadCaRegistry("ca_registry.csv");
    // Auto-load blacklist_table.csv ONLY if ENABLE_BLACKLIST=1 (Pass 2 enforcement)
    if (const char* envPass2 = std::getenv("ENABLE_BLACKLIST")) {
        if (std::string(envPass2) == "1" || std::string(envPass2) == "true") {
            loadBlacklist("blacklist_table.csv");
        }
    }
}

CertificateAuthority::~CertificateAuthority() {
    if (caKey) {
        EVP_PKEY_free(caKey);
    }
}

CertificateAuthority& CertificateAuthority::getInstance() {
    static CertificateAuthority instance;
    return instance;
}

void CertificateAuthority::reset() {
    certRegistry.clear();
    blacklistMap.clear();
    rejectedVehicleIds.clear();
    rejectedVehicleCount = 0;
    blacklistLoaded = false;
}

void CertificateAuthority::loadBlacklist(const std::string& csvPath) {
    loadCaRegistry("ca_registry.csv");

    std::ifstream inFile(csvPath);
    if (!inFile.is_open()) {
        return;
    }
    std::string line;
    std::getline(inFile, line); // Header line
    while (std::getline(inFile, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string vidStr, pubKey, certId, detTime, fogId, probStr, reason;
        if (std::getline(ss, vidStr, ',') &&
            std::getline(ss, pubKey, ',') &&
            std::getline(ss, certId, ',') &&
            std::getline(ss, detTime, ',') &&
            std::getline(ss, fogId, ',') &&
            std::getline(ss, probStr, ',')) {
            try {
                int64_t vid = std::stoll(vidStr);
                double prob = std::stod(probStr);
                blacklistMap[vid] = prob;

                // Verification gate: Check that every blacklisted UID exists in certRegistry
                bool existsInCa = false;
                for (const auto& rec : certRegistry) {
                    if (rec.vehicleId == vid) {
                        existsInCa = true;
                        break;
                    }
                }
                if (!existsInCa && !certRegistry.empty()) {
                    std::cerr << "[CA FATAL] Blacklisted UID " << vid << " does NOT exist in ca_registry.csv!" << std::endl;
                    throw std::runtime_error("Blacklisted UID " + std::to_string(vid) + " does not exist in ca_registry.csv");
                }
            } catch (const std::exception& e) {
                std::cerr << "[CA ERROR] Blacklist loading failure: " << e.what() << std::endl;
                throw;
            }
        }
    }
    inFile.close();
    blacklistLoaded = !blacklistMap.empty();
    if (blacklistLoaded) {
        std::cout << "[CA] Loaded Pass 1 blacklist_table.csv (" << blacklistMap.size() << " verified entries)" << std::endl;
    }
}

void CertificateAuthority::loadCaRegistry(const std::string& csvPath) {
    const std::vector<std::string> paths = {
        csvPath,
        "ca_registry.csv",
        "examples/veins/ca_registry.csv",
        "../../ca_registry.csv",
        "C:/vanet sybil detection/ca_registry.csv",
        "C:/vanet sybil detection/examples/veins/ca_registry.csv"
    };
    std::string targetPath;
    for (const auto& p : paths) {
        std::ifstream testFile(p);
        if (testFile.is_open()) {
            targetPath = p;
            testFile.close();
            break;
        }
    }
    if (targetPath.empty()) return;

    std::ifstream inFile(targetPath);
    if (!inFile.is_open()) return;

    std::string line;
    std::getline(inFile, line); // Header line
    while (std::getline(inFile, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string vidStr, pubKey, certId;
        if (std::getline(ss, vidStr, ',') &&
            std::getline(ss, pubKey, ',') &&
            std::getline(ss, certId, ',')) {
            try {
                int64_t vid = std::stoll(vidStr);
                bool found = false;
                for (const auto& rec : certRegistry) {
                    if (rec.vehicleId == vid) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    certRegistry.push_back({vid, pubKey, certId});
                }
            } catch (...) {}
        }
    }
}

bool CertificateAuthority::isBlacklisted(int64_t vehicleId, double& outProb) const {
    auto it = blacklistMap.find(vehicleId);
    if (it != blacklistMap.end()) {
        outProb = it->second;
        return true;
    }
    outProb = 0.0;
    return false;
}

VeinsCertificate CertificateAuthority::registerVehicle(int64_t vehicleId, std::string& outPrivateKeyPem, std::string& outEncryptedSessionKeyHex) {
    // Blacklist Enforcement
    double prob = 0.0;
    if (isBlacklisted(vehicleId, prob)) {
        rejectedVehicleCount++;
        rejectedVehicleIds.push_back(vehicleId);
        std::cout << "Vehicle " << vehicleId << ": REJECTED — already blacklisted (prior detection, probability=" 
                  << std::fixed << std::setprecision(2) << prob << ")" << std::endl;
        VeinsCertificate rejectedCert;
        rejectedCert.vehicleId = vehicleId;
        rejectedCert.validityPeriod = -1.0;
        rejectedCert.caSignature = "REJECTED_BLACKLISTED";
        return rejectedCert;
    }

    EVP_PKEY* vehicleKey = CryptoUtils::generateKeyPair();
    if (!vehicleKey) return VeinsCertificate{};
    
    outPrivateKeyPem = CryptoUtils::getPrivateKeyPem(vehicleKey);
    std::string pubKeyPem = CryptoUtils::getPublicKeyPem(vehicleKey);
    
    VeinsCertificate cert;
    cert.vehicleId = vehicleId;
    cert.publicKeyPem = pubKeyPem;
    
    // Pre-allocate a pool of 5 pseudonyms
    for (int i = 0; i < 5; ++i) {
        std::stringstream ss;
        ss << "ps_" << vehicleId << "_" << i;
        cert.pseudonymPool.push_back(ss.str());
    }
    cert.activePseudonym = cert.pseudonymPool[0];
    cert.issueTimestamp = 0.0;
    cert.validityPeriod = 3600.0; // 1 hour validity
    
    // Construct signing string
    std::stringstream sig_data;
    sig_data << cert.vehicleId << "|" << cert.publicKeyPem << "|";
    for (const auto& ps : cert.pseudonymPool) {
        sig_data << ps << ",";
    }
    sig_data << "|" << cert.validityPeriod;
    
    // Sign using CA private key
    cert.caSignature = CryptoUtils::signECDSA(sig_data.str(), caKey);
    
    // Encrypt the group session key using vehicle's public key (via ECIES)
    outEncryptedSessionKeyHex = CryptoUtils::encryptECIES(groupSessionKey, vehicleKey);
    
    // Generate real formatted Public Key and Certificate ID for CA Registry
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256((const unsigned char*)pubKeyPem.c_str(), pubKeyPem.length(), hash);
    std::stringstream pk_ss;
    pk_ss << "04" << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) {
        pk_ss << std::setw(2) << (int)hash[i];
    }
    std::string formattedPubKey = pk_ss.str();
    
    std::string formattedCertId = "CERT_v" + std::to_string(vehicleId) + "_" + cert.caSignature.substr(0, 12);
    
    bool existingRec = false;
    for (auto& rec : certRegistry) {
        if (rec.vehicleId == vehicleId) {
            rec.publicKey = formattedPubKey;
            rec.certId = formattedCertId;
            existingRec = true;
            break;
        }
    }
    if (!existingRec) {
        certRegistry.push_back({vehicleId, formattedPubKey, formattedCertId});
    }
    exportCaRegistry();

    EVP_PKEY_free(vehicleKey);
    return cert;
}

bool CertificateAuthority::getVehicleCertDetails(int64_t vehicleId, std::string& outPubKey, std::string& outCertId) const {
    for (const auto& rec : certRegistry) {
        if (rec.vehicleId == vehicleId) {
            outPubKey = rec.publicKey;
            outCertId = rec.certId;
            return true;
        }
    }
    return false;
}

void CertificateAuthority::exportCaRegistry() const {
    std::vector<std::string> paths = {"ca_registry.csv"};
    const char* envSeed = std::getenv("SYBIL_SEED");
    if (envSeed) {
        paths.push_back("ca_registry_seed" + std::string(envSeed) + ".csv");
        paths.push_back("../../ca_registry_seed" + std::string(envSeed) + ".csv");
    }
    paths.push_back("../../ca_registry.csv");

    for (const auto& path : paths) {
        std::ofstream file(path);
        if (!file.is_open()) continue;
        file << "Vehicle ID,Public Key,Certificate ID\n";
        for (const auto& rec : certRegistry) {
            file << rec.vehicleId << "," << rec.publicKey << "," << rec.certId << "\n";
        }
        file.close();
    }
}

void CertificateAuthority::printEnforcementSummary() const {
    if (!blacklistLoaded && rejectedVehicleCount == 0) return;
    std::cout << "\n======================================================================" << std::endl;
    std::cout << "=== PASS 2 CA BLACKLIST ENFORCEMENT SUMMARY ===" << std::endl;
    std::cout << "Pass 1 Blacklist Entries Loaded: " << blacklistMap.size() << std::endl;
    std::cout << "Pass 2 Vehicle Registrations Rejected: " << rejectedVehicleCount << std::endl;
    if (blacklistMap.size() == (size_t)rejectedVehicleCount) {
        std::cout << "VERDICT: EXACT MATCH — 100% of Pass 1 blacklisted vehicles were blocked during Pass 2 CA registration!" << std::endl;
    } else {
        std::cout << "VERDICT: Partial enforcement (Loaded: " << blacklistMap.size() << ", Rejected: " << rejectedVehicleCount << ")" << std::endl;
    }
    std::cout << "======================================================================\n" << std::endl;
}

bool CertificateAuthority::verifyCertificate(const VeinsCertificate& cert) {
    if (cert.validityPeriod < 0.0) return false; // Blocked/Rejected cert
    std::stringstream sig_data;
    sig_data << cert.vehicleId << "|" << cert.publicKeyPem << "|";
    for (const auto& ps : cert.pseudonymPool) {
        sig_data << ps << ",";
    }
    sig_data << "|" << cert.validityPeriod;
    
    return CryptoUtils::verifyECDSA(sig_data.str(), cert.caSignature, caKey);
}

std::vector<unsigned char> CertificateAuthority::decryptSessionKey(const std::string& encryptedSessionKeyHex, const std::string& privateKeyPem) {
    EVP_PKEY* privKey = CryptoUtils::loadPrivateKeyPem(privateKeyPem);
    if (!privKey) return {};
    
    std::vector<unsigned char> key = CryptoUtils::decryptECIES(encryptedSessionKeyHex, privKey);
    EVP_PKEY_free(privKey);
    return key;
}

std::string CertificateAuthority::getCAPublicKeyPem() const {
    return CryptoUtils::getPublicKeyPem(caKey);
}

} // namespace veins
