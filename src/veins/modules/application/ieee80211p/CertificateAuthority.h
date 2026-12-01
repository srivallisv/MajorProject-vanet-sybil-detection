#ifndef VEINS_CERTIFICATEAUTHORITY_H_
#define VEINS_CERTIFICATEAUTHORITY_H_

#include <string>
#include <vector>
#include <map>
#include <cstdint>
#include <openssl/evp.h>
#include "veins/veins.h"

namespace veins {

struct VEINS_API VeinsCertificate {
    int64_t vehicleId = 0;
    std::string publicKeyPem;
    std::vector<std::string> pseudonymPool;
    std::string activePseudonym;
    double issueTimestamp = 0.0;
    double validityPeriod = 0.0;
    std::string caSignature;
};

class VEINS_API CertificateAuthority {
public:
    static CertificateAuthority& getInstance();
    
    // Register vehicle and obtain its cert, private key, and encrypted session key
    VeinsCertificate registerVehicle(int64_t vehicleId, std::string& outPrivateKeyPem, std::string& outEncryptedSessionKeyHex);
    
    // Verify a vehicle's certificate using CA's public key
    bool verifyCertificate(const VeinsCertificate& cert);
    
    // Decrypt the session key using vehicle's private key
    std::vector<unsigned char> decryptSessionKey(const std::string& encryptedSessionKeyHex, const std::string& privateKeyPem);

    // Get CA Public Key Pem for verification
    std::string getCAPublicKeyPem() const;

    // Load blacklist table from Pass 1 (verifies every UID exists in CA registry)
    void loadBlacklist(const std::string& csvPath = "blacklist_table.csv");
    bool isBlacklisted(int64_t vehicleId, double& outProb) const;
    int getRejectedCount() const { return rejectedVehicleCount; }
    void printEnforcementSummary() const;

    // Load/save CA Registry
    void loadCaRegistry(const std::string& csvPath = "ca_registry.csv");
    bool getVehicleCertDetails(int64_t vehicleId, std::string& outPubKey, std::string& outCertId) const;
    const VeinsCertificate* getCertificate(int64_t vehicleId) const;

    void reset();

private:
    CertificateAuthority();
    ~CertificateAuthority();
    CertificateAuthority(const CertificateAuthority&) = delete;
    CertificateAuthority& operator=(const CertificateAuthority&) = delete;

    EVP_PKEY* caKey; // CA's own ECC key pair
    std::vector<unsigned char> groupSessionKey; // Shared AES-256 session key

    struct CertRecord {
        int64_t vehicleId;
        std::string publicKey;
        std::string certId;
    };
    std::vector<CertRecord> certRegistry;
    std::map<int64_t, VeinsCertificate> issuedCerts;
    std::map<int64_t, double> blacklistMap;
    bool blacklistLoaded = false;
    int rejectedVehicleCount = 0;
    std::vector<int64_t> rejectedVehicleIds;

    void exportCaRegistry() const;
};

} // namespace veins

#endif
