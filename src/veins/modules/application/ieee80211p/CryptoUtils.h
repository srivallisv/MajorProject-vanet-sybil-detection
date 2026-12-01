#ifndef VEINS_CRYPTOUTILS_H_
#define VEINS_CRYPTOUTILS_H_

#include <string>
#include <vector>
#include <openssl/evp.h>
#include "veins/veins.h"

namespace veins {

class VEINS_API CryptoUtils {
public:
    static void init();
    
    // ECC Key Generation (secp256r1)
    static EVP_PKEY* generateKeyPair();
    static std::string getPublicKeyPem(EVP_PKEY* pkey);
    static std::string getPrivateKeyPem(EVP_PKEY* pkey);
    static EVP_PKEY* loadPublicKeyPem(const std::string& pem);
    static EVP_PKEY* loadPrivateKeyPem(const std::string& pem);
    
    // ECDSA Signature (SHA-256)
    static std::string signECDSA(const std::string& msg, EVP_PKEY* privateKey);
    static bool verifyECDSA(const std::string& msg, const std::string& sig_hex, EVP_PKEY* publicKey);
    
    // ECIES Encryption/Decryption using ECC keys
    static std::string encryptECIES(const std::vector<unsigned char>& plaintext, EVP_PKEY* recipientPubKey);
    static std::vector<unsigned char> decryptECIES(const std::string& ciphertext_hex, EVP_PKEY* recipientPrivKey);
    
    // AES-256-CBC Symmetric Encryption/Decryption
    static std::string encryptAES(const std::string& plaintext, const std::vector<unsigned char>& key);
    static std::string decryptAES(const std::string& ciphertext_hex, const std::vector<unsigned char>& key);
    
    // Utility helpers
    static std::string hexEncode(const std::vector<unsigned char>& data);
    static std::vector<unsigned char> hexDecode(const std::string& hex);
    
    // Step 2: Wesolowski VDF Operations
    static bool generateVdfModulus(int bits, std::string& n_hex);
    static bool computeWesolowskiVdf(const std::string& x_hex, int T, const std::string& n_hex, std::string& y_hex, std::string& pi_hex);
    static bool verifyWesolowskiVdf(const std::string& x_hex, int T, const std::string& n_hex, const std::string& y_hex, const std::string& pi_hex);
    static std::string deriveFiatShamirPrime(const std::string& x_hex, int T, const std::string& y_hex);
    static std::string generateChallengeX(const std::string& fogId, int64_t vehicleId, const std::string& vehiclePseudonym, double timestamp, long nonce, const std::string& n_hex);
    static void benchmarkModulusSizes();
    static double measureTimePerSquaringIteration(int bits);
};

} // namespace veins

#endif
