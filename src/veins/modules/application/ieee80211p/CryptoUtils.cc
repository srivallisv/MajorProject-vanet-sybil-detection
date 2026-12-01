#include "veins/modules/application/ieee80211p/CryptoUtils.h"
#include <openssl/pem.h>
#include <openssl/rand.h>
#include <openssl/err.h>
#include <openssl/ec.h>
#include <openssl/bn.h>
#include <openssl/sha.h>
#include <iomanip>
#include <sstream>
#include <vector>
#include <iostream>
#include <algorithm>
#include <chrono>

namespace veins {

void CryptoUtils::init() {
    static bool initialized = false;
    if (!initialized) {
        OpenSSL_add_all_algorithms();
        ERR_load_crypto_strings();
        initialized = true;
    }
}

EVP_PKEY* CryptoUtils::generateKeyPair() {
    init();
    EVP_PKEY_CTX* ctx = EVP_PKEY_CTX_new_id(EVP_PKEY_EC, NULL);
    if (!ctx) return NULL;
    
    if (EVP_PKEY_keygen_init(ctx) <= 0) {
        EVP_PKEY_CTX_free(ctx);
        return NULL;
    }
    
    if (EVP_PKEY_CTX_set_ec_paramgen_curve_nid(ctx, NID_X9_62_prime256v1) <= 0) {
        EVP_PKEY_CTX_free(ctx);
        return NULL;
    }
    
    EVP_PKEY* pkey = NULL;
    if (EVP_PKEY_keygen(ctx, &pkey) <= 0) {
        EVP_PKEY_CTX_free(ctx);
        return NULL;
    }
    
    EVP_PKEY_CTX_free(ctx);
    return pkey;
}

std::string CryptoUtils::getPublicKeyPem(EVP_PKEY* pkey) {
    if (!pkey) return "";
    BIO* bio = BIO_new(BIO_s_mem());
    if (!PEM_write_bio_PUBKEY(bio, pkey)) {
        BIO_free(bio);
        return "";
    }
    char* data = NULL;
    long len = BIO_get_mem_data(bio, &data);
    std::string pem(data, len);
    BIO_free(bio);
    return pem;
}

std::string CryptoUtils::getPrivateKeyPem(EVP_PKEY* pkey) {
    if (!pkey) return "";
    BIO* bio = BIO_new(BIO_s_mem());
    if (!PEM_write_bio_PrivateKey(bio, pkey, NULL, NULL, 0, NULL, NULL)) {
        BIO_free(bio);
        return "";
    }
    char* data = NULL;
    long len = BIO_get_mem_data(bio, &data);
    std::string pem(data, len);
    BIO_free(bio);
    return pem;
}

EVP_PKEY* CryptoUtils::loadPublicKeyPem(const std::string& pem) {
    init();
    BIO* bio = BIO_new_mem_buf(pem.data(), pem.size());
    if (!bio) return NULL;
    EVP_PKEY* pkey = PEM_read_bio_PUBKEY(bio, NULL, NULL, NULL);
    BIO_free(bio);
    return pkey;
}

EVP_PKEY* CryptoUtils::loadPrivateKeyPem(const std::string& pem) {
    init();
    BIO* bio = BIO_new_mem_buf(pem.data(), pem.size());
    if (!bio) return NULL;
    EVP_PKEY* pkey = PEM_read_bio_PrivateKey(bio, NULL, NULL, NULL);
    BIO_free(bio);
    return pkey;
}

std::string CryptoUtils::signECDSA(const std::string& msg, EVP_PKEY* privateKey) {
    if (!privateKey) return "";
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) return "";
    
    if (EVP_SignInit_ex(ctx, EVP_sha256(), NULL) <= 0) {
        EVP_MD_CTX_free(ctx);
        return "";
    }
    
    if (EVP_SignUpdate(ctx, msg.data(), msg.size()) <= 0) {
        EVP_MD_CTX_free(ctx);
        return "";
    }
    
    unsigned int sigLen = EVP_PKEY_size(privateKey);
    std::vector<unsigned char> sig(sigLen);
    
    if (EVP_SignFinal(ctx, sig.data(), &sigLen, privateKey) <= 0) {
        EVP_MD_CTX_free(ctx);
        return "";
    }
    
    EVP_MD_CTX_free(ctx);
    sig.resize(sigLen);
    return hexEncode(sig);
}

bool CryptoUtils::verifyECDSA(const std::string& msg, const std::string& sig_hex, EVP_PKEY* publicKey) {
    if (!publicKey || sig_hex.empty()) return false;
    std::vector<unsigned char> sig = hexDecode(sig_hex);
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) return false;
    
    if (EVP_VerifyInit_ex(ctx, EVP_sha256(), NULL) <= 0) {
        EVP_MD_CTX_free(ctx);
        return false;
    }
    
    if (EVP_VerifyUpdate(ctx, msg.data(), msg.size()) <= 0) {
        EVP_MD_CTX_free(ctx);
        return false;
    }
    
    int ret = EVP_VerifyFinal(ctx, sig.data(), sig.size(), publicKey);
    EVP_MD_CTX_free(ctx);
    return (ret == 1);
}

std::string CryptoUtils::encryptECIES(const std::vector<unsigned char>& plaintext, EVP_PKEY* recipientPubKey) {
    // Ephemeral key generation
    EVP_PKEY* ephem_pkey = generateKeyPair();
    if (!ephem_pkey) return "";
    
    // Derive shared secret via ECDH
    EVP_PKEY_CTX* ctx = EVP_PKEY_CTX_new(ephem_pkey, NULL);
    if (!ctx) {
        EVP_PKEY_free(ephem_pkey);
        return "";
    }
    if (EVP_PKEY_derive_init(ctx) <= 0 || EVP_PKEY_derive_set_peer(ctx, recipientPubKey) <= 0) {
        EVP_PKEY_CTX_free(ctx);
        EVP_PKEY_free(ephem_pkey);
        return "";
    }
    
    size_t secretLen = 0;
    EVP_PKEY_derive(ctx, NULL, &secretLen);
    std::vector<unsigned char> secret(secretLen);
    if (EVP_PKEY_derive(ctx, secret.data(), &secretLen) <= 0) {
        EVP_PKEY_CTX_free(ctx);
        EVP_PKEY_free(ephem_pkey);
        return "";
    }
    EVP_PKEY_CTX_free(ctx);
    
    // Derive symmetric key using first 32 bytes of the shared secret
    std::vector<unsigned char> aesKey(32, 0);
    size_t copyLen = std::min(secret.size(), aesKey.size());
    std::copy(secret.begin(), secret.begin() + copyLen, aesKey.begin());
    
    // Encrypt the plaintext using the derived key
    std::string pt_str((const char*)plaintext.data(), plaintext.size());
    std::string ct_hex = encryptAES(pt_str, aesKey);
    
    // Serialize ephemeral public key to PEM
    std::string ephem_pub_pem = getPublicKeyPem(ephem_pkey);
    EVP_PKEY_free(ephem_pkey);
    
    // Formulate final payload: length_of_pem (4 bytes hex) + pem + ct_hex
    std::stringstream payload;
    payload << std::setw(4) << std::setfill('0') << std::hex << ephem_pub_pem.size();
    payload << ephem_pub_pem;
    payload << ct_hex;
    
    return payload.str();
}

std::vector<unsigned char> CryptoUtils::decryptECIES(const std::string& ciphertext_hex, EVP_PKEY* recipientPrivKey) {
    if (ciphertext_hex.size() < 4) return {};
    
    // Parse ephemeral public key PEM length
    std::string len_hex = ciphertext_hex.substr(0, 4);
    unsigned int pem_len = (unsigned int)strtol(len_hex.c_str(), NULL, 16);
    
    if (ciphertext_hex.size() < 4 + pem_len) return {};
    
    std::string ephem_pub_pem = ciphertext_hex.substr(4, pem_len);
    std::string ct_hex = ciphertext_hex.substr(4 + pem_len);
    
    EVP_PKEY* ephem_pkey = loadPublicKeyPem(ephem_pub_pem);
    if (!ephem_pkey) return {};
    
    // Derive shared secret
    EVP_PKEY_CTX* ctx = EVP_PKEY_CTX_new(recipientPrivKey, NULL);
    if (!ctx) {
        EVP_PKEY_free(ephem_pkey);
        return {};
    }
    if (EVP_PKEY_derive_init(ctx) <= 0 || EVP_PKEY_derive_set_peer(ctx, ephem_pkey) <= 0) {
        EVP_PKEY_CTX_free(ctx);
        EVP_PKEY_free(ephem_pkey);
        return {};
    }
    
    size_t secretLen = 0;
    EVP_PKEY_derive(ctx, NULL, &secretLen);
    std::vector<unsigned char> secret(secretLen);
    if (EVP_PKEY_derive(ctx, secret.data(), &secretLen) <= 0) {
        EVP_PKEY_CTX_free(ctx);
        EVP_PKEY_free(ephem_pkey);
        return {};
    }
    EVP_PKEY_CTX_free(ctx);
    EVP_PKEY_free(ephem_pkey);
    
    // Derive AES key
    std::vector<unsigned char> aesKey(32, 0);
    size_t copyLen = std::min(secret.size(), aesKey.size());
    std::copy(secret.begin(), secret.begin() + copyLen, aesKey.begin());
    
    // Decrypt ciphertext
    std::string pt_str = decryptAES(ct_hex, aesKey);
    if (pt_str.empty()) return {};
    
    return std::vector<unsigned char>(pt_str.begin(), pt_str.end());
}

std::string CryptoUtils::encryptAES(const std::string& plaintext, const std::vector<unsigned char>& key) {
    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    if (!ctx) return "";
    
    unsigned char iv[16];
    if (RAND_bytes(iv, 16) <= 0) {
        EVP_CIPHER_CTX_free(ctx);
        return "";
    }
    
    if (EVP_EncryptInit_ex(ctx, EVP_aes_256_cbc(), NULL, key.data(), iv) <= 0) {
        EVP_CIPHER_CTX_free(ctx);
        return "";
    }
    
    std::vector<unsigned char> ciphertext(plaintext.size() + 16);
    int len = 0;
    if (EVP_EncryptUpdate(ctx, ciphertext.data(), &len, (const unsigned char*)plaintext.data(), plaintext.size()) <= 0) {
        EVP_CIPHER_CTX_free(ctx);
        return "";
    }
    int ciphertext_len = len;
    
    if (EVP_EncryptFinal_ex(ctx, ciphertext.data() + len, &len) <= 0) {
        EVP_CIPHER_CTX_free(ctx);
        return "";
    }
    ciphertext_len += len;
    ciphertext.resize(ciphertext_len);
    
    EVP_CIPHER_CTX_free(ctx);
    
    // Final result is IV prepended to ciphertext
    std::vector<unsigned char> result;
    result.insert(result.end(), iv, iv + 16);
    result.insert(result.end(), ciphertext.begin(), ciphertext.end());
    
    return hexEncode(result);
}

std::string CryptoUtils::decryptAES(const std::string& ciphertext_hex, const std::vector<unsigned char>& key) {
    std::vector<unsigned char> data = hexDecode(ciphertext_hex);
    if (data.size() < 16) return "";
    
    unsigned char iv[16];
    std::copy(data.begin(), data.begin() + 16, iv);
    
    std::vector<unsigned char> ciphertext(data.begin() + 16, data.end());
    
    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    if (!ctx) return "";
    
    if (EVP_DecryptInit_ex(ctx, EVP_aes_256_cbc(), NULL, key.data(), iv) <= 0) {
        EVP_CIPHER_CTX_free(ctx);
        return "";
    }
    
    std::vector<unsigned char> plaintext(ciphertext.size() + 16);
    int len = 0;
    if (EVP_DecryptUpdate(ctx, plaintext.data(), &len, ciphertext.data(), ciphertext.size()) <= 0) {
        EVP_CIPHER_CTX_free(ctx);
        return "";
    }
    int plaintext_len = len;
    
    int ret = EVP_DecryptFinal_ex(ctx, plaintext.data() + len, &len);
    if (ret <= 0) {
        EVP_CIPHER_CTX_free(ctx);
        return ""; // Decryption failed
    }
    plaintext_len += len;
    plaintext.resize(plaintext_len);
    
    EVP_CIPHER_CTX_free(ctx);
    return std::string((const char*)plaintext.data(), plaintext.size());
}

std::string CryptoUtils::hexEncode(const std::vector<unsigned char>& data) {
    std::stringstream ss;
    for (unsigned char b : data) {
        ss << std::hex << std::setw(2) << std::setfill('0') << (int)b;
    }
    return ss.str();
}

std::vector<unsigned char> CryptoUtils::hexDecode(const std::string& hex) {
    std::vector<unsigned char> res;
    for (size_t i = 0; i < hex.length(); i += 2) {
        if (i + 2 > hex.length()) break;
        std::string byteString = hex.substr(i, 2);
        unsigned char byte = (unsigned char) strtol(byteString.c_str(), NULL, 16);
        res.push_back(byte);
    }
    return res;
}

bool CryptoUtils::generateVdfModulus(int bits, std::string& n_hex) {
    init();
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* p = BN_new();
    BIGNUM* q = BN_new();
    BIGNUM* N = BN_new();
    
    // Generate two distinct primes of length bits/2
    if (!BN_generate_prime_ex(p, bits / 2, 1, NULL, NULL, NULL) ||
        !BN_generate_prime_ex(q, bits / 2, 1, NULL, NULL, NULL) ||
        !BN_mul(N, p, q, ctx)) {
        BN_clear_free(p);
        BN_clear_free(q);
        BN_free(N);
        BN_CTX_free(ctx);
        return false;
    }
    
    char* hex = BN_bn2hex(N);
    n_hex = std::string(hex);
    OPENSSL_free(hex);
    
    // Discard primes p and q immediately
    BN_clear_free(p);
    BN_clear_free(q);
    BN_free(N);
    BN_CTX_free(ctx);
    return true;
}

std::string CryptoUtils::deriveFiatShamirPrime(const std::string& x_hex, int T, const std::string& y_hex) {
    init();
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* l = BN_new();
    
    int counter = 0;
    unsigned char hash[32];
    
    while (true) {
        std::stringstream ss;
        ss << x_hex << "_" << T << "_" << y_hex << "_" << counter;
        std::string input = ss.str();
        
        SHA256((const unsigned char*)input.c_str(), input.length(), hash);
        
        BN_bin2bn(hash, 16, l);
        BN_set_bit(l, 0); // Ensure it is odd
        
        if (BN_is_prime_ex(l, 32, ctx, NULL) == 1) {
            break;
        }
        counter++;
    }
    
    char* hex = BN_bn2hex(l);
    std::string res(hex);
    OPENSSL_free(hex);
    
    BN_free(l);
    BN_CTX_free(ctx);
    return res;
}

bool CryptoUtils::computeWesolowskiVdf(const std::string& x_hex, int T, const std::string& n_hex, std::string& y_hex, std::string& pi_hex) {
    init();
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* x = BN_new();
    BIGNUM* N = BN_new();
    BIGNUM* y = BN_new();
    BIGNUM* pi = BN_new();
    
    if (BN_hex2bn(&x, x_hex.c_str()) <= 0 || BN_hex2bn(&N, n_hex.c_str()) <= 0) {
        BN_free(x);
        BN_free(N);
        BN_free(y);
        BN_free(pi);
        BN_CTX_free(ctx);
        return false;
    }
    
    BN_copy(y, x); // y_0 = x
    
    for (int i = 0; i < T; ++i) {
        BN_mod_mul(y, y, y, N, ctx);
    }
    
    char* y_hex_char = BN_bn2hex(y);
    y_hex = std::string(y_hex_char);
    OPENSSL_free(y_hex_char);
    
    std::string l_hex = deriveFiatShamirPrime(x_hex, T, y_hex);
    BIGNUM* l = BN_new();
    BN_hex2bn(&l, l_hex.c_str());
    
    BIGNUM* r = BN_new();
    BN_one(r);
    BN_one(pi);
    
    BIGNUM* temp = BN_new();
    BIGNUM* two = BN_new();
    BN_set_word(two, 2);
    
    for (int i = 0; i < T; ++i) {
        BN_mul(temp, r, two, ctx);
        int bit_val = (BN_cmp(temp, l) >= 0) ? 1 : 0;
        
        if (bit_val == 1) {
            BN_sub(r, temp, l);
        } else {
            BN_copy(r, temp);
        }
        
        BN_mod_mul(temp, pi, pi, N, ctx);
        if (bit_val == 1) {
            BN_mod_mul(pi, temp, x, N, ctx);
        } else {
            BN_copy(pi, temp);
        }
    }
    
    char* pi_hex_char = BN_bn2hex(pi);
    pi_hex = std::string(pi_hex_char);
    OPENSSL_free(pi_hex_char);
    
    BN_free(x);
    BN_free(N);
    BN_free(y);
    BN_free(pi);
    BN_free(l);
    BN_free(r);
    BN_free(temp);
    BN_free(two);
    BN_CTX_free(ctx);
    return true;
}

bool CryptoUtils::verifyWesolowskiVdf(const std::string& x_hex, int T, const std::string& n_hex, const std::string& y_hex, const std::string& pi_hex) {
    init();
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* x = BN_new();
    BIGNUM* N = BN_new();
    BIGNUM* y = BN_new();
    BIGNUM* pi = BN_new();
    
    if (BN_hex2bn(&x, x_hex.c_str()) <= 0 || BN_hex2bn(&N, n_hex.c_str()) <= 0 ||
        BN_hex2bn(&y, y_hex.c_str()) <= 0 || BN_hex2bn(&pi, pi_hex.c_str()) <= 0) {
        BN_free(x);
        BN_free(N);
        BN_free(y);
        BN_free(pi);
        BN_CTX_free(ctx);
        return false;
    }
    
    std::string l_hex = deriveFiatShamirPrime(x_hex, T, y_hex);
    BIGNUM* l = BN_new();
    BN_hex2bn(&l, l_hex.c_str());
    
    BIGNUM* r = BN_new();
    BIGNUM* two = BN_new();
    BN_set_word(two, 2);
    BIGNUM* T_bn = BN_new();
    BN_set_word(T_bn, T);
    
    BN_mod_exp(r, two, T_bn, l, ctx);
    
    BIGNUM* val1 = BN_new();
    BIGNUM* val2 = BN_new();
    BIGNUM* val = BN_new();
    
    BN_mod_exp(val1, pi, l, N, ctx);
    BN_mod_exp(val2, x, r, N, ctx);
    BN_mod_mul(val, val1, val2, N, ctx);
    
    bool verified = (BN_cmp(val, y) == 0);
    
    BN_free(x);
    BN_free(N);
    BN_free(y);
    BN_free(pi);
    BN_free(l);
    BN_free(r);
    BN_free(two);
    BN_free(T_bn);
    BN_free(val1);
    BN_free(val2);
    BN_free(val);
    BN_CTX_free(ctx);
    
    return verified;
}

void CryptoUtils::benchmarkModulusSizes() {
    init();
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* x = BN_new();
    BIGNUM* N512 = BN_new();
    BIGNUM* N1024 = BN_new();
    
    BN_pseudo_rand(x, 256, -1, 0);
    
    BIGNUM* temp = BN_new();
    BN_pseudo_rand(temp, 512, -1, 0);
    BN_set_bit(temp, 0);
    BN_copy(N512, temp);
    
    BN_pseudo_rand(temp, 1024, -1, 0);
    BN_set_bit(temp, 0);
    BN_copy(N1024, temp);
    
    int T = 3000;
    
    auto start512 = std::chrono::high_resolution_clock::now();
    BIGNUM* y512 = BN_new();
    BN_copy(y512, x);
    for (int i = 0; i < T; ++i) {
        BN_mod_mul(y512, y512, y512, N512, ctx);
    }
    auto end512 = std::chrono::high_resolution_clock::now();
    double time512 = std::chrono::duration<double, std::milli>(end512 - start512).count();
    
    auto start1024 = std::chrono::high_resolution_clock::now();
    BIGNUM* y1024 = BN_new();
    BN_copy(y1024, x);
    for (int i = 0; i < T; ++i) {
        BN_mod_mul(y1024, y1024, y1024, N1024, ctx);
    }
    auto end1024 = std::chrono::high_resolution_clock::now();
    double time1024 = std::chrono::duration<double, std::milli>(end1024 - start1024).count();
    
    std::cout << "\n=== VDF MODULUS BENCHMARK (T=" << T << ") ===" << std::endl;
    std::cout << "512-bit modulus: " << time512 << " ms" << std::endl;
    std::cout << "1024-bit modulus: " << time1024 << " ms" << std::endl;
    std::cout << "======================================\n" << std::endl;
    
    BN_free(x);
    BN_free(N512);
    BN_free(N1024);
    BN_free(temp);
    BN_free(y512);
    BN_free(y1024);
    BN_CTX_free(ctx);
}

double CryptoUtils::measureTimePerSquaringIteration(int bits) {
    init();
    std::string n_hex;
    if (!generateVdfModulus(bits, n_hex)) {
        return 0.001;
    }
    std::string x_hex = "1234567890ABCDEF";
    int T = 10000;
    std::string y_hex, pi_hex;
    
    auto start = std::chrono::high_resolution_clock::now();
    bool success = computeWesolowskiVdf(x_hex, T, n_hex, y_hex, pi_hex);
    auto end = std::chrono::high_resolution_clock::now();
    if (!success) return 0.001;
    
    double timeMs = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "[FogNode Benchmark] bits=" << bits << ", T=" << T << ", total time=" << timeMs << " ms, time/iteration=" << (timeMs / T) << " ms" << std::endl;
    return timeMs / T;
}

std::string CryptoUtils::generateChallengeX(const std::string& fogId, int64_t vehicleId, const std::string& vehiclePseudonym, double timestamp, long nonce, const std::string& n_hex) {
    init();
    std::stringstream ss;
    ss << fogId << "_" << vehicleId << "_" << vehiclePseudonym << "_" << timestamp << "_" << nonce;
    std::string input = ss.str();
    
    unsigned char hash[32];
    SHA256((const unsigned char*)input.c_str(), input.length(), hash);
    
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* bn_x = BN_new();
    BIGNUM* N = BN_new();
    BN_hex2bn(&N, n_hex.c_str());
    
    BN_bin2bn(hash, 32, bn_x);
    
    BIGNUM* mod_x = BN_new();
    BN_mod(mod_x, bn_x, N, ctx);
    
    if (BN_is_zero(mod_x) || BN_is_one(mod_x)) {
        BN_set_word(mod_x, 2);
    }
    
    char* xHex_char = BN_bn2hex(mod_x);
    std::string x_hex(xHex_char);
    OPENSSL_free(xHex_char);
    
    BN_free(bn_x);
    BN_free(N);
    BN_free(mod_x);
    BN_CTX_free(ctx);
    
    return x_hex;
}

} // namespace veins
