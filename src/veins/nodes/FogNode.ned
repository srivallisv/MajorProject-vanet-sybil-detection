package org.car2x.veins.nodes;

simple FogNode
{
    parameters:
        @class(veins::FogNode);
        @display("i=device/server");
        double periodicInterval @unit(s) = default(10s);
        // 512-bit: 3.16ms, 1024-bit: 5.59ms — 512-bit chosen for simulation feasibility across many vehicles
        int rsaModulusSize = default(512); // Bit length of the VDF RSA modulus (512 or 1024)
        double maxExpectedDensity = default(0.02); // max vehicles/meter expected for normalization

        // Step 4: Dataset generation parameters
        string datasetPath = default("vanet_dataset.csv");   // Output CSV file path
        int datasetFlushInterval = default(500);              // Flush to disk every N rows
        string weightMode = default("softmax");              // "softmax" (default published) or "fraction"
        double thresholdMultiplierK = default(1.0);          // k multiplier in Median + k * MAD
    gates:
        input directIn @directIn;
}
