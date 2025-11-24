//
//  AudioFeatureExtractor.swift
//  onnx-runtime-ios
//
//  Created by Đoàn Văn Khoan on 24/11/25.
//


import Foundation
import onnxruntime_objc
import Accelerate


class AudioFeatureExtractor {
    
    
    private var melspectrogramSession: ORTSession
    private let embeddingSession: ORTSession
    private let sampleRate: Int = 16000
    
    
    // Buffers for streaming processing
    private var rawDataBuffer: [Int16] = []
    private var melspectrogramBuffer: [[Float]] = []
    private var featureBuffer: [[Float]] = []
    private var accumulatedSamples: Int = 0
    private var rawDataRemainder: [Int16] = []
    
    
    // Constants
    private let maxBufferLength: Int
    private let melspectrogramMaxLen: Int = 970 // 10 seconds * 97 frames/seconds
    private let featureBufferMaxLen: Int = 120
    
    
    init(
        melspectrogramModelPath: String,
        embeddingModelPath: String
    ) throws {
        
        maxBufferLength = sampleRate * 10
        
        // Initialize ONNX Runtime Environment
        let env = try ORTEnv(loggingLevel: .warning)
        
        
        // Load melspectrogram model
        let melOptions = try ORTSessionOptions()
        try melOptions.setIntraOpNumThreads(4)
        self.melspectrogramSession = try ORTSession(
            env: env,
            modelPath: melspectrogramModelPath,
            sessionOptions: melOptions
        )
        
        
        // Load embedding model
        let embOptions = try ORTSessionOptions()
        try embOptions.setIntraOpNumThreads(4)
        embeddingSession = try ORTSession(
            env: env,
            modelPath: embeddingModelPath,
            sessionOptions: embOptions
        )
        
        
        // Initialize Buffer
        reset()
        
    }
    
    
    // Reset all of buffers
    func reset() {
        rawDataBuffer.removeAll()
        melspectrogramBuffer = Array(
            repeating: Array(repeating: 1.0, count: 32),
            count: 76
        )
        featureBuffer = []
        accumulatedSamples = 0
        rawDataRemainder.removeAll()
        
        
        // Initialize feature buffer with random data
        if let randomFeatures = try? generateRandomFeatures() {
            featureBuffer = randomFeatures
        }
    }
    
    
    // MARK: - MELSPECTROGRAM
    private func computeMelspectrogram(_ audioData: [Int16]) throws -> [[Float]] {
        
        // Transform Int16 to Float32
        var floatData =  audioData.map { Float($0) }
        
        // Create input tensor shape [1, samples]
        let shape: [NSNumber] = [
            1,
            NSNumber(value: audioData.count)
        ]
        let inputData = Data(
            bytes: &floatData,
            count:  floatData.count * MemoryLayout<Float>.size
        )
        
        
        // INPUT TENSOR
        let inputTensor = try ORTValue(
            tensorData: NSMutableData(data: inputData),
            elementType: .float,
            shape: shape
        )
        
        
        // Run inference
        let outputs = try melspectrogramSession.run(
            withInputs: [
                "input": inputTensor
            ],
            outputNames: [
                "output"
            ],
            runOptions: nil
        )
        
        
        guard let outputTensor = outputs["output"],
              let outputData = try? outputTensor.tensorData() as Data
        else {
            throw NSError(
                domain: "AudioFeatureExtractor",
                code: 1,
                userInfo: [
                    NSLocalizedDescriptionKey: "Failed to get melspectrogram output."
                ]
            )
        }
        
        
        // Parse output [frames, 32]
        let floatArray = outputData.withUnsafeBytes { pointer in
            Array(
                pointer.bindMemory(to: Float.self)
            )
        }
        
        
        // Transform: spec/10 + 2 (seem Python code)
        let transformedArray = floatArray.map { $0 / 10.0 + 2.0 }
        
        
        // Reshape to [[Float]] with 32 features per frame
        let numFrames = transformedArray.count / 32
        var result: [[Float]] = []
        
        for i in 0..<numFrames {
            let frame = Array(
                transformedArray[i*32..<(i+1)*32]
            )
            result.append(frame)
        }
        
        return result
        
    }
    
    
    // MARK: - EMBEDDINGS
    private func computeEmbedding(_ melspec: [[Float]]) throws -> [[Float]] {
        
        guard melspec.count >= 76
        else {
            throw NSError(
                domain: "AudioFeatureExtractor",
                code: 2,
                userInfo: [
                    NSLocalizedDescriptionKey: "Melspectrogram too short"
                ]
            )
        }
        
        
        // Create windows with stride 8
        var windows: [[[Float]]] = []
        var i = 0
        while i <= melspec.count - 76 {
            let window = Array(
                melspec[i..<i+76]
            )
            windows.append(window)
            i += 8
        }
        
        
        guard !windows.isEmpty else {
            return []
        }
        
        // Flatten windows to batch [batch_size, 76, 32, 1]
        var flatData: [Float] = []
        for window in windows {
            for frame in window {
                flatData.append(contentsOf: frame)
            }
        }
        
        // SHAPE
        let shape: [NSNumber] = [
            NSNumber(value: windows.count),
            76,
            32,
            1
        ]
        
        
        // INPUT DATA
        let inputData = Data(
            bytes: flatData,
            count: flatData.count * MemoryLayout<Float>.size
        )
        let inputTensor = try ORTValue(
            tensorData: NSMutableData(data: inputData),
            elementType: .float,
            shape: shape
        )
        
        
        // Run inference
        let outputs = try embeddingSession.run(
            withInputs: [
                "input_1": inputTensor
            ],
            outputNames: [
                "output"
            ],
            runOptions: nil
        )
        
        
        guard let outputTensor = outputs["output"],
              let outputData = try? outputTensor.tensorData() as Data
        else {
            throw NSError(
                domain: "AudioFeatureExtractor",
                code: 3,
                userInfo: [
                    NSLocalizedDescriptionKey: "Failed to get embedding output"
                ]
            )
        }
        
        
        // Parse output [batch_size, 96]
        let floatArray = outputData.withUnsafeBytes { pointer in
            Array(
                pointer.bindMemory(to: Float.self)
            )
        }
        
        
        // Reshape to [[Float]] with 96 features per window
        let embeddingDim = 96
        var result: [[Float]] = []
        for i in 0..<windows.count {
            
            let embedding = Array(
                floatArray[
                    i*embeddingDim..<(i + 1)*embeddingDim
                ]
            )
            result.append(embedding)
            
        }
        
        
        return result
        
    }
    
    
    // MARK: - PROCESS STREAMING AUDIO DATA
    func processAudioChunk(_ audioData: [Int16]) throws -> Int {
        
        var data = audioData
        var processedSamples = 0
        
        
        // Combined with remainder from previous
        if !rawDataRemainder.isEmpty {
            data = rawDataRemainder + data
            rawDataRemainder.removeAll()
        }
        
        
        // Calculate quantity of samples need to handle (must be multiple numbers of 1280)
        if accumulatedSamples + data.count >= 1280 {
            
            let remainder = (accumulatedSamples + data.count) % 1280
            
            if remainder != 0 {
                let evenChunks = Array(
                    data[0..<data.count - remainder]
                )
                rawDataBuffer.append(contentsOf: evenChunks)
                
                accumulatedSamples += evenChunks.count
                rawDataRemainder = Array(
                    data[data.count - remainder..<data.count]
                )
            } else {
                rawDataBuffer.append(contentsOf: data)
                accumulatedSamples += data.count
            }
            
        } else {
            rawDataBuffer.append(contentsOf: data)
            accumulatedSamples += data.count
        }
        
        
        // Limite buffer size
        if rawDataBuffer.count > maxBufferLength {
            rawDataBuffer = Array(
                rawDataBuffer.suffix(maxBufferLength)
            )
        }
        
        
        // MELSPECTROGRAM when enough samples
        if accumulatedSamples >= 1280 && accumulatedSamples % 1280 == 0 {
            
            let audioToProcess = Array(
                rawDataBuffer.suffix(accumulatedSamples + 480) // 480 = 160 * 3
            )
            
            let melspec = try computeMelspectrogram(audioToProcess)
            
            // Update melspectrogram buffer
            melspectrogramBuffer.append(contentsOf: melspec)
            
            if melspectrogramBuffer.count > melspectrogramMaxLen {
                melspectrogramBuffer = Array(
                    melspectrogramBuffer.suffix(melspectrogramMaxLen)
                )
            }
            
            // EMBEDDINGS from new windows
            let numChunks = accumulatedSamples / 1280
            for i in (0..<numChunks).reversed() {
                
                let idx = melspectrogramBuffer.count - 8 * i
                if idx >= 76 {
                    let window = Array(
                        melspectrogramBuffer[idx-76..<idx]
                    )
                    if let embedding = try? computeEmbedding(window) {
                        featureBuffer.append(contentsOf: embedding)
                    }
                }
                
            }
            
            
            // Limite feature buffer
            if featureBuffer.count > featureBufferMaxLen {
                featureBuffer = Array(
                    featureBuffer.suffix(featureBufferMaxLen)
                )
            }
            
            processedSamples = accumulatedSamples
            accumulatedSamples = 0
        }
        
        return processedSamples > 0 ? processedSamples : accumulatedSamples
    }
    
    
    // Get features to prediction
    func getFeatures(numFrames: Int = 16) -> [[Float]] {
        guard featureBuffer.count >= numFrames else {
            return featureBuffer
        }
        return Array(
            featureBuffer.suffix(numFrames)
        )
    }
    
    
    // Generate random features to initialize
    private func generateRandomFeatures() throws -> [[Float]] {
        
        let randomAudio = (0..<(sampleRate * 4)).map { _ in
            Int16.random(in: -1000...1000)
        }
        
        let melspec = try computeMelspectrogram(randomAudio)
        return try computeEmbedding(melspec)
        
    }
}
