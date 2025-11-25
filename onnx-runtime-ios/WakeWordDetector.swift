//
//  WakeWordDetector.swift
//  onnx-runtime-ios
//
//  Created by Đoàn Văn Khoan on 24/11/25.
//

import Foundation
import onnxruntime_objc
import Combine


// MARK: - Use trained ONNX Model
class WakeWordDetector: ObservableObject {
    
    @Published var detectionScore: Float = 0.0
    @Published var isDetected: Bool = false
    @Published var isListening: Bool = false
    
    
    public let featureExtractor: AudioFeatureExtractor
    public let wakeWordSession: ORTSession
    public let threshold: Float
    
    // clip size in seconds
    public let clipSize: Float = 3.0
    // amount frames for each prediction, calculate from clip_size
    public let windowSize: Int
    // embedding dimension
    public let embeddingDim: Int = 96
    
    
    // Smoothing for predictions
    public var scoreHistory: [Float] = []
    public let historySize: Int = 5
    
    
    init(
        melspectrogramPath: String,
        embeddingPath: String,
        wakeWordPath: String,
        threshold: Float = 0.5
    ) throws {
        
        self.threshold = threshold
        
        // Feature Extractor
        self.featureExtractor = try AudioFeatureExtractor(
            melspectrogramModelPath: melspectrogramPath,
            embeddingModelPath: embeddingPath
        )
        
        
        let sampleRate = 16000
        let melspecFrames = (Int(clipSize * Float(sampleRate)) - 480) / 160 + 1
        self.windowSize = (melspecFrames - 76) / 8 + 1
        
        print("Calculated window size: \(windowSize) frames for \(clipSize)s clips")
        
        
        // Load Wake Word Model
        let env = try ORTEnv(loggingLevel: .warning)
        let options = try ORTSessionOptions()
        try options.setIntraOpNumThreads(4)
        
        
        self.wakeWordSession = try ORTSession(
            env: env,
            modelPath: wakeWordPath,
            sessionOptions: options
        )
        
    }
    
    
    // Reset detector state
    func reset() {
        featureExtractor.reset()
        scoreHistory.removeAll()
        DispatchQueue.main.async {
            self.detectionScore = 0.0
            self.isDetected = false
        }
    }
    
    
    // Protect audio chunk and detect wake word
    func processAudio(_ audioData: [Int16]) throws {
        
        // Process audio through feature extractor
        let chunks = try featureExtractor.processAudioChunk(audioData)
        
        print("Chunks: ", chunks)
        
        // Get features and predict
        let features = featureExtractor.getFeatures(numFrames: windowSize)
        
        print("Features: ", features)
        
        if features.count >= windowSize {
            let score = try predictWakeWord(features: features)
            updateDetection(score: score)
        }
        
    }
    
    
    
    // MARK: - Predict
    private func predictWakeWord(
        features: [[Float]]
    ) throws -> Float {
        
        // Model architecture in training:
        // nn.Flatten() -> Linear(timesteps*96, 32) -> ... -> Linear(32, 1) -> Sigmoid
        // Input shape: [batch=1, timesteps, embedding_dim=96]
        
        
        // Flatten features to array [1, frames, 96]
        var flatFeatures: [Float] = []
        for frame in features {
            flatFeatures.append(contentsOf: frame)
        }
        
        
        // SHAPE
        let shape: [NSNumber] = [
            1,
            NSNumber(value: features.count),
            NSNumber(value: embeddingDim)
        ]
        
        // INPUT TENSOR
        let inputData = Data(
            bytes: flatFeatures,
            count: flatFeatures.count * MemoryLayout<Float>.size
        )
        let inputTensor = try ORTValue(
            tensorData: NSMutableData(data: inputData),
            elementType: .float,
            shape: shape
        )
        
        
        // Run inference
        let outputs = try wakeWordSession.run(
            withInputs: [
                "onnx::Flatten_0": inputTensor
            ],
            outputNames: [
                "19"
            ],
            runOptions: nil
        )
        
        
        guard let outputTensor = outputs["19"],
              let outputData = try? outputTensor.tensorData() as Data
        else {
            throw NSError(
                domain: "WakeWordDetector",
                code: 1,
                userInfo: [
                    NSLocalizedDescriptionKey: "Failed to get prediction output"
                ]
            )
        }
        
        
        // Parse output (general is sigmoid score 0-1)
        let scores = outputData.withUnsafeBytes { pointer in
            Array(
                pointer.bindMemory(to: Float.self)
            )
        }
        
        
        return scores.first ?? 0.0
        
    }
    
    
    // MARK: - Update for smoothing
    private func updateDetection(score: Float) {
        
        // Add to history
        scoreHistory.append(score)
        
        if scoreHistory.count > historySize {
            scoreHistory.removeFirst()
        }
        
        
        // Calculate smoothed score
        let smoothedScore = scoreHistory.reduce(0, +) /  Float(scoreHistory.count)
        
        DispatchQueue.main.async { [weak self] in
            
            guard let self else { return }
            
            self.detectionScore = smoothedScore
            
            // Trigger detection if above threshold
            if smoothedScore >= self.threshold && !self.isDetected {
                self.isDetected = true
                self.onWakeWordDetected()
            } else if smoothedScore < self.threshold * 0.8 {
                // Reset detection with hysteresis
                self.isDetected = false
            } else {
                print("smoothedScore: ", smoothedScore)
            }
            
        }
    }
    
    
    // Callback when detect wake word
    private func onWakeWordDetected() {
        
        print("Wake word detected! Score: \(detectionScore)")
        
        // Haptic feedback
        #if os(iOS)
        let generator = UINotificationFeedbackGenerator()
        generator.notificationOccurred(.success)
        #endif
        
        // Reset score history to avoid multiple triggers
        scoreHistory.removeAll()
        
    }
    
    
    func predictFromFile(audioFilePath: String) throws -> Float {
        
        guard let audioData = loadAudioFile(path: audioFilePath) else {
            throw NSError(domain: "WakeWordDetector", code: 2,
                         userInfo: [NSLocalizedDescriptionKey: "Failed to load audio file"])
        }
        
        reset()
        
        // Process entire audio
        let chunkSize = 1280 // 80ms chunks
        var maxScore: Float = 0.0
        
        for i in stride(from: 0, to: audioData.count, by: chunkSize) {
            let end = min(i + chunkSize, audioData.count)
            let chunk = Array(audioData[i..<end])
            
            try processAudio(chunk)
            maxScore = max(maxScore, detectionScore)
        }
        
        return maxScore
    }
    
    
    // Load audio file (PCM 16-bit, 16kHz)
    private func loadAudioFile(path: String) -> [Int16]? {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else {
            return nil
        }
        
        return data.withUnsafeBytes { pointer in
            Array(pointer.bindMemory(to: Int16.self))
        }
    }
    
}
