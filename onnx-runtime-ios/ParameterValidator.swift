//
//  ParameterValidator.swift
//  onnx-runtime-ios
//
//  Created by Đoàn Văn Khoan on 25/11/25.
//

import Foundation

/// Utility để validate parameters khớp với training code
class ParameterValidator {
    
    // TRAINING PARAMETERS (từ Python code)
    static let sampleRate = 16000
    static let clipSizeSeconds: Float = 3.0
    static let melspecWindowSize = 76
    static let melspecStride = 8
    static let melspecBins = 32
    static let embeddingDim = 96
    static let chunkSize = 1280  // 80ms
    static let contextPadding = 480  // 160*3
    
    /// Validate melspectrogram shape cho một clip
    static func validateMelspecShape(samples: Int) -> (isValid: Bool, expectedFrames: Int, message: String) {
        let expectedFrames = (samples - contextPadding) / 160 + 1
        
        let message = """
        Melspectrogram Shape Validation:
        - Input samples: \(samples)
        - Expected frames: \(expectedFrames)
        - Melspec bins: \(melspecBins)
        - Formula: (samples - \(contextPadding)) / 160 + 1
        """
        
        return (true, expectedFrames, message)
    }
    
    /// Validate embedding window count
    static func validateEmbeddingWindows(melspecFrames: Int) -> (isValid: Bool, expectedWindows: Int, message: String) {
        guard melspecFrames >= melspecWindowSize else {
            return (false, 0, "❌ Not enough melspec frames: \(melspecFrames) < \(melspecWindowSize)")
        }
        
        let expectedWindows = (melspecFrames - melspecWindowSize) / melspecStride + 1
        
        let message = """
        Embedding Windows Validation:
        - Melspec frames: \(melspecFrames)
        - Window size: \(melspecWindowSize)
        - Stride: \(melspecStride)
        - Expected windows: \(expectedWindows)
        - Formula: (frames - \(melspecWindowSize)) / \(melspecStride) + 1
        """
        
        return (true, expectedWindows, message)
    }
    
    /// Validate complete pipeline cho clip_size
    static func validatePipeline(clipSizeSeconds: Float = clipSizeSeconds) -> String {
        let samples = Int(Float(sampleRate) * clipSizeSeconds)
        
        // Step 1: Melspectrogram
        let melspecResult = validateMelspecShape(samples: samples)
        
        // Step 2: Embeddings
        let embeddingResult = validateEmbeddingWindows(melspecFrames: melspecResult.expectedFrames)
        
        // Step 3: Model input shape
        let modelInputShape = "[\(embeddingResult.expectedWindows), \(embeddingDim)]"
        let flattenedDim = embeddingResult.expectedWindows * embeddingDim
        
        return """
        
        ═══════════════════════════════════════════════════════════
        🔍 PARAMETER VALIDATION REPORT
        ═══════════════════════════════════════════════════════════
        
        📊 Audio Configuration:
        - Sample Rate: \(sampleRate) Hz
        - Clip Duration: \(clipSizeSeconds) seconds
        - Total Samples: \(samples)
        - Chunk Size: \(chunkSize) samples (80ms)
        
        ═══════════════════════════════════════════════════════════
        
        \(melspecResult.message)
        
        ═══════════════════════════════════════════════════════════
        
        \(embeddingResult.message)
        
        ═══════════════════════════════════════════════════════════
        
        🤖 Model Input Validation:
        - Wake word model input shape: \(modelInputShape)
        - After flatten: [\(flattenedDim)] features
        - Expected by FCN Linear layer: input_dim = \(flattenedDim)
        
        ⚠️  CRITICAL: Training code must have:
           nn.Linear(\(flattenedDim), 32)
        
        ═══════════════════════════════════════════════════════════
        
        ⏱️  Timing Analysis:
        - Time to first melspec: \(Float(contextPadding) / Float(sampleRate) * 1000)ms
        - Time to first embedding: \(Float(melspecWindowSize * 160) / Float(sampleRate) * 1000)ms
        - Full clip processing: \(clipSizeSeconds * 1000)ms
        - Streaming update rate: \(Float(chunkSize) / Float(sampleRate) * 1000)ms
        
        ═══════════════════════════════════════════════════════════
        
        ✅ Pipeline Status: \(embeddingResult.isValid ? "VALID" : "INVALID")
        
        """
    }
    
    /// Test với actual audio features
    static func testActualFeatures(featureExtractor: AudioFeatureExtractor, clipSizeSeconds: Float = clipSizeSeconds) throws -> String {
        let samples = Int(Float(sampleRate) * clipSizeSeconds)
        
        // Generate random test audio
        let testAudio = (0..<samples).map { _ in Int16.random(in: -1000...1000) }
        
        // Reset extractor
        featureExtractor.reset()
        
        // Process audio in chunks
        let chunkSize = Self.chunkSize
        var processedSamples = 0
        
        for i in stride(from: 0, to: testAudio.count, by: chunkSize) {
            let end = min(i + chunkSize, testAudio.count)
            let chunk = Array(testAudio[i..<end])
            processedSamples += try featureExtractor.processAudioChunk(chunk)
        }
        
        // Get final features
        let features = featureExtractor.getFeatures(numFrames: 1000) // Get all
        
        let expectedWindows = validateEmbeddingWindows(melspecFrames: (samples - contextPadding) / 160 + 1).expectedWindows
        
        return """
        
        ═══════════════════════════════════════════════════════════
        🧪 ACTUAL FEATURE TEST RESULTS
        ═══════════════════════════════════════════════════════════
        
        📊 Test Configuration:
        - Test audio samples: \(samples)
        - Processed samples: \(processedSamples)
        - Chunk size: \(chunkSize)
        
        📈 Feature Output:
        - Actual feature count: \(features.count)
        - Expected feature count: \(expectedWindows)
        - Feature dimension: \(features.isEmpty ? 0 : features[0].count)
        - Expected dimension: \(embeddingDim)
        
        ✅ Shape Match: \(features.count == expectedWindows && (features.isEmpty || features[0].count == embeddingDim) ? "PASS ✓" : "FAIL ✗")
        
        \(features.count != expectedWindows ? "⚠️  WARNING: Feature count mismatch! Got \(features.count), expected \(expectedWindows)" : "")
        
        ═══════════════════════════════════════════════════════════
        
        """
    }
    
    /// Validate model input/output shapes
    static func validateModelIO(inputShape: [Int], outputShape: [Int]) -> String {
        let expectedInput = [1, validateEmbeddingWindows(
            melspecFrames: validateMelspecShape(
                samples: Int(Float(sampleRate) * clipSizeSeconds)
            ).expectedFrames
        ).expectedWindows, embeddingDim]
        
        let expectedOutput = [1, 1]
        
        let inputMatch = inputShape == expectedInput
        let outputMatch = outputShape == expectedOutput
        
        return """
        
        ═══════════════════════════════════════════════════════════
        🔬 MODEL I/O VALIDATION
        ═══════════════════════════════════════════════════════════
        
        📥 Input Shape:
        - Actual: \(inputShape)
        - Expected: \(expectedInput)
        - Match: \(inputMatch ? "✓ PASS" : "✗ FAIL")
        
        📤 Output Shape:
        - Actual: \(outputShape)
        - Expected: \(expectedOutput)
        - Match: \(outputMatch ? "✓ PASS" : "✗ FAIL")
        
        ═══════════════════════════════════════════════════════════
        
        Overall Status: \(inputMatch && outputMatch ? "✅ VALID" : "❌ INVALID")
        
        """
    }
    
    /// Generate comprehensive validation report
    static func generateReport(featureExtractor: AudioFeatureExtractor? = nil) throws -> String {
        var report = validatePipeline()
        
        if let extractor = featureExtractor {
            report += try testActualFeatures(featureExtractor: extractor)
        }
        
        return report
    }
}

// MARK: - Validation Extensions

extension WakeWordDetector {
    /// Validate detector configuration
    func validateConfiguration() -> String {
        return """
        
        ═══════════════════════════════════════════════════════════
        ⚙️  DETECTOR CONFIGURATION
        ═══════════════════════════════════════════════════════════
        
        - Clip Size: \(clipSize) seconds
        - Window Size: \(windowSize) frames
        - Embedding Dim: \(embeddingDim)
        - Threshold: \(threshold)
        - History Size: \(historySize) frames
        
        Expected Shape: [\(windowSize), \(embeddingDim)]
        
        ═══════════════════════════════════════════════════════════
        
        """
    }
}

// MARK: - Debug Helpers

extension AudioFeatureExtractor {
    /// Get current buffer states for debugging
    func getBufferStates() -> String {
        let features = getFeatures(numFrames: 1000)
        
        return """
        
        ═══════════════════════════════════════════════════════════
        📦 BUFFER STATES
        ═══════════════════════════════════════════════════════════
        
        - Feature buffer size: \(features.count) frames
        - Feature dimension: \(features.isEmpty ? 0 : features[0].count)
        - Accumulated samples: \(accumulatedSamples)
        - Raw buffer remainder: \(rawDataRemainder.count) samples
        
        ═══════════════════════════════════════════════════════════
        
        """
    }
}
