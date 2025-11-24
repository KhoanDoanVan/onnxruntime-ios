//
//  AudioRecorder.swift
//  onnx-runtime-ios
//
//  Created by Đoàn Văn Khoan on 24/11/25.
//

import Foundation
import AVFoundation
import Combine



class AudioRecorder: NSObject, ObservableObject {
    
    
    @Published var isRecording = false
    @Published var audioLevel: Float = 0.0
    
    
    private var audioEngine: AVAudioEngine?
    private let sampleRate: Double = 16000
    private let channels: UInt32 = 1
    
    
    var onAudioData: (([Int16]) -> Void)?
    
    
    override init() {
        super.init()
        setupAudioSession()
    }
    
    
    // Setup Audio Session
    private func setupAudioSession() {
        let audioSession = AVAudioSession.sharedInstance()
        do {
            try audioSession.setCategory(
                .record,
                mode: .measurement,
                options: []
            )
            try audioSession.setActive(true)
        } catch {
            print("Failed to setup audio session: \(error)")
        }
    }
    
    
    // MARK: - Start recording
    func startRecording() {
        
        guard !isRecording else { return }
        
        audioEngine = AVAudioEngine()
        guard let audioEngine else { return }
        
        let inputNode = audioEngine.inputNode
        let recordingFormat = inputNode.outputFormat(forBus: 0)
        
        
        // Format expect: 16kHz, mono, PCM 16-bit
        guard let desiredFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: sampleRate,
            channels: channels,
            interleaved: true
        ) else {
            print("Failed to create desired audio format")
            return
        }
        
        
        // Converter from hardware format to desired format
        guard let converter =  AVAudioConverter(
            from: recordingFormat,
            to: desiredFormat
        ) else {
            print("Failed to create audio converter")
            return
        }
        
        
        // Install tap to  receive audio data
        inputNode.installTap(
            onBus: 0,
            bufferSize: 1024,
            format: recordingFormat
        ) { [weak self] buffer, time in
            
            guard let self else { return }
            
            // Convert to desired format
            self.processAudioBuffer(
                buffer,
                converter: converter,
                desiredFormat: desiredFormat
            )
            
        }
        
        
        do {
            
            try audioEngine.start()
            DispatchQueue.main.async {
                self.isRecording = true
            }
            print("Audio recording started !!!")
        } catch {
            print("Failed to start audio engine: \(error)")
        }
        
    }
    
    
    // MARK: - Stop recording
    func stopRecording() {
        guard let audioEngine = audioEngine, isRecording else { return }
        
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        
        DispatchQueue.main.async {
            self.isRecording = false
        }
        
        print("⏹ Audio recording stopped")
    }
    
    
    
    // Process audio buffer and convert to Int16
    private func processAudioBuffer(
        _ buffer: AVAudioPCMBuffer,
        converter: AVAudioConverter,
        desiredFormat: AVAudioFormat
    ) {
        
        // Calculate Buffer size necessary
        let capacity = AVAudioFrameCount(
            Double(buffer.frameLength) * desiredFormat.sampleRate / buffer.format.sampleRate
        )
        
        guard let convertedBuffer = AVAudioPCMBuffer(
            pcmFormat: desiredFormat,
            frameCapacity: capacity
        ) else {
            return
        }
        
        var error: NSError?
        let inputBlock: AVAudioConverterInputBlock = { inNumPackets, outStatus in
            outStatus.pointee = .haveData
            return buffer
        }
        
        converter.convert(to: convertedBuffer, error: &error, withInputFrom: inputBlock)

        
        if let error = error {
            print("Conversion error: \(error)")
            return
        }
        
        // Convert to Int16 array
        guard let channelData = convertedBuffer.int16ChannelData
        else { return }
        
        let frameLength = Int(convertedBuffer.frameLength)
        let audioData = Array(
            UnsafeBufferPointer(
                start: channelData[0],
                count: frameLength
            )
        )
        
        calculateAudioLevel(audioData)
        
        
        onAudioData?(audioData)
        
    }
    
    
    // Calculate RMS for visualization
    private func calculateAudioLevel(_ audioData: [Int16]) {
        guard !audioData.isEmpty else { return }
        
        // Calculate RMS
        let sumSquares = audioData.reduce(0) { $0 + Float($1) * Float($1) }
        let rms = sqrt(sumSquares / Float(audioData.count))
        
        // Normalize to 0-1 range (assuming max value around 10000)
        let normalizedLevel = min(rms / 10000.0, 1.0)
        
        DispatchQueue.main.async {
            self.audioLevel = normalizedLevel
        }
    }
    
    
    deinit {
        stopRecording()
    }
    
}
