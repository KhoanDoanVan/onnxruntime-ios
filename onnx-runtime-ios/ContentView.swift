//
//  ContentView.swift
//  onnx-runtime-ios
//
//  Created by Đoàn Văn Khoan on 24/11/25.
//

import SwiftUI

struct ContentView: View {
    
    @StateObject private var audioRecorder = AudioRecorder()
    @StateObject private var wakeWordDetector: WakeWordDetector
    
    @State private var statusMessage = "Tap to start listening"
    @State private var detectionHistory: [DetectionEvent] = []
    
    
    
    
    init() {
        
        let melspectrogramPath = Bundle.main.path(forResource: "melspectrogram", ofType: "onnx")!
        let embeddingPath = Bundle.main.path(forResource: "embedding_model", ofType: "onnx")!
        let wakeWordPath = Bundle.main.path(forResource: "turn_on_the_office_lights", ofType: "onnx")!
                
        let detector = try! WakeWordDetector(
            melspectrogramPath: melspectrogramPath,
            embeddingPath: embeddingPath,
            wakeWordPath: wakeWordPath,
            threshold: 0.5
        )
        
        
        _wakeWordDetector = StateObject(wrappedValue: detector)
    }
    
    
    
    var body: some View {
        VStack {
            Image(systemName: "globe")
                .imageScale(.large)
                .foregroundStyle(.tint)
            Text("Hello, world!")
        }
        .padding()
    }
    
    
    private var scoreColor: Color {
        if wakeWordDetector.detectionScore > 0.7 {
            return .green
        } else if wakeWordDetector.detectionScore > 0.4 {
            return .orange
        } else {
            return .gray
        }
    }
    
    
    private func setupDetection() {
        audioRecorder.onAudioData = { audioData in
            do {
                try wakeWordDetector.processAudio(audioData)
            } catch {
                print("Error processing audio: \(error)")
            }
        }
    }
    
    
    private func toggleListening() {
        if audioRecorder.isRecording {
            audioRecorder.stopRecording()
            statusMessage = "Stopped listening"
        } else {
            wakeWordDetector.reset()
            audioRecorder.startRecording()
            statusMessage = "Listening for: 'Turn on the office lights'"
        }
    }
    
    
    private func onWakeWordDetected() {
        let event = DetectionEvent(
            timestamp: Date(),
            score: wakeWordDetector.detectionScore
        )
        detectionHistory.insert(event, at: 0)
        
        // Maximize 10 events
        if detectionHistory.count > 10 {
            detectionHistory = Array(detectionHistory.prefix(10))
        }
        
        statusMessage = "====> Wake word detected!"
        
        // Reset status after 3 seconds
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) {
            if audioRecorder.isRecording {
                statusMessage = "Listening for: 'Turn on the office lights'"
            }
        }
    }
}

#Preview {
    ContentView()
}

