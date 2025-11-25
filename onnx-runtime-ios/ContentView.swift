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
        
        
        print("melspectrogram: ", melspectrogramPath)
        print("embedding: ", embeddingPath)
        print("wakeWord: ", wakeWordPath)
        
                
        let detector = try! WakeWordDetector(
            melspectrogramPath: melspectrogramPath,
            embeddingPath: embeddingPath,
            wakeWordPath: wakeWordPath,
            threshold: 0.9999
        )
        
        
        print("detector: ",detector)
        
        
        _wakeWordDetector = StateObject(wrappedValue: detector)
    }
    
    
    
    var body: some View {
        NavigationView {
            VStack(spacing: 30) {
                // Status indicator
                StatusIndicatorView(
                    isListening: audioRecorder.isRecording,
                    isDetected: wakeWordDetector.isDetected,
                    score: wakeWordDetector.detectionScore
                )
                
                // Audio level visualizer
                AudioLevelView(level: audioRecorder.audioLevel)
                
                // Score display
                VStack(spacing: 10) {
                    Text("Detection Score")
                        .font(.headline)
                        .foregroundColor(.secondary)
                    
                    Text(String(format: "%.3f", wakeWordDetector.detectionScore))
                        .font(.system(size: 48, weight: .bold, design: .rounded))
                        .foregroundColor(scoreColor)
                }
                
                // Progress bar
                ProgressView(value: wakeWordDetector.detectionScore, total: 1.0)
                    .progressViewStyle(LinearProgressViewStyle(tint: scoreColor))
                    .scaleEffect(y: 3)
                    .padding(.horizontal, 40)
                
                Spacer()
                
                // Detection history
                if !detectionHistory.isEmpty {
                    DetectionHistoryView(events: detectionHistory)
                }
                
                Spacer()
                
                // Control button
                Button(action: toggleListening) {
                    HStack {
                        Image(systemName: audioRecorder.isRecording ? "stop.circle.fill" : "mic.circle.fill")
                            .font(.system(size: 28))
                        Text(audioRecorder.isRecording ? "Stop Listening" : "Start Listening")
                            .font(.headline)
                    }
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity)
                    .padding()
                    .background(audioRecorder.isRecording ? Color.red : Color.blue)
                    .cornerRadius(15)
                }
                .padding(.horizontal, 40)
                
                // Status message
                Text(statusMessage)
                    .font(.subheadline)
                    .foregroundColor(.secondary)
                    .padding(.bottom)
            }
            .padding()
            .navigationTitle("Wake Word Detection")
            .navigationBarTitleDisplayMode(.inline)
        }
        .onAppear(perform: setupDetection)
        .onChange(of: wakeWordDetector.isDetected) { newValue in
            if newValue {
                onWakeWordDetected()
            }
        }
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
                print("Setup finished")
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

