//
//  StatusIndicatorView.swift
//  onnx-runtime-ios
//
//  Created by Đoàn Văn Khoan on 24/11/25.
//

import SwiftUI

struct StatusIndicatorView: View {
    let isListening: Bool
    let isDetected: Bool
    let score: Float
    
    var body: some View {
        ZStack {
            Circle()
                .fill(backgroundColor)
                .frame(width: 120, height: 120)
                .shadow(color: backgroundColor.opacity(0.5), radius: 20)
            
            Image(systemName: iconName)
                .font(.system(size: 50))
                .foregroundColor(.white)
        }
        .scaleEffect(isDetected ? 1.1 : 1.0)
        .animation(.spring(response: 0.3), value: isDetected)
    }
    
    private var backgroundColor: Color {
        if isDetected {
            return .green
        } else if isListening {
            return .blue
        } else {
            return .gray
        }
    }
    
    private var iconName: String {
        if isDetected {
            return "checkmark.circle.fill"
        } else if isListening {
            return "waveform"
        } else {
            return "mic.slash.fill"
        }
    }
}
