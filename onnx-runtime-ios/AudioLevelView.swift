//
//  AudioLevelView.swift
//  onnx-runtime-ios
//
//  Created by Đoàn Văn Khoan on 24/11/25.
//

import SwiftUI


struct AudioLevelView: View {
    let level: Float
    
    var body: some View {
        HStack(spacing: 4) {
            ForEach(0..<20) { index in
                RoundedRectangle(cornerRadius: 2)
                    .fill(barColor(for: index))
                    .frame(width: 8, height: barHeight(for: index))
            }
        }
        .frame(height: 50)
    }
    
    private func barHeight(for index: Int) -> CGFloat {
        let threshold = Float(index) / 20.0
        return level > threshold ? 50 : 10
    }
    
    private func barColor(for index: Int) -> Color {
        let threshold = Float(index) / 20.0
        if level > threshold {
            if index < 12 {
                return .green
            } else if index < 16 {
                return .yellow
            } else {
                return .red
            }
        }
        return .gray.opacity(0.3)
    }
}
