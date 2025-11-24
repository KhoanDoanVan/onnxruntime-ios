//
//  DetectionHistoryView.swift
//  onnx-runtime-ios
//
//  Created by Đoàn Văn Khoan on 24/11/25.
//

import SwiftUI


struct DetectionHistoryView: View {
    let events: [DetectionEvent]
    
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Recent Detections")
                .font(.headline)
                .padding(.horizontal)
            
            ScrollView {
                VStack(spacing: 4) {
                    ForEach(events) { event in
                        HStack {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundColor(.green)
                            
                            Text(event.timestamp, style: .time)
                                .font(.caption)
                            
                            Spacer()
                            
                            Text(String(format: "%.3f", event.score))
                                .font(.caption.monospacedDigit())
                                .foregroundColor(.secondary)
                        }
                        .padding(.horizontal)
                        .padding(.vertical, 4)
                        .background(Color.gray.opacity(0.1))
                        .cornerRadius(8)
                    }
                }
                .padding(.horizontal)
            }
            .frame(maxHeight: 150)
        }
    }
}
