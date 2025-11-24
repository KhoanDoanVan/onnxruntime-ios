//
//  DetectionEvent+Model.swift
//  onnx-runtime-ios
//
//  Created by Đoàn Văn Khoan on 24/11/25.
//

import Foundation




struct DetectionEvent: Identifiable {
    let id = UUID()
    let timestamp: Date
    let score: Float
}
