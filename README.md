# ONNX Runtime iOS

This project demonstrates how to run an **ONNX model** on iOS using **ONNX Runtime Objective-C API** with Swift.

---

## Features

* Load an ONNX model in Swift
* Run inference using ONNX Runtime Objective-C API
* Swift bridging header to call Objective-C API
* Works on iOS 13.0+ (adjustable in Podfile)

---

## Requirements

* Xcode 15+
* CocoaPods
* Swift 5+
* iOS 13.0+ (configurable)

---

## Installation

1. **Init pod in the repository:**

```bash
cd onnx-runtime-ios
pod init
```

2. **Open the CocoaPods dependencies file and fill:**

```bash
platform :ios, '13.0'

target 'onnx-runtime-ios' do
  # Comment the next line if you don't want to use dynamic frameworks
  use_frameworks!

  # Pods for onnx-runtime-ios
  pod 'onnxruntime-objc'
end
```

2. **Installing the dependencies**

```bash
pod install
```

> After installation, always open the workspace:

```bash
open onnx-runtime-ios.xcworkspace
```

---

## Project Setup

1. **Add your ONNX model**

* Place `model.onnx` into the `Resources` folder of the project.
* Make sure it is included in **Target Membership**.

2. **Bridging Header**

* The project uses a bridging header `Bridging-Header.h` to call ONNX Runtime C API:

```objc
#import <onnxruntime.h>
```

* Check **Build Settings → Swift Compiler → Objective-C Bridging Header** points to your header file.

* Check values of  `Objective-C Bridging Header` : **onnx-runtime-ios/Bridging-Header.h**

3. **Header Search Paths**

* Ensure the paths to Pod headers are included:

```
$(SRCROOT)/Pods/Headers/Public
$(SRCROOT)/Pods/Headers/Public/onnxruntime-c
$(SRCROOT)/Pods/Headers/Public/onnxruntime-objc
```

* Mark them as `recursive`.
