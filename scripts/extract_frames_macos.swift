// Native macOS hardware-accelerated MP4 frame extractor using AVFoundation.
// Usage: extract_frames_macos <video_path> <out_dir> <max_width> <t1> [t2 ...]
// Writes JPEG files named `frame_000.jpg`, `frame_001.jpg`, ... and prints JSON metadata.

import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let args = CommandLine.arguments
guard args.count >= 5 else {
    fputs("Usage: extract_frames_macos <video_path> <out_dir> <max_width> <t1> [t2 ...]\n", stderr)
    exit(2)
}

let videoPath = args[1]
let outDir = args[2]
let maxWidth = CGFloat(Double(args[3]) ?? 512.0)
let timestamps = args[4...].compactMap { Double($0) }

let fm = FileManager.default
try fm.createDirectory(atPath: outDir, withIntermediateDirectories: true)

let url = URL(fileURLWithPath: videoPath)
let asset = AVURLAsset(url: url)
let durationSec = CMTimeGetSeconds(asset.duration)

let generator = AVAssetImageGenerator(asset: asset)
generator.appliesPreferredTrackTransform = true
generator.maximumSize = CGSize(width: maxWidth, height: maxWidth)
generator.requestedTimeToleranceBefore = CMTime(seconds: 0.5, preferredTimescale: 600)
generator.requestedTimeToleranceAfter = CMTime(seconds: 0.5, preferredTimescale: 600)

var extracted: [[String: Any]] = []
for (idx, rawT) in timestamps.enumerated() {
    let clampedT = max(0.0, min(rawT, max(0.0, durationSec - 0.1)))
    let cmTime = CMTime(seconds: clampedT, preferredTimescale: 600)
    var actualTime = CMTime.zero
    do {
        let cgImage = try generator.copyCGImage(at: cmTime, actualTime: &actualTime)
        let outPath = String(format: "%@/frame_%03d.jpg", outDir, idx)
        let outURL = URL(fileURLWithPath: outPath)
        guard let dest = CGImageDestinationCreateWithURL(
            outURL as CFURL,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            continue
        }
        let opts: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: 0.72]
        CGImageDestinationAddImage(dest, cgImage, opts as CFDictionary)
        if CGImageDestinationFinalize(dest) {
            extracted.append([
                "path": outPath,
                "requested_sec": round(rawT * 100.0) / 100.0,
                "actual_sec": round(CMTimeGetSeconds(actualTime) * 100.0) / 100.0,
            ])
        }
    } catch {
        continue
    }
}

let payload: [String: Any] = [
    "video_path": videoPath,
    "duration_sec": durationSec.isFinite ? round(durationSec * 100.0) / 100.0 : 0.0,
    "frames": extracted,
]
let jsonData = try JSONSerialization.data(withJSONObject: payload, options: [])
if let s = String(data: jsonData, encoding: .utf8) {
    print(s)
}
