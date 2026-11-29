import AVFoundation
import CoreVideo
import Foundation

let args = CommandLine.arguments
guard args.count == 5, let width = Int(args[2]), let height = Int(args[3]),
      let fps = Int32(args[4]), width > 0, height > 0, fps > 0 else {
    fatalError("Expected destination, width, height and frame rate")
}
let writer = try AVAssetWriter(url: URL(fileURLWithPath: args[1]), fileType: .mp4)
let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
    AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height,
])
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height,
])
guard writer.canAdd(input) else { fatalError("Could not add the video stream") }
writer.add(input)
guard writer.startWriting() else { fatalError("Could not start writing: \(String(describing: writer.error))") }
writer.startSession(atSourceTime: .zero)
let source = FileHandle.standardInput
let frameBytes = width * height * 3
var frame: Int64 = 0
while true {
    var pixels = Data()
    while pixels.count < frameBytes, let part = try source.read(upToCount: frameBytes - pixels.count), !part.isEmpty {
        pixels.append(part)
    }
    if pixels.isEmpty { break }
    guard pixels.count == frameBytes else { fatalError("Truncated RGB frame") }
    while !input.isReadyForMoreMediaData {
        guard writer.status == .writing else { fatalError("Video writer stopped") }
        Thread.sleep(forTimeInterval: 0.002)
    }
    var buffer: CVPixelBuffer?
    guard let pool = adaptor.pixelBufferPool,
          CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer) == kCVReturnSuccess,
          let pixelBuffer = buffer else { fatalError("Could not allocate video frame") }
    CVPixelBufferLockBaseAddress(pixelBuffer, [])
    let dst = CVPixelBufferGetBaseAddress(pixelBuffer)!.assumingMemoryBound(to: UInt8.self)
    let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
    pixels.withUnsafeBytes { raw in
        let src = raw.bindMemory(to: UInt8.self)
        for y in 0..<height {
            for x in 0..<width {
                let i = (y * width + x) * 3
                let j = y * bytesPerRow + x * 4
                dst[j] = src[i + 2]
                dst[j + 1] = src[i + 1]
                dst[j + 2] = src[i]
                dst[j + 3] = 255
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(pixelBuffer, [])
    guard adaptor.append(pixelBuffer, withPresentationTime: CMTime(value: frame, timescale: fps)) else {
        fatalError("Could not encode video frame \(frame)")
    }
    frame += 1
}
guard frame > 0 else { fatalError("No video frames") }
writer.endSession(atSourceTime: CMTime(value: frame, timescale: fps))
input.markAsFinished()
let done = DispatchSemaphore(value: 0)
writer.finishWriting { done.signal() }
done.wait()
guard writer.status == .completed else { fatalError("Video writing failed: \(String(describing: writer.error))") }
