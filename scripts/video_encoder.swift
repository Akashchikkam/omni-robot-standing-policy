// Raw BGRA frames on stdin -> H.264 mp4, with macOS's own encoder (nothing to install). Used by scripts/make_videos.py.
// enc out.mp4 width height fps [bits per second]
import AVFoundation
import Foundation
let a = CommandLine.arguments, W = Int(a[2])!, H = Int(a[3])!, fps = Int32(a[4])!, rate = a.count > 5 ? Int(a[5])! : 6_000_000
let url = URL(fileURLWithPath: a[1]); try? FileManager.default.removeItem(at: url)
let w = try! AVAssetWriter(outputURL: url, fileType: .mp4)
w.shouldOptimizeForNetworkUse = true
let s: [String: Any] = [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: W, AVVideoHeightKey: H,
  AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: rate, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel]]
let inp = AVAssetWriterInput(mediaType: .video, outputSettings: s); inp.expectsMediaDataInRealTime = false
let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: inp, sourcePixelBufferAttributes: [
  kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: W, kCVPixelBufferHeightKey as String: H])
w.add(inp); w.startWriting(); w.startSession(atSourceTime: .zero)
let n = W * H * 4; var i: Int64 = 0
while true {
  var d = Data(capacity: n)
  while d.count < n { let c = FileHandle.standardInput.readData(ofLength: n - d.count); if c.isEmpty { break }; d.append(c) }
  if d.count < n { break }
  while !inp.isReadyForMoreMediaData { usleep(1000) }
  var pb: CVPixelBuffer?; CVPixelBufferPoolCreatePixelBuffer(nil, ad.pixelBufferPool!, &pb)
  CVPixelBufferLockBaseAddress(pb!, [])
  let dst = CVPixelBufferGetBaseAddress(pb!)!, bpr = CVPixelBufferGetBytesPerRow(pb!)
  d.withUnsafeBytes { p in for y in 0..<H { memcpy(dst + y * bpr, p.baseAddress! + y * W * 4, W * 4) } }
  CVPixelBufferUnlockBaseAddress(pb!, [])
  if !ad.append(pb!, withPresentationTime: CMTime(value: i, timescale: fps)) { print("append failed", w.error as Any); exit(1) }
  i += 1
}
inp.markAsFinished(); let g = DispatchSemaphore(value: 0); w.finishWriting { g.signal() }; g.wait()
print("\(a[1]): \(i) frames, status \(w.status.rawValue)")
