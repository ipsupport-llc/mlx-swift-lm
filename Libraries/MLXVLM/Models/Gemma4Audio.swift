import Foundation
import MLX

/// Log-mel features as transformers' `Gemma4AudioFeatureExtractor` computes
/// them. The defaults are the E2B and E4B settings: 16 kHz mono, 320-sample Hann
/// frames every 160, |rfft 512|, 128 HTK mel bins over 0–8 kHz, log(mel + floor).
/// Computed on the CPU in float32.
public struct Gemma4AudioFeatureExtractor: Sendable {
    public let sampleRate: Int
    public let featureSize: Int
    public let frameLength: Int
    public let hopLength: Int
    public let fftLength: Int
    public let minFrequency: Double
    public let maxFrequency: Double
    public let melFloor: Float
    public let padToMultipleOf: Int
    public let inputScaleFactor: Float
    public let preemphasis: Float
    public let preemphasisHTKFlavor: Bool
    public let perBinMean: [Float]?
    public let perBinStddev: [Float]?
    /// Longest clip in samples (transformers' default `max_length`, 30 s).
    public let maxSamples: Int

    /// - Parameters:
    ///   - frameLength: Samples in a frame.
    ///   - hopLength: Samples between frames.
    ///   - fftLength: Transform size; the next power of two at or above the frame when `nil`.
    public init(
        sampleRate: Int = 16_000, featureSize: Int = 128, frameLength: Int = 320,
        hopLength: Int = 160, fftLength: Int? = nil, minFrequency: Double = 0,
        maxFrequency: Double = 8000, melFloor: Float = 1e-3, padToMultipleOf: Int = 128,
        inputScaleFactor: Float = 1, preemphasis: Float = 0, preemphasisHTKFlavor: Bool = true,
        perBinMean: [Float]? = nil, perBinStddev: [Float]? = nil, maxSamples: Int = 480_000
    ) {
        self.inputScaleFactor = inputScaleFactor
        self.preemphasis = preemphasis
        self.preemphasisHTKFlavor = preemphasisHTKFlavor
        self.perBinMean = perBinMean
        self.perBinStddev = perBinStddev
        self.maxSamples = maxSamples
        self.sampleRate = sampleRate
        self.featureSize = featureSize
        self.frameLength = frameLength
        self.hopLength = hopLength
        var fft = 1
        while fft < frameLength { fft *= 2 }
        self.fftLength = fftLength ?? fft
        self.minFrequency = minFrequency
        self.maxFrequency = maxFrequency
        self.melFloor = melFloor
        self.padToMultipleOf = padToMultipleOf
    }

    /// `[bins, mels]` triangular HTK filters, no normalization.
    func melFilters() -> [Float] {
        let bins = fftLength / 2 + 1
        func hzToMel(_ f: Double) -> Double { 2595 * log10(1 + f / 700) }
        func melToHz(_ m: Double) -> Double { 700 * (pow(10, m / 2595) - 1) }
        let mMin = hzToMel(minFrequency)
        let mMax = hzToMel(maxFrequency)
        let edges = (0 ..< featureSize + 2).map {
            melToHz(mMin + (mMax - mMin) * Double($0) / Double(featureSize + 1))
        }
        var out = [Float](repeating: 0, count: bins * featureSize)
        for i in 0 ..< bins {
            let f = Double(sampleRate) / 2 * Double(i) / Double(bins - 1)
            for j in 0 ..< featureSize {
                let down = (f - edges[j]) / (edges[j + 1] - edges[j])
                let up = (edges[j + 2] - f) / (edges[j + 2] - edges[j + 1])
                out[i * featureSize + j] = Float(max(0, min(down, up)))
            }
        }
        return out
    }

    public enum ExtractionError: LocalizedError {
        case tooLong(seconds: Double, limit: Double)
        case tooShort
        public var errorDescription: String? {
            switch self {
            case .tooLong(let s, let l):
                String(format: "The audio clip is %.1f s; at most %.0f s is supported.", s, l)
            case .tooShort: "The audio clip is too short."
            }
        }
    }

    /// `samples`: 16 kHz mono. Returns features `[1, T, featureSize]` (zero
    /// where masked) and the frame mask `[1, T]`. Clips over `maxSamples` are
    /// refused, not cut (a cut clip would be answered as if whole).
    public func callAsFunction(_ samples: [Float]) throws -> (features: MLXArray, mask: MLXArray) {
        guard samples.count <= maxSamples else {
            throw ExtractionError.tooLong(
                seconds: Double(samples.count) / Double(sampleRate),
                limit: Double(maxSamples) / Double(sampleRate))
        }
        let multiple = padToMultipleOf
        let paddedCount = ((samples.count + multiple - 1) / multiple) * multiple
        let padLeft = frameLength / 2
        var wave = [Float](repeating: 0, count: padLeft + paddedCount)
        var valid = [Bool](repeating: false, count: padLeft + paddedCount)
        for (i, s) in samples.enumerated() {
            wave[padLeft + i] = s * inputScaleFactor
            valid[padLeft + i] = true
        }
        let unfold = frameLength + 1
        let frameCount = wave.count < unfold ? 0 : (wave.count - unfold) / hopLength + 1
        guard frameCount > 0 else { throw ExtractionError.tooShort }
        let bins = fftLength / 2 + 1

        // Each frame reads frameLength + 1 samples (preemphasis needs the
        // extra one); periodic Hann window; then a real DFT as two matmuls.
        let window = (0 ..< frameLength).map {
            Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(frameLength)))
        }
        let p = preemphasis
        var frames = [Float](repeating: 0, count: frameCount * frameLength)
        for t in 0 ..< frameCount {
            let x = wave[(t * hopLength) ..< (t * hopLength + unfold)].map { $0 }
            for n in 0 ..< frameLength {
                let v: Float
                if p <= 0 {
                    v = x[n]
                } else if preemphasisHTKFlavor {
                    v = n == 0 ? x[0] * (1 - p) : x[n] - p * x[n - 1]
                } else {
                    v = x[n + 1] - p * x[n]
                }
                frames[t * frameLength + n] = v * window[n]
            }
        }
        var cosM = [Float](repeating: 0, count: frameLength * bins)
        var sinM = [Float](repeating: 0, count: frameLength * bins)
        for n in 0 ..< frameLength {
            for k in 0 ..< bins {
                let a = 2 * Double.pi * Double(n * k % fftLength) / Double(fftLength)
                cosM[n * bins + k] = Float(cos(a))
                sinM[n * bins + k] = Float(-sin(a))
            }
        }
        var frameMask = [Bool](repeating: false, count: frameCount)
        for t in 0 ..< frameCount { frameMask[t] = valid[t * hopLength + unfold - 1] }

        return Stream.withNewDefaultStream(device: .cpu) {
            let f = MLXArray(frames, [frameCount, frameLength])
            let re = matmul(f, MLXArray(cosM, [frameLength, bins]))
            let im = matmul(f, MLXArray(sinM, [frameLength, bins]))
            let magnitude = sqrt(re * re + im * im)
            let mel = matmul(magnitude, MLXArray(melFilters(), [bins, featureSize]))
            let maskArray = MLXArray(frameMask.map { $0 ? Float(1) : 0 }, [frameCount, 1])
            var logMel = log(mel + melFloor)
            if let perBinMean { logMel = logMel - MLXArray(perBinMean, [1, featureSize]) }
            if let perBinStddev { logMel = logMel / MLXArray(perBinStddev, [1, featureSize]) }
            logMel = logMel * maskArray
            let features = expandedDimensions(logMel, axis: 0)
            let mask = MLXArray(frameMask, [1, frameCount])
            eval(features, mask)
            return (features, mask)
        }
    }

    /// Soft tokens the encoder makes from the frames `frameMask` keeps: two stride-2
    /// subsamplings of those frames, each rounding up.
    public static func softTokenCount(frameMask: [Bool]) -> Int {
        let frames = frameMask.filter { $0 }.count
        return ((frames + 1) / 2 + 1) / 2
    }
}
