import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

// MARK: - Audio input for the base Gemma 4 (`gemma4`) VLM
//
// E2B and E4B checkpoints carry an audio tower (`audio_config`, `audio_tower`,
// `embed_audio`). The processor turns each clip into log-mel frames and expands its
// placeholder to BOA + soft tokens + EOA; the model runs the tower on each clip's real
// frames and scatters the soft tokens onto the `<audio>` positions.

struct Gemma4AudioInputTests {

    private static let processorJSON = """
        {
          "processor_class": "Gemma4Processor",
          "audio_token_id": 258881,
          "boa_token_id": 256000,
          "eoa_token_id": 258883,
          "feature_extractor": {
            "feature_extractor_type": "Gemma4AudioFeatureExtractor",
            "sampling_rate": 16000,
            "feature_size": 128,
            "frame_length": 400,
            "hop_length": 200,
            "fft_length": 1024,
            "input_scale_factor": 1.0,
            "mel_floor": 0.001
          }
        }
        """

    @Test("Audio keys decode into a feature extractor")
    func decodesProcessorAudioKeys() throws {
        let config = try JSONDecoder().decode(
            Gemma4ProcessorConfiguration.self, from: Data(Self.processorJSON.utf8))
        #expect(config.audioTokenId == 258_881)
        #expect(config.boaTokenId == 256_000)
        #expect(config.eoaTokenId == 258_883)
        let extractor = try #require(config.audioFeatures)
        #expect(extractor.sampleRate == 16_000)
        #expect(extractor.featureSize == 128)
        #expect(extractor.frameLength == 400)
        #expect(extractor.hopLength == 200)
        #expect(extractor.fftLength == 1024)
    }

    @Test("Encode and decode keep the audio keys and the feature extractor")
    func processorConfigRoundTrip() throws {
        let config = try JSONDecoder().decode(
            Gemma4ProcessorConfiguration.self, from: Data(Self.processorJSON.utf8))
        let again = try JSONDecoder().decode(
            Gemma4ProcessorConfiguration.self, from: JSONEncoder().encode(config))
        #expect(again.audioTokenId == config.audioTokenId)
        #expect(again.boaTokenId == config.boaTokenId)
        #expect(again.eoaTokenId == config.eoaTokenId)
        let extractor = try #require(again.audioFeatures)
        #expect(extractor.sampleRate == 16_000)
        #expect(extractor.frameLength == 400)
        #expect(extractor.hopLength == 200)
        #expect(extractor.fftLength == 1024)
    }

    @Test("A config without feature_extractor has no audio features")
    func imageOnlyProcessorConfig() throws {
        let config = try JSONDecoder().decode(
            Gemma4ProcessorConfiguration.self,
            from: Data(#"{"processor_class": "Gemma4Processor"}"#.utf8))
        #expect(config.audioFeatures == nil)
        let again = try JSONDecoder().decode(
            Gemma4ProcessorConfiguration.self, from: JSONEncoder().encode(config))
        #expect(again.audioFeatures == nil)
    }

    @Test("One second of audio is 99 frames and 25 soft tokens")
    func extractsFeatures() throws {
        let extractor = Gemma4AudioFeatureExtractor()
        let samples = (0 ..< 16_000).map { Float(sin(2 * Double.pi * 440 * Double($0) / 16_000)) }
        let (features, mask) = try extractor(samples)
        let frameMask = mask.reshaped(-1).asArray(Bool.self)
        #expect(features.shape == [1, frameMask.count, 128])
        // A frame needs 321 samples, 160 of them behind the first: 99 fit in a second.
        #expect(frameMask.filter { $0 }.count == 99)
        // Real frames come first: the model reads them as a prefix.
        #expect(frameMask.prefix(99).allSatisfy { $0 })
        #expect(Gemma4AudioFeatureExtractor.softTokenCount(frameMask: frameMask) == 25)
    }

    /// The processor counts soft tokens from the frame mask before the model runs. The
    /// tower must produce exactly that many for every clip length, or `prepare` throws.
    @Test(
        "The tower makes as many soft tokens as the processor counts",
        arguments: [1, 2, 3, 4, 5, 8, 13, 37, 40, 101])
    func towerMatchesSoftTokenCount(frames: Int) throws {
        let model = Gemma4(try Self.makeTinyConfig())
        eval(model)

        // Padded past the real frames, as a batch with a longer clip would be.
        let padded = frames + 3
        let features = MLXRandom.normal([1, padded, Self.melBins])
        let frameMask = (0 ..< padded).map { $0 < frames }
        let softTokens = Gemma4AudioFeatureExtractor.softTokenCount(frameMask: frameMask)

        let logits = try Self.lastLogits(
            model, softTokens: [softTokens],
            audio: LMInput.ProcessedAudio(
                features: features, mask: MLXArray(frameMask, [1, padded])))
        #expect(logits.shape == [1, 1, 200])
    }

    @Test("Two clips of different lengths scatter in order")
    func scattersTwoClips() throws {
        let model = Gemma4(try Self.makeTinyConfig())
        eval(model)

        let lengths = [9, 20]
        let longest = 20
        let features = MLXRandom.normal([2, longest, Self.melBins])
        let masks = lengths.map { length in (0 ..< longest).map { $0 < length } }
        let softTokens = masks.map { Gemma4AudioFeatureExtractor.softTokenCount(frameMask: $0) }

        let logits = try Self.lastLogits(
            model, softTokens: softTokens,
            audio: LMInput.ProcessedAudio(
                features: features, mask: MLXArray(masks.flatMap { $0 }, [2, longest])))
        #expect(logits.shape == [1, 1, 200])
    }

    @Test("Frames the mask drops anywhere are left out")
    func readsANonPrefixMask() throws {
        let model = Gemma4(try Self.makeTinyConfig())
        eval(model)
        let frameMask = [false, true, true, true, true, true, true, true]
        let softTokens = Gemma4AudioFeatureExtractor.softTokenCount(frameMask: frameMask)
        #expect(softTokens == 2)
        let logits = try Self.lastLogits(
            model, softTokens: [softTokens],
            audio: LMInput.ProcessedAudio(
                features: MLXRandom.normal([1, 8, Self.melBins]),
                mask: MLXArray(frameMask, [1, 8])))
        #expect(logits.shape == [1, 1, 200])
    }

    @Test("A checkpoint without an audio encoder refuses audio")
    func refusesAudioWithoutTower() throws {
        let model = Gemma4(try Self.makeTinyConfig(audio: false))
        eval(model)
        let tokens = MLXArray([5, 6, 7].map { Int32($0) }).expandedDimensions(axis: 0)
        let input = LMInput(
            text: .init(tokens: tokens),
            audio: LMInput.ProcessedAudio(features: MLXRandom.normal([1, 8, Self.melBins])))
        #expect(throws: (any Error).self) {
            _ = try model.prepare(
                input, cache: try model.newCache(parameters: nil), state: nil,
                prefill: .init(stepSize: 1024))
        }
    }

    @Test("A prompt with the wrong number of audio tokens is refused")
    func refusesTokenCountMismatch() throws {
        let model = Gemma4(try Self.makeTinyConfig())
        eval(model)
        let features = MLXRandom.normal([1, 16, Self.melBins])
        #expect(throws: (any Error).self) {
            _ = try Self.lastLogits(
                model, softTokens: [3], audio: LMInput.ProcessedAudio(features: features))
        }
    }

    @Test("Channels-first audio convolutions load in MLX's layout")
    func sanitizesConvolutionLayouts() throws {
        let model = Gemma4(try Self.makeTinyConfig())
        eval(model)

        var weights: [String: MLXArray] = [:]
        var expected: [String: [Int]] = [:]
        for (key, value) in model.parameters().flattened() where key.hasPrefix("audio_tower.") {
            expected[key] = value.shape
            if key.hasSuffix("conv.weight"), value.ndim == 4 {
                weights["model.\(key)"] = value.transposed(0, 3, 1, 2)
            } else if key.hasSuffix("depthwise_conv1d.weight") {
                weights["model.\(key)"] = value.transposed(0, 2, 1)
            } else {
                weights["model.\(key)"] = value
            }
        }
        #expect(expected.keys.contains { $0.hasSuffix("layer0.conv.weight") })
        #expect(expected.keys.contains { $0.hasSuffix("depthwise_conv1d.weight") })

        let sanitized = model.sanitize(weights: weights)
        for (key, shape) in expected {
            #expect(sanitized[key]?.shape == shape, "\(key)")
        }
        // Already in MLX's layout: left alone.
        let again = model.sanitize(weights: sanitized)
        for (key, shape) in expected {
            #expect(again[key]?.shape == shape, "\(key)")
        }
    }

    @Test("A checkpoint without audio_config drops the audio tensors")
    func dropsAudioWithoutTower() throws {
        let model = Gemma4(try Self.makeTinyConfig(audio: false))
        let sanitized = model.sanitize(weights: [
            "model.audio_tower.output_proj.weight": MLXArray.zeros([2, 2]),
            "model.embed_audio.embedding_projection.weight": MLXArray.zeros([2, 2]),
        ])
        #expect(sanitized.isEmpty)
    }

    // MARK: - Helpers

    private static let melBins = 8
    private static let audioTokenId = 102

    /// Runs `prepare` on a prompt holding one run of audio tokens per clip.
    private static func lastLogits(
        _ model: Gemma4, softTokens: [Int], audio: LMInput.ProcessedAudio
    ) throws -> MLXArray {
        var tokens: [Int32] = [5, 6]
        for count in softTokens {
            tokens += Array(repeating: Int32(audioTokenId), count: count)
            tokens += [7]
        }
        let input = LMInput(
            text: .init(tokens: MLXArray(tokens).expandedDimensions(axis: 0)), audio: audio)
        let result = try model.prepare(
            input, cache: try model.newCache(parameters: nil), state: nil,
            prefill: .init(stepSize: 1024))
        guard case .logits(let out) = result else {
            Issue.record("Expected .logits from Gemma4.prepare")
            return MLXArray(0)
        }
        eval(out.logits)
        return out.logits
    }

    /// Tiny `gemma4` config. The audio tower's first convolution has as many channels as
    /// there are mel bins, as in the reference (128 and 128).
    private static func makeTinyConfig(audio: Bool = true) throws -> Gemma4Configuration {
        let audioConfig = """
            "audio_token_id": \(audioTokenId),
            "audio_config": {
              "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2,
              "output_proj_dims": 12, "subsampling_conv_channels": [\(melBins), 4],
              "conv_kernel_size": 5, "attention_chunk_size": 4, "attention_context_left": 5,
              "attention_context_right": 0
            },
            """
        let json = """
            {
              "model_type": "gemma4",
              "image_token_id": 100,
              \(audio ? audioConfig : "")
              "text_config": {
                "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 64,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                "global_head_dim": 32, "vocab_size": 200, "vocab_size_per_layer_input": 200,
                "num_kv_shared_layers": 0, "hidden_size_per_layer_input": 8,
                "sliding_window": 16, "sliding_window_pattern": 2, "max_position_embeddings": 512
              },
              "vision_config": {
                "num_hidden_layers": 1, "hidden_size": 16, "intermediate_size": 32,
                "num_attention_heads": 2, "head_dim": 8, "patch_size": 4,
                "default_output_length": 4, "pooling_kernel_size": 1, "position_embedding_size": 8
              }
            }
            """
        return try JSONDecoder().decode(Gemma4Configuration.self, from: Data(json.utf8))
    }
}
