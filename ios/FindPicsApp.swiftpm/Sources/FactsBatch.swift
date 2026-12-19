import CoreImage
import FindPicsCore
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

/// BATCHED WRITER DECODE (12-19). The night pass spends ~0.5 s of each ~1 s photo decoding ~47 tokens one photo at a time;
/// a decode step for 1 photo and for 8 photos both stream the same 1.8 GB of weights, so on the Mac (mlx-vlm,
/// data/private/batchtest/REPORT.md) 8 photos per call cost 4.0x less decode per photo and 2.11x less overall. mlx-swift-lm
/// has no batched VLM generation, so this is the missing piece, built as a wrapper rather than a fork:
///
///   1. PREFILL EACH PHOTO ALONE, exactly as the one-photo path does (vision encoder + prompt through the model with
///      its own KV cache). The package's own batched prefill is NOT used: Qwen3VL's deepstack step indexes the
///      flattened batch positions along the sequence axis, which is only right for one row (and chunked prefill across
///      rows broke independence at B=16 in the Mac test). Per-photo prefill is also what keeps a photo independent of its
///      batch-mates.
///   2. STACK the per-photo KV caches (all KVCacheSimple, same length because the images have the same size) into one
///      batched cache, and stack the M-RoPE position deltas the same way ([B, 1]).
///   3. DECODE the B rows together: greedy, the repetition penalty (1.05 over the prompt + generated tokens, the
///      same set the package's RepetitionContext holds), the same stop tokens, the same FactsLine.shouldStop rule.
///      Rows that finish early keep riding along (their extra tokens are ignored) until every row is done.
///
/// Photos of different shapes cannot share a batch (different image-token counts), so `generate` groups by prepared
/// shape and runs a group of one as B=1 through the same loop.
enum FactsBatch {
    /// Batch sizes the last `generate` actually ran (for the #factsbatch log).
    nonisolated(unsafe) static var batchSizes: [Int] = []
    /// Seconds spent in per-photo prefill, summed over runs (profiling for #factsbatch / the Mac harness).
    nonisolated(unsafe) static var prefillSecs = 0.0

    /// Same key Qwen3VL stores its M-RoPE delta under (private to the package; the id string is its contract).
    static let ropeDeltasKey = LMOutput.Key<MLXArray>("qwen35vl.ropeDeltas")

    /// The raw written text for each image (FactsLine.applyRepeatStop is the caller's), same order as `images`.
    /// `maxBatch` rows at most per decode; 1 = the unbatched schedule through this same loop.
    static func generate(ctx: ModelContext, images: [CIImage], prompt: String, maxTokens: Int,
                         maxBatch: Int, side: Double = 448) async throws -> [(text: String, tokens: Int)] {
        var inputs: [LMInput] = []
        for img in images {
            var input = UserInput(chat: [.user(prompt, images: [.ciImage(img)])],
                                  additionalContext: ["enable_thinking": false])
            input.processing.resize = CGSize(width: side, height: side)
            inputs.append(try await ctx.processor.prepare(input: input))
        }
        // group by what must match to stack: prompt length and image grid
        var groups: [String: [Int]] = [:], order: [String] = []
        for (i, lm) in inputs.enumerated() {
            let grid = (lm.image?.frames ?? []).map { "\($0.t)x\($0.h)x\($0.w)" }.joined(separator: ",")
            let key = "\(lm.text.tokens.dim(-1))|\(grid)"
            if groups[key] == nil { order.append(key) }
            groups[key, default: []].append(i)
        }
        var out = [(text: String, tokens: Int)](repeating: ("", 0), count: images.count)
        batchSizes = []
        for key in order {
            let idx = groups[key]!
            var s = 0
            while s < idx.count {
                let chunk = Array(idx[s ..< min(idx.count, s + max(1, maxBatch))])
                let texts = try runChunk(ctx: ctx, inputs: chunk.map { inputs[$0] }, maxTokens: maxTokens)
                batchSizes.append(chunk.count)
                for (j, i) in chunk.enumerated() { out[i] = texts[j] }
                s += chunk.count
            }
        }
        return out
    }

    private static func runChunk(ctx: ModelContext, inputs: [LMInput], maxTokens: Int) throws -> [(text: String, tokens: Int)] {
        let B = inputs.count
        let tP0 = Date()
        let penalty: Float = 1.05
        // 1. per-photo prefill
        var caches: [[KVCache]] = [], firsts: [MLXArray] = [], deltas: [MLXArray] = [], prompts: [[Int]] = []
        for lm in inputs {
            let cache = try ctx.model.newCache(parameters: nil)
            guard case .logits(let o) = try ctx.model.prepare(lm, cache: cache, state: nil, prefill: .init())
            else { throw NSError(domain: "FactsBatch", code: 1) }
            let last = o.logits[0, -1]
            eval([last] + cache.flatMap { $0.state })
            caches.append(cache); firsts.append(last)
            deltas.append((o.state?[ropeDeltasKey] ?? MLXArray.zeros([1], dtype: .int32)).reshaped([1]))
            prompts.append(lm.text.tokens.asType(.int32).flattened().asArray(Int32.self).map { Int($0) })
        }
        prefillSecs += Date().timeIntervalSince(tP0)
        // 2. stack the caches and the rope deltas
        let cache: [KVCache]
        if B == 1 {
            cache = caches[0]
        } else {
            var stacked = try ctx.model.newCache(parameters: nil)
            for l in 0 ..< stacked.count {
                guard type(of: stacked[l]) == KVCacheSimple.self else { throw NSError(domain: "FactsBatch", code: 2) }
                let ks = caches.map { $0[l].state[0] }, vs = caches.map { $0[l].state[1] }
                stacked[l].state = [concatenated(ks, axis: 0), concatenated(vs, axis: 0)]
            }
            cache = stacked
        }
        var state = LMOutput.State()
        state[ropeDeltasKey] = concatenated(deltas, axis: 0).reshaped([B, 1])
        caches.removeAll(keepingCapacity: false)

        // 3. batched greedy decode with the repetition penalty
        let logits = MLX.stacked(firsts, axis: 0)                      // [B, V]
        let V = logits.dim(-1)
        var seenHost = [Bool](repeating: false, count: B * V)
        for (b, p) in prompts.enumerated() { for t in p where t >= 0 && t < V { seenHost[b * V + t] = true } }
        var seen = MLXArray(seenHost, [B, V])
        let vocabIdx = MLXArray(0 ..< V).asType(.int32)[.newAxis, 0...]
        func pick(_ l: MLXArray) -> MLXArray {
            let pen = MLX.where(l .< 0, l * penalty, l / penalty)
            let y = argMax(MLX.where(seen, pen, l), axis: -1)           // [B]
            seen = seen .|| (vocabIdx .== y.asType(.int32)[0..., .newAxis])
            return y
        }
        var stop = ctx.configuration.eosTokenIds
        if let e = ctx.tokenizer.eosTokenId { stop.insert(e) }
        for t in ctx.configuration.extraEOSTokens { if let id = ctx.tokenizer.convertTokenToId(t) { stop.insert(id) } }
        let unk = ctx.tokenizer.unknownTokenId

        var y = pick(logits)
        asyncEval(y)
        var texts = [String](repeating: "", count: B), counts = [Int](repeating: 0, count: B), done = [Bool](repeating: false, count: B)
        var detok = (0 ..< B).map { _ in NaiveStreamingDetokenizer(tokenizer: ctx.tokenizer) }
        var step = 0
        while true {
            var next: MLXArray? = nil
            if step + 1 < maxTokens {                                    // launch step t+1 before reading step t
                let r = ctx.model(LMInput.Text(tokens: y[0..., .newAxis]), cache: cache, state: state)
                state = r.state ?? state
                next = pick(r.logits[0..., -1, 0...])
                asyncEval([next!] + cache.flatMap { $0.state })
            }
            let ids = y.asArray(UInt32.self)
            for b in 0 ..< B where !done[b] {
                let t = Int(ids[b])
                if t == unk || stop.contains(t) { done[b] = true; continue }
                detok[b].append(token: t); counts[b] += 1
                if let piece = detok[b].next() {
                    texts[b] += piece
                    // same early stop as Judge.generate: stop as soon as the line starts to loop
                    if FactsLine.shouldStop(texts[b]) { done[b] = true }
                }
            }
            step += 1
            guard let n = next, !done.allSatisfy({ $0 }) else { break }
            y = n
            if step % 256 == 0 { MLX.Memory.clearCache() }
        }
        return (0 ..< B).map { (texts[$0], counts[$0]) }
    }
}
