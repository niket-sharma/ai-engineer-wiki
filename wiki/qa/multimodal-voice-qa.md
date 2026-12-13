---
title: "Vision, Speech & Multimodal Q&A"
tags: [qa, multimodal, vision, speech, reasoning]
related: ["[[transformer-architecture]]", "[[embedding-models]]", "[[attention-mechanism]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
last_updated: 2026-12-13
---

# Vision, Speech & Multimodal Q&A

> Imported from `raw/guide/ai-engineering-interview-revision-guide.md` (Section 20.8). For collapsible flashcards, see [[practice-08-multimodal-voice]].

---

## L1 — Foundations & Recall

### Q3. What is an image embedding?

**A:** An image encoder (CNN or ViT) maps an image to a vector capturing its semantic content. With contrastive training on image–text pairs (CLIP), the vectors align with text embeddings so similar concepts are close across modalities. Used for image search, deduplication, classification and as VLM inputs.

---

### Q5. What are the main architecture patterns for multimodal models?

**A:** (1) Dual encoders with contrastive alignment (CLIP, SigLIP) for retrieval. (2) Encoder + projector + LLM (LLaVA-style) for understanding. (3) Cross-attention fusion (Flamingo: LLM layers cross-attend to visual features). (4) Query-based resamplers (BLIP-2 Q-Former). (5) Native early-fusion models that tokenize all modalities into one transformer (Chameleon, GPT-4o-style). (6) Diffusion models conditioned on text for generation.

---

### Q12. What is speculative (pre-emptive) generation in a voice agent?

**A:** Starting LLM generation on the partial or interim transcript before the user is confirmed finished. If the final transcript matches (or nearly matches), the response is ready immediately; if the user keeps talking, the speculative output is discarded. It trades extra compute for lower perceived latency.

---

### Q18. What is SSML, and what can you control with it?

**A:** Speech Synthesis Markup Language: XML tags that control TTS output, such as `<break time="300ms"/>` for pauses, `<say-as interpret-as="telephone">` or "date" for formatting, `<phoneme>` for pronunciation, `<prosody rate pitch volume>` for delivery, and `<emphasis>`. Generate it from LLM output (or have the LLM emit it) where the TTS engine supports it.

---

### Q39. What is visual question answering?

**A:** Answering natural-language questions about an image ("How many people are wearing hats?"). It requires combining visual perception with language understanding and reasoning. Modern VLMs handle it in general form; benchmarks include VQAv2, GQA, TextVQA, and document variants like DocVQA.

---

---

## L2 — Applied & Mechanism

### Q1. How do multimodal models handle different kinds of input?

**A:** Models that understand or generate several modalities (text, images, audio, video). Each modality is turned into embeddings by a modality-specific encoder (ViT for images, audio encoders for speech), projected into a shared space or the LLM's token space, and processed jointly by a transformer. Native multimodal models tokenize all modalities and train jointly from the start. (see [[guide-14-reasoning-multimodal#sec-14-2]])

---

### Q2. How does a vision-language model see an image?

**A:** The image is resized and split into patches; a vision encoder (ViT, often CLIP/SigLIP-pretrained) produces patch embeddings; a projector (MLP or a resampler like Q-Former/Perceiver) maps them into the LLM's embedding space as "image tokens"; the LLM attends to them alongside text. High-resolution images are tiled into crops, which multiplies token count.

---

### Q4. How was CLIP trained, and why is it everywhere?

**A:** CLIP trains an image encoder and a text encoder jointly on ~400M image–caption pairs with a contrastive loss: in each batch, matching pairs should have high cosine similarity and mismatched pairs low. Result: a shared embedding space enabling zero-shot classification (compare an image with text prompts like "a photo of a dog"), text–image search, and vision encoders and text conditioning for VLMs and diffusion models.

---

### Q6. How do diffusion models generate images?

**A:** Training: add Gaussian noise to images over many steps and train a network to predict the noise (or velocity) at each step, conditioned on text embeddings. Generation: start from pure noise and iteratively denoise into an image. Latent diffusion (Stable Diffusion) works in a compressed VAE latent space for efficiency; classifier-free guidance strengthens prompt adherence; newer models (SD3, Flux) use diffusion transformers and flow matching (rectified flow).

---

### Q7. How do modern text-to-speech systems work?

**A:** Converting text to natural speech. Older pipelines: text → acoustic model (Tacotron, FastSpeech) → mel spectrogram → vocoder (WaveNet, HiFi-GAN). Modern: end-to-end models (VITS), and LLM-style models that generate neural audio codec tokens (VALL-E, many commercial TTS systems) with zero-shot voice cloning from short samples, plus streaming TTS for low-latency agents.

---

### Q8. How does Whisper transcribe speech?

**A:** Whisper is an encoder–decoder transformer. Audio is resampled to 16 kHz, converted to 30-second log-mel spectrogram windows, encoded, and the decoder autoregressively generates text tokens, with special tokens for language, task (transcribe or translate) and timestamps. Trained on ~680k hours of weakly supervised multilingual data, which makes it robust to accents and noise.

---

### Q9. Break down the latency budget of a real-time voice agent.

**A:** Target ~500–1000 ms from user stops speaking to first audio. Typical budget: end-of-turn detection 200–500 ms (VAD silence threshold or semantic turn detection; often the largest), streaming ASR finalization 100–300 ms, LLM time to first token 200–500 ms, TTS time to first audio 100–300 ms, network and audio buffering 50–200 ms. Biggest levers: smarter turn detection, faster LLM TTFT (smaller model, prompt caching, co-location), streaming everything, and starting TTS on the first sentence.

---

### Q10. How does a voice agent know the user has finished talking?

**A:** Deciding when the user has finished their turn so the agent can respond, without cutting them off or waiting too long. Methods: VAD with a silence threshold (simple, but pauses cause interruptions), semantic end-of-turn models that look at the transcript ("I want to book a flight to…" is incomplete), prosody cues, and combinations with adaptive thresholds.

---

### Q11. Why does sending text to TTS sentence by sentence reduce latency?

**A:** Instead of waiting for the full LLM response, the system splits the streaming text at sentence (or clause) boundaries and sends each chunk to TTS as soon as it completes. The user hears the first sentence while the rest is still being generated, cutting time-to-first-audio to roughly LLM TTFT plus first-sentence generation plus TTS startup.

---

### Q13. How do filler phrases hide tool latency?

**A:** Short utterances spoken while a slow operation runs ("Let me check that for you…", "One moment while I look up your order"). They keep the conversation natural during tool calls, telling the user the agent is working instead of leaving dead air.

---

### Q14. How should a voice agent handle a tool call that takes a long time?

**A:** Speak a filler or progress message immediately; run the tool asynchronously; set timeouts with fallback responses; give periodic updates if it runs long; keep listening so the user can interrupt or add info; for very long tasks, offer a callback or follow-up message; and optimize or prefetch likely tool calls.

---

### Q15. How does a voice agent's system prompt differ from a text chatbot's?

**A:** Output is heard, not read: short sentences, no Markdown, bullets, tables, URLs or emojis; spell out numbers, dates and abbreviations as spoken; one question at a time; confirm critical details by reading them back; conversational tone; handle interruptions and unclear ASR gracefully ("Sorry, did you say fifteen or fifty?"); and keep responses brief to reduce latency and listener fatigue.

---

### Q16. How does tool calling work inside a voice conversation?

**A:** Same as text: the LLM receives tool schemas and emits structured calls; the harness executes them and returns results. Voice-specific: play filler speech during execution, keep tool calls fast or async, confirm actions verbally before irreversible steps, and convert results into speakable responses. Realtime speech APIs support tool calls within the audio session.

---

### Q17. How do you capture dates, phone numbers and addresses accurately by voice?

**A:** Ask for one item at a time; use ASR hints and constrained grammars for digits and formats; normalize with code (date parsers, phone validation, address verification APIs); read values back for confirmation ("That's 5-5-5, 0-1-2-3, correct?"); allow DTMF keypad entry for numbers on phone calls; and re-prompt on validation failure.

---

### Q19. How do you get TTS to say names, brands and acronyms correctly?

**A:** Pronunciation dictionaries or lexicons (word → phonemes); SSML `<phoneme>` tags (IPA) or `<sub alias="...">`; text normalization before TTS (spell acronyms with spaces, "S Q L" vs "sequel"); respelling hints; and testing a list of critical terms with the chosen voice.

---

### Q20. How do you improve speech recognition on domain vocabulary?

**A:** Keyword boosting or phrase hints (custom vocabulary) supported by most ASR APIs; contextual biasing with the expected entity list for the conversation (e.g. the customer's medications); fine-tuning the ASR model on domain audio; post-processing with fuzzy matching against known entity lists; and LLM-based transcript correction using context.

---

### Q21. How do you make a voice agent robust to accents and noise?

**A:** Choose ASR models trained on diverse accents and evaluate word error rate per accent; noise suppression and echo cancellation on the client; robust VAD; fine-tuning on representative audio; confirmation strategies for low-confidence transcripts; letting the LLM tolerate ASR errors; and fallback to DTMF or human handoff.

---

### Q22. How do you handle callers who switch languages mid-call?

**A:** Use multilingual ASR with automatic language identification per utterance (or code-switching-capable models); pass the detected language to the LLM and instruct it to respond in the user's current language; use a multilingual TTS voice or switch voices; and test code-switched speech explicitly.

---

### Q23. How can a voice agent detect emotion and adjust its tone?

**A:** Combine acoustic emotion recognition (pitch, energy, speaking rate) with text sentiment on the transcript; pass emotion signals to the LLM to adapt wording (apologize, slow down, simplify); use expressive TTS with style or emotion control (or SSML prosody); and escalate to humans on sustained frustration.

---

### Q24. How should a voice agent cope with transcription errors?

**A:** Use ASR confidence scores: confirm or re-ask for low-confidence critical values; let the LLM infer intent from noisy transcripts with context; constrain expected answers where possible; give n-best hypotheses to the LLM; design graceful clarification prompts; and track word error rate and misunderstanding rate by intent.

---

### Q25. How do you support barge-in, where the user interrupts the agent?

**A:** Keep listening while speaking (with echo cancellation so the agent doesn't hear itself); when VAD detects real user speech, stop TTS playback immediately, cancel or pause LLM generation and pending audio, record how much of the response was actually spoken (so context reflects what the user heard), and process the new utterance. Tune to ignore backchannels ("uh-huh") and noise.

---

### Q26. Cascaded ASR → LLM → TTS vs native speech-to-speech: what are the trade-offs?

**A:** *Cascaded*: modular (best-in-class components, any LLM), transparent transcripts for logging and guardrails, easier tool calling and control; but higher latency and loses paralinguistic information (tone, emotion). *Native speech-to-speech*: lower latency, natural prosody, understands and produces emotion and interruptions more naturally; but less control, harder to debug and guard, fewer model choices, and often costlier.

---

### Q27. Half-duplex vs full-duplex voice agents: what's the difference?

**A:** Half-duplex: one party speaks at a time, like a walkie-talkie; the agent doesn't listen while talking (or handles interruptions crudely). Full-duplex: the agent listens and speaks simultaneously, enabling natural interruptions, backchannels and overlapping speech, like human conversation. Full-duplex is harder (echo cancellation, deciding when to yield).

---

### Q28. WebRTC or WebSocket for a voice agent, and why?

**A:** WebRTC for real-time audio from browsers and mobile: UDP-based with jitter buffers, packet-loss concealment, built-in echo cancellation, noise suppression, and NAT traversal, giving lower latency on poor networks. WebSocket (TCP) is simpler for server-to-server streaming or prototypes, but head-of-line blocking adds latency under packet loss. Common setup: WebRTC from client to media server, WebSockets between backend services.

---

### Q29. What do SIP and RTP each do?

**A:** SIP (Session Initiation Protocol) is signaling: it sets up, modifies and ends calls (who's calling whom, codecs). RTP (Real-time Transport Protocol) carries the actual audio/video media packets once the session exists. Voice agents on phone networks connect via SIP trunks and receive audio over RTP.

---

### Q30. Why is speech recognition worse on phone calls, and how do you compensate?

**A:** Telephony audio is narrowband (8 kHz sampling, ~300–3400 Hz), compressed with lossy codecs (G.711, G.729), with packet loss, background noise and varied handsets. Improve with ASR models trained on telephony audio (8 kHz models), fine-tuning on call recordings, noise suppression, keyword boosting, and confirmation strategies for critical values.

---

### Q31. How does an outbound calling system tell voicemail from a live person?

**A:** Answering machine detection (AMD): analyze the first seconds of audio, e.g. a short "Hello?" followed by silence suggests a human; a long continuous greeting suggests voicemail; detect the beep tone. Modern approaches use ML classifiers on audio and transcript ("leave a message after the tone"). Then branch: leave a voicemail message after the beep, or start the conversation.

---

### Q32. Which metrics would you track for a voice agent?

**A:** Latency (time to first audio, end-to-end response time), ASR word error rate (by accent and noise level), turn-taking quality (interruption rate, false barge-ins), task success and containment rate, transfer-to-human rate, call duration, CSAT, TTS naturalness (MOS ratings), and compliance (required disclosures). Use simulated callers (TTS-driven test agents) for regression testing.

---

### Q33. How does multimodal RAG differ from text RAG?

**A:** Retrieval over images, tables, charts, audio or video, not just text. Differences: indexing uses multimodal embeddings, captions, OCR or page-image embeddings (ColPali); retrieved items may be images that need a VLM to interpret at generation time; chunking means regions, pages or video segments; and evaluation must check visual understanding.

---

### Q34. How would you build a system that understands both images and text?

**A:** Choose an approach: a VLM that takes both directly (simplest), or a pipeline that converts images to text first (OCR, captioning) then uses an LLM. Handle image preprocessing (resizing, tiling), token cost, storage by reference, multimodal embeddings for search, and evaluation on mixed inputs.

---

### Q35. How do shared embedding spaces enable cross-modal search?

**A:** Embeddings from encoders trained to map different modalities into one shared space (CLIP-style contrastive training). Cross-modal search embeds a query in one modality (text) and finds nearest neighbors among items in another (images, video frames, audio) because semantically matching items are close.

---

### Q36. How do you evaluate multimodal systems?

**A:** Task benchmarks (VQA, document QA such as DocVQA, chart QA, MMMU, captioning metrics), cross-modal retrieval recall@k, hallucination checks for visual grounding (objects described that aren't present, e.g. POPE), human evaluation of descriptions, robustness to image quality, safety tests including cross-modal attacks, and latency and cost per input.

---

### Q37. What makes real-time multimodal processing hard?

**A:** High data rates (video frames, audio streams), latency budgets, large token counts per image or frame, synchronizing modalities, GPU cost, network bandwidth, deciding which frames to process (sampling, change detection), and handling interruptions and streaming outputs.

---

### Q38. How do AI systems understand video?

**A:** Sample frames (fixed rate, scene-change detection, or keyframes); encode frames with vision encoders (with token compression across time); add the audio transcript; feed to a video-capable model or index segments for retrieval; and use temporal grounding (timestamps) in answers. For long videos, hierarchical summarization or retrieval over segments.

---

### Q40. How do models understand documents where layout carries meaning?

**A:** Extracting structure and meaning from documents (forms, invoices, PDFs, tables) where layout carries meaning. Approaches: OCR + layout-aware models that combine text, position and visual features (LayoutLM family); OCR-free models reading page images directly (Donut, Nougat); and modern VLMs that read rendered pages, plus specialized table-structure models.

---

### Q41. How do you fine-tune a vision-language model?

**A:** Collect image–instruction–answer data for your task; usually freeze the vision encoder and fine-tune the projector and LLM with LoRA (or unfreeze the encoder for domain-shifted images such as medical or satellite); match the model's image preprocessing and chat template; mask loss to answers; evaluate on held-out task data and check for regression on general abilities.

---

### Q42. What drives latency and cost in multimodal production systems?

**A:** Images and video consume many tokens (hundreds to thousands per image, more for high resolution); video multiplies by frames; audio adds ASR and TTS cost. Reduce by resizing and cropping to what matters, choosing lower-detail modes, sampling fewer frames, caching embeddings and captions, pre-processing with cheaper specialized models (OCR, detectors), and routing simple text-only requests away from VLMs.

---

### Q43. How do you moderate content that mixes images, audio and text?

**A:** Run classifiers per modality (image nudity and violence models, audio transcription + text moderation, OCR on images for embedded text), plus multimodal classifiers or VLM judges for combinations (harmless image + text that together are harmful, memes), hash matching for known illegal content, and human review for edge cases.

---

### Q44. How do current text-to-video models work?

**A:** Generating video clips from text (and optionally images). SOTA systems (Sora, Veo, Kling, Runway, open models such as HunyuanVideo and Wan) use diffusion transformers over spatio-temporal latent patches from a video VAE, trained with diffusion or flow matching on large captioned video datasets, often with re-captioning for better text alignment. Challenges: temporal consistency, physics, long durations, compute cost, and misuse.

---

### Q45. Early fusion vs late fusion: what's the difference?

**A:** *Early fusion*: combine modalities at the input or low-level feature stage (concatenate tokens into one transformer); enables rich cross-modal interactions but costs more compute and needs aligned training data. *Late fusion*: process each modality separately and combine at the decision level (average scores, concatenate final embeddings); simpler and modular but misses fine-grained interactions. Intermediate fusion (cross-attention between modality streams) sits between.

---

---

## L3 — Scenarios & System Design

### Q46. Scenario: the vision-language model describes things that aren't in the image. How do you fix it?

**A:** Measure object hallucination rates on a labeled set. Then: higher-resolution input or tiling for small details; prompts that ask it to describe only what's visible and say "unclear"; grounding with detectors or OCR outputs in the prompt; a stronger model; fine-tuning on accurate, grounded captions (and negatives); and verification passes for critical claims.

---

### Q47. Scenario: a VLM handles single images well but fails on long multi-page documents. What do you change?

**A:** Retrieve the relevant pages first (page-level retrieval with ColPali or OCR text search) instead of sending everything; process pages individually and aggregate (map-reduce); include page numbers and structure; use models with longer multimodal context; convert pages to text with layout-aware parsing for text-heavy content; and evaluate on multi-page QA.

---

### Q48. Scenario: a multimodal model answers from the text and ignores the image. How do you fix it?

**A:** Check the image is actually passed correctly (preprocessing, format, token placement). Then: prompt to ground answers in the image; avoid text that suggests an answer; fine-tune with data where the answer requires the image (and counterfactual pairs where text priors mislead); evaluate with tests where text-only answers fail; or use a model with stronger visual grounding.

---

### Q49. Scenario: the image model ignores precise layout or control instructions. How do you get more control?

**A:** Use stronger text encoders (T5-based or LLM-based) and models known for prompt adherence; add structural control (ControlNet with edges, depth or pose; IP-Adapter for reference images; regional prompting; layout-to-image); tune classifier-free guidance scale; use prompt rewriting; inpainting for local edits; and fine-tune with LoRA/DreamBooth for specific subjects or styles.

---

### Q50. Scenario: generated images are sharp but all look alike. How do you restore diversity?

**A:** Lower the classifier-free guidance scale (high guidance increases fidelity but reduces diversity); vary seeds and prompts (prompt augmentation); use different samplers or add stochasticity; check for overfitting or mode collapse from fine-tuning on small datasets (more varied data, regularization images); and measure diversity metrics (e.g. pairwise distances) alongside quality metrics (FID, human ratings).

---

### Q51. Scenario: image generation is too slow. How do you speed up sampling?

**A:** Faster samplers (DPM-Solver++, fewer steps); distilled few-step models (LCM, SDXL Turbo, consistency models, rectified-flow distillation); lower resolution then upscale; FP16/FP8 and compiled kernels (TensorRT, torch.compile); caching of intermediate features across steps (DeepCache-style); batching requests; and smaller model variants.

---
