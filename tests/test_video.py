import base64
import http.client
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image
from unittest.mock import MagicMock, patch

from lora_dataset.captioning import (
    CaptionProvider,
    NANOGPT_VIDEO_BASE64_BUDGET,
    OpenAICompatibleCaptionProvider,
    apply_video_trigger,
    build_caption_instruction,
    normalize_video_caption_for_profile,
)
from lora_dataset.engine import DatasetEngine
from lora_dataset.profile import DatasetProfileRegistry
from lora_dataset.source import DatasetSource
from lora_dataset.video import (
    VIDEO_EXTENSIONS,
    VideoOrientationExcluded,
    ffmpeg_filter,
    normalize_video_config,
    prepare_video,
    probe_video,
    sample_video_frames,
)
from lora_dataset.transcription import (
    WhisperTranscriber,
    _serialize_segment,
    discover_original_video,
    harvester_start_time,
    transcript_for_window,
)


FFMPEG = shutil.which("ffmpeg")


def make_video(path, duration=0.75, size="320x240"):
    if not FFMPEG:
        pytest.skip("FFmpeg is not available")
    path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=12",
            "-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")


class FakeVideoCaptionProvider(CaptionProvider):
    def __init__(self):
        self.calls = []

    def caption(self, image_path, instruction, context=None):
        raise AssertionError("Video mode must not call the single-image caption method")

    def caption_video(self, video_path, instruction, context=None):
        self.calls.append((Path(video_path), instruction, dict(context or {})))
        return "a colorful test pattern moves continuously across the frame"


def video_profile():
    return DatasetProfileRegistry().recipe("MiniMax H3", "Concept", "motion_token")


def test_video_source_and_filter_are_deterministic(tmp_path):
    make_video(tmp_path / "b.mp4")
    make_video(tmp_path / "a.mkv")
    (tmp_path / "ignore.txt").write_text("x", encoding="utf-8")
    items = DatasetSource(tmp_path, extensions=VIDEO_EXTENSIONS).discover()
    assert [item.relative_path for item in items] == ["a.mkv", "b.mp4"]
    expression = ffmpeg_filter({
        "fps": 24,
        "width": 1024,
        "height": 768,
        "resize_mode": "crop_to_fill",
        "crop_position": "top",
    })
    assert "fps=24" in expression
    assert "crop=1024:768:(iw-ow)/2:0" in expression

    native = normalize_video_config({
        "resize_mode": "keep_native",
        "width": 64,
        "height": 64,
    })
    assert native["width"] == 0 and native["height"] == 0
    native_expression = ffmpeg_filter(native)
    assert "scale=" not in native_expression
    assert "crop=" not in native_expression
    assert "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:color=black" in native_expression


def test_keep_native_preserves_source_dimensions(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "prepared.mp4"
    make_video(source)
    metadata = prepare_video(source, output, {
        "duration": 0.5,
        "fps": 6,
        "width": 64,
        "height": 64,
        "resize_mode": "keep_native",
    })
    assert metadata["width"] == 320
    assert metadata["height"] == 240


@pytest.mark.parametrize(
    ("size", "expected_dimensions", "expected_orientation"),
    [
        ("320x240", (96, 64), "landscape"),
        ("240x320", (64, 96), "portrait"),
    ],
)
def test_orientation_normalization_and_exact_frame_count(
    tmp_path, size, expected_dimensions, expected_orientation
):
    source = tmp_path / f"{expected_orientation}-source.mp4"
    output = tmp_path / f"{expected_orientation}-prepared.mp4"
    make_video(source, duration=0.5, size=size)
    config = {
        "fps": 6,
        "target_frame_count": 13,
        "resize_mode": "crop_to_fill",
        "size_strategy": "normalize_by_orientation",
        "landscape_width": 96,
        "landscape_height": 64,
        "portrait_width": 64,
        "portrait_height": 96,
        "orientation_filter": "both",
    }

    metadata = prepare_video(source, output, config)

    assert (metadata["width"], metadata["height"]) == expected_dimensions
    assert metadata["source_orientation"] == expected_orientation
    assert metadata["frames"] == 13
    assert metadata["fps"] == pytest.approx(6.0, abs=0.01)
    assert metadata["duration"] == pytest.approx(13 / 6, abs=0.05)


def test_orientation_filter_rejects_mismatched_clip(tmp_path):
    source = tmp_path / "portrait.mp4"
    make_video(source, size="240x320")
    with pytest.raises(VideoOrientationExcluded, match="source is portrait"):
        prepare_video(source, tmp_path / "prepared.mp4", {
            "orientation_filter": "landscape_only",
            "resize_mode": "crop_to_fill",
            "size_strategy": "normalize_by_orientation",
        })


def test_orientation_normalization_rejects_variable_fit_within():
    with pytest.raises(ValueError, match="preserves variable output dimensions"):
        normalize_video_config({
            "size_strategy": "normalize_by_orientation",
            "resize_mode": "fit_within",
        })


def test_video_engine_prepares_captions_validates_and_resumes(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "project"
    make_video(source / "clip.mov")
    provider = FakeVideoCaptionProvider()
    config = {
        "duration": 0.5,
        "fps": 6,
        "width": 256,
        "height": 256,
        "resize_mode": "crop_to_fill",
        "crop_position": "center",
        "caption_frames": 4,
        "caption_megapixels": 0.1,
        "keep_audio": False,
    }
    first = DatasetEngine(
        source,
        destination,
        video_profile(),
        caption_provider=provider,
        caption_provider_version="fake-video-v1",
        media_type="videos",
        video_config=config,
    ).run("resume")
    output = destination / "dataset" / "clip.mp4"
    caption = destination / "dataset" / "clip.txt"
    assert first["training_ready"] is True
    assert first["media_type"] == "videos"
    assert output.is_file() and caption.is_file()
    assert caption.read_text(encoding="utf-8").startswith("motion_token, ")
    assert provider.calls[0][0] == output
    assert provider.calls[0][2]["media_type"] == "video"
    assert "ordered frames sampled chronologically" in provider.calls[0][1]
    assert 'required trigger is "motion_token"' in provider.calls[0][1]
    metadata = probe_video(output, config)
    assert metadata["width"] == 256 and metadata["height"] == 256
    assert metadata["fps"] == pytest.approx(6.0, abs=0.05)
    frames, _ = sample_video_frames(output, count=4, megapixels=0.1, config=config)
    assert len(frames) == min(4, metadata["frames"])

    second_provider = FakeVideoCaptionProvider()
    second = DatasetEngine(
        source,
        destination,
        video_profile(),
        caption_provider=second_provider,
        caption_provider_version="fake-video-v1",
        media_type="videos",
        video_config=config,
    ).run("resume")
    assert second["processed_this_run"] == 0
    assert second_provider.calls == []


def test_video_engine_can_prepare_media_without_captioning_or_transcription(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "project"
    make_video(source / "clip.mp4")
    provider = FakeVideoCaptionProvider()
    config = {
        "duration": 0.5,
        "fps": 6,
        "width": 256,
        "height": 256,
        "resize_mode": "crop_to_fill",
        "caption_frames": 4,
        "transcribe_audio": True,
    }

    result = DatasetEngine(
        source,
        destination,
        video_profile(),
        caption_provider=provider,
        caption_provider_version="must-not-run",
        media_type="videos",
        video_config=config,
        captioning_enabled=False,
    ).run("resume")

    assert result["captioning_enabled"] is False
    assert result["audit_valid"] is True
    assert (destination / "dataset" / "clip.mp4").is_file()
    assert not (destination / "dataset" / "clip.txt").exists()
    assert provider.calls == []


def test_video_instruction_is_temporal_but_image_instruction_is_unchanged():
    recipe = video_profile()
    video_instruction = build_caption_instruction(recipe, "video")
    assert "MiniMax H3 LoRA training" in video_instruction
    assert "distinguish camera movement from subject movement" in video_instruction
    assert "camera remains stationary" in video_instruction
    assert "include all clearly spoken words in quotation marks" in video_instruction
    assert "leaving the shared target style primarily represented by the trigger" in video_instruction
    assert "Use natural English rather than tag-style captions" in video_instruction
    assert "attached image" in build_caption_instruction(recipe)


@pytest.mark.parametrize("model", ["Krea 2", "Anima"])
def test_video_mode_rejects_non_h3_profiles(tmp_path, model):
    source = tmp_path / "source"
    source.mkdir()
    recipe = DatasetProfileRegistry().recipe(model, "Concept", "motion_token")
    engine = DatasetEngine(
        source,
        tmp_path / "project",
        recipe,
        media_type="videos",
        video_config={},
    )
    with pytest.raises(ValueError, match="Select MiniMax H3"):
        engine.run("resume")


def test_h3_profile_rejects_image_media_mode(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    engine = DatasetEngine(source, tmp_path / "project", video_profile())
    with pytest.raises(ValueError, match="Select videos"):
        engine.run("resume")


@pytest.mark.parametrize(
    "bad_caption",
    [
        "the camera appears to move around the subject",
        "the subject probably turns toward the camera",
        "masterpiece, a person walks across a room",
        "a highly detailed professional video of a moving vehicle",
    ],
)
def test_h3_video_caption_validation_rejects_uncertainty_and_quality_tags(bad_caption):
    with pytest.raises(ValueError, match="Video caption contains prohibited"):
        normalize_video_caption_for_profile(bad_caption, video_profile())


def test_video_caption_allows_negative_words_inside_quoted_dialogue():
    caption = (
        'A bald muscular man looks upward and speaks as the view cuts to another man, '
        'who says, "Well, aren\'t we fierce?"'
    )
    assert normalize_video_caption_for_profile(caption, video_profile()) == caption


def test_video_caption_still_rejects_negative_visual_prose_outside_dialogue():
    caption = 'A throne room without guards as a man says, "Well, aren\'t we fierce?"'
    with pytest.raises(ValueError, match="negative or absence language"):
        normalize_video_caption_for_profile(caption, video_profile())


def test_video_caption_allows_curly_quoted_negative_dialogue():
    caption = "A man turns toward the speaker and asks, “Aren't we fierce?”"
    assert normalize_video_caption_for_profile(caption, video_profile()) == caption


def test_video_validation_gets_two_distinct_affirmative_retries(tmp_path):
    class SequenceVideoCaptioner(CaptionProvider):
        def __init__(self):
            self.responses = [
                "A street without pedestrians.",
                "No pedestrians occupy the street.",
                "An empty street stretches beneath glowing signs as the camera moves forward.",
            ]
            self.calls = []

        def caption(self, image_path, instruction, context=None):
            raise NotImplementedError

        def caption_video(self, video_path, instruction, context=None):
            self.calls.append({"instruction": instruction, "context": context})
            return self.responses.pop(0)

    source = tmp_path / "source"
    destination = tmp_path / "project"
    make_video(source / "clip.mp4")
    provider = SequenceVideoCaptioner()
    result = DatasetEngine(
        source,
        destination,
        video_profile(),
        caption_provider=provider,
        caption_provider_version="sequence-video-v1",
        media_type="videos",
        video_config={
            "duration": 0.75,
            "fps": 12,
            "size_strategy": "single_size",
            "resize_mode": "keep_native",
            "caption_frames": 2,
            "caption_megapixels": 0.1,
        },
    ).run("resume")

    assert result["complete"] == 1
    assert len(provider.calls) == 3
    assert provider.calls[1]["context"]["validation_retry_attempt"] == 1
    assert provider.calls[2]["context"]["validation_retry_attempt"] == 2
    assert "negative or absence language" not in provider.calls[1]["instruction"]
    assert provider.calls[1]["instruction"] != provider.calls[2]["instruction"]


def test_video_trigger_is_forced_to_the_exact_caption_prefix():
    recipe = video_profile()
    assert apply_video_trigger("a subject moves, motion_token", recipe) == (
        "motion_token, a subject moves"
    )
    assert apply_video_trigger("motion_token, a subject moves", recipe) == (
        "motion_token, a subject moves"
    )


def test_openai_video_caption_request_contains_ordered_frame_images():
    provider = OpenAICompatibleCaptionProvider({
        "backend": "OpenRouter",
        "api_url": "https://example.invalid/v1",
        "api_key": "test",
        "model_name": "vision-model",
    })
    captured = {}

    def fake_request(messages):
        captured["messages"] = messages
        return "a subject moves from left to right"

    provider._openai_request = fake_request
    frames = [Image.new("RGB", (32, 24), color) for color in ("red", "blue", "green")]
    with patch("lora_dataset.captioning.sample_video_frames", return_value=(frames, {"duration": 5.0})):
        result = provider.caption_video(
            "clip.mp4",
            "Describe the visible motion.",
            {"video_config": {"caption_frames": 3, "caption_megapixels": 0.1}},
        )
    content = captured["messages"][1]["content"]
    assert result == "a subject moves from left to right"
    assert [part["type"] for part in content].count("image_url") == 3
    labels = [
        part["text"] for part in content
        if part["type"] == "text" and part["text"].startswith("Ordered video frame")
    ]
    assert labels == [
        "Ordered video frame 1 of 3:",
        "Ordered video frame 2 of 3:",
        "Ordered video frame 3 of 3:",
    ]


def test_nanogpt_video_frames_use_bounded_jpeg_payload():
    provider = OpenAICompatibleCaptionProvider({
        "backend": "NanoGPT",
        "api_url": "https://example.invalid/v1",
        "api_key": "test",
        "model_name": "vision-model",
    })
    frames = [
        Image.effect_noise((1024, 768), 100).convert("RGB")
        for _ in range(8)
    ]

    encoded, description = provider._encode_video_frames(frames)

    assert {media_type for media_type, _image_b64 in encoded} == {"image/jpeg"}
    assert sum(len(image_b64) for _media_type, image_b64 in encoded) <= (
        NANOGPT_VIDEO_BASE64_BUDGET
    )
    assert description.startswith("JPEG q")
    with Image.open(io.BytesIO(base64.b64decode(encoded[0][1]))) as image:
        assert image.format == "JPEG"


def test_nanogpt_video_request_labels_compressed_frames_as_jpeg():
    provider = OpenAICompatibleCaptionProvider({
        "backend": "NanoGPT",
        "api_url": "https://example.invalid/v1",
        "api_key": "test",
        "model_name": "vision-model",
    })
    captured = {}
    provider._openai_request = lambda messages: captured.setdefault("messages", messages) and "motion"
    frames = [Image.new("RGB", (32, 24), "black") for _ in range(2)]
    with patch("lora_dataset.captioning.sample_video_frames", return_value=(frames, {"duration": 5.0})):
        provider.caption_video("clip.mp4", "Describe the clip.", {"video_config": {}})

    image_urls = [
        part["image_url"]["url"]
        for part in captured["messages"][1]["content"]
        if part["type"] == "image_url"
    ]
    assert image_urls
    assert all(url.startswith("data:image/jpeg;base64,") for url in image_urls)


def test_video_prompt_without_transcript_does_not_seed_absence_language():
    provider = OpenAICompatibleCaptionProvider({
        "backend": "NanoGPT",
        "api_url": "https://example.invalid/v1",
        "api_key": "test",
        "model_name": "vision-model",
    })
    captured = {}
    provider._openai_request = lambda messages: captured.setdefault("messages", messages) and "motion"
    frames = [Image.new("RGB", (32, 24), "black") for _ in range(2)]
    with patch("lora_dataset.captioning.sample_video_frames", return_value=(frames, {"duration": 5.0})):
        provider.caption_video("clip.mp4", "Describe the clip.", {"video_config": {}})

    text = " ".join(
        part["text"]
        for part in captured["messages"][1]["content"]
        if part["type"] == "text"
    )
    assert "No reliable" not in text
    assert "complete evidence" in text


def test_openai_request_retries_remote_disconnect():
    provider = OpenAICompatibleCaptionProvider({
        "backend": "NanoGPT",
        "api_url": "https://example.invalid/v1",
        "api_key": "test",
        "model_name": "vision-model",
        "request_attempts": 3,
    })
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps({
        "choices": [{"message": {"content": "recovered caption"}}]
    }).encode("utf-8")

    with (
        patch(
            "lora_dataset.captioning.urllib.request.urlopen",
            side_effect=[http.client.RemoteDisconnected("closed"), response],
        ) as urlopen,
        patch("lora_dataset.captioning.time.sleep") as sleep,
    ):
        result = provider._openai_request([{"role": "user", "content": "caption"}])

    assert result == "recovered caption"
    assert urlopen.call_count == 2
    sleep.assert_called_once_with(1)


def test_openai_video_caption_request_includes_whisper_evidence():
    provider = OpenAICompatibleCaptionProvider({
        "backend": "OpenRouter",
        "api_url": "https://example.invalid/v1",
        "api_key": "test",
        "model_name": "vision-model",
    })
    captured = {}
    provider._openai_request = lambda messages: captured.setdefault("messages", messages) and "a woman says hello"
    frames = [Image.new("RGB", (32, 24), "black")]
    with patch("lora_dataset.captioning.sample_video_frames", return_value=(frames, {"duration": 5.0})):
        provider.caption_video(
            "clip.mp4",
            "Describe the clip.",
            {"video_config": {}, "audio_evidence": "Hello there."},
        )
    text_parts = [part["text"] for part in captured["messages"][1]["content"] if part["type"] == "text"]
    assert any("Hello there." in text for text in text_parts)


def test_harvester_timestamp_and_transcript_window_alignment(tmp_path):
    clip = tmp_path / "movie__0042_t0000265000.mp4"
    assert harvester_start_time(clip) == 265.0
    transcript = {
        "segments": [
            {"start": 260.0, "end": 264.0, "text": "Too early."},
            {"start": 265.1, "end": 267.0, "text": "Open the door."},
            {"start": 269.5, "end": 271.0, "text": "At the edge."},
            {"start": 272.0, "end": 273.0, "text": "Too late."},
        ]
    }
    assert transcript_for_window(transcript, 265.0, 5.0) == "Open the door. At the edge."


def test_transcript_window_uses_only_reliable_overlapping_words():
    transcript = {
        "segments": [
            {
                "reliable": True,
                "words": [
                    {"start": 264.0, "end": 264.5, "word": " Ignore"},
                    {"start": 265.1, "end": 265.5, "word": " Nose"},
                    {"start": 265.5, "end": 266.0, "word": " dive!"},
                    {"start": 271.0, "end": 271.5, "word": " Ignore"},
                ],
            },
            {
                "reliable": False,
                "words": [{"start": 266.0, "end": 267.0, "word": " Hallucination"}],
            },
        ]
    }
    assert transcript_for_window(transcript, 265.0, 5.0) == "Nose dive!"


def test_whisper_confidence_filter_rejects_weak_dialogue():
    reliable = _serialize_segment({
        "start": 4.0,
        "end": 6.0,
        "text": "Nose dive!",
        "avg_logprob": -0.75,
        "no_speech_prob": 0.01,
        "compression_ratio": 0.7,
        "words": [
            {"start": 4.0, "end": 4.7, "word": " Nose", "probability": 0.48},
            {"start": 4.7, "end": 5.4, "word": " dive!", "probability": 0.54},
        ],
    }, offset=3165.0, audio_duration=15.0)
    assert reliable["reliable"] is True
    assert reliable["words"][0]["start"] == 3169.0

    weak = _serialize_segment({
        "start": 4.0,
        "end": 6.0,
        "text": "What the hell is happening?",
        "avg_logprob": -2.7,
        "no_speech_prob": 0.01,
        "compression_ratio": 0.7,
        "words": [
            {"start": 4.0, "end": 6.0, "word": " What", "probability": 0.12},
        ],
    }, offset=3165.0, audio_duration=15.0)
    assert weak["reliable"] is False
    assert "low_segment_probability" in weak["rejection_reasons"]
    assert "low_word_probability" in weak["rejection_reasons"]


def test_context_window_keeps_five_second_source_span_for_exact_frame_clip(tmp_path):
    source = tmp_path / "movie.mkv"
    source.write_bytes(b"movie")
    transcriber = WhisperTranscriber(tmp_path / "cache")
    with (
        patch.object(transcriber, "_extract_dialogue_window") as extract,
        patch.object(transcriber, "_transcribe_audio", return_value={"segments": []}),
    ):
        transcriber.transcribe_window(source, 3170.0, 107 / 24)

    _, _, window_start, window_duration = extract.call_args.args
    assert window_start == 3165.0
    assert window_duration == pytest.approx(15.0)


def test_video_audio_evidence_transcribes_context_window_from_original(tmp_path):
    source_directory = tmp_path / "source"
    source_directory.mkdir()
    original = tmp_path / "movie.mkv"
    original.write_bytes(b"movie")
    clip = source_directory / "movie__0042_t0000265000.mp4"
    clip.write_bytes(b"clip")
    engine = DatasetEngine(
        source_directory,
        tmp_path / "project",
        video_profile(),
        media_type="videos",
        video_config={"transcribe_audio": False},
    )

    class FakeTranscriber:
        def __init__(self):
            self.calls = []

        def transcribe_window(self, path, start, duration):
            self.calls.append((Path(path), start, duration))
            return {
                "segments": [{
                    "reliable": True,
                    "words": [
                        {"start": 265.1, "end": 265.5, "word": " Nose"},
                        {"start": 265.5, "end": 266.0, "word": " dive!"},
                    ],
                }]
            }

    engine.transcriber = FakeTranscriber()
    engine.original_video_path = original
    assert engine._video_audio_evidence(clip, {"duration": 5.0}) == "Nose dive!"
    assert engine.transcriber.calls == [(original, 265.0, 5.0)]


def test_video_defaults_to_contextual_whisper_model():
    config = normalize_video_config({})
    assert config["whisper_model"] == "large-v3-turbo"
    assert config["schema_version"] == 5


def test_clip_harvester_manifest_discovers_original_video(tmp_path):
    original = tmp_path / "movie.mkv"
    original.write_bytes(b"movie")
    (tmp_path / "clip_harvester_source.json").write_text(
        json.dumps({"schema_version": 1, "source_video": str(original)}), encoding="utf-8"
    )
    assert discover_original_video(tmp_path) == original.resolve()
