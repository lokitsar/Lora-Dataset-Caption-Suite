from pathlib import Path

from PIL import Image

from lora_dataset.captioning import CaptionProvider
from lora_dataset.engine import DatasetEngine
from lora_dataset.nodes import DatasetSourceNode
from lora_dataset.profile import DatasetProfileRegistry
from lora_dataset.source import DatasetSource, is_mirror_relative_path


def make_asymmetric_image(path, size=(40, 24)):
    """Left half red, right half blue, so a horizontal flip is visible in the pixels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, (0, 0, 255))
    for x in range(size[0] // 2):
        for y in range(size[1]):
            image.putpixel((x, y), (255, 0, 0))
    image.save(path)


def profile():
    return DatasetProfileRegistry().recipe("Krea 2", "Character", "test_subject", None)


class SideReportingCaptionProvider(CaptionProvider):
    """Describes which side the red half is on, as a captioner looking at the prepared image would."""

    def __init__(self):
        self.calls = []

    def caption(self, image_path, instruction, context=None):
        with Image.open(image_path) as image:
            left_is_red = image.convert("RGB").getpixel((2, 2))[0] > 200
        self.calls.append((Path(image_path).name, left_is_red))
        side = "left" if left_is_red else "right"
        return f"a red panel on the {side} side of the frame"


def test_mirror_off_by_default_discovers_each_image_once(tmp_path):
    make_asymmetric_image(tmp_path / "src" / "a.png")
    items = DatasetSource(tmp_path / "src").discover()
    assert [item.relative_path for item in items] == ["a.png"]


def test_mirror_adds_one_flipped_twin_per_image_with_distinct_ids_and_hashes(tmp_path):
    make_asymmetric_image(tmp_path / "src" / "a.png")
    make_asymmetric_image(tmp_path / "src" / "b.png", size=(44, 24))
    items = DatasetSource(tmp_path / "src", mirror=True).discover()
    assert [item.relative_path for item in items] == ["a.png", "a.png#mirror", "b.png", "b.png#mirror"]
    assert len({item.item_id for item in items}) == 4
    assert len({item.content_hash for item in items}) == 4
    assert [is_mirror_relative_path(item.relative_path) for item in items] == [False, True, False, True]


def test_video_sources_ignore_the_mirror_option(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "clip.mp4").write_bytes(b"not a real video")
    items = DatasetSource(tmp_path / "src", extensions={".mp4"}, mirror=True).discover()
    assert [item.relative_path for item in items] == ["clip.mp4"]


def test_flipped_copy_is_flipped_before_captioning_and_gets_its_own_caption(tmp_path):
    make_asymmetric_image(tmp_path / "src" / "pose.png")
    provider = SideReportingCaptionProvider()
    engine = DatasetEngine(
        tmp_path / "src",
        tmp_path / "out",
        profile(),
        caption_provider=provider,
        mirror_images=True,
    )
    result = engine.run("resume")

    dataset = tmp_path / "out" / "dataset"
    assert sorted(path.name for path in dataset.glob("*.png")) == ["pose.png", "pose_flip.png"]
    assert sorted(path.name for path in dataset.glob("*.txt")) == ["pose.txt", "pose_flip.txt"]

    with Image.open(dataset / "pose.png") as original, Image.open(dataset / "pose_flip.png") as flipped:
        assert original.convert("RGB").getpixel((2, 2))[0] > 200
        assert flipped.convert("RGB").getpixel((2, 2))[0] < 50
        assert flipped.convert("RGB").getpixel((37, 2))[0] > 200

    assert "left side" in (dataset / "pose.txt").read_text(encoding="utf-8")
    assert "right side" in (dataset / "pose_flip.txt").read_text(encoding="utf-8")
    assert sorted(provider.calls) == [("pose.png", True), ("pose_flip.png", False)]
    assert result is not None


def test_resume_does_not_recaption_existing_pairs_and_the_original_stays_untouched(tmp_path):
    make_asymmetric_image(tmp_path / "src" / "pose.png")
    source_bytes = (tmp_path / "src" / "pose.png").read_bytes()
    provider = SideReportingCaptionProvider()

    def build():
        return DatasetEngine(tmp_path / "src", tmp_path / "out", profile(), caption_provider=provider, mirror_images=True)

    build().run("resume")
    first_calls = len(provider.calls)
    build().run("resume")
    assert len(provider.calls) == first_calls
    assert (tmp_path / "src" / "pose.png").read_bytes() == source_bytes


def test_numbered_naming_keeps_the_pair_together(tmp_path):
    make_asymmetric_image(tmp_path / "src" / "one.png")
    engine = DatasetEngine(
        tmp_path / "src",
        tmp_path / "out",
        profile(),
        caption_provider=SideReportingCaptionProvider(),
        output_naming_mode="lora_name_numbered",
        lora_name="emma",
        mirror_images=True,
    )
    engine.run("resume")
    names = sorted(path.name for path in (tmp_path / "out" / "dataset").glob("*.png"))
    assert names == ["emma_0001.png", "emma_0002.png"]


def test_source_node_exposes_the_option_and_reports_the_doubling(tmp_path):
    make_asymmetric_image(tmp_path / "src" / "a.png")
    make_asymmetric_image(tmp_path / "src" / "b.png")
    inputs = DatasetSourceNode.INPUT_TYPES()
    assert inputs["optional"]["mirror_images"][0] == "BOOLEAN"
    assert inputs["optional"]["mirror_images"][1]["default"] is False

    config, status = DatasetSourceNode().discover(str(tmp_path / "src"), True, "images", mirror_images=True)
    assert config["mirror_images"] is True
    assert "2 originals plus 2 flipped copies" in status

    config, status = DatasetSourceNode().discover(str(tmp_path / "src"), True, "images")
    assert config["mirror_images"] is False
    assert "flipped" not in status

    config, _ = DatasetSourceNode().discover(str(tmp_path / "src"), True, "videos", mirror_images=True)
    assert config["mirror_images"] is False
