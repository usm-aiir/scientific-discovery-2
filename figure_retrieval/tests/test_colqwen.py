"""The ColQwen2.5 model and its input preparation (CPU, tiny random model, no downloads)."""

import sys
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import BatchFeature, Qwen2_5_VLConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from figure_retrieval.colqwen import (  # noqa: E402
    IMAGE_PROMPT,
    ColQwen2_5,
    ColQwen2_5_Processor,
)

IMAGE_TOKEN = 95


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 100,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [2, 3, 3],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
            "fullatt_block_indexes": [0],
        },
        image_token_id=IMAGE_TOKEN,
        video_token_id=96,
        vision_start_token_id=97,
        vision_end_token_id=98,
    )
    return ColQwen2_5(config).eval()


class FakeProcessor(ColQwen2_5_Processor):
    """Records what the tokenizer would get; image i has 4 * (i + 1) patches."""

    def __init__(self):
        pass

    def __call__(self, text, images=None, **options):
        self.text, self.images, self.options = text, images, options
        if images is None:
            return None
        sizes = [4 * (i + 1) for i in range(len(images))]
        return BatchFeature(
            {
                "pixel_values": torch.cat(
                    [torch.full((n, 2), float(n)) for n in sizes]
                ),
                "image_grid_thw": torch.tensor([[1, 2, n // 2] for n in sizes]),
            }
        )


def test_vectors_have_length_one_and_padding_is_zero(model):
    ids = torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10]])
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask)
    assert out.shape == (2, 4, 128)
    assert torch.equal(out[0, :2], torch.zeros(2, 128))
    torch.testing.assert_close(out[mask.bool()].norm(dim=-1), torch.ones(6))


def test_padding_between_images_does_not_reach_the_model(model):
    # 2x4 and 2x2 patches; every 2x2 block of patches is one image token
    grid = torch.tensor([[1, 2, 4], [1, 2, 2]])
    ids = torch.tensor([[97, 95, 95, 98], [0, 97, 95, 98]])
    mask = (ids != 0).long()
    patches = torch.randn(2, 8, 3 * 2 * 14 * 14)
    changed = patches.clone()
    changed[1, 4:] = 99.0  # the padding after the second image
    with torch.no_grad():
        a, b = (
            model(
                input_ids=ids,
                attention_mask=mask,
                mm_token_type_ids=(ids == IMAGE_TOKEN).long(),
                pixel_values=p,
                image_grid_thw=grid,
            )
            for p in (patches, changed)
        )
        patches[1, 3] += 1.0  # the second image's last real patch
        c = model(
            input_ids=ids,
            attention_mask=mask,
            mm_token_type_ids=(ids == IMAGE_TOKEN).long(),
            pixel_values=patches,
            image_grid_thw=grid,
        )
    assert torch.equal(a, b)
    assert torch.equal(a[0], c[0])
    assert not torch.equal(a[1], c[1])


def test_questions_get_the_prefix_and_ten_extra_tokens():
    processor = FakeProcessor()
    processor.process_queries(["a b"])
    assert processor.text == ["a b" + "<|endoftext|>" * 10]
    processor.query_prefix = "Query: "
    processor.process_queries(["x", "y"])
    end = "<|endoftext|>" * 10
    assert processor.text == ["Query: x" + end, "Query: y" + end]
    assert processor.options == {"padding": "longest", "return_tensors": "pt"}


def test_images_become_rgb_with_one_padded_row_each():
    processor = FakeProcessor()
    out = processor.process_images([Image.new("L", (9, 9)), Image.new("RGBA", (9, 9))])
    assert [image.mode for image in processor.images] == ["RGB", "RGB"]
    assert processor.text == [IMAGE_PROMPT, IMAGE_PROMPT]
    assert processor.options == {"padding": "longest", "return_tensors": "pt"}
    assert out["pixel_values"][:, :, 0].tolist() == [[4.0] * 4 + [0.0] * 4, [8.0] * 8]


@pytest.mark.parametrize("batch_size", [1, 2, 128])
def test_maxsim_adds_up_each_tokens_best_match(batch_size):
    questions = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 1.0], [0.0, 0.0]]])
    images = torch.tensor(
        [[[1.0, 2.0], [3.0, 0.0]], [[0.0, 5.0], [4.0, 4.0]], [[1.0, 1.0], [0.0, 0.0]]]
    )
    # question 1: best x + best y; question 2: best x + y (its second token is padding)
    scores = ColQwen2_5_Processor.score_multi_vector(questions, images, batch_size)
    assert scores.tolist() == [[5.0, 9.0, 2.0], [3.0, 8.0, 2.0]]
    assert scores.dtype == torch.float32


def test_a_trained_adapter_can_be_saved_and_loaded_again(model, tmp_path):
    model.save_pretrained(tmp_path / "base")
    base = ColQwen2_5.from_pretrained(tmp_path / "base")
    layers = r".*(language_model.*q_proj|custom_text_proj)$"
    adapter = get_peft_model(base, LoraConfig(r=2, target_modules=layers))
    with torch.no_grad():
        for name, weight in adapter.named_parameters():
            if "lora_B" in name:
                weight.fill_(0.1)
    adapter.save_pretrained(tmp_path / "first")

    # like train.py: load an adapter, train it further, save it
    loaded = ColQwen2_5.from_pretrained(tmp_path / "first").eval()
    with torch.no_grad():
        for name, weight in loaded.named_parameters():
            if "lora_B" in name:
                weight.mul_(2)
    loaded.save_pretrained(tmp_path / "second")
    again = ColQwen2_5.from_pretrained(tmp_path / "second").eval()

    weights = {n: w for n, w in again.named_parameters() if "lora_B" in n}
    assert len(weights) == 3  # two q_proj layers and the last layer
    assert all(torch.equal(w, torch.full_like(w, 0.2)) for w in weights.values())
    inputs = {
        "input_ids": torch.tensor([[5, 6, 7]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
    }
    with torch.no_grad():
        assert torch.equal(again(**inputs), loaded(**inputs))
        assert not torch.equal(again(**inputs), model(**inputs))
