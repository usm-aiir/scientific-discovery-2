"""ColQwen2.5 on top of transformers: the model, and the processor that prepares its inputs."""

import torch
from torch import nn
from transformers import Qwen2_5_VLModel, Qwen2VLProcessor

VECTOR_SIZE = 128
IMAGE_PROMPT = (
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Describe the image.<|im_end|><|endoftext|>"
)
# Added after every question; the model learned to use these extra tokens.
QUERY_SUFFIX = "<|endoftext|>" * 10


# The saved adapters store the name custom_text_proj, so it can't be renamed.
class ColQwen2_5(Qwen2_5_VLModel):  # noqa: N801
    """Qwen2.5-VL with a last layer that turns every token into a vector of length 1."""

    # Weight names in the saved models -> names in transformers.
    _checkpoint_conversion_mapping = {
        r"^base_model\.model\.custom_text_proj": "custom_text_proj",
        r"^model\.layers": "language_model.layers",
        r"^model\.embed_tokens": "language_model.embed_tokens",
        r"^model\.norm": "language_model.norm",
    }

    def __init__(self, config):
        super().__init__(config)
        self.custom_text_proj = nn.Linear(config.text_config.hidden_size, VECTOR_SIZE)
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # Without the mapping, weights that don't match by name would stay random.
        kwargs.setdefault("key_mapping", dict(cls._checkpoint_conversion_mapping))
        return super().from_pretrained(*args, **kwargs)

    def forward(self, attention_mask, pixel_values=None, image_grid_thw=None, **inputs):
        """Return a (batch, tokens, 128) tensor, with zeros at the padding."""
        if pixel_values is not None:  # drop the padding process_images added
            sizes = image_grid_thw[:, 1] * image_grid_thw[:, 2]
            pixel_values = torch.cat([p[:n] for p, n in zip(pixel_values, sizes)])
        hidden = (
            super()
            .forward(
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                use_cache=False,
                return_dict=True,
                **inputs,
            )
            .last_hidden_state
        )
        vectors = self.custom_text_proj(hidden)
        vectors = vectors / vectors.norm(dim=-1, keepdim=True)
        return vectors * attention_mask.unsqueeze(-1)


class ColQwen2_5_Processor(Qwen2VLProcessor):  # noqa: N801
    """Turns questions and images into model inputs, padded on the left."""

    query_prefix = ""

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        video_processor=None,
        chat_template=None,
        **kwargs,
    ):
        super().__init__(
            image_processor, tokenizer, video_processor, chat_template, **kwargs
        )
        self.tokenizer.padding_side = "left"

    def process_queries(self, texts):
        """Questions -> padded token ids and attention mask."""
        texts = [self.query_prefix + text + QUERY_SUFFIX for text in texts]
        return self(text=texts, padding="longest", return_tensors="pt")

    def process_images(self, images):
        """Images -> model inputs, with each image's patches padded to the longest image."""
        batch = self(
            text=[IMAGE_PROMPT] * len(images),
            images=[image.convert("RGB") for image in images],
            padding="longest",
            return_tensors="pt",
        )
        # One row per image, so a batch can be split between GPUs.
        sizes = batch["image_grid_thw"][:, 1] * batch["image_grid_thw"][:, 2]
        batch["pixel_values"] = nn.utils.rnn.pad_sequence(
            torch.split(batch["pixel_values"], sizes.tolist()), batch_first=True
        )
        return batch

    @staticmethod
    def score_multi_vector(queries, images, batch_size=128):
        """
        Score every question against every image with MaxSim.

        Parameters
        ----------
        queries : torch.Tensor
            Question vectors, (questions, tokens, dim), with zeros at the padding.
        images : torch.Tensor
            Image vectors, (images, tokens, dim), on the same device.
        batch_size : int, optional
            Questions and images scored at once.

        Returns
        -------
        torch.Tensor
            (questions, images) scores in float32 on the CPU.
        """
        rows = [
            torch.cat(
                [
                    torch.einsum("bnd,csd->bcns", q, d).amax(dim=3).sum(dim=2)
                    for d in images.split(batch_size)
                ],
                dim=1,
            ).cpu()
            for q in queries.split(batch_size)
        ]
        return torch.cat(rows).float()
