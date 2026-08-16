import copy
from typing import Dict

import folder_paths
import torch
from safetensors.torch import load_file


class MinimaxH3ApplyTextEmbeddings:
    """Apply weighted MiniMax-H3 text embedding templates to an existing conditioning."""

    EMBEDDING_WIDTH = 5120
    TAG_KEYS = ("minimax_token_tags", "text_token_tags")
    _cache: Dict[str, torch.Tensor] = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding_name": (folder_paths.get_filename_list("embeddings"),),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "apply"
    CATEGORY = "conditioning/minimax_h3"

    def _load_embedding(self, path: str) -> torch.Tensor:
        cached = self._cache.get(path)
        if cached is not None:
            return cached

        tensors = load_file(path)
        if "weight" not in tensors:
            keys = ", ".join(sorted(tensors.keys()))
            raise KeyError(f"Expected key 'weight' in {path}. Found keys: {keys}")

        weight = tensors["weight"]
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D tensor for 'weight' in {path}, got shape {tuple(weight.shape)}")
        if weight.shape[1] != self.EMBEDDING_WIDTH:
            raise ValueError(
                f"Expected embedding width {self.EMBEDDING_WIDTH} in {path}, got shape {tuple(weight.shape)}"
            )

        # Keep a CPU copy cached; cast/move later based on each conditioning tensor.
        self._cache[path] = weight.detach().cpu().contiguous()
        return self._cache[path]

    def _prepend_tokens(self, base: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        if base.ndim == 2:
            return torch.cat([extra.to(base.device, base.dtype), base], dim=0)
        if base.ndim == 3:
            # Expected shape like [batch, tokens, channels].
            extra_3d = extra.to(base.device, base.dtype).unsqueeze(0).expand(base.shape[0], -1, -1)
            return torch.cat([extra_3d, base], dim=1)
        raise ValueError(
            f"Unsupported conditioning tensor rank {base.ndim}. Expected 2D or 3D tensor."
        )

    def _prepend_token_tags_if_present(self, meta: dict, n_tokens: int, device: torch.device):
        # Comfy MiniMax H3 consumes `minimax_token_tags`, while some pipelines use
        # `text_token_tags`; support both so token/tag lengths stay aligned.
        for key in self.TAG_KEYS:
            if key not in meta:
                continue
            tags = meta.get(key)

            if torch.is_tensor(tags):
                tags = tags.view(-1)
                ones = torch.ones((n_tokens,), dtype=tags.dtype, device=device)
                meta[key] = torch.cat([ones, tags.to(device)], dim=0)
            elif isinstance(tags, list):
                meta[key] = ([1] * n_tokens) + list(tags)

    def apply(self, conditioning, embedding_name, strength):
        if float(strength) == 0.0:
            return (conditioning,)

        path = folder_paths.get_full_path_or_raise("embeddings", embedding_name)
        merged = self._load_embedding(path) * float(strength)
        added_tokens = merged.shape[0]

        out = []
        for item in conditioning:
            if not isinstance(item, (list, tuple)) or len(item) == 0 or not torch.is_tensor(item[0]):
                out.append(item)
                continue

            base_tensor = item[0]
            updated_tensor = self._prepend_tokens(base_tensor, merged)

            if len(item) == 1:
                out.append([updated_tensor])
                continue

            meta = copy.deepcopy(item[1]) if isinstance(item[1], dict) else item[1]
            if isinstance(meta, dict):
                self._prepend_token_tags_if_present(meta, added_tokens, updated_tensor.device)

            out.append([updated_tensor, meta])

        return (out,)


NODE_CLASS_MAPPINGS = {
    "MinimaxH3ApplyTextEmbeddings": MinimaxH3ApplyTextEmbeddings,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MinimaxH3ApplyTextEmbeddings": "MiniMax-H3 Apply Text Embeddings",
}
